"""HTTP server for the phone web app.

Serves the static front end and exposes two conversion endpoints. The browser
never sees the API key: it posts a capture here, and this process makes the
upstream call.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import ssl
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .client import AuthError, DEFAULT_MODEL, NvidiaClient, NvidiaError, is_local_endpoint
from .convert import NoMathFound, OUTPUT_FORMATS, clean_output, build_messages
from .sensors import fit_samples

WEB_ROOT = Path(__file__).resolve().parent.parent / "web"
MAX_BODY_BYTES = 12 * 1024 * 1024  # generous for a base64 JPEG, bounded for safety


class Handler(BaseHTTPRequestHandler):
    server_version = "mathformula"

    # ---- plumbing ---------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:
        if self.server.verbose:  # type: ignore[attr-defined]
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # The page uses the camera and motion sensors; keep it locked down
        # otherwise so a stray injected script cannot exfiltrate a capture.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("Empty request body.")
        if length > MAX_BODY_BYTES:
            raise ValueError(
                f"Body is {length:,} bytes; limit is {MAX_BODY_BYTES:,}. "
                "Capture at a lower resolution."
            )
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Body was not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("Body must be a JSON object.")
        return data

    # ---- routes -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._health()
        return self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})

        if path == "/api/convert/image":
            return self._convert_image(payload)
        if path == "/api/convert/sensor":
            return self._convert_sensor(payload)
        return self._json(404, {"error": f"No such endpoint: {path}"})

    def _health(self) -> None:
        cfg = self.server.config  # type: ignore[attr-defined]
        local = is_local_endpoint(cfg["base_url"])
        self._json(
            200,
            {
                "ok": True,
                "model": cfg["model"],
                "base_url": cfg["base_url"],
                "self_hosted": local,
                # Whether a key is configured, never the key itself.
                "key_configured": bool(cfg["api_key"]),
                "vision_ready": bool(cfg["api_key"]) or local,
                "formats": list(OUTPUT_FORMATS),
            },
        )

    def _client(self) -> NvidiaClient:
        cfg = self.server.config  # type: ignore[attr-defined]
        return NvidiaClient(
            api_key=cfg["api_key"] or None,
            base_url=cfg["base_url"],
            model=cfg["model"],
            timeout=cfg["timeout"],
        )

    def _convert_image(self, payload: dict) -> None:
        image = payload.get("image")
        if not isinstance(image, str) or not image.startswith("data:image/"):
            return self._json(400, {"error": "Expected 'image' as a data:image/... URI."})

        output_format = payload.get("format", "latex")
        if output_format not in OUTPUT_FORMATS:
            return self._json(400, {"error": f"Unknown format {output_format!r}."})

        note = payload.get("note") or None
        if note is not None and not isinstance(note, str):
            return self._json(400, {"error": "'note' must be a string."})

        try:
            messages = build_messages(
                text=note, image_data_uri=image, output_format=output_format
            )
            raw = self._client().chat(messages)
        except AuthError as exc:
            # A missing or rejected key is this deployment's configuration
            # problem, not an upstream outage.
            return self._json(503, {"error": str(exc)})
        except NvidiaError as exc:
            return self._json(502, {"error": str(exc)})
        except (ValueError, OSError) as exc:
            return self._json(400, {"error": str(exc)})

        cleaned = clean_output(raw)
        if cleaned.strip().upper().startswith("NO_MATH_FOUND"):
            return self._json(422, {"error": "No readable math in that frame.", "raw": raw})
        self._json(200, {"formula": cleaned, "raw": raw, "format": output_format})

    def _convert_sensor(self, payload: dict) -> None:
        samples = payload.get("samples")
        if not isinstance(samples, list) or not samples:
            return self._json(400, {"error": "Expected a non-empty 'samples' array."})
        if len(samples) > 20000:
            return self._json(400, {"error": "Too many samples; cap a recording at 20000."})

        channel = payload.get("channel", "magnitude")
        if not isinstance(channel, str):
            return self._json(400, {"error": "'channel' must be a string."})

        try:
            fit = fit_samples(samples, channel=channel, unit=str(payload.get("unit", "")))
        except (ValueError, TypeError, KeyError) as exc:
            return self._json(400, {"error": str(exc)})

        self._json(200, {"fit": fit.as_dict(), "formula": fit.best.latex})

    def _serve_static(self, path: str) -> None:
        relative = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (WEB_ROOT / relative).resolve()

        # Refuse anything that escapes the web root.
        if not str(target).startswith(str(WEB_ROOT.resolve())) or not target.is_file():
            return self._send(404, b"Not found", "text/plain; charset=utf-8")

        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self._send(200, target.read_bytes(), content_type)


def local_ip() -> str:
    """Best-effort LAN address, for the 'open this on your phone' hint."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mathformula-server", description="Serve the camera/sensor web app."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="Port (default: 8080).")
    parser.add_argument("--model", default=None, help=f"Model id (default: {DEFAULT_MODEL}).")
    parser.add_argument("--base-url", default=None, help="Upstream API base, e.g. a local NIM.")
    parser.add_argument("--timeout", type=float, default=90.0, help="Upstream timeout seconds.")
    parser.add_argument("--tls-cert", default=None, help="TLS certificate (needed for phone use).")
    parser.add_argument("--tls-key", default=None, help="TLS private key.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Log every request.")
    return parser


def main(argv: list[str] | None = None) -> int:
    from .cli import load_dotenv

    load_dotenv(Path.cwd() / ".env")
    args = build_parser().parse_args(argv)

    base_url = args.base_url or os.environ.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
    api_key = os.environ.get("NVIDIA_API_KEY", "")
    model = args.model or os.environ.get("NVIDIA_MODEL") or DEFAULT_MODEL

    if not api_key and not is_local_endpoint(base_url):
        print(
            "warning: no NVIDIA_API_KEY set. Sensor fitting works offline, but "
            "camera conversion will fail until you set one or point --base-url "
            "at a NIM you run yourself.",
            flush=True,
        )

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.config = {  # type: ignore[attr-defined]
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "timeout": args.timeout,
    }
    httpd.verbose = args.verbose  # type: ignore[attr-defined]

    scheme = "http"
    if args.tls_cert and args.tls_key:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.tls_cert, args.tls_key)
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
        scheme = "https"

    print(f"mathformula serving on {scheme}://{args.host}:{args.port}")
    print(f"  model     {model}")
    print(f"  upstream  {base_url}")
    if args.host in ("0.0.0.0", "::"):
        print(f"  phone     {scheme}://{local_ip()}:{args.port}")
    if scheme == "http" and args.host not in ("127.0.0.1", "localhost"):
        print(
            "  note      camera and motion sensors need a secure context; over\n"
            "            plain HTTP a phone will refuse them. Pass --tls-cert/--tls-key."
        )

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
