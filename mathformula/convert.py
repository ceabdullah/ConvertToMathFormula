"""Turn an image of math, or a description of it, into a formula string."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from .client import NvidiaClient

OUTPUT_FORMATS = ("latex", "asciimath", "mathml")

_FORMAT_INSTRUCTIONS = {
    "latex": "LaTeX math (no surrounding $ or $$ delimiters, no \\begin{equation})",
    "asciimath": "AsciiMath",
    "mathml": "MathML (a single <math> element)",
}

_SYSTEM_PROMPT = (
    "You transcribe mathematics into machine-readable notation. "
    "Reply with the formula and nothing else: no explanation, no preamble, "
    "no markdown code fences, no delimiters. If the input contains several "
    "distinct equations, put each on its own line. If you cannot read any "
    "math in the input, reply with exactly: NO_MATH_FOUND"
)

_MIME_BY_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)

# Images are inlined as data URIs, and NVIDIA's endpoint caps a single request
# body well below what a large photo encodes to. Fail early with advice rather
# than letting the server return an opaque 413.
MAX_IMAGE_BYTES = 180_000


class NoMathFound(ValueError):
    """The model reported that the input contained no readable math."""


def detect_mime(data: bytes, path: Path) -> str:
    for magic, mime in _MIME_BY_MAGIC:
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix in (".png", ".gif", ".webp"):
        return f"image/{suffix.lstrip('.')}"
    raise ValueError(
        f"Could not determine an image type for {path}. "
        f"Supported: png, jpeg, gif, webp."
    )


def encode_image(path: str | Path) -> str:
    """Read an image and return it as a base64 data URI."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such image: {path}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Image is empty: {path}")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image is {len(data):,} bytes; the inline limit is "
            f"{MAX_IMAGE_BYTES:,}. Downscale it first, e.g. "
            f"`magick {path} -resize 1200x -quality 80 smaller.jpg`."
        )
    mime = detect_mime(data, path)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def build_messages(
    *,
    text: str | None = None,
    image_path: str | Path | None = None,
    image_data_uri: str | None = None,
    output_format: str = "latex",
) -> list[dict[str, Any]]:
    """Build the chat messages.

    The image may come from disk (`image_path`) or already encoded
    (`image_data_uri`) — the web front end captures frames in the browser and
    posts a data URI, so there is no file to read.
    """
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(
            f"Unknown output format {output_format!r}. Choose from: {', '.join(OUTPUT_FORMATS)}"
        )
    if image_path and image_data_uri:
        raise ValueError("Pass image_path or image_data_uri, not both.")
    if not text and not image_path and not image_data_uri:
        raise ValueError("Provide text, an image, or both.")

    instruction = f"Transcribe the mathematics as {_FORMAT_INSTRUCTIONS[output_format]}."

    content: list[dict[str, Any]] = []
    uri = image_data_uri or (encode_image(image_path) if image_path else None)
    if uri:
        content.append({"type": "image_url", "image_url": {"url": uri}})
        if text:
            instruction = f"{instruction}\n\nAdditional context: {text}"
    elif text:
        instruction = f"{instruction}\n\nInput:\n{text}"

    content.append({"type": "text", "text": instruction})

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def clean_output(raw: str) -> str:
    """Strip the wrappers models add despite being told not to."""
    out = raw.strip()

    # Reasoning models may emit a <think>...</think> block before the answer.
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL | re.IGNORECASE).strip()

    # ```latex ... ``` or plain ``` ... ```
    fence = re.match(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", out, flags=re.DOTALL)
    if fence:
        out = fence.group(1).strip()

    # $$...$$, \[...\], \(...\), then single $...$
    for opener, closer in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)")):
        if out.startswith(opener) and out.endswith(closer) and len(out) > len(opener) + len(closer):
            out = out[len(opener) : -len(closer)].strip()
            break
    else:
        if out.startswith("$") and out.endswith("$") and len(out) > 2:
            out = out[1:-1].strip()

    return out


def convert(
    *,
    text: str | None = None,
    image_path: str | Path | None = None,
    output_format: str = "latex",
    client: NvidiaClient | None = None,
    model: str | None = None,
    raw: bool = False,
) -> str:
    """Convert math to a formula string. Raises NoMathFound if there is none."""
    client = client or NvidiaClient()
    messages = build_messages(text=text, image_path=image_path, output_format=output_format)
    response = client.chat(messages, model=model)

    if raw:
        return response

    cleaned = clean_output(response)
    if cleaned.strip().upper().startswith("NO_MATH_FOUND"):
        raise NoMathFound("The model found no readable math in the input.")
    return cleaned
