import json
import math
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import requests

from mathformula.client import is_local_endpoint
from mathformula.server import Handler

SECRET = "nvapi-supersecret-never-leaks-000000"
TINY_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def start_server(**config_overrides):
    config = {
        "api_key": SECRET,
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "nvidia/cosmos3-nano-reasoner",
        "timeout": 5.0,
    }
    config.update(config_overrides)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.config = config
    httpd.verbose = False
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def request(url, payload=None, method=None):
    """Return (status, parsed_body_or_text)."""
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method or ("POST" if data else "GET"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            body = response.read().decode()
            status = response.status
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()
        status = exc.code
    try:
        return status, json.loads(body)
    except json.JSONDecodeError:
        return status, body


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.httpd, self.base = start_server()
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)


class TestHealth(ServerCase):
    def test_reports_model_without_leaking_key(self):
        status, body = request(f"{self.base}/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["model"], "nvidia/cosmos3-nano-reasoner")
        self.assertTrue(body["key_configured"])
        self.assertNotIn(SECRET, json.dumps(body))

    def test_self_hosted_needs_no_key(self):
        httpd, base = start_server(api_key="", base_url="http://127.0.0.1:8000/v1")
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        _, body = request(f"{base}/api/health")
        self.assertTrue(body["self_hosted"])
        self.assertTrue(body["vision_ready"])
        self.assertFalse(body["key_configured"])

    def test_hosted_without_key_is_not_vision_ready(self):
        httpd, base = start_server(api_key="")
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        _, body = request(f"{base}/api/health")
        self.assertFalse(body["vision_ready"])


class TestStatic(ServerCase):
    def test_serves_index(self):
        status, body = request(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn("Convert", body)

    def test_serves_app_js_with_charset(self):
        status, body = request(f"{self.base}/app.js")
        self.assertEqual(status, 200)
        self.assertIn("evaluateModel", body)

    def test_path_traversal_is_refused(self):
        for attack in ("/../mathformula/client.py", "/..%2f..%2fetc%2fpasswd", "/../../etc/passwd"):
            status, _ = request(self.base + attack)
            self.assertEqual(status, 404, f"traversal not blocked: {attack}")

    def test_unknown_path_404s(self):
        status, _ = request(f"{self.base}/nope.txt")
        self.assertEqual(status, 404)


class TestSensorEndpoint(ServerCase):
    def test_fits_a_sinusoid_end_to_end(self):
        samples = [
            {
                "t": i * 10.0,
                "x": 9.81 + 0.3 * math.sin(2 * math.pi * 2.0 * (i * 0.01)),
                "y": 0.0,
                "z": 0.0,
            }
            for i in range(400)
        ]
        status, body = request(
            f"{self.base}/api/convert/sensor", {"samples": samples, "channel": "x"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["fit"]["best"]["model"], "sinusoid")
        self.assertAlmostEqual(body["fit"]["best"]["params"]["frequency_hz"], 2.0, places=2)
        self.assertIn("\\sin", body["formula"])

    def test_works_without_any_api_key(self):
        # Sensor fitting is local math; it must not depend on upstream access.
        httpd, base = start_server(api_key="")
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        samples = [{"t": i * 20.0, "x": 3.0, "y": 4.0, "z": 0.0} for i in range(40)]
        status, body = request(f"{base}/api/convert/sensor", {"samples": samples})
        self.assertEqual(status, 200)
        self.assertIn("5", body["formula"])

    def test_empty_samples_400s(self):
        status, body = request(f"{self.base}/api/convert/sensor", {"samples": []})
        self.assertEqual(status, 400)
        self.assertIn("error", body)

    def test_too_many_samples_400s(self):
        samples = [{"t": i, "x": 0.0, "y": 0.0, "z": 0.0} for i in range(20001)]
        status, _ = request(f"{self.base}/api/convert/sensor", {"samples": samples})
        self.assertEqual(status, 400)

    def test_bad_channel_400s(self):
        samples = [{"t": i * 20.0, "x": 1.0, "y": 1.0, "z": 1.0} for i in range(40)]
        status, _ = request(f"{self.base}/api/convert/sensor", {"samples": samples, "channel": "w"})
        self.assertEqual(status, 400)

    def test_malformed_json_400s(self):
        req = urllib.request.Request(
            f"{self.base}/api/convert/sensor", data=b"{not json",
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)


class TestImageEndpoint(ServerCase):
    def _stub(self, content):
        response = mock.Mock(spec=requests.Response)
        response.status_code = 200
        response.headers = {}
        response.text = ""
        response.json.return_value = {"choices": [{"message": {"content": content}}]}
        return response

    def test_converts_and_cleans(self):
        with mock.patch("requests.Session.post", return_value=self._stub("```latex\nE = mc^2\n```")):
            status, body = request(
                f"{self.base}/api/convert/image", {"image": TINY_PNG, "format": "latex"}
            )
        self.assertEqual(status, 200)
        self.assertEqual(body["formula"], "E = mc^2")

    def test_sends_key_upstream_but_not_back_to_browser(self):
        with mock.patch("requests.Session.post", return_value=self._stub("x^2")) as post:
            status, body = request(f"{self.base}/api/convert/image", {"image": TINY_PNG})
        self.assertEqual(status, 200)
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], f"Bearer {SECRET}")
        self.assertNotIn(SECRET, json.dumps(body))

    def test_image_is_forwarded_as_image_url_part(self):
        with mock.patch("requests.Session.post", return_value=self._stub("x")) as post:
            request(f"{self.base}/api/convert/image", {"image": TINY_PNG})
        content = post.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertEqual(content[0]["image_url"]["url"], TINY_PNG)

    def test_note_reaches_the_prompt(self):
        with mock.patch("requests.Session.post", return_value=self._stub("x")) as post:
            request(f"{self.base}/api/convert/image", {"image": TINY_PNG, "note": "only line two"})
        content = post.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertTrue(any("only line two" in p.get("text", "") for p in content))

    def test_no_math_found_returns_422(self):
        with mock.patch("requests.Session.post", return_value=self._stub("NO_MATH_FOUND")):
            status, body = request(f"{self.base}/api/convert/image", {"image": TINY_PNG})
        self.assertEqual(status, 422)
        self.assertIn("error", body)

    def test_non_data_uri_rejected(self):
        status, _ = request(f"{self.base}/api/convert/image", {"image": "https://evil.test/x.png"})
        self.assertEqual(status, 400)

    def test_missing_image_rejected(self):
        status, _ = request(f"{self.base}/api/convert/image", {"format": "latex"})
        self.assertEqual(status, 400)

    def test_bad_format_rejected(self):
        status, _ = request(f"{self.base}/api/convert/image", {"image": TINY_PNG, "format": "runes"})
        self.assertEqual(status, 400)

    def test_upstream_failure_becomes_502_without_key(self):
        error = requests.ConnectionError("upstream down")
        with mock.patch("requests.Session.post", side_effect=error), \
             mock.patch("mathformula.client.time.sleep"):
            status, body = request(f"{self.base}/api/convert/image", {"image": TINY_PNG})
        self.assertEqual(status, 502)
        self.assertNotIn(SECRET, json.dumps(body))

    def test_upstream_auth_failure_does_not_echo_key(self):
        # A rejected key is a configuration fault (503), not a gateway fault.
        response = mock.Mock(spec=requests.Response)
        response.status_code = 401
        response.headers = {}
        response.text = "invalid api key"
        with mock.patch("requests.Session.post", return_value=response):
            status, body = request(f"{self.base}/api/convert/image", {"image": TINY_PNG})
        self.assertEqual(status, 503)
        self.assertNotIn(SECRET, json.dumps(body))

    def test_missing_key_is_503_not_502(self):
        httpd, base = start_server(api_key="")
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        status, body = request(f"{base}/api/convert/image", {"image": TINY_PNG})
        self.assertEqual(status, 503)
        self.assertIn("NVIDIA_API_KEY", body["error"])


class TestUnknownRoute(ServerCase):
    def test_unknown_api_post_404s(self):
        status, _ = request(f"{self.base}/api/convert/telepathy", {"x": 1})
        self.assertEqual(status, 404)


class TestLocalEndpointDetection(unittest.TestCase):
    def test_local_hosts(self):
        for url in (
            "http://127.0.0.1:8000/v1",
            "http://localhost:8000/v1",
            "http://[::1]:8000/v1",
            "http://nim.local:8000/v1",
        ):
            self.assertTrue(is_local_endpoint(url), url)

    def test_remote_hosts(self):
        for url in ("https://integrate.api.nvidia.com/v1", "https://example.com/v1"):
            self.assertFalse(is_local_endpoint(url), url)


if __name__ == "__main__":
    unittest.main()
