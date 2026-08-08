import json
import unittest
from unittest import mock

import requests

from mathformula.client import (
    AuthError,
    NvidiaClient,
    NvidiaError,
    RateLimitError,
    _redact,
)


def fake_response(status=200, body=None, text=None, headers=None):
    resp = mock.Mock(spec=requests.Response)
    resp.status_code = status
    resp.headers = headers or {}
    resp.text = text if text is not None else json.dumps(body or {})
    if body is None and text is not None:
        resp.json.side_effect = ValueError("not json")
    else:
        resp.json.return_value = body or {}
    return resp


def completion(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def client_with(responses, **kwargs):
    return NvidiaClient(api_key="nvapi-test-key-000000000000", session=FakeSession(responses), **kwargs)


class TestRedact(unittest.TestCase):
    def test_long_key_keeps_only_edges(self):
        out = _redact("nvapi-aaaaaaaaaaaaaaaaSECRETbbbb1234")
        self.assertNotIn("SECRET", out)
        self.assertTrue(out.startswith("nvapi-aa"))
        self.assertTrue(out.endswith("1234"))

    def test_short_key_fully_masked(self):
        self.assertEqual(_redact("nvapi-abc"), "nvapi-***")


class TestAuth(unittest.TestCase):
    def test_missing_key_raises_with_guidance(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(AuthError) as ctx:
                NvidiaClient()
        self.assertIn("NVIDIA_API_KEY", str(ctx.exception))

    def test_env_key_is_used(self):
        with mock.patch.dict("os.environ", {"NVIDIA_API_KEY": "nvapi-from-env"}, clear=True):
            self.assertEqual(NvidiaClient().api_key, "nvapi-from-env")

    def test_401_raises_auth_error_without_leaking_key(self):
        c = client_with([fake_response(401, {"detail": "invalid key"})])
        with self.assertRaises(AuthError) as ctx:
            c.chat([{"role": "user", "content": "hi"}])
        self.assertNotIn("nvapi-test-key-000000000000", str(ctx.exception))

    def test_403_raises_auth_error(self):
        c = client_with([fake_response(403, {"detail": "forbidden"})])
        with self.assertRaises(AuthError):
            c.chat([{"role": "user", "content": "hi"}])


class TestRequestShape(unittest.TestCase):
    def test_posts_openai_compatible_payload(self):
        session = FakeSession([fake_response(200, completion("x^2"))])
        c = NvidiaClient(api_key="nvapi-k", session=session)
        c.chat([{"role": "user", "content": "hi"}], model="nvidia/other")

        call = session.calls[0]
        self.assertEqual(call["url"], "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(call["headers"]["Authorization"], "Bearer nvapi-k")
        self.assertEqual(call["json"]["model"], "nvidia/other")
        self.assertFalse(call["json"]["stream"])
        self.assertEqual(call["json"]["temperature"], 0.0)

    def test_base_url_trailing_slash_is_normalised(self):
        session = FakeSession([fake_response(200, completion("x"))])
        c = NvidiaClient(api_key="nvapi-k", base_url="https://example.test/v1/", session=session)
        c.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(session.calls[0]["url"], "https://example.test/v1/chat/completions")


class TestRetries(unittest.TestCase):
    @mock.patch("mathformula.client.time.sleep")
    def test_retries_500_then_succeeds(self, sleep):
        c = client_with([fake_response(500, {"e": "boom"}), fake_response(200, completion("a+b"))])
        self.assertEqual(c.chat([{"role": "user", "content": "hi"}]), "a+b")
        sleep.assert_called_once()

    @mock.patch("mathformula.client.time.sleep")
    def test_exhausted_429_raises_rate_limit(self, sleep):
        c = client_with([fake_response(429, {"e": "slow down"})] * 4)
        with self.assertRaises(RateLimitError):
            c.chat([{"role": "user", "content": "hi"}])

    @mock.patch("mathformula.client.time.sleep")
    def test_retry_after_header_is_honoured(self, sleep):
        c = client_with(
            [
                fake_response(429, {"e": "slow"}, headers={"Retry-After": "7"}),
                fake_response(200, completion("z")),
            ]
        )
        c.chat([{"role": "user", "content": "hi"}])
        sleep.assert_called_once_with(7.0)

    @mock.patch("mathformula.client.time.sleep")
    def test_network_errors_retry_then_fail(self, sleep):
        c = client_with([requests.ConnectionError("dns")] * 4)
        with self.assertRaises(NvidiaError):
            c.chat([{"role": "user", "content": "hi"}])

    def test_404_names_the_model_and_does_not_retry(self):
        session = FakeSession([fake_response(404, {"e": "no model"})])
        c = NvidiaClient(api_key="nvapi-k", model="nvidia/typo", session=session)
        with self.assertRaises(NvidiaError) as ctx:
            c.chat([{"role": "user", "content": "hi"}])
        self.assertIn("nvidia/typo", str(ctx.exception))
        self.assertEqual(len(session.calls), 1)


class TestResponseParsing(unittest.TestCase):
    def test_plain_string_content(self):
        c = client_with([fake_response(200, completion("\\frac{1}{2}"))])
        self.assertEqual(c.chat([{"role": "user", "content": "hi"}]), "\\frac{1}{2}")

    def test_content_parts_are_joined(self):
        body = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "x^2 "},
                            {"type": "text", "text": "+ 1"},
                        ]
                    }
                }
            ]
        }
        c = client_with([fake_response(200, body)])
        self.assertEqual(c.chat([{"role": "user", "content": "hi"}]), "x^2 + 1")

    def test_falls_back_to_reasoning_content(self):
        body = {"choices": [{"message": {"content": "", "reasoning_content": "e^{i\\pi}"}}]}
        c = client_with([fake_response(200, body)])
        self.assertEqual(c.chat([{"role": "user", "content": "hi"}]), "e^{i\\pi}")

    def test_non_json_body_raises(self):
        c = client_with([fake_response(200, body=None, text="<html>gateway</html>")])
        with self.assertRaises(NvidiaError):
            c.chat([{"role": "user", "content": "hi"}])

    def test_no_choices_raises(self):
        c = client_with([fake_response(200, {"choices": []})])
        with self.assertRaises(NvidiaError):
            c.chat([{"role": "user", "content": "hi"}])

    def test_empty_content_raises(self):
        c = client_with([fake_response(200, completion("   "))])
        with self.assertRaises(NvidiaError):
            c.chat([{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    unittest.main()
