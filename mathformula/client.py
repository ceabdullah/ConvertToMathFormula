"""Minimal client for NVIDIA's OpenAI-compatible chat completions endpoint.

Deliberately built on `requests` rather than the `openai` SDK: the surface we
need is one POST, and a thin wrapper keeps the dependency list to one package
and the failure modes readable.
"""

from __future__ import annotations

import os
import time
from typing import Any
from urllib.parse import urlparse

import requests

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/cosmos3-nano-reasoner"
DEFAULT_TIMEOUT = 60.0
MAX_ATTEMPTS = 4


class NvidiaError(RuntimeError):
    """Any failure talking to the NVIDIA API."""


class AuthError(NvidiaError):
    """The API key was missing, rejected, or lacks access to the model."""


class RateLimitError(NvidiaError):
    """Rate limited, and retries did not clear it."""


def is_local_endpoint(base_url: str) -> bool:
    """True for a NIM running on this machine, which serves without auth.

    `docker run ... nvcr.io/nim/nvidia/cosmos3-reasoner` exposes an
    OpenAI-compatible server on 127.0.0.1:8000 that takes no Authorization
    header, so requiring a key there would be wrong.
    """
    host = urlparse(base_url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local")


def _redact(key: str) -> str:
    """Render a key safely for logs and error messages."""
    if len(key) <= 12:
        return "nvapi-***"
    return f"{key[:9]}...{key[-4:]}"


class NvidiaClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("NVIDIA_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        if not self.api_key and not is_local_endpoint(self.base_url):
            raise AuthError(
                "No API key. Set NVIDIA_API_KEY in the environment (or copy "
                ".env.example to .env), or pass api_key=. Get one at "
                "https://build.nvidia.com. A NIM you run yourself needs no key — "
                "point NVIDIA_BASE_URL at it, e.g. http://127.0.0.1:8000/v1."
            )
        self.model = model or os.environ.get("NVIDIA_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self._session = session or requests.Session()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Send a chat completion and return the assistant's text content."""
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/chat/completions"

        last_error: str | None = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                resp = self._session.post(url, json=payload, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = f"network error: {exc}"
                if attempt == MAX_ATTEMPTS - 1:
                    break
                time.sleep(2**attempt)
                continue

            if resp.status_code in (401, 403):
                raise AuthError(
                    f"NVIDIA API rejected key {_redact(self.api_key)} "
                    f"(HTTP {resp.status_code}). The key may be revoked, expired, "
                    f"or lack access to model '{payload['model']}'. "
                    f"Response: {_body_snippet(resp)}"
                )
            if resp.status_code == 404:
                raise NvidiaError(
                    f"Model '{payload['model']}' not found at {self.base_url}. "
                    f"Check the model id against https://build.nvidia.com. "
                    f"Response: {_body_snippet(resp)}"
                )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}: {_body_snippet(resp)}"
                if attempt == MAX_ATTEMPTS - 1:
                    break
                time.sleep(_retry_delay(resp, attempt))
                continue
            if resp.status_code >= 400:
                raise NvidiaError(f"HTTP {resp.status_code}: {_body_snippet(resp)}")

            return _extract_content(resp)

        if last_error and last_error.startswith("HTTP 429"):
            raise RateLimitError(f"Rate limited after {MAX_ATTEMPTS} attempts. {last_error}")
        raise NvidiaError(f"Request failed after {MAX_ATTEMPTS} attempts. {last_error}")


def _retry_delay(resp: requests.Response, attempt: int) -> float:
    """Honour Retry-After when the server sends it, else exponential backoff."""
    header = resp.headers.get("Retry-After")
    if header:
        try:
            return min(float(header), 30.0)
        except ValueError:
            pass
    return float(2**attempt)


def _body_snippet(resp: requests.Response, limit: int = 300) -> str:
    text = (resp.text or "").strip().replace("\n", " ")
    return text[:limit] if text else "<empty body>"


def _extract_content(resp: requests.Response) -> str:
    try:
        data = resp.json()
    except ValueError as exc:
        raise NvidiaError(f"Response was not JSON: {_body_snippet(resp)}") from exc

    choices = data.get("choices")
    if not choices:
        raise NvidiaError(f"Response contained no choices: {data}")

    message = choices[0].get("message") or {}
    content = message.get("content")

    # Reasoning models may split the answer across content parts, or return the
    # visible answer alongside a separate reasoning field.
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        content = "".join(parts)

    if not content:
        content = message.get("reasoning_content") or ""

    if not content.strip():
        raise NvidiaError(f"Model returned empty content. Full choice: {choices[0]}")

    return content
