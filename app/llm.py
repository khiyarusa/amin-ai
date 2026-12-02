"""Minimal async client for a local llama.cpp server.

The browser never talks to llama.cpp directly. Keeping one small adapter here
means the UI stays stable if the inference engine changes later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx


class UpstreamError(RuntimeError):
    """Raised when the local inference server is unreachable or rejects a request."""


@dataclass(frozen=True)
class ChatParams:
    temperature: float
    top_p: float
    top_k: int
    max_tokens: int


class LlamaClient:
    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = httpx.Timeout(connect=10.0, read=timeout, write=30.0, pool=10.0)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)

    async def health(self) -> dict[str, Any]:
        """Return {'ok': bool, 'status': str} without raising for a down server."""
        try:
            async with self._client() as client:
                response = await client.get("/health", timeout=3.0)
            if response.status_code == 200:
                return {"ok": True, "status": "ready"}
            return {"ok": False, "status": "loading" if response.status_code == 503 else "down"}
        except (httpx.HTTPError, OSError):
            return {"ok": False, "status": "down"}

    async def models(self) -> dict[str, Any]:
        try:
            async with self._client() as client:
                response = await client.get("/v1/models", timeout=5.0)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError, OSError) as exc:
            raise UpstreamError("مدل محلی در دسترس نیست.") from exc

    def _payload(
        self,
        messages: list[dict[str, str]],
        params: ChatParams,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": "amin-local",
            "messages": messages,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "max_tokens": params.max_tokens,
            "stream": stream,
            "stream_options": {"include_usage": True},
            "cache_prompt": True,
            # Qwen3 supports a "thinking" mode. Amin's first release uses the
            # faster non-thinking mode; the UI does not expose raw reasoning.
            "chat_template_kwargs": {"enable_thinking": False},
        }

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        params: ChatParams,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield simplified events: delta, done, or error."""
        payload = self._payload(messages, params, stream=True)
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        saw_content = False

        try:
            async with self._client() as client:
                async with client.stream(
                    "POST", "/v1/chat/completions", json=payload
                ) as response:
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", "replace")
                        raise UpstreamError(self._error_message(response.status_code, body))

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue

                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        if chunk.get("timings"):
                            timings = chunk["timings"]

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if text:
                            saw_content = True
                            yield {"type": "delta", "text": text}

            if not saw_content:
                yield {
                    "type": "error",
                    "message": "پاسخی از مدل دریافت نشد. لطفاً دوباره تلاش کنید.",
                }
                return

            yield {
                "type": "done",
                "usage": usage,
                "timings": timings,
            }
        except UpstreamError:
            raise
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                "پاسخ مدل بیش از حد طول کشید. لطفاً دوباره تلاش کنید."
            ) from exc
        except (httpx.HTTPError, OSError) as exc:
            raise UpstreamError(
                "ارتباط با موتور محلی برقرار نشد. مطمئن شوید سرور مدل در حال اجراست."
            ) from exc

    async def complete(
        self,
        messages: list[dict[str, str]],
        params: ChatParams,
    ) -> dict[str, Any]:
        """Non-streaming completion used by smoke tests and diagnostics."""
        payload = self._payload(messages, params, stream=False)
        try:
            async with self._client() as client:
                response = await client.post("/v1/chat/completions", json=payload)
            if response.status_code >= 400:
                raise UpstreamError(
                    self._error_message(response.status_code, response.text)
                )
            data = response.json()
            choices = data.get("choices") or []
            text = ""
            if choices:
                text = (choices[0].get("message") or {}).get("content") or ""
            return {
                "text": text,
                "usage": data.get("usage") or {},
                "timings": data.get("timings") or {},
            }
        except UpstreamError:
            raise
        except httpx.TimeoutException as exc:
            raise UpstreamError("پاسخ مدل بیش از حد طول کشید.") from exc
        except (httpx.HTTPError, ValueError, OSError) as exc:
            raise UpstreamError("ارتباط با موتور محلی برقرار نشد.") from exc

    @staticmethod
    def _error_message(status: int, body: str) -> str:
        # Do not include the upstream body: it can echo prompt text, and this
        # string is both shown to the user and written to logs.
        del body
        if status in (400, 422):
            return "درخواست برای مدل معتبر نبود. لطفاً گفتگوی جدیدی شروع کنید."
        if status == 404:
            return "مسیر مدل محلی پیدا نشد. نسخه llama.cpp را بررسی کنید."
        return f"موتور محلی خطا داد (کد {status}). جزئیات در پنجره اجرا دیده می‌شود."
