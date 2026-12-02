"""Amin AI web application.

Run locally with:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.config import Settings, get_settings
from app.llm import ChatParams, LlamaClient, UpstreamError

logger = logging.getLogger("amin")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)
    max_tokens: int | None = Field(default=None, ge=32, le=1024)

    @field_validator("messages")
    @classmethod
    def last_message_must_be_user(cls, value: list[Message]) -> list[Message]:
        if value[-1].role != "user":
            raise ValueError("آخرین پیام باید از طرف کاربر باشد.")
        return value


def prepare_messages(
    messages: list[Message], settings: Settings
) -> list[dict[str, str]]:
    """Keep recent turns within a small context budget, then add the system prompt."""
    clean = [
        {"role": m.role, "content": m.content.strip()}
        for m in messages
        if m.content.strip()
    ][-settings.max_history_messages :]

    total = 0
    kept: list[dict[str, str]] = []
    for item in reversed(clean):
        total += len(item["content"])
        if kept and total > settings.max_history_chars:
            break
        kept.append(item)
    kept.reverse()

    if not kept or kept[-1]["role"] != "user":
        raise ValueError("پیام کاربر یافت نشد.")

    return [{"role": "system", "content": settings.system_prompt}, *kept]


def _sse(event: dict[str, Any]) -> str:
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return f"data: {data}\n\n"


def create_app(
    settings: Settings | None = None,
    client: LlamaClient | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    llama = client or LlamaClient(settings.llama_base_url, settings.request_timeout)

    app = FastAPI(
        title="Amin AI",
        version=settings.version,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.llama = llama

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_body_bytes:
            return JSONResponse(
                {"detail": "درخواست بیش از حد بزرگ است."}, status_code=413
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
        return response

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        upstream = await llama.health()
        return {
            "status": "ok" if upstream["ok"] else "degraded",
            "engine": upstream["status"],
            "version": settings.version,
        }

    @app.get("/api/info")
    async def info() -> dict[str, Any]:
        return {
            "name": settings.app_name,
            "name_latin": settings.app_name_latin,
            "version": settings.version,
            "model": settings.model_display,
            "base_model": settings.base_model,
            "base_model_license": settings.base_model_license,
            "base_model_url": settings.base_model_url,
            "backend": settings.backend,
            "capabilities": {
                "web_search": False,
                "local_only": True,
                "streaming": True,
            },
        }

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
        total_chars = sum(len(m.content) for m in payload.messages)
        if total_chars > settings.max_input_chars:
            return JSONResponse(
                {
                    "detail": (
                        f"متن گفتگو طولانی است (حداکثر {settings.max_input_chars} نویسه). "
                        "گفتگوی جدیدی شروع کنید."
                    )
                },
                status_code=413,
            )

        try:
            messages = prepare_messages(payload.messages, settings)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)

        params = ChatParams(
            temperature=settings.temperature,
            top_p=settings.top_p,
            top_k=settings.top_k,
            max_tokens=payload.max_tokens or settings.max_tokens,
        )

        async def event_stream() -> AsyncIterator[str]:
            started = time.perf_counter()
            try:
                async for event in llama.stream_chat(messages, params):
                    if await request.is_disconnected():
                        break
                    if event.get("type") == "done":
                        event["elapsed_ms"] = round(
                            (time.perf_counter() - started) * 1000
                        )
                    yield _sse(event)
            except UpstreamError as exc:
                logger.warning("Upstream error: %s", exc)
                yield _sse({"type": "error", "message": str(exc)})
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected chat error")
                yield _sse(
                    {
                        "type": "error",
                        "message": "خطای پیش‌بینی‌نشده رخ داد. لطفاً دوباره تلاش کنید.",
                    }
                )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


app = create_app()
