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
from app.context import build_context
from app.knowledge import KnowledgeBase, get_knowledge_base
from app.llm import ChatParams, LlamaClient, UpstreamError
from app.search import WebSearch, needs_search

logger = logging.getLogger("amin")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("پیام خالی است.")
        return value


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)
    max_tokens: int | None = Field(default=None, ge=32, le=1024)
    web: bool = False

    @field_validator("messages")
    @classmethod
    def last_message_must_be_user(cls, value: list[Message]) -> list[Message]:
        if value[-1].role != "user":
            raise ValueError("آخرین پیام باید از طرف کاربر باشد.")
        return value


def prepare_messages(
    messages: list[Message], settings: Settings, max_chars: int | None = None
) -> list[dict[str, str]]:
    """Keep recent turns within a small context budget, then add the system prompt."""
    clean = [
        {"role": m.role, "content": m.content.strip()}
        for m in messages
        if m.content.strip()
    ][-settings.max_history_messages :]

    budget = max_chars or settings.max_history_chars
    total = 0
    kept: list[dict[str, str]] = []
    for item in reversed(clean):
        total += len(item["content"])
        if kept and total > budget:
            break
        kept.append(item)
    kept.reverse()

    if not kept or kept[-1]["role"] != "user":
        raise ValueError("پیام کاربر یافت نشد.")

    return [{"role": "system", "content": settings.system_prompt}, *kept]


def _sse(event: dict[str, Any]) -> str:
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return f"data: {data}\n\n"


def _query_from(messages: list[Message]) -> str:
    users = [m.content.strip() for m in messages if m.role == "user"]
    if not users:
        return ""
    query = users[-1]
    if len(query) < 14 and len(users) > 1:
        query = f"{users[-2]} {query}"
    return query[:400]


def create_app(
    settings: Settings | None = None,
    client: LlamaClient | None = None,
    search: WebSearch | None = None,
    knowledge: KnowledgeBase | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    llama = client or LlamaClient(settings.llama_base_url, settings.request_timeout)
    web = search or WebSearch(
        timeout=min(7.0, settings.search_timeout),
        max_results=settings.search_max_results,
        max_context_chars=settings.search_context_chars,
    )
    kb = knowledge or get_knowledge_base()

    app = FastAPI(
        title="Amin AI",
        version=settings.version,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.llama = llama
    app.state.search = web
    app.state.knowledge = kb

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
                "web_search": True,
                "knowledge_base": True,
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
            prepare_messages(payload.messages, settings)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)

        query = _query_from(payload.messages)
        params = ChatParams(
            temperature=settings.temperature,
            top_p=settings.top_p,
            top_k=settings.top_k,
            max_tokens=payload.max_tokens or settings.max_tokens,
        )
        do_web = payload.web and needs_search(query)

        async def event_stream() -> AsyncIterator[str]:
            started = time.perf_counter()
            try:
                if do_web:
                    yield _sse(
                        {"type": "status", "message": "در حال جست‌وجوی وب…"}
                    )

                built = await build_context(
                    query, settings, web, kb, web_enabled=do_web
                )
                if built.web_error:
                    yield _sse({"type": "warning", "message": built.web_error})
                if built.sources:
                    yield _sse(
                        {
                            "type": "sources",
                            "sources": [source.as_public() for source in built.sources],
                        }
                    )

                if built.fallback:
                    yield _sse({"type": "delta", "text": built.fallback})
                    yield _sse(
                        {
                            "type": "done",
                            "usage": {"completion_tokens": 0},
                            "timings": {},
                            "elapsed_ms": round((time.perf_counter() - started) * 1000),
                            "web_used": built.web_used,
                        }
                    )
                    return

                max_history = (
                    settings.web_history_chars
                    if built.web_used or built.sources
                    else settings.max_history_chars
                )
                try:
                    messages = prepare_messages(
                        payload.messages, settings, max_chars=max_history
                    )
                except ValueError as exc:
                    yield _sse({"type": "error", "message": str(exc)})
                    return

                messages[0]["content"] = built.system_prompt

                if await request.is_disconnected():
                    return

                async for event in llama.stream_chat(messages, params):
                    if await request.is_disconnected():
                        break
                    if event.get("type") == "done":
                        event["elapsed_ms"] = round(
                            (time.perf_counter() - started) * 1000
                        )
                        event["web_used"] = built.web_used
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
