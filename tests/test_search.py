from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

from fastapi.testclient import TestClient

from app.config import Settings
from app.knowledge import KnowledgeBase, get_knowledge_base
from app.llm import ChatParams
from app.main import create_app
from app.search import SearchContext, Source, WebSearch, clean_query, needs_search, validate_url


class FakeLlama:
    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []
        self.health_ok = True

    async def health(self) -> dict[str, Any]:
        return {"ok": self.health_ok, "status": "ready" if self.health_ok else "down"}

    async def stream_chat(
        self, messages: list[dict[str, str]], params: ChatParams
    ) -> AsyncIterator[dict[str, Any]]:
        self.messages = messages
        yield {"type": "delta", "text": "پاسخ آزمایشی"}
        yield {"type": "done", "usage": {"completion_tokens": 2}, "timings": {}}


class FakeSearch:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.queries: list[str] = []

    async def build(self, query: str) -> SearchContext:
        self.queries.append(query)
        if self.fail:
            raise RuntimeError("boom")
        return SearchContext(
            sources=[
                Source(
                    id=1,
                    title="منبع آزمایشی",
                    url="https://example.com/source",
                    snippet="خلاصه منبع",
                    text="متن منبع آزمایشی درباره نوروز.",
                    kind="web",
                )
            ],
            text="[1] منبع آزمایشی — https://example.com/source\nمتن منبع آزمایشی درباره نوروز.",
        )


def sse_events(text: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[5:].strip())
        for block in text.split("\n\n")
        for line in block.splitlines()
        if line.startswith("data:")
    ]


def test_validate_url_blocks_local_and_private() -> None:
    assert validate_url("http://127.0.0.1:8000") is None
    assert validate_url("http://localhost/") is None
    assert validate_url("http://[::1]/") is None
    assert validate_url("ftp://example.com/file") is None
    assert validate_url("https://1.1.1.1/") == "https://1.1.1.1/"


def test_clean_query_and_needs_search() -> None:
    assert clean_query("حافظ کیست؟") == "حافظ"
    assert clean_query("نوروز چیست") == "نوروز"
    assert needs_search("قیمت دلار امروز")
    assert not needs_search("سلام")
    assert not needs_search("ممنون")


def test_ddg_parser_handles_href_before_class(monkeypatch) -> None:
    page = """
    <a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Ffa&amp;rut=x" class='result-link'>عنوان فارسی</a>
    <td class='result-snippet'>خلاصه <b>منبع</b></td>
    """
    search = WebSearch()

    class FakeResponse:
        status_code = 200
        text = page

    async def fake_get(url: str, params=None):  # type: ignore[no-untyped-def]
        return FakeResponse()

    monkeypatch.setattr(search, "_get", fake_get)
    results = asyncio.run(search._ddg("تست"))
    assert len(results) == 1
    assert results[0].url == "https://example.com/fa"
    assert "عنوان" in results[0].title
    assert "خلاصه" in results[0].snippet


def test_knowledge_base_retrieves_culture() -> None:
    kb = get_knowledge_base()
    entries = kb.search("نوروز چه آیینی دارد؟")
    assert entries and entries[0].id == "nowruz"
    assert kb.search("قیمت دلار امروز") == []


def test_api_web_search_injects_context_and_emits_sources() -> None:
    fake_llama = FakeLlama()
    fake_search = FakeSearch()
    app = create_app(
        settings=Settings(),
        client=fake_llama,
        search=fake_search,
        knowledge=KnowledgeBase([]),
    )
    client = TestClient(app)
    response = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "قیمت دلار امروز؟"}], "web": True},
    )
    assert response.status_code == 200
    events = sse_events(response.text)
    assert events[0]["type"] == "status"
    assert any(event["type"] == "sources" for event in events)
    assert events[-1]["type"] == "done"
    assert events[-1]["web_used"] is True
    assert fake_search.queries == ["قیمت دلار امروز؟"]
    system = fake_llama.messages[0]["content"]
    assert "اطلاعات وب" in system
    assert "متن منبع آزمایشی" in system


def test_api_without_web_does_not_search() -> None:
    fake_llama = FakeLlama()
    fake_search = FakeSearch()
    app = create_app(settings=Settings(), client=fake_llama, search=fake_search, knowledge=KnowledgeBase([]))
    client = TestClient(app)
    response = client.post(
        "/api/chat", json={"messages": [{"role": "user", "content": "قیمت دلار امروز؟"}]}
    )
    events = sse_events(response.text)
    assert fake_search.queries == []
    assert all(event["type"] != "sources" for event in events)


def test_api_knowledge_sources_without_web() -> None:
    fake_llama = FakeLlama()
    app = create_app(
        settings=Settings(),
        client=fake_llama,
        search=FakeSearch(),
        knowledge=get_knowledge_base(),
    )
    client = TestClient(app)
    response = client.post(
        "/api/chat", json={"messages": [{"role": "user", "content": "نوروز چه آیینی دارد؟"}]}
    )
    events = sse_events(response.text)
    sources = [e for e in events if e["type"] == "sources"]
    assert sources and sources[0]["sources"][0]["kind"] == "knowledge"
    assert "دانش فرهنگی" in fake_llama.messages[0]["content"]


def test_api_search_failure_is_warning_not_crash() -> None:
    fake_llama = FakeLlama()
    app = create_app(
        settings=Settings(),
        client=fake_llama,
        search=FakeSearch(fail=True),
        knowledge=KnowledgeBase([]),
    )
    client = TestClient(app)
    response = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "آخرین خبر ایران"}], "web": True},
    )
    events = sse_events(response.text)
    assert any(event["type"] == "warning" for event in events)
    assert events[-1]["type"] == "done"
