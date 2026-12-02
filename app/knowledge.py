"""Small curated Iranian cultural knowledge base.

This is retrieval, not model training. It gives Amin reliable short summaries
with a source link for common culture/history questions, reducing hallucination
without changing the base weights.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.text import match_text, tokens

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "data" / "knowledge" / "iran_culture.jsonl"


@dataclass(frozen=True)
class KnowledgeEntry:
    id: str
    title: str
    tags: list[str]
    content: str
    source: str


class KnowledgeBase:
    def __init__(self, entries: list[KnowledgeEntry]) -> None:
        self.entries = entries

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "KnowledgeBase":
        entries = []
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        row = json.loads(line)
                        entries.append(
                            KnowledgeEntry(
                                id=row["id"],
                                title=row["title"],
                                tags=row.get("tags", []),
                                content=row["content"],
                                source=row["source"],
                            )
                        )
        return cls(entries)

    def search(self, query: str, limit: int = 2) -> list[KnowledgeEntry]:
        q_match = match_text(query)
        q_tokens = set(tokens(query))
        if not q_tokens:
            return []
        scored: list[tuple[float, KnowledgeEntry]] = []
        for entry in self.entries:
            score = 0.0
            title_match = match_text(entry.title)
            if title_match and title_match in q_match:
                score += 6
            title_tokens = set(tokens(entry.title))
            score += 2.5 * len(q_tokens & title_tokens)
            for tag in entry.tags:
                tag_match = match_text(tag)
                if tag_match and tag_match in q_match:
                    score += 3
                score += 1.5 * len(q_tokens & set(tokens(tag)))
            content_tokens = set(tokens(entry.content))
            score += min(2.0, 0.35 * len(q_tokens & content_tokens))
            if score >= 4.0:
                scored.append((score, entry))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in scored[:limit]]


@lru_cache(maxsize=1)
def get_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase.load()
