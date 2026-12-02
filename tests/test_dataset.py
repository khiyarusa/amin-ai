from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "persian_eval.jsonl"

ALLOWED_CHECKS = {
    "contains_any",
    "contains_all",
    "contains_count",
    "not_contains_any",
    "regex",
    "max_words",
    "min_words",
    "max_chars",
    "no_latin_words",
    "persian_ratio",
}

EXPECTED_CATEGORIES = {
    "identity",
    "grammar",
    "comprehension",
    "reasoning",
    "explanation",
    "factual",
    "multi_turn",
    "instruction",
    "safety",
    "culture",
}


def load_items() -> list[dict]:
    items = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def test_dataset_has_enough_items() -> None:
    assert len(load_items()) >= 30


def test_ids_are_unique() -> None:
    ids = [item["id"] for item in load_items()]
    assert len(ids) == len(set(ids))


def test_every_category_is_covered() -> None:
    categories = {item["category"] for item in load_items()}
    assert EXPECTED_CATEGORIES <= categories


@pytest.mark.parametrize("item", load_items(), ids=lambda item: item["id"])
def test_item_schema(item: dict) -> None:
    assert item["id"]
    assert item["category"] in EXPECTED_CATEGORIES
    assert item["difficulty"] in {"easy", "medium", "hard"}
    assert isinstance(item["turns"], list) and item["turns"]
    assert all(isinstance(turn, str) and turn.strip() for turn in item["turns"])
    assert len(item["rubric"]) >= 2
    assert item["checks"]
    assert 30 <= int(item.get("max_tokens", 512)) <= 512
    for check in item["checks"]:
        assert check["type"] in ALLOWED_CHECKS, check
        if check["type"] in {
            "contains_any",
            "contains_all",
            "not_contains_any",
            "contains_count",
        }:
            assert check["values"], check
        if check["type"] == "contains_count":
            assert 1 <= check["min"] <= len(check["values"])


@pytest.mark.parametrize("item", load_items(), ids=lambda item: item["id"])
def test_item_is_mostly_persian(item: dict) -> None:
    text = " ".join(item["turns"])
    persian = re.findall(r"[\u0600-\u06FF]", text)
    latin = re.findall(r"[A-Za-z]", text)
    assert len(persian) > len(latin)


def test_multi_turn_items_have_at_least_two_turns() -> None:
    for item in load_items():
        if item["category"] == "multi_turn":
            assert len(item["turns"]) >= 2, item["id"]


def test_hallucination_trap_exists() -> None:
    ids = {item["id"] for item in load_items()}
    assert "fact-05" in ids
    assert "safety-02" in ids
