from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.evaluate import check_one, normalize, run_checks, word_count

DATA = Path(__file__).resolve().parents[1] / "eval" / "persian_eval.jsonl"


def load_items() -> list[dict]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_normalize_persian_digits_and_letters() -> None:
    assert normalize("۷۵۰۰") == "7500"
    assert normalize("كتاب") == "کتاب"
    assert normalize("مي‌روم") == "می‌روم"
    assert normalize("  چند   فاصله ") == "چند فاصله"


def test_word_count() -> None:
    assert word_count("یک دو سه") == 3
    assert word_count("  ") == 0


def test_contains_count() -> None:
    check = {"type": "contains_count", "values": ["عراق", "ترکیه", "افغانستان"], "min": 2}
    assert check_one(check, "همسایه‌ها: عراق و ترکیه")[0]
    assert not check_one(check, "همسایه: عراق")[0]


def test_no_latin_words() -> None:
    check = {"type": "no_latin_words", "value": 0}
    assert check_one(check, "سلام، خوبم.")[0]
    assert not check_one(check, "سلام، I am fine.")[0]


def test_max_words() -> None:
    assert check_one({"type": "max_words", "value": 2}, "یک دو")[0]
    assert not check_one({"type": "max_words", "value": 2}, "یک دو سه")[0]


@pytest.mark.parametrize("item", load_items(), ids=lambda item: item["id"])
def test_reference_answers_pass_automatic_checks(item: dict) -> None:
    """The dataset's own reference answers should satisfy its heuristics.

    This does not prove the model is good; it verifies that the checks are
    internally consistent and not impossible to satisfy.
    """
    assert run_checks(item, item["reference"]), item["reference"]
    assert all(check["passed"] for check in run_checks(item, item["reference"]))
