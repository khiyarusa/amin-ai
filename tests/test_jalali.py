from __future__ import annotations

from app.jalali import gregorian_to_jalali, today_context


def test_known_jalali_dates() -> None:
    assert gregorian_to_jalali(2026, 3, 21) == (1405, 1, 1)
    assert gregorian_to_jalali(2026, 12, 2) == (1405, 9, 11)
    assert gregorian_to_jalali(2024, 3, 20) == (1403, 1, 1)
    assert gregorian_to_jalali(2025, 3, 20) == (1403, 12, 30)


def test_today_context_has_both_calendars() -> None:
    text = today_context()
    assert "خورشیدی" in text
    assert "میلادی" in text
