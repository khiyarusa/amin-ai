"""Small, dependency-free Gregorian → Jalali conversion for Amin.

Iran uses UTC+03:30 year-round (no DST since 2022), so a fixed offset is
accurate for product prompts. The arithmetic is the standard jalaali algorithm.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

IRAN_TZ = timezone(timedelta(hours=3, minutes=30))
MONTHS = (
    "فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور",
    "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند",
)


def gregorian_to_jalali(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    g_days = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    gy2 = gy - 1600
    gm2 = gm - 1
    gd2 = gd - 1
    day_no = (
        365 * gy2
        + (gy2 + 3) // 4
        - (gy2 + 99) // 100
        + (gy2 + 399) // 400
        + g_days[gm2]
        + gd2
    )
    if gm > 2 and ((gy % 4 == 0 and gy % 100 != 0) or gy % 400 == 0):
        day_no += 1
    j_day_no = day_no - 79
    j_np = j_day_no // 12053
    j_day_no %= 12053
    jy = 979 + 33 * j_np + 4 * (j_day_no // 1461)
    j_day_no %= 1461
    if j_day_no >= 366:
        jy += (j_day_no - 1) // 365
        j_day_no = (j_day_no - 1) % 365
    if j_day_no < 186:
        jm = 1 + j_day_no // 31
        jd = 1 + j_day_no % 31
    else:
        jm = 7 + (j_day_no - 186) // 30
        jd = 1 + (j_day_no - 186) % 30
    return jy, jm, jd


def today_jalali(now: datetime | None = None) -> str:
    now = (now or datetime.now(tz=IRAN_TZ)).astimezone(IRAN_TZ)
    jy, jm, jd = gregorian_to_jalali(now.year, now.month, now.day)
    return f"{jd} {MONTHS[jm - 1]} {jy}"


def today_context(now: datetime | None = None) -> str:
    now = (now or datetime.now(tz=IRAN_TZ)).astimezone(IRAN_TZ)
    jy, jm, jd = gregorian_to_jalali(now.year, now.month, now.day)
    return (
        f"امروز {jd} {MONTHS[jm - 1]} {jy} خورشیدی "
        f"({now.year:04d}-{now.month:02d}-{now.day:02d} میلادی) است."
    )
