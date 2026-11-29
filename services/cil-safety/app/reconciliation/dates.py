"""Partial-date handling.

A clinical date may be full (YYYY-MM-DD), month-only (YYYY-MM), year-only (YYYY)
or empty. We never impute a missing day. Instead every date is represented as the
closed range of calendar days it could be, and callers decide whether a rule holds
for *every* day in the range (certain) or only *some* (possible).
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

_FULL = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
_YEAR = re.compile(r"^(\d{4})$")


@dataclass(frozen=True)
class DateRange:
    earliest: date
    latest: date
    precision: str  # "day" | "month" | "year"
    raw: str

    @property
    def is_partial(self) -> bool:
        return self.precision != "day"


def parse_date_range(raw: Optional[str]) -> Optional[DateRange]:
    """Parse an ISO-8601 (possibly partial) date. Returns None for empty/invalid."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        if m := _FULL.match(s):
            d = date(int(m[1]), int(m[2]), int(m[3]))
            return DateRange(d, d, "day", s)
        if m := _MONTH.match(s):
            y, mo = int(m[1]), int(m[2])
            last = calendar.monthrange(y, mo)[1]
            return DateRange(date(y, mo, 1), date(y, mo, last), "month", s)
        if m := _YEAR.match(s):
            y = int(m[1])
            return DateRange(date(y, 1, 1), date(y, 12, 31), "year", s)
    except ValueError:
        return None
    return None


def study_day(event_date: date, first_dose: date) -> int:
    """SDTM convention: first dose is Day 1 and there is no Day 0."""
    delta = (event_date - first_dose).days
    return delta + 1 if delta >= 0 else delta
