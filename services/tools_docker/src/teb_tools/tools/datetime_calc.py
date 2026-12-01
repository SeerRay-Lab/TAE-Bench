"""Date/time arithmetic backed by the IANA tz database (zoneinfo) and the `holidays` calendars."""

import os
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import holidays as holidays_lib
from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta
from pydantic import Field

from teb_tools.core.errors import ToolError, require
from teb_tools.core.registry import tool

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _zone(name: str | None) -> ZoneInfo | timezone:
    if not name or name.upper() == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ToolError("INVALID_ARGS", f"unknown IANA time zone '{name}' (e.g. Asia/Shanghai)") from exc


def _parse(value: str, tz_name: str | None, ambiguous: str = "earlier", dayfirst: bool = False) -> datetime:
    """Parse ISO-like text; naive values are wall-clock times in tz_name (default UTC)."""
    require(isinstance(value, str) and value.strip() != "", "datetime value is empty")
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        try:
            dt = date_parser.parse(value, dayfirst=dayfirst)
        except (ValueError, OverflowError) as exc:
            raise ToolError("INVALID_ARGS", f"cannot parse datetime '{value}'") from exc
    if dt.tzinfo is not None:
        return dt
    zone = _zone(tz_name)
    local = dt.replace(tzinfo=zone, fold=1 if ambiguous == "later" else 0)
    if isinstance(zone, ZoneInfo):
        roundtrip = local.astimezone(timezone.utc).astimezone(zone)
        if roundtrip.replace(tzinfo=None) != dt:
            raise ToolError("INVALID_ARGS",
                            f"{value} does not exist in {tz_name} (skipped by a DST transition)")
    return local


def _describe(dt: datetime) -> dict:
    offset = dt.utcoffset()
    return {
        "datetime": dt.isoformat(),
        "timezone": getattr(dt.tzinfo, "key", None) or str(dt.tzinfo),
        "utc_offset": _fmt_offset(offset),
        "tz_abbreviation": dt.tzname(),
        "is_dst": bool(dt.dst()) if dt.dst() is not None else None,
        "weekday": WEEKDAYS[dt.weekday()],
        "epoch_seconds": dt.timestamp(),
    }


def _fmt_offset(offset: timedelta | None) -> str | None:
    if offset is None:
        return None
    total = int(offset.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}"


def _to_date(value: str) -> date:
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError as exc:
        raise ToolError("INVALID_ARGS", f"expected a date YYYY-MM-DD, got '{value}'") from exc


def _calendar(country: str | None, subdivision: str | None, years: list[int]):
    if not country:
        return {}
    try:
        return holidays_lib.country_holidays(country.upper(), subdiv=subdivision, years=years)
    except (NotImplementedError, KeyError) as exc:
        raise ToolError("INVALID_ARGS", f"no holiday calendar for country={country} subdivision={subdivision}") from exc


@tool("datetime_calc", """
Date and time calculations using the IANA time zone database and official public-holiday calendars.
ops:
- convert: datetime + from_tz -> to_tz (DST aware). Naive datetimes are wall-clock time in from_tz.
- diff: end - start as exact elapsed seconds/hours/days plus a calendar breakdown (years, months, days).
- add: add years/months/weeks/days (calendar, local wall clock) and hours/minutes/seconds (elapsed time);
  or business_days with an optional holiday country.
- info: weekday, ISO week, day of year, quarter, leap year, days in month, epoch seconds.
- business_days: count working days in [start, end) excluding weekends and public holidays of `country`.
- holidays: list public holidays for country/year.
- parse: normalise free-form date text to ISO 8601 (reports whether day/month order is ambiguous).
- now: current real time in tz (or TEB_FROZEN_NOW if the benchmark froze the clock).
""")
def datetime_calc(
    op: Annotated[Literal["convert", "diff", "add", "info", "business_days", "holidays", "parse", "now"],
                  Field(description="Operation")],
    datetime_value: Annotated[str | None, Field(description="Datetime/date text for convert/add/info/parse")] = None,
    start: Annotated[str | None, Field(description="Start for diff/business_days")] = None,
    end: Annotated[str | None, Field(description="End for diff/business_days")] = None,
    tz: Annotated[str | None, Field(description="IANA zone for naive inputs (default UTC), e.g. Asia/Shanghai")] = None,
    from_tz: Annotated[str | None, Field(description="convert: source zone for naive datetime")] = None,
    to_tz: Annotated[str | None, Field(description="convert: target zone")] = None,
    years: int = 0, months: int = 0, weeks: int = 0, days: int = 0,
    hours: float = 0, minutes: float = 0, seconds: float = 0,
    business_days: Annotated[int | None, Field(description="add: shift by N working days instead")] = None,
    country: Annotated[str | None, Field(description="ISO country code for holidays, e.g. CN, US, AU")] = None,
    subdivision: Annotated[str | None, Field(description="State/province code for holidays, e.g. WA")] = None,
    year: Annotated[int | None, Field(description="holidays: calendar year")] = None,
    ambiguous: Annotated[Literal["earlier", "later"], Field(description="Which instant to use for a repeated DST hour")] = "earlier",
    dayfirst: Annotated[bool, Field(description="parse: interpret 03/04/2026 as 3 April")] = False,
) -> dict:
    if op == "convert":
        require(datetime_value is not None and to_tz is not None, "convert needs datetime_value and to_tz")
        src = _parse(datetime_value, from_tz or tz, ambiguous)
        dst = src.astimezone(_zone(to_tz))
        return {"input": _describe(src), "output": _describe(dst)}

    if op == "diff":
        require(start is not None and end is not None, "diff needs start and end")
        a, b = _parse(start, tz, ambiguous), _parse(end, tz, ambiguous)
        elapsed = (b - a).total_seconds()
        rd = relativedelta(b.astimezone(a.tzinfo), a)
        return {
            "start": a.isoformat(), "end": b.isoformat(),
            "total_seconds": elapsed, "total_minutes": elapsed / 60, "total_hours": elapsed / 3600,
            "total_days": elapsed / 86400,
            "calendar_days": (b.astimezone(a.tzinfo).date() - a.date()).days,
            "breakdown": {"years": rd.years, "months": rd.months, "days": rd.days,
                          "hours": rd.hours, "minutes": rd.minutes, "seconds": rd.seconds},
        }

    if op == "add":
        require(datetime_value is not None, "add needs datetime_value")
        base = _parse(datetime_value, tz, ambiguous)
        if business_days is not None:
            cal = _calendar(country, subdivision, list(range(base.year - 1, base.year + 3 + abs(business_days) // 200)))
            step = 1 if business_days >= 0 else -1
            current, remaining, skipped = base, abs(business_days), []
            while remaining:
                current += timedelta(days=step)
                d = current.date()
                if d.weekday() >= 5:
                    continue
                if d in cal:
                    skipped.append({"date": d.isoformat(), "holiday": cal.get(d)})
                    continue
                remaining -= 1
            return {"input": base.isoformat(), **_describe(current), "holidays_skipped": skipped}
        wall = base.replace(tzinfo=None) + relativedelta(years=years, months=months, weeks=weeks, days=days)
        zone_name = getattr(base.tzinfo, "key", None)
        shifted = _parse(wall.isoformat(), zone_name, ambiguous) if zone_name else wall.replace(tzinfo=base.tzinfo)
        shifted = (shifted.astimezone(timezone.utc) + timedelta(hours=hours, minutes=minutes, seconds=seconds)
                   ).astimezone(base.tzinfo)
        return {"input": base.isoformat(), **_describe(shifted)}

    if op == "info":
        require(datetime_value is not None, "info needs datetime_value")
        dt = _parse(datetime_value, tz, ambiguous)
        iso = dt.isocalendar()
        next_month = (dt.replace(day=1) + relativedelta(months=1))
        return {
            **_describe(dt),
            "date": dt.date().isoformat(),
            "iso_year": iso.year, "iso_week": iso.week, "iso_weekday": iso.weekday,
            "day_of_year": dt.timetuple().tm_yday,
            "quarter": (dt.month - 1) // 3 + 1,
            "is_leap_year": dt.year % 4 == 0 and (dt.year % 100 != 0 or dt.year % 400 == 0),
            "days_in_month": (next_month - dt.replace(day=1)).days,
        }

    if op == "business_days":
        require(start is not None and end is not None, "business_days needs start and end")
        a, b = _to_date(start), _to_date(end)
        require((b - a).days <= 366 * 50, "range longer than 50 years")
        sign = 1 if b >= a else -1
        lo, hi = (a, b) if sign > 0 else (b, a)
        cal = _calendar(country, subdivision, list(range(lo.year, hi.year + 1)))
        count, holidays_hit, d = 0, [], lo
        while d < hi:
            if d.weekday() < 5:
                if d in cal:
                    holidays_hit.append({"date": d.isoformat(), "holiday": cal.get(d)})
                else:
                    count += 1
            d += timedelta(days=1)
        return {"start": a.isoformat(), "end_exclusive": b.isoformat(), "business_days": sign * count,
                "weekday_holidays_excluded": holidays_hit, "country": country, "subdivision": subdivision}

    if op == "holidays":
        require(country is not None and year is not None, "holidays needs country and year")
        cal = _calendar(country, subdivision, [year])
        return {"country": country.upper(), "subdivision": subdivision, "year": year,
                "holidays": [{"date": d.isoformat(), "name": n, "weekday": WEEKDAYS[d.weekday()]}
                             for d, n in sorted(cal.items())],
                "calendar_source": f"python-holidays {holidays_lib.__version__}"}

    if op == "parse":
        require(datetime_value is not None, "parse needs datetime_value")
        dt = _parse(datetime_value, tz, ambiguous, dayfirst=dayfirst)
        ambiguous_order = False
        try:
            alt = date_parser.parse(datetime_value, dayfirst=not dayfirst)
            ambiguous_order = alt.date() != dt.date()
        except (ValueError, OverflowError):
            pass
        return {"input": datetime_value, "iso": dt.isoformat(), "day_month_order_ambiguous": ambiguous_order,
                "timezone_assumed": dt.tzinfo is not None and tz is not None}

    if op == "now":
        frozen = os.environ.get("TEB_FROZEN_NOW")
        now = _parse(frozen, "UTC") if frozen else datetime.now(timezone.utc)
        return {**_describe(now.astimezone(_zone(tz))), "frozen": bool(frozen)}

    raise ToolError("INVALID_ARGS", f"unknown op {op}")

