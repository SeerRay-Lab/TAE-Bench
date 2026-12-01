"""Unit conversion (pint) and currency conversion from a frozen ECB reference-rate snapshot."""

import bisect
import csv
import functools
from datetime import date
from typing import Annotated

import pint
from pydantic import Field

from teb_tools.core import config
from teb_tools.core.errors import ToolError, require
from teb_tools.core.registry import tool

# Traditional Chinese market units (市制) that pint does not ship.
_CHINESE_UNITS = """
jin = 500 * gram = 斤
liang = jin / 10 = 两
qian_cn = liang / 10 = 钱
gongjin = kilogram = 公斤
dan_cn = 50 * kilogram = 担
li_cn = 500 * meter = 市里
zhang = 10 / 3 * meter = 丈
chi = meter / 3 = 尺
cun = chi / 10 = 寸
mu = 10000 / 15 * meter ** 2 = 亩
qing = 100 * mu = 顷
"""


@functools.cache
def _registry() -> pint.UnitRegistry:
    ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
    for line in _CHINESE_UNITS.strip().splitlines():
        ureg.define(line)
    return ureg


@tool("unit_convert", """
Convert a quantity between physical units with pint (length, mass, area, volume, speed, pressure,
energy, power, temperature incl. offsets, data size, time, and Chinese market units jin/liang/mu/chi/cun/zhang/li_cn).
Unit strings follow pint syntax: 'km/h', 'mile', 'degF', 'kWh', 'MiB', 'ft**2', 'mu', 'jin'.
""")
def unit_convert(
    value: Annotated[float, Field(description="Numeric magnitude")],
    from_unit: Annotated[str, Field(description="Source unit, e.g. 'mile' or 'degC'")],
    to_unit: Annotated[str, Field(description="Target unit, e.g. 'km' or 'degF'")],
) -> dict:
    ureg = _registry()
    try:
        quantity = ureg.Quantity(value, from_unit)
        converted = quantity.to(to_unit)
    except pint.errors.UndefinedUnitError as exc:
        raise ToolError("INVALID_ARGS", f"unknown unit: {exc}") from exc
    except pint.errors.DimensionalityError as exc:
        raise ToolError("INVALID_ARGS", f"incompatible dimensions: {exc}") from exc
    except (pint.errors.OffsetUnitCalculusError, ValueError) as exc:
        raise ToolError("INVALID_ARGS", str(exc)) from exc
    return {
        "value": value,
        "from_unit": str(quantity.units),
        "to_unit": str(converted.units),
        "result": float(converted.magnitude),
        "dimensionality": str(quantity.dimensionality),
    }


@functools.cache
def _ecb_table() -> tuple[list[date], dict[date, dict[str, float]], str]:
    path = config.DATA_DIR / "eurofxref-hist.csv"
    if not path.exists():
        raise ToolError("TOOL_FAILED", "ECB rate snapshot missing from image")
    rows: dict[date, dict[str, float]] = {}
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        for row in reader:
            if not row or not row[0].strip():
                continue
            day = date.fromisoformat(row[0].strip())
            rates = {"EUR": 1.0}
            for cur, raw in zip(header[1:], row[1:]):
                raw = raw.strip()
                if cur and raw and raw != "N/A":
                    rates[cur] = float(raw)
            rows[day] = rates
    snapshot = (config.DATA_DIR / "eurofxref-hist.snapshot_date")
    return sorted(rows), rows, snapshot.read_text().strip() if snapshot.exists() else "unknown"


def _rate_on(day: date, currency: str) -> tuple[float, date]:
    dates, rows, _ = _ecb_table()
    index = bisect.bisect_right(dates, day) - 1
    # Walk back over days where this currency was not quoted (e.g. suspended series).
    for i in range(index, max(index - 10, -1), -1):
        if currency in rows[dates[i]]:
            return rows[dates[i]][currency], dates[i]
    raise ToolError("INVALID_ARGS", f"no ECB rate for {currency} on or shortly before {day}")


@tool("currency_convert", """
Convert money between currencies using the European Central Bank euro foreign exchange reference rates
(frozen historical snapshot, ~30 currencies incl. USD CNY JPY GBP AUD HKD). Uses the latest ECB fixing
on or before `on_date` (ECB publishes on TARGET working days around 16:00 CET) and reports which date was used.
""")
def currency_convert(
    amount: Annotated[float, Field(description="Amount in from_currency")],
    from_currency: Annotated[str, Field(description="ISO 4217 code, e.g. USD")],
    to_currency: Annotated[str, Field(description="ISO 4217 code, e.g. CNY")],
    on_date: Annotated[str | None, Field(description="YYYY-MM-DD; default = latest date in the snapshot")] = None,
) -> dict:
    dates, rows, snapshot_date = _ecb_table()
    src, dst = from_currency.strip().upper(), to_currency.strip().upper()
    if on_date:
        try:
            day = date.fromisoformat(on_date.strip())
        except ValueError as exc:
            raise ToolError("INVALID_ARGS", f"on_date must be YYYY-MM-DD, got {on_date}") from exc
    else:
        day = dates[-1]
    require(day >= dates[0], f"on_date before first ECB fixing {dates[0]}")
    require(day.isoformat() <= snapshot_date or day <= dates[-1],
            f"on_date {day} is after the snapshot was taken ({snapshot_date})")
    currencies = set().union(*rows.values())
    for cur in (src, dst):
        require(cur in currencies, f"currency {cur} not in ECB data; known: {', '.join(sorted(currencies))}")
    rate_src, date_src = _rate_on(day, src)
    rate_dst, date_dst = _rate_on(day, dst)
    rate = rate_dst / rate_src
    return {
        "amount": amount, "from_currency": src, "to_currency": dst,
        "result": amount * rate,
        "rate": rate,
        "requested_date": day.isoformat(),
        "rate_date": max(date_src, date_dst).isoformat(),
        "eur_rates": {src: rate_src, dst: rate_dst},
        "source": "ECB euro foreign exchange reference rates (eurofxref-hist)",
        "snapshot_downloaded": snapshot_date,
        "last_fixing_in_snapshot": dates[-1].isoformat(),
    }
