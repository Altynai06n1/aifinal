"""PM2.5 -> US EPA Air Quality Index (AQI) and category.

Why this module exists: users decide on actions ("can I run?") from a category,
not from µg/m³. The forecast evaluation also scores AQI-category accuracy, so
the model, the agent and the evaluation must all share one conversion.

Breakpoints: US EPA PM2.5 table as revised in February 2024 (effective May 2024),
for 24-hour mean concentrations. This matches our daily-mean forecast.
TO VERIFY against the source before the defense: EPA, "Technical Assistance
Document for the Reporting of Daily Air Quality – the Air Quality Index (AQI)",
and 40 CFR Part 58 Appendix G.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

GOOD = "Good"
MODERATE = "Moderate"
USG = "Unhealthy for Sensitive Groups"
UNHEALTHY = "Unhealthy"
VERY_UNHEALTHY = "Very Unhealthy"
HAZARDOUS = "Hazardous"

CATEGORIES: tuple[str, ...] = (GOOD, MODERATE, USG, UNHEALTHY, VERY_UNHEALTHY, HAZARDOUS)

AQI_MAX = 500


@dataclass(frozen=True)
class Band:
    """One row of the EPA table: a concentration range mapped linearly onto an index range."""

    c_low: float
    c_high: float
    i_low: int
    i_high: int
    category: str


BANDS: tuple[Band, ...] = (
    Band(0.0, 9.0, 0, 50, GOOD),
    Band(9.1, 35.4, 51, 100, MODERATE),
    Band(35.5, 55.4, 101, 150, USG),
    Band(55.5, 125.4, 151, 200, UNHEALTHY),
    Band(125.5, 225.4, 201, 300, VERY_UNHEALTHY),
    Band(225.5, 325.4, 301, 500, HAZARDOUS),
)


def _validate(pm25: float) -> float:
    """Reject inputs early: a silent NaN or negative would turn into a wrong health verdict."""
    if isinstance(pm25, bool) or not isinstance(pm25, Real):
        raise TypeError(f"PM2.5 must be a real number, got {type(pm25).__name__}")
    value = float(pm25)
    if math.isnan(value):
        raise ValueError("PM2.5 is NaN")
    if math.isinf(value):
        raise ValueError("PM2.5 is infinite")
    if value < 0:
        raise ValueError(f"PM2.5 cannot be negative, got {value}")
    return value


def truncate_pm25(pm25: float) -> float:
    """EPA truncates (not rounds) PM2.5 to 0.1 µg/m³ so that values fall into exactly one band.

    The small epsilon guards against float noise such as 35.4 being stored as 35.39999.
    """
    value = _validate(pm25)
    return math.floor(value * 10 + 1e-9) / 10


def _band_for(truncated: float) -> Band | None:
    """None means the concentration is above the table (beyond the index)."""
    for band in BANDS:
        if truncated <= band.c_high:
            return band
    return None


def _round_half_up(x: float) -> int:
    """EPA rounds the index to the nearest integer; Python's round() uses banker's rounding."""
    return int(math.floor(x + 0.5))


def pm25_to_aqi(pm25: float) -> int:
    """Convert a 24-h mean PM2.5 (µg/m³) to an integer AQI.

    Concentrations above the table's top (325.4) are capped at 500: the EPA scale is
    not defined there, and "Hazardous" is already the strongest verdict we can give.
    """
    c = truncate_pm25(pm25)
    band = _band_for(c)
    if band is None:
        return AQI_MAX
    slope = (band.i_high - band.i_low) / (band.c_high - band.c_low)
    return _round_half_up(band.i_low + slope * (c - band.c_low))


def aqi_to_category(aqi: int) -> str:
    """Category from an already computed AQI, e.g. when a tool returns only the index."""
    if isinstance(aqi, bool) or not isinstance(aqi, Real):
        raise TypeError(f"AQI must be a real number, got {type(aqi).__name__}")
    if math.isnan(aqi) or aqi < 0:
        raise ValueError(f"AQI must be a non-negative number, got {aqi}")
    for band in BANDS:
        if aqi <= band.i_high:
            return band.category
    return HAZARDOUS


def pm25_to_category(pm25: float) -> str:
    """Category straight from concentration, so callers need not go through the index."""
    c = truncate_pm25(pm25)
    band = _band_for(c)
    return HAZARDOUS if band is None else band.category


@dataclass(frozen=True)
class AqiResult:
    """Bundle returned to tools so the agent quotes numbers that came from code."""

    pm25: float
    aqi: int
    category: str


def classify_pm25(pm25: float) -> AqiResult:
    """One call for tools: the raw input, its AQI and its category."""
    value = _validate(pm25)
    return AqiResult(pm25=value, aqi=pm25_to_aqi(value), category=pm25_to_category(value))
