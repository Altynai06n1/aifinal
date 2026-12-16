"""Thin client for the free Open-Meteo APIs (no key needed).

Why a separate module: every network call lives here, behind an injectable
`session`, so the dataset code and all tests can run offline with canned JSON.

All requests ask for `timezone=Asia/Almaty`, so the API returns local wall-clock
times and our "day" is the Almaty calendar day, not the UTC day. Times are kept
as naive local datetimes: Almaty has no DST, and the API already resolved the
offset. Confirmed: Almaty moved from UTC+6 to UTC+5 on 2024-03-01 00:00, so
clocks went back to 23:00 and 2024-02-29 has a repeated 23:00 local hour (25 h).
Grouping by local date tolerates that duplicate.

Variable names follow the Open-Meteo docs as we understand them; TO VERIFY:
https://open-meteo.com/en/docs/air-quality-api, /en/docs/historical-weather-api,
/en/docs.
"""
from __future__ import annotations

import time
from datetime import date
from typing import Any, Iterable, Protocol

import numpy as np
import pandas as pd
import requests

from airq.config import ALMATY_LAT, ALMATY_LON, TIMEZONE

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

AIR_VARS: tuple[str, ...] = ("pm2_5",)
WEATHER_VARS: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
)
# Not sure every endpoint offers these; missing -> NaN column instead of a failure.
OPTIONAL_VARS: frozenset[str] = frozenset({"boundary_layer_height"})

TIMEOUT_S = 30.0
RETRY_WAIT_S = 2.0
ATTEMPTS = 2


class OpenMeteoError(RuntimeError):
    """One error type for callers: network failure, HTTP error or unexpected JSON."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _Response(Protocol):
    status_code: int

    def json(self) -> Any: ...


class Session(Protocol):
    """The subset of `requests.Session` we use, so tests can pass a fake."""

    def get(self, url: str, params: dict[str, Any], timeout: float) -> _Response: ...


def _iso(day: date | str) -> str:
    """Accept both dates and ISO strings; validate early so a typo fails before any request."""
    return day.isoformat() if isinstance(day, date) else date.fromisoformat(day).isoformat()


def _error_reason(response: _Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return "no JSON body"
    return str(payload.get("reason", payload)) if isinstance(payload, dict) else str(payload)


def _get_json(url: str, params: dict[str, Any], session: Session | None) -> dict[str, Any]:
    """GET with one retry on network errors and 5xx: Open-Meteo is free and occasionally flaky."""
    http = session if session is not None else requests.Session()
    last_error = "no attempt made"
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(RETRY_WAIT_S)
        try:
            response = http.get(url, params=params, timeout=TIMEOUT_S)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = f"network error: {exc}"
            continue
        if response.status_code >= 500:
            last_error = f"HTTP {response.status_code}"
            continue
        if response.status_code != 200:
            raise OpenMeteoError(
                f"{url} returned HTTP {response.status_code}: {_error_reason(response)}",
                status=response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise OpenMeteoError(f"{url} returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise OpenMeteoError(f"{url} returned unexpected JSON type")
        return payload
    raise OpenMeteoError(f"{url} failed after {ATTEMPTS} attempts: {last_error}")


def parse_hourly(payload: dict[str, Any], variables: Iterable[str]) -> pd.DataFrame:
    """Turn an Open-Meteo JSON body into a tidy hourly frame with a local `time` column.

    Fails loudly on a wrong timezone or ragged arrays: either would silently shift
    or misalign days in the dataset.
    """
    tz = payload.get("timezone")
    if tz is not None and tz != TIMEZONE:
        raise OpenMeteoError(f"expected timezone {TIMEZONE}, got {tz}")
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise OpenMeteoError("response has no 'hourly.time' block")
    times = hourly["time"]
    frame = pd.DataFrame({"time": pd.to_datetime(times, format="%Y-%m-%dT%H:%M")})
    for var in variables:
        if var not in hourly:
            if var in OPTIONAL_VARS:
                frame[var] = np.nan
                continue
            raise OpenMeteoError(f"response is missing variable '{var}'")
        values = hourly[var]
        if len(values) != len(times):
            raise OpenMeteoError(f"'{var}' has {len(values)} values for {len(times)} times")
        frame[var] = pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce").astype(float)
    return frame


def _base_params(variables: Iterable[str]) -> dict[str, Any]:
    return {
        "latitude": ALMATY_LAT,
        "longitude": ALMATY_LON,
        "hourly": ",".join(variables),
        "timezone": TIMEZONE,
    }


def _fetch_weather(url: str, extra: dict[str, Any], session: Session | None) -> pd.DataFrame:
    """If an endpoint rejects an optional variable, retry without it rather than lose the day."""
    try:
        payload = _get_json(url, {**_base_params(WEATHER_VARS), **extra}, session)
        return parse_hourly(payload, WEATHER_VARS)
    except OpenMeteoError as exc:
        if exc.status != 400:
            raise
    required = tuple(v for v in WEATHER_VARS if v not in OPTIONAL_VARS)
    payload = _get_json(url, {**_base_params(required), **extra}, session)
    return parse_hourly(payload, WEATHER_VARS)


def fetch_air_quality(
    start: date | str, end: date | str, session: Session | None = None
) -> pd.DataFrame:
    """Hourly CAMS PM2.5 (µg/m³) for Almaty, local time, both dates inclusive."""
    params = {**_base_params(AIR_VARS), "start_date": _iso(start), "end_date": _iso(end)}
    return parse_hourly(_get_json(AIR_QUALITY_URL, params, session), AIR_VARS)


def fetch_weather_archive(
    start: date | str, end: date | str, session: Session | None = None
) -> pd.DataFrame:
    """Hourly observed (reanalysis) weather for Almaty, local time, both dates inclusive."""
    return _fetch_weather(ARCHIVE_URL, {"start_date": _iso(start), "end_date": _iso(end)}, session)


def fetch_weather_forecast(days: int = 4, session: Session | None = None) -> pd.DataFrame:
    """Hourly weather forecast starting today 00:00 local; days=4 covers D+0..D+3."""
    if not 1 <= days <= 16:
        raise ValueError(f"days must be between 1 and 16, got {days}")
    return _fetch_weather(FORECAST_URL, {"forecast_days": days}, session)
