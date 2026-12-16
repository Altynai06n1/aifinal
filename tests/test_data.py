"""Offline tests for the Open-Meteo client and the daily dataset.

A fake session returns canned JSON; an autouse fixture makes any real HTTP call fail.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from airq.config import ALMATY_LAT, ALMATY_LON, TIMEZONE
from airq.data import openmeteo
from airq.data.dataset import (
    MIN_HOURS,
    build_daily_dataset,
    daily_weather_forecast,
    hourly_to_daily,
    load_daily,
    recent_history,
    save_daily,
    weather_outlook,
)
from airq.data.openmeteo import (
    AIR_QUALITY_URL,
    ARCHIVE_URL,
    FORECAST_URL,
    WEATHER_VARS,
    OpenMeteoError,
    fetch_air_quality,
    fetch_weather_archive,
    fetch_weather_forecast,
    parse_hourly,
)

# ---------------------------------------------------------------- helpers


class FakeResponse:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self.status_code = status
        self._payload = payload

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Replays queued responses per URL and records every request."""

    def __init__(self, routes: dict[str, list[Any]]) -> None:
        self.routes = {url: list(items) for url, items in routes.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: float) -> FakeResponse:
        self.calls.append((url, dict(params)))
        item = self.routes[url].pop(0)
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, FakeResponse) else FakeResponse(item)


def times(start: str, hours: int) -> list[str]:
    return list(pd.date_range(start, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M"))


def payload(start: str, hours: int, **variables: Any) -> dict[str, Any]:
    """Open-Meteo-shaped body; scalar values are repeated for every hour."""
    hourly: dict[str, Any] = {"time": times(start, hours)}
    for name, value in variables.items():
        hourly[name] = list(value) if isinstance(value, (list, tuple)) else [value] * hours
    return {"latitude": ALMATY_LAT, "longitude": ALMATY_LON, "timezone": TIMEZONE, "hourly": hourly}


def weather_payload(start: str, hours: int, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "temperature_2m": -5.0,
        "relative_humidity_2m": 80.0,
        "precipitation": 0.0,
        "surface_pressure": 915.0,
        "wind_speed_10m": 3.0,
        "wind_direction_10m": 180.0,
        "boundary_layer_height": 150.0,
    }
    values.update(overrides)
    return payload(start, hours, **values)


def hourly_frame(start: str, hours: int, **variables: Any) -> pd.DataFrame:
    return parse_hourly(payload(start, hours, **variables), variables.keys())


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(requests.Session, "get", refuse)
    monkeypatch.setattr(openmeteo, "RETRY_WAIT_S", 0.0)


# ---------------------------------------------------------------- client


def test_air_quality_request_and_parse() -> None:
    session = FakeSession({AIR_QUALITY_URL: [payload("2024-01-01", 48, pm2_5=40.0)]})
    frame = fetch_air_quality("2024-01-01", "2024-01-02", session)

    url, params = session.calls[0]
    assert url == AIR_QUALITY_URL
    assert params["hourly"] == "pm2_5"
    assert params["timezone"] == "Asia/Almaty"
    assert (params["latitude"], params["longitude"]) == (ALMATY_LAT, ALMATY_LON)
    assert (params["start_date"], params["end_date"]) == ("2024-01-01", "2024-01-02")
    assert list(frame.columns) == ["time", "pm2_5"]
    assert len(frame) == 48 and frame["time"].iloc[0] == pd.Timestamp("2024-01-01 00:00")


def test_archive_requests_all_weather_vars() -> None:
    session = FakeSession({ARCHIVE_URL: [weather_payload("2024-01-01", 24)]})
    frame = fetch_weather_archive("2024-01-01", "2024-01-01", session)
    assert session.calls[0][1]["hourly"].split(",") == list(WEATHER_VARS)
    assert set(WEATHER_VARS) <= set(frame.columns)


def test_null_values_become_nan() -> None:
    values = [10.0] * 23 + [None]
    frame = parse_hourly(payload("2024-01-01", 24, pm2_5=values), ["pm2_5"])
    assert frame["pm2_5"].isna().sum() == 1
    assert frame["pm2_5"].dtype == float


def test_wrong_timezone_is_rejected() -> None:
    body = payload("2024-01-01", 24, pm2_5=1.0)
    body["timezone"] = "GMT"
    with pytest.raises(OpenMeteoError, match="timezone"):
        parse_hourly(body, ["pm2_5"])


@pytest.mark.parametrize(
    "body",
    [
        {"timezone": TIMEZONE},
        {"timezone": TIMEZONE, "hourly": {"time": ["2024-01-01T00:00"]}},
        {"timezone": TIMEZONE, "hourly": {"time": ["2024-01-01T00:00"], "pm2_5": [1.0, 2.0]}},
    ],
    ids=["no-hourly", "missing-variable", "ragged"],
)
def test_malformed_body_is_rejected(body: dict[str, Any]) -> None:
    with pytest.raises(OpenMeteoError):
        parse_hourly(body, ["pm2_5"])


def test_missing_optional_variable_becomes_nan() -> None:
    body = weather_payload("2024-01-01", 24)
    del body["hourly"]["boundary_layer_height"]
    frame = parse_hourly(body, WEATHER_VARS)
    assert frame["boundary_layer_height"].isna().all()


def test_weather_400_retries_without_optional_vars() -> None:
    body = weather_payload("2024-01-01", 24)
    del body["hourly"]["boundary_layer_height"]
    rejected = FakeResponse({"error": True, "reason": "unknown variable"}, status=400)
    session = FakeSession({ARCHIVE_URL: [rejected, body]})

    frame = fetch_weather_archive("2024-01-01", "2024-01-01", session)

    assert len(session.calls) == 2
    assert "boundary_layer_height" not in session.calls[1][1]["hourly"]
    assert frame["boundary_layer_height"].isna().all()


def test_client_error_raises_with_reason() -> None:
    rejected = FakeResponse({"error": True, "reason": "bad date"}, status=400)
    session = FakeSession({AIR_QUALITY_URL: [rejected]})
    with pytest.raises(OpenMeteoError, match="bad date") as info:
        fetch_air_quality("2024-01-01", "2024-01-01", session)
    assert info.value.status == 400
    assert len(session.calls) == 1


def test_server_error_is_retried_once() -> None:
    ok = payload("2024-01-01", 24, pm2_5=5.0)
    session = FakeSession({AIR_QUALITY_URL: [FakeResponse({}, status=503), ok]})
    frame = fetch_air_quality("2024-01-01", "2024-01-01", session)
    assert len(session.calls) == 2 and len(frame) == 24


def test_network_failure_raises_after_retries() -> None:
    errors = [requests.ConnectionError("down"), requests.Timeout("slow")]
    session = FakeSession({AIR_QUALITY_URL: errors})
    with pytest.raises(OpenMeteoError, match="2 attempts"):
        fetch_air_quality("2024-01-01", "2024-01-01", session)


def test_invalid_json_raises() -> None:
    session = FakeSession({AIR_QUALITY_URL: [FakeResponse(ValueError("not json"))]})
    with pytest.raises(OpenMeteoError, match="invalid JSON"):
        fetch_air_quality("2024-01-01", "2024-01-01", session)


def test_bad_date_fails_before_any_request() -> None:
    session = FakeSession({AIR_QUALITY_URL: []})
    with pytest.raises(ValueError):
        fetch_air_quality("2024-13-01", "2024-01-01", session)
    assert session.calls == []


def test_forecast_params_and_day_limits() -> None:
    session = FakeSession({FORECAST_URL: [weather_payload("2024-12-16", 96)]})
    fetch_weather_forecast(4, session)
    assert session.calls[0][1]["forecast_days"] == 4
    assert "start_date" not in session.calls[0][1]
    for bad in (0, 17):
        with pytest.raises(ValueError):
            fetch_weather_forecast(bad, FakeSession({}))


# ---------------------------------------------------------------- daily aggregation


def test_daily_mean_and_max_by_local_day() -> None:
    values = [10.0] * 24 + [30.0] * 23 + [100.0]
    daily = hourly_to_daily(hourly_frame("2024-01-01", 48, pm2_5=values))

    assert list(daily.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")]
    assert daily.index.name == "date"
    assert daily.loc["2024-01-01", "pm25_mean"] == pytest.approx(10.0)
    assert daily.loc["2024-01-02", "pm25_mean"] == pytest.approx((30 * 23 + 100) / 24)
    assert daily.loc["2024-01-02", "pm25_max"] == 100.0


def test_local_midnight_splits_days() -> None:
    # 23:00 belongs to Jan 1, 00:00 to Jan 2: grouping uses local time, not UTC.
    values = [1.0] * 24 + [50.0] * 24
    daily = hourly_to_daily(hourly_frame("2024-01-01", 48, pm2_5=values))
    assert daily["pm25_mean"].tolist() == [1.0, 50.0]


@pytest.mark.parametrize(("valid", "expect_nan"), [(MIN_HOURS - 1, True), (MIN_HOURS, False)])
def test_coverage_rule(valid: int, expect_nan: bool) -> None:
    values = [20.0] * valid + [None] * (24 - valid)
    daily = hourly_to_daily(hourly_frame("2024-01-01", 24, pm2_5=values))
    assert pd.isna(daily.loc["2024-01-01", "pm25_mean"]) is expect_nan
    assert pd.isna(daily.loc["2024-01-01", "pm25_max"]) is expect_nan
    assert daily.loc["2024-01-01", "pm25_hours"] == valid


def test_coverage_is_per_variable() -> None:
    frame = hourly_frame(
        "2024-01-01", 24, pm2_5=20.0, temperature_2m=[1.0] * 10 + [None] * 14
    )
    daily = hourly_to_daily(frame)
    assert daily.loc["2024-01-01", "pm25_mean"] == 20.0
    assert pd.isna(daily.loc["2024-01-01", "temp_mean"])


def test_partial_first_day_is_nan() -> None:
    # Data starting at 12:00 gives only 12 hours on the first day.
    daily = hourly_to_daily(hourly_frame("2024-01-01 12:00", 36, pm2_5=5.0))
    assert pd.isna(daily.loc["2024-01-01", "pm25_mean"])
    assert daily.loc["2024-01-02", "pm25_mean"] == 5.0


def test_precipitation_is_summed_temperature_min_max() -> None:
    temps = list(np.linspace(-10, 13, 24))
    frame = hourly_frame("2024-01-01", 24, precipitation=0.5, temperature_2m=temps)
    daily = hourly_to_daily(frame)
    assert daily.loc["2024-01-01", "precip_sum"] == pytest.approx(12.0)
    assert daily.loc["2024-01-01", "temp_min"] == pytest.approx(-10)
    assert daily.loc["2024-01-01", "temp_max"] == pytest.approx(13)


def test_wind_direction_is_circular_mean() -> None:
    directions = [350.0, 10.0] * 12
    frame = hourly_frame("2024-01-01", 24, wind_speed_10m=10.0, wind_direction_10m=directions)
    daily = hourly_to_daily(frame)
    assert daily.loc["2024-01-01", "wind_dir_mean"] == pytest.approx(0.0, abs=1e-6)


def test_wind_components_use_blowing_from_convention() -> None:
    # Wind from the north (0°) blows southward: v is negative, u is zero.
    frame = hourly_frame("2024-01-01", 24, wind_speed_10m=10.0, wind_direction_10m=0.0)
    row = hourly_to_daily(frame).loc["2024-01-01"]
    assert row["wind_u_mean"] == pytest.approx(0.0, abs=1e-9)
    assert row["wind_v_mean"] == pytest.approx(-10.0)


def test_missing_day_is_an_explicit_nan_row() -> None:
    frame = pd.concat(
        [hourly_frame("2024-01-01", 24, pm2_5=1.0), hourly_frame("2024-01-03", 24, pm2_5=3.0)]
    )
    daily = hourly_to_daily(frame)
    assert len(daily) == 3
    assert pd.isna(daily.loc["2024-01-02", "pm25_mean"])
    assert daily.loc["2024-01-02", "pm25_hours"] == 0


def test_repeated_local_hour_is_tolerated() -> None:
    # Almaty moved UTC+6 -> UTC+5 on 2024-03-01 00:00: clocks went back to 23:00 on
    # 2024-02-29, so that local day has 25 hours. How Open-Meteo labels the repeat is unverified.
    stamps = times("2024-02-29", 24) + ["2024-02-29T23:00"]
    body = {"timezone": TIMEZONE, "hourly": {"time": stamps, "pm2_5": [10.0] * 24 + [60.0]}}
    daily = hourly_to_daily(parse_hourly(body, ["pm2_5"]))
    assert daily.loc["2024-02-29", "pm25_hours"] == 25
    assert daily.loc["2024-02-29", "pm25_mean"] == pytest.approx(300 / 25)


def test_hourly_to_daily_input_checks() -> None:
    with pytest.raises(ValueError):
        hourly_to_daily(pd.DataFrame({"pm2_5": [1.0]}))
    with pytest.raises(ValueError):
        hourly_to_daily(pd.DataFrame({"time": ["2024-01-01"], "pm2_5": [1.0]}))
    assert hourly_to_daily(pd.DataFrame({"time": pd.to_datetime([])})).empty


# ---------------------------------------------------------------- dataset and tool views


def _dataset_session(start: str, days: int) -> FakeSession:
    pm = [float(10 + h // 24) for h in range(24 * days)]
    return FakeSession(
        {
            AIR_QUALITY_URL: [payload(start, 24 * days, pm2_5=pm)],
            ARCHIVE_URL: [weather_payload(start, 24 * days)],
        }
    )


def test_build_daily_dataset_joins_sources() -> None:
    daily = build_daily_dataset("2024-01-01", "2024-01-05", _dataset_session("2024-01-01", 5))
    assert len(daily) == 5
    assert daily.index[0] == pd.Timestamp("2024-01-01")
    assert daily["pm25_mean"].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0]
    for col in ("temp_mean", "precip_sum", "wind_dir_mean", "blh_mean", "pm25_hours"):
        assert col in daily.columns


def test_build_daily_dataset_pads_requested_range() -> None:
    # API returned only 3 of the 5 requested days: the last two must still be rows.
    daily = build_daily_dataset("2024-01-01", "2024-01-05", _dataset_session("2024-01-01", 3))
    assert len(daily) == 5
    assert daily.loc["2024-01-05"].drop("pm25_hours").isna().all()
    assert daily.loc["2024-01-05", "pm25_hours"] == 0


def test_save_load_round_trip(tmp_path: Any) -> None:
    daily = build_daily_dataset("2024-01-01", "2024-01-03", _dataset_session("2024-01-01", 3))
    daily.loc["2024-01-02", "temp_mean"] = np.nan
    path = save_daily(daily, tmp_path / "nested" / "daily.csv")
    loaded = load_daily(path)
    pd.testing.assert_frame_equal(loaded, daily, check_freq=False, check_dtype=False)
    assert loaded.index.freqstr == "D"


def test_recent_history_window_and_aqi() -> None:
    daily = build_daily_dataset("2024-01-01", "2024-01-05", _dataset_session("2024-01-01", 5))
    daily.loc["2024-01-03", "pm25_mean"] = np.nan

    records = recent_history(daily, days=3, end="2024-01-04")

    assert [r["date"] for r in records] == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert records[0]["pm25_mean"] == 11.0
    assert records[0]["aqi"] == 55 and records[0]["category"] == "Moderate"  # 51 + 1.9*49/26.3
    assert records[1]["pm25_mean"] is None and "aqi" not in records[1]
    assert isinstance(records[0]["pm25_hours"], int)
    with pytest.raises(ValueError):
        recent_history(daily, days=0)


def test_weather_outlook_covers_d0_to_d3() -> None:
    session = FakeSession({FORECAST_URL: [weather_payload("2024-12-16", 96, precipitation=0.25)]})
    records = weather_outlook(4, session)
    assert [r["date"] for r in records] == ["2024-12-16", "2024-12-17", "2024-12-18", "2024-12-19"]
    assert records[0]["precip_sum"] == 6.0
    assert records[0]["temp_mean"] == -5.0
    assert "pm25_mean" not in records[0]


def test_daily_weather_forecast_frame() -> None:
    session = FakeSession({FORECAST_URL: [weather_payload("2024-12-16", 96)]})
    daily = daily_weather_forecast(4, session)
    assert len(daily) == 4 and daily.index.name == "date"
