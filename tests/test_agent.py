"""Offline tests for the four agent tools: synthetic history, fake weather, fake or tiny models.

What matters most: every number in a payload comes from `airq.aqi` / the model,
today's PM2.5 never reaches the forecaster, and every failure is a structured
error, never an exception or a made-up value.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pytest

from airq.agent.tools import (
    DATA_UNAVAILABLE,
    FORECAST_TOOL,
    GUIDANCE_TOOL,
    HISTORY_TOOL,
    INTERNAL_ERROR,
    INVALID_ARGUMENTS,
    MODEL_UNAVAILABLE,
    OUT_OF_RANGE,
    STALE_DATA,
    TOOL_SCHEMAS,
    TOOLS,
    UNKNOWN_TOOL,
    WEATHER_TOOL,
    WEATHER_UNAVAILABLE,
    ADVICE,
    ToolContext,
    execute_tool,
)
from airq.aqi import BANDS, CATEGORIES, classify_pm25
from airq.data import OpenMeteoError
from airq.model import PersistenceForecaster, QuantileForecaster
from airq.model.schema import combine, forecast_rows

TODAY = date(2024, 1, 10)
YESTERDAY = pd.Timestamp("2024-01-09")
FAST_PARAMS = {"max_iter": 30, "learning_rate": 0.1, "max_leaf_nodes": 8, "min_samples_leaf": 10, "random_state": 0}


# ---------------------------------------------------------------- fixtures


def synthetic_daily(start: str = "2023-01-01", end: str = "2024-01-10", seed: int = 1) -> pd.DataFrame:
    """Same columns as the real daily dataset; includes *today* so leakage would be visible."""
    index = pd.date_range(start, end, freq="D", name="date")
    n = len(index)
    rng = np.random.default_rng(seed)
    winter = np.cos(2 * np.pi * (index.dayofyear.to_numpy() - 1) / 365.25)
    pm = np.exp(2.6 + winter + rng.normal(0, 0.3, n))
    temp = 10 - 14 * winter + rng.normal(0, 3, n)
    wind = rng.gamma(2.0, 1.2, n)
    return pd.DataFrame(
        {
            "pm25_mean": pm,
            "pm25_max": pm * 1.5,
            "pm25_hours": 24,
            "temp_mean": temp,
            "temp_min": temp - 5,
            "temp_max": temp + 5,
            "rh_mean": 60 + 10 * winter,
            "precip_sum": rng.exponential(0.5, n),
            "pressure_mean": 915 + 5 * winter,
            "wind_speed_mean": wind,
            "wind_u_mean": -wind,
            "wind_v_mean": 0.0,
            "wind_dir_mean": 90.0,
            "blh_mean": 600 - 350 * winter,
        },
        index=index,
    )


def weather_frame(start: date = TODAY, days: int = 4) -> pd.DataFrame:
    index = pd.date_range(pd.Timestamp(start), periods=days, freq="D", name="date")
    return pd.DataFrame(
        {
            "temp_mean": [-5.0, -7.25, -3.0, 1.0][:days],
            "temp_min": [-10.0] * days,
            "temp_max": [0.0] * days,
            "rh_mean": [80.0] * days,
            "precip_sum": [0.0, 1.5, 0.0, 0.0][:days],
            "pressure_mean": [920.0] * days,
            "wind_speed_mean": [3.0, 2.0, 10.0, 12.0][:days],
            "wind_u_mean": [0.0] * days,
            "wind_v_mean": [0.0] * days,
            "wind_dir_mean": [180.0] * days,
            "blh_mean": [150.0, 120.0, 600.0, 800.0][:days],
        },
        index=index,
    )


class FakeForecaster:
    """Fixed q10/q50/q90 per horizon; records what history it was given."""

    def __init__(self, values: dict[int, tuple[float, float, float]] | None = None) -> None:
        self.values = values or {1: (20.0, 40.0, 70.0), 2: (5.0, 8.0, 12.0), 3: (50.0, 130.0, 240.0), 4: (30.0, 60.0, 90.0)}
        self.seen_history: pd.DataFrame | None = None
        self.seen_weather: pd.DataFrame | None = None
        self.trained_until = pd.Timestamp("2023-12-31")

    def predict(
        self,
        daily: pd.DataFrame,
        origins: Iterable[pd.Timestamp | str] | None = None,
        weather_forecast: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        self.seen_history, self.seen_weather = daily, weather_forecast
        index = pd.DatetimeIndex([pd.Timestamp(o) for o in origins], name="origin")
        parts = []
        for h, (q10, q50, q90) in self.values.items():
            q = np.array([[q10, q50, q90]])
            parts.append(forecast_rows(index, h, q[:, 1], q))
        return combine(parts)


class BrokenForecaster:
    def predict(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        raise RuntimeError("boom")


def make_ctx(**overrides: Any) -> ToolContext:
    params: dict[str, Any] = {
        "daily": synthetic_daily(),
        "forecaster": FakeForecaster(),
        "fetch_weather": lambda days: weather_frame(days=days),
        "today": TODAY,
    }
    params.update(overrides)
    return ToolContext(**params)


def run(name: str, args: Any = None, ctx: ToolContext | None = None) -> dict[str, Any]:
    result = execute_tool(name, args, ctx or make_ctx())
    json.dumps(result, allow_nan=False)  # payloads must be strict JSON for the LLM
    return result


def assert_error(result: dict[str, Any], code: str) -> None:
    assert result["ok"] is False, result
    assert result["error"]["code"] == code, result
    assert result["error"]["message"]
    assert "Do not estimate" in result["error"]["instruction"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any accidental real Open-Meteo call fails the test instead of hitting the internet."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr("requests.Session.get", refuse)


# ---------------------------------------------------------------- schemas and dispatch


def test_four_tools_with_matching_schemas() -> None:
    names = [s["function"]["name"] for s in TOOL_SCHEMAS]
    assert sorted(names) == sorted(TOOLS) and len(names) == 4
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        params = schema["function"]["parameters"]
        assert params["type"] == "object" and params["additionalProperties"] is False
    json.dumps(TOOL_SCHEMAS)


def test_unknown_tool_and_bad_arguments() -> None:
    assert_error(run("get_stock_price"), UNKNOWN_TOOL)
    assert_error(run(FORECAST_TOOL, "{not json"), INVALID_ARGUMENTS)
    assert_error(run(FORECAST_TOOL, "[1, 2]"), INVALID_ARGUMENTS)
    assert_error(run(FORECAST_TOOL, {"dayz": 2}), INVALID_ARGUMENTS)


def test_json_string_and_empty_arguments_accepted() -> None:
    assert len(run(FORECAST_TOOL, '{"days": 2}')["forecast"]) == 2
    assert len(run(FORECAST_TOOL, "")["forecast"]) == 4
    assert len(run(FORECAST_TOOL, None)["forecast"]) == 4


def test_unexpected_exception_becomes_internal_error() -> None:
    assert_error(run(FORECAST_TOOL, {}, make_ctx(forecaster=BrokenForecaster())), INTERNAL_ERROR)


# ---------------------------------------------------------------- forecast


def test_forecast_numbers_come_from_model_and_aqi_module() -> None:
    result = run(FORECAST_TOOL, {})
    assert result["ok"] and result["today"] == "2024-01-10"
    assert result["based_on_data_until"] == "2024-01-09"
    assert result["model_trained_until"] == "2023-12-31"
    leads = [r["lead"] for r in result["forecast"]]
    dates = [r["date"] for r in result["forecast"]]
    assert leads == ["D+0", "D+1", "D+2", "D+3"]
    assert dates == ["2024-01-10", "2024-01-11", "2024-01-12", "2024-01-13"]
    for record, (q10, q50, q90) in zip(result["forecast"], FakeForecaster().values.values()):
        expected = classify_pm25(q50)
        assert record["pm25"] == q50
        assert (record["aqi"], record["category"]) == (expected.aqi, expected.category)
        low, high = record["interval_10_90"]["low"], record["interval_10_90"]["high"]
        assert (low["pm25"], low["aqi"]) == (q10, classify_pm25(q10).aqi)
        assert (high["pm25"], high["aqi"], high["category"]) == (q90, classify_pm25(q90).aqi, classify_pm25(q90).category)


def test_forecast_never_sees_todays_pm25() -> None:
    ctx = make_ctx()
    run(FORECAST_TOOL, {}, ctx)
    seen = ctx.forecaster.seen_history
    assert seen.index.max() == YESTERDAY
    assert pd.Timestamp(TODAY) not in seen.index
    assert "pm25_mean" not in ctx.forecaster.seen_weather.columns


def test_forecast_days_limits_rows() -> None:
    result = run(FORECAST_TOOL, {"days": 1})
    assert [r["lead"] for r in result["forecast"]] == ["D+0"]
    for bad in (0, 5, True, "abc", 1.5):
        assert_error(run(FORECAST_TOOL, {"days": bad}), INVALID_ARGUMENTS)


def test_forecast_errors_when_inputs_missing() -> None:
    assert_error(run(FORECAST_TOOL, {}, make_ctx(daily=None)), DATA_UNAVAILABLE)
    no_model = make_ctx(forecaster=None, unavailable={"model": "model file not found; run train"})
    result = run(FORECAST_TOOL, {}, no_model)
    assert_error(result, MODEL_UNAVAILABLE)
    assert "run train" in result["error"]["message"]


def test_forecast_rejects_stale_history() -> None:
    stale = make_ctx(daily=synthetic_daily(end="2024-01-05"))
    assert_error(run(FORECAST_TOOL, {}, stale), STALE_DATA)
    gap = synthetic_daily()
    gap.loc[YESTERDAY, "pm25_mean"] = np.nan
    assert_error(run(FORECAST_TOOL, {}, make_ctx(daily=gap)), STALE_DATA)


def test_forecast_needs_weather_for_every_target_day() -> None:
    def fail(days: int) -> pd.DataFrame:
        raise OpenMeteoError("HTTP 503")

    assert_error(run(FORECAST_TOOL, {}, make_ctx(fetch_weather=fail)), WEATHER_UNAVAILABLE)
    short = make_ctx(fetch_weather=lambda days: weather_frame(days=2))
    result = run(FORECAST_TOOL, {}, short)
    assert_error(result, WEATHER_UNAVAILABLE)
    assert "2024-01-12" in result["error"]["message"]
    assert run(FORECAST_TOOL, {"days": 2}, short)["ok"]


def test_persistence_forecast_has_no_interval() -> None:
    result = run(FORECAST_TOOL, {"days": 2}, make_ctx(forecaster=PersistenceForecaster()))
    last = synthetic_daily().loc[YESTERDAY, "pm25_mean"]
    for record in result["forecast"]:
        assert record["pm25"] == round(last, 1)
        assert record["interval_10_90"] == {"low": None, "high": None}


def test_forecast_with_real_quantile_model() -> None:
    daily = synthetic_daily(start="2022-01-01")
    model = QuantileForecaster(params=FAST_PARAMS).fit(daily, end="2023-12-31")
    result = run(FORECAST_TOOL, {}, make_ctx(daily=daily, forecaster=model))
    assert result["ok"] and len(result["forecast"]) == 4
    for record in result["forecast"]:
        low, high = record["interval_10_90"]["low"], record["interval_10_90"]["high"]
        assert low["pm25"] <= record["pm25"] <= high["pm25"]
        assert record["category"] in CATEGORIES


# ---------------------------------------------------------------- history


def test_history_defaults_to_last_seven_complete_days() -> None:
    daily = synthetic_daily()
    result = run(HISTORY_TOOL, {})
    assert result["ok"]
    dates = [d["date"] for d in result["days"]]
    assert dates == [d.date().isoformat() for d in pd.date_range("2024-01-03", "2024-01-09")]
    for row in result["days"]:
        value = daily.loc[pd.Timestamp(row["date"]), "pm25_mean"]
        assert row["pm25_mean"] == round(value, 1)
        assert row["aqi"] == classify_pm25(value).aqi and row["category"] == classify_pm25(value).category


def test_history_end_date_and_missing_day() -> None:
    daily = synthetic_daily()
    daily.loc[pd.Timestamp("2023-12-01"), "pm25_mean"] = np.nan
    result = run(HISTORY_TOOL, {"days": 3, "end_date": "2023-12-02"}, make_ctx(daily=daily))
    assert [d["date"] for d in result["days"]] == ["2023-11-30", "2023-12-01", "2023-12-02"]
    missing = result["days"][1]
    assert missing["pm25_mean"] is None and missing["aqi"] is None and missing["category"] is None


def test_history_errors() -> None:
    assert_error(run(HISTORY_TOOL, {"end_date": "2024-01-10"}), OUT_OF_RANGE)  # today is not complete
    assert_error(run(HISTORY_TOOL, {"end_date": "2022-06-01"}), OUT_OF_RANGE)
    assert_error(run(HISTORY_TOOL, {"end_date": "10/01/2024"}), INVALID_ARGUMENTS)
    assert_error(run(HISTORY_TOOL, {"days": 400}), INVALID_ARGUMENTS)
    assert_error(run(HISTORY_TOOL, {}, make_ctx(daily=None)), DATA_UNAVAILABLE)


# ---------------------------------------------------------------- weather


def test_weather_outlook_records_and_units() -> None:
    result = run(WEATHER_TOOL, {"days": 3})
    assert result["ok"]
    assert [d["lead"] for d in result["days"]] == ["D+0", "D+1", "D+2"]
    assert result["days"][1]["temp_mean"] == round(-7.25, 1)
    assert result["days"][1]["precip_sum"] == 1.5
    assert result["units"]["temp_mean"] == "°C"
    assert all("pm25_mean" not in d and "aqi" not in d for d in result["days"])


def test_weather_outlook_drops_past_rows() -> None:
    ctx = make_ctx(fetch_weather=lambda days: weather_frame(start=date(2024, 1, 9), days=4))
    assert [d["date"] for d in run(WEATHER_TOOL, {"days": 4}, ctx)["days"]][0] == "2024-01-10"


def test_weather_outlook_errors() -> None:
    def offline(days: int) -> pd.DataFrame:
        raise OpenMeteoError("network error")

    assert_error(run(WEATHER_TOOL, {}, make_ctx(fetch_weather=offline)), WEATHER_UNAVAILABLE)
    assert_error(run(WEATHER_TOOL, {}, make_ctx(fetch_weather=None)), WEATHER_UNAVAILABLE)
    assert_error(run(WEATHER_TOOL, {}, make_ctx(fetch_weather=lambda d: weather_frame().iloc[:0])), WEATHER_UNAVAILABLE)
    assert_error(run(WEATHER_TOOL, {"days": 9}), INVALID_ARGUMENTS)


# ---------------------------------------------------------------- guidance


def test_guidance_from_pm25_uses_aqi_module() -> None:
    result = run(GUIDANCE_TOOL, {"pm25": 40.0})
    expected = classify_pm25(40.0)
    assert result["level"] == {"pm25": 40.0, "aqi": expected.aqi, "category": expected.category}
    assert result["group"] == "general" and result["verdict"] == "ok"
    assert "not medical advice" in result["disclaimer"]


def test_guidance_sensitive_groups_are_stricter() -> None:
    general = run(GUIDANCE_TOOL, {"category": "unhealthy for sensitive groups"})
    sensitive = run(GUIDANCE_TOOL, {"category": "Unhealthy for Sensitive Groups", "sensitive": True})
    assert general["level"]["category"] == sensitive["level"]["category"]
    assert (general["verdict"], sensitive["verdict"]) == ("ok", "reduce")


def test_guidance_from_aqi() -> None:
    result = run(GUIDANCE_TOOL, {"aqi": 160})
    assert result["level"] == {"aqi": 160, "category": "Unhealthy"}
    assert result["verdict"] == "reduce"


def test_guidance_without_level_returns_thresholds_only() -> None:
    result = run(GUIDANCE_TOOL, {})
    assert "verdict" not in result and "level" not in result
    table = [(t["category"], t["aqi_low"], t["aqi_high"], t["pm25_low"], t["pm25_high"]) for t in result["thresholds"]]
    assert table == [(b.category, b.i_low, b.i_high, b.c_low, b.c_high) for b in BANDS]


def test_guidance_errors() -> None:
    assert_error(run(GUIDANCE_TOOL, {"pm25": 30, "aqi": 80}), INVALID_ARGUMENTS)
    assert_error(run(GUIDANCE_TOOL, {"category": "Smoky"}), INVALID_ARGUMENTS)
    assert_error(run(GUIDANCE_TOOL, {"pm25": -1}), INVALID_ARGUMENTS)
    assert_error(run(GUIDANCE_TOOL, {"pm25": "lots"}), INVALID_ARGUMENTS)
    assert_error(run(GUIDANCE_TOOL, {"aqi": 50, "sensitive": "yes"}), INVALID_ARGUMENTS)


def test_advice_covers_every_category_and_contains_no_numbers() -> None:
    order = ["ok", "caution", "reduce", "avoid"]
    assert set(ADVICE) == set(CATEGORIES)
    previous = {"general": 0, "sensitive": 0}
    for category in CATEGORIES:
        for group in ("general", "sensitive"):
            advice = ADVICE[category][group]
            assert advice.verdict in order
            assert not re.search(r"\d", advice.text), advice.text
            rank = order.index(advice.verdict)
            assert rank >= previous[group], f"{category}/{group} is less strict than a cleaner category"
            previous[group] = rank
        assert order.index(ADVICE[category]["sensitive"].verdict) >= order.index(ADVICE[category]["general"].verdict)


# ---------------------------------------------------------------- context loading


def test_from_disk_reports_missing_files(tmp_path: Any) -> None:
    ctx = ToolContext.from_disk(tmp_path / "none.csv", tmp_path / "none.joblib", fetch_weather=None, today=TODAY)
    assert set(ctx.unavailable) == {"daily", "model"}
    assert_error(run(HISTORY_TOOL, {}, ctx), DATA_UNAVAILABLE)
    result = run(FORECAST_TOOL, {}, ctx)
    assert_error(result, DATA_UNAVAILABLE)
    assert "fetch" in result["error"]["message"]
