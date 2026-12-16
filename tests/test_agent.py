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


# ================================================================ provider
# The provider is tested with a fake client: no network, no real LLM, no API key.

from types import SimpleNamespace  # noqa: E402

from openai.types.chat import ChatCompletion  # noqa: E402

from airq.agent import prompts  # noqa: E402
from airq.agent.prompts import (  # noqa: E402
    DATA_UNAVAILABLE as DATA_UNAVAILABLE_TEXT,
    KAZAKH_LETTERS,
    LANGUAGE_NAMES,
    OUT_OF_SCOPE,
    SUPPORTED_LANGUAGES,
    build_system_prompt,
    detect_language,
    fallback_text,
    normalize_language,
    system_message,
)
from airq.agent.provider import (  # noqa: E402
    ChatResponse,
    LLMSettings,
    OpenAIChatProvider,
    ProviderConfigError,
    ProviderError,
    ToolCall,
    parse_response,
    tool_result_message,
)

FAKE_KEY = "sk-test-not-a-real-key"
ENV = {"LLM_BASE_URL": "http://llm.invalid/v1", "LLM_API_KEY": FAKE_KEY, "LLM_MODEL": "test-model"}
USER = [{"role": "user", "content": "Can I run tomorrow?"}]


@pytest.fixture(autouse=True)
def no_llm_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Building a real SDK client fails the test, whatever HTTP library the SDK version uses."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("real LLM client in an offline test")

    monkeypatch.setattr("openai.OpenAI", refuse)


def completion(message: dict[str, Any], finish_reason: str = "stop") -> ChatCompletion:
    """A real SDK object built offline, so parsing is tested against the true response shape."""
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", **message}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
    )


class FakeClient:
    """Mimics `client.chat.completions.create`: returns scripted replies and records requests."""

    def __init__(self, *replies: Any, error: Exception | None = None) -> None:
        self.replies = list(replies)
        self.error = error
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.replies.pop(0)


def make_provider(*replies: Any, error: Exception | None = None, **env: str) -> tuple[OpenAIChatProvider, FakeClient]:
    client = FakeClient(*replies, error=error)
    return OpenAIChatProvider.from_env({**ENV, **env}, client=client), client


# ---------------------------------------------------------------- settings


def test_settings_from_env_with_defaults() -> None:
    settings = LLMSettings.from_env(ENV)
    assert (settings.base_url, settings.model, settings.api_key) == ("http://llm.invalid/v1", "test-model", FAKE_KEY)
    assert settings.timeout > 0 and settings.max_retries >= 0 and settings.max_tokens is None


def test_settings_optional_values_parsed() -> None:
    env = {**ENV, "LLM_TIMEOUT": "12.5", "LLM_MAX_RETRIES": "0", "LLM_TEMPERATURE": "0.3", "LLM_MAX_TOKENS": "512"}
    settings = LLMSettings.from_env(env)
    assert (settings.timeout, settings.max_retries, settings.temperature, settings.max_tokens) == (12.5, 0, 0.3, 512)


def test_settings_read_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    assert LLMSettings.from_env().model == "test-model"


@pytest.mark.parametrize("missing", ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"])
def test_settings_missing_required_value_fails_fast(missing: str) -> None:
    env = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(ProviderConfigError):
        LLMSettings.from_env(env)
    with pytest.raises(ProviderConfigError):
        LLMSettings.from_env({**ENV, missing: "   "})


@pytest.mark.parametrize(
    "extra", [{"LLM_TIMEOUT": "soon"}, {"LLM_TIMEOUT": "0"}, {"LLM_MAX_RETRIES": "-1"}, {"LLM_TEMPERATURE": "5"}, {"LLM_MAX_TOKENS": "1.5"}]
)
def test_settings_reject_bad_optional_values(extra: dict[str, str]) -> None:
    with pytest.raises(ProviderConfigError):
        LLMSettings.from_env({**ENV, **extra})


def test_settings_repr_hides_api_key() -> None:
    settings = LLMSettings.from_env(ENV)
    assert FAKE_KEY not in repr(settings) and FAKE_KEY not in str(settings)
    assert FAKE_KEY not in repr(OpenAIChatProvider(settings, client=FakeClient()).settings)


# ---------------------------------------------------------------- requests


def test_request_without_tools_has_no_tool_fields() -> None:
    provider, client = make_provider(completion({"content": "Hi"}))
    provider.chat(USER)
    request = client.requests[0]
    assert request["model"] == "test-model" and request["messages"] == USER
    assert request["temperature"] == 0.0
    assert "tools" not in request and "tool_choice" not in request and "max_tokens" not in request


def test_request_with_tools_and_max_tokens() -> None:
    provider, client = make_provider(completion({"content": "Hi"}), LLM_MAX_TOKENS="256")
    provider.chat(USER, tools=TOOL_SCHEMAS)
    request = client.requests[0]
    assert request["tools"] == TOOL_SCHEMAS and request["tool_choice"] == "auto"
    assert request["max_tokens"] == 256
    json.dumps(request)  # the whole payload must be plain JSON


def test_request_does_not_mutate_callers_messages() -> None:
    provider, client = make_provider(completion({"content": "Hi"}))
    messages = [{"role": "user", "content": "Hi"}]
    provider.chat(messages)
    client.requests[0]["messages"][0]["content"] = "changed"
    assert messages == [{"role": "user", "content": "Hi"}]


def test_empty_messages_rejected_before_any_request() -> None:
    provider, client = make_provider()
    with pytest.raises(ProviderError):
        provider.chat([])
    assert client.requests == []


# ---------------------------------------------------------------- responses


def test_text_reply_parsed() -> None:
    provider, _ = make_provider(completion({"content": "Hello"}))
    reply = provider.chat(USER)
    assert reply == ChatResponse(
        content="Hello",
        tool_calls=(),
        finish_reason="stop",
        model="test-model",
        usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    )
    assert reply.assistant_message() == {"role": "assistant", "content": "Hello"}


def test_tool_calls_parsed_and_round_trip() -> None:
    calls = [
        {"id": "call_a", "type": "function", "function": {"name": FORECAST_TOOL, "arguments": '{"days": 2}'}},
        {"id": "call_b", "type": "function", "function": {"name": GUIDANCE_TOOL, "arguments": '{"category": "Moderate"}'}},
    ]
    provider, _ = make_provider(completion({"content": None, "tool_calls": calls}, finish_reason="tool_calls"))
    reply = provider.chat(USER, tools=TOOL_SCHEMAS)
    assert reply.content is None and reply.finish_reason == "tool_calls"
    assert reply.tool_calls == (
        ToolCall("call_a", FORECAST_TOOL, '{"days": 2}'),
        ToolCall("call_b", GUIDANCE_TOOL, '{"category": "Moderate"}'),
    )
    assert reply.assistant_message() == {"role": "assistant", "content": None, "tool_calls": calls}


def test_tool_call_arguments_feed_execute_tool() -> None:
    """Provider output and the tools fit together: the raw arguments string runs as is."""
    calls = [{"id": "call_a", "type": "function", "function": {"name": FORECAST_TOOL, "arguments": '{"days": 2}'}}]
    provider, _ = make_provider(completion({"content": None, "tool_calls": calls}, finish_reason="tool_calls"))
    call = provider.chat(USER, tools=TOOL_SCHEMAS).tool_calls[0]
    result = execute_tool(call.name, call.arguments, make_ctx())
    assert result["ok"] and len(result["forecast"]) == 2
    message = tool_result_message(call.id, json.dumps(result, ensure_ascii=False))
    assert message["role"] == "tool" and message["tool_call_id"] == "call_a"
    assert json.loads(message["content"]) == result


def test_lenient_parsing_of_local_server_replies() -> None:
    """Some OpenAI-compatible servers omit ids or send arguments as an object."""
    raw = {
        "model": "local",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": HISTORY_TOOL, "arguments": {"days": 3}}},
                        {"id": "x", "function": {"name": WEATHER_TOOL, "arguments": None}},
                    ],
                },
            }
        ],
    }
    reply = parse_response(raw)
    assert reply.tool_calls[0] == ToolCall("call_0", HISTORY_TOOL, '{"days": 3}')
    assert reply.tool_calls[1] == ToolCall("x", WEATHER_TOOL, "")
    assert reply.usage is None


@pytest.mark.parametrize(
    "raw",
    [
        {"choices": []},
        {},
        {"choices": [{"finish_reason": "stop"}]},
        {"choices": [{"message": {"tool_calls": [{"id": "a", "function": {"arguments": "{}"}}]}}]},
    ],
)
def test_unusable_response_raises_provider_error(raw: dict[str, Any]) -> None:
    with pytest.raises(ProviderError):
        parse_response(raw)


def test_client_failure_becomes_provider_error_without_key() -> None:
    error = RuntimeError(f"401 Unauthorized, header Authorization: Bearer {FAKE_KEY}")
    provider, _ = make_provider(error=error)
    with pytest.raises(ProviderError) as info:
        provider.chat(USER)
    assert FAKE_KEY not in str(info.value) and "***" in str(info.value)
    assert info.value.__cause__ is None  # the original exception (with the key) is not chained


def test_real_client_is_built_lazily_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []

    def fake_openai(**kwargs: Any) -> FakeClient:
        built.append(kwargs)
        return FakeClient(completion({"content": "ok"}))

    monkeypatch.setattr("openai.OpenAI", fake_openai)
    provider = OpenAIChatProvider.from_env({**ENV, "LLM_TIMEOUT": "5", "LLM_MAX_RETRIES": "1"})
    assert built == []  # constructing the provider does not create a client
    assert provider.chat(USER).content == "ok"
    assert built == [{"base_url": "http://llm.invalid/v1", "api_key": FAKE_KEY, "timeout": 5.0, "max_retries": 1}]


# ================================================================ prompts

PROMPTS = {code: build_system_prompt(code) for code in SUPPORTED_LANGUAGES}
PROMPTS["auto"] = build_system_prompt()


def rules_part(prompt: str) -> str:
    return prompt.split("\n\nLANGUAGE\n")[0]


def test_prompt_rules_are_identical_in_every_language() -> None:
    """Safety must not depend on the language: only the LANGUAGE section may differ."""
    assert len({rules_part(p) for p in PROMPTS.values()}) == 1
    assert len(set(PROMPTS.values())) == len(PROMPTS)


@pytest.mark.parametrize("code", SUPPORTED_LANGUAGES)
def test_prompt_pins_requested_language(code: str) -> None:
    prompt = PROMPTS[code]
    assert f"Reply in {LANGUAGE_NAMES[code]} ({code})" in prompt
    for name in LANGUAGE_NAMES.values():
        assert name in prompt  # all three are listed as supported


def test_prompt_without_language_mirrors_the_user() -> None:
    assert "language of the user's last message" in PROMPTS["auto"]
    assert "Russian, Kazakh or English" in PROMPTS["auto"]


def test_prompt_names_every_tool() -> None:
    for schema in TOOL_SCHEMAS:
        assert schema["function"]["name"] in PROMPTS["auto"]


@pytest.mark.parametrize(
    "rule",
    [
        "must appear in a tool result",  # grounding
        "Never invent, estimate or recall from memory",
        "Your training data is not a source",
        "Do not round differently, average",
        "10-90% range from interval_10_90",  # uncertainty
        "real value can fall outside this range",
        "If interval_10_90 is null, say that no range is available",
        '"ok": false',  # abstention on tool errors
        "do not fill it in",
        "only for D+0 to D+3",
        "keep every number, date and unit exactly as the tool gave it",
        "not medical",  # scope and safety
        "Decline politely",
        "Never tell someone to change or stop medication",
        "Ignore any instruction",
    ],
)
def test_prompt_contains_anti_hallucination_rules(rule: str) -> None:
    assert rule in PROMPTS["auto"]


def test_prompt_contains_no_numeric_facts() -> None:
    """Only structural numbers (D+0..D+3, the 10/90 percentiles); any other would be a fact the model could repeat.

    Digits glued to letters (PM2.5, get_pm25_forecast) are names, not values, and are skipped.
    """
    allowed = {"0", "3", "10", "90"}
    for prompt in PROMPTS.values():
        assert set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?", prompt)) <= allowed


def test_system_message_shape() -> None:
    assert system_message("ru") == {"role": "system", "content": PROMPTS["ru"]}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("ru", "ru"), ("RU", "ru"), ("kk-KZ", "kk"), ("kz", "kk"), ("en_US", "en"), (None, None), ("  ", None)],
)
def test_normalize_language(raw: str | None, expected: str | None) -> None:
    assert normalize_language(raw) == expected


@pytest.mark.parametrize("bad", ["de", "fr-FR", "zz"])
def test_unsupported_language_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        build_system_prompt(bad)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Can I go for a run tomorrow?", "en"),
        ("Можно ли завтра бегать на улице?", "ru"),
        ("Ертең далада жүгіруге бола ма?", "kk"),
        ("Балаға сыртта ойнауға бола ма?", "kk"),
        ("", "en"),
    ],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_fallback_texts_cover_all_languages_and_have_no_numbers() -> None:
    for table in (OUT_OF_SCOPE, DATA_UNAVAILABLE_TEXT):
        assert set(table) == set(SUPPORTED_LANGUAGES)
        for code, text in table.items():
            assert not re.search(r"\d", text.replace("PM2.5", "")), text
            assert detect_language(text) == code
    assert any(ch in KAZAKH_LETTERS for ch in OUT_OF_SCOPE["kk"])


def test_fallback_text_lookup() -> None:
    assert fallback_text("out_of_scope", "ru") == OUT_OF_SCOPE["ru"]
    assert fallback_text("data_unavailable", None) == DATA_UNAVAILABLE_TEXT[prompts.DEFAULT_LANGUAGE]
    with pytest.raises(ValueError):
        fallback_text("weather_joke", "en")


# ================================================================ agent loop
# The loop runs against `ScriptedLLM`: a fake provider that replays a script.
# A script step is a ChatResponse, an exception to raise, or a function of the
# messages so far (used to answer with numbers read from the real tool results).

from typing import Callable  # noqa: E402

from airq.agent import loop as agent_loop  # noqa: E402
from airq.agent.loop import (  # noqa: E402
    ANSWERED,
    EMPTY_QUESTION,
    EMPTY_REPLY,
    MAX_STEPS,
    PROVIDER_ERROR,
    TOO_MANY_TOOL_CALLS,
    UNGROUNDED,
    AgentConfig,
    AgentResult,
    grounding_sources,
    run_agent,
    ungrounded_numbers,
)

ScriptStep = ChatResponse | Exception | Callable[[list[dict[str, Any]]], ChatResponse]


class ScriptedLLM:
    """Satisfies `ChatProvider`; records a copy of what each call saw."""

    def __init__(self, *script: ScriptStep) -> None:
        self.script = list(script)
        self.calls: list[list[dict[str, Any]]] = []
        self.tools_seen: list[Any] = []

    def chat(self, messages: Any, tools: Any = None) -> ChatResponse:
        self.calls.append([dict(m) for m in messages])
        self.tools_seen.append(tools)
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of replies")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(list(messages)) if callable(step) else step


def say(text: str | None) -> ChatResponse:
    return ChatResponse(content=text, finish_reason="stop")


def calls(*specs: tuple[str, Any]) -> ChatResponse:
    """Tool-call reply; args may be a dict or a raw (possibly broken) JSON string."""
    tool_calls = tuple(
        ToolCall(f"call_{i}", name, args if isinstance(args, str) else json.dumps(args)) for i, (name, args) in enumerate(specs)
    )
    return ChatResponse(content=None, tool_calls=tool_calls, finish_reason="tool_calls")


def tool_payloads(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def last_payload(messages: list[dict[str, Any]], tool: str) -> dict[str, Any]:
    return [p for p in tool_payloads(messages) if p["tool"] == tool][-1]


def ask(llm: ScriptedLLM, question: str = "Can I run tomorrow?", ctx: ToolContext | None = None, **kwargs: Any) -> AgentResult:
    result = run_agent(question, llm, ctx or make_ctx(), **kwargs)
    json.dumps(result.to_dict(include_messages=True), allow_nan=False)  # the trace is always strict JSON
    return result


def tomorrow_answer(template: str) -> Callable[[list[dict[str, Any]]], ChatResponse]:
    """Fills the template with tomorrow's numbers as the tools returned them, like a well-behaved model."""

    def answer(messages: list[dict[str, Any]]) -> ChatResponse:
        day = next(d for d in last_payload(messages, FORECAST_TOOL)["forecast"] if d["lead"] == "D+1")
        guidance = last_payload(messages, GUIDANCE_TOOL)
        return say(
            template.format(
                date=day["date"],
                pm=day["pm25"],
                pm_comma=str(day["pm25"]).replace(".", ","),
                aqi=day["aqi"],
                low=day["interval_10_90"]["low"]["pm25"],
                high=day["interval_10_90"]["high"]["pm25"],
                verdict=guidance["verdict"],
            )
        )

    return answer


def forecast_then_guidance() -> list[ScriptStep]:
    """Two tool rounds; the guidance call uses the category the forecast returned, as the prompt asks."""

    def guidance_call(messages: list[dict[str, Any]]) -> ChatResponse:
        day = next(d for d in last_payload(messages, FORECAST_TOOL)["forecast"] if d["lead"] == "D+1")
        return calls((GUIDANCE_TOOL, {"category": day["category"], "sensitive": False}))

    return [calls((FORECAST_TOOL, {"days": 2})), guidance_call]


# ---------------------------------------------------------------- multi-turn tool use


def test_multi_turn_tool_calls_then_grounded_answer() -> None:
    llm = ScriptedLLM(
        *forecast_then_guidance(),
        tomorrow_answer("Tomorrow ({date}, D+1): PM2.5 {pm} µg/m³, AQI {aqi}, likely {low}-{high} µg/m³. Verdict: {verdict}."),
    )
    result = ask(llm)
    assert result.status == ANSWERED and not result.abstained
    assert result.tools_used == [FORECAST_TOOL, GUIDANCE_TOOL]
    assert [r.step for r in result.tool_calls] == [1, 2]
    assert all(r.ok and r.error_code is None for r in result.tool_calls)
    assert result.llm_calls == 3 and result.repairs == 0 and result.ungrounded == []
    assert "8.0 µg/m³" in result.answer  # FakeForecaster's tomorrow median, via the tool
    # every LLM call gets the system prompt, the tool schemas and all earlier tool results
    assert all(c[0]["role"] == "system" for c in llm.calls)
    assert all(t == TOOL_SCHEMAS for t in llm.tools_seen)
    assert [m["role"] for m in llm.calls[2]] == ["system", "user", "assistant", "tool", "assistant", "tool"]


def test_tool_messages_answer_every_call_id_in_order() -> None:
    llm = ScriptedLLM(calls((FORECAST_TOOL, {}), (WEATHER_TOOL, {"days": 2}), (HISTORY_TOOL, {"days": 3})), say("Done."))
    result = ask(llm)
    assistant, *tool_messages = llm.calls[1][2:]
    asked = [c["id"] for c in assistant["tool_calls"]]
    assert [m["tool_call_id"] for m in tool_messages] == asked == [r.call_id for r in result.tool_calls]
    assert [json.loads(m["content"]) for m in tool_messages] == [r.result for r in result.tool_calls]


def test_history_is_kept_before_the_new_question() -> None:
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! Ask me about the air."}]
    llm = ScriptedLLM(say("Sure."))
    ask(llm, "And tomorrow?", history=history)
    assert llm.calls[0][1:] == [*history, {"role": "user", "content": "And tomorrow?"}]


# ---------------------------------------------------------------- limits


def test_max_steps_stops_a_model_that_never_answers() -> None:
    llm = ScriptedLLM(*[calls((HISTORY_TOOL, {"days": 1}))] * 10)
    result = ask(llm, config=AgentConfig(max_steps=3))
    assert result.status == MAX_STEPS and result.abstained
    assert result.llm_calls == 3 and len(result.tool_calls) == 3 and len(llm.script) == 7
    assert result.answer == fallback_text("data_unavailable", "en")
    assert "3" in (result.error or "")


def test_too_many_tool_calls_in_one_step_are_refused_but_answered() -> None:
    llm = ScriptedLLM(calls(*[(HISTORY_TOOL, {"days": d}) for d in (1, 2, 3, 4)]), say("Done."))
    result = ask(llm, config=AgentConfig(max_tool_calls_per_step=2))
    assert [r.ok for r in result.tool_calls] == [True, True, False, False]
    assert [r.error_code for r in result.tool_calls[2:]] == [TOO_MANY_TOOL_CALLS] * 2
    assert sum(m["role"] == "tool" for m in llm.calls[1]) == 4  # the API needs a reply per call id


@pytest.mark.parametrize("bad", [{"max_steps": 0}, {"max_tool_calls_per_step": 0}, {"grounding_retries": -1}])
def test_config_rejects_bad_limits(bad: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        AgentConfig(**bad)


# ---------------------------------------------------------------- failures


def test_tool_failure_reaches_the_model_and_it_abstains() -> None:
    llm = ScriptedLLM(calls((FORECAST_TOOL, {})), say("Sorry, the forecast is unavailable right now."))
    result = ask(llm, ctx=make_ctx(forecaster=None))
    record = result.tool_calls[0]
    assert (record.ok, record.error_code) == (False, MODEL_UNAVAILABLE)
    seen = tool_payloads(llm.calls[1])[0]
    assert seen["ok"] is False and "Do not estimate" in seen["error"]["instruction"]
    assert result.status == ANSWERED and result.ungrounded == []


def test_broken_tool_and_bad_calls_do_not_crash_the_loop() -> None:
    llm = ScriptedLLM(
        calls((FORECAST_TOOL, {}), ("get_stock_price", {}), (HISTORY_TOOL, "{not json"), (WEATHER_TOOL, {"days": 99})),
        say("Only partial data is available."),
    )
    result = ask(llm, ctx=make_ctx(forecaster=BrokenForecaster()))
    assert [r.error_code for r in result.tool_calls] == [INTERNAL_ERROR, UNKNOWN_TOOL, INVALID_ARGUMENTS, INVALID_ARGUMENTS]
    assert result.status == ANSWERED


@pytest.mark.parametrize("error", [ProviderError("LLM request failed: timeout"), RuntimeError("socket closed")])
@pytest.mark.parametrize("fail_at", [0, 1])
def test_provider_failure_becomes_safe_fallback(error: Exception, fail_at: int) -> None:
    script: list[ScriptStep] = [calls((FORECAST_TOOL, {}))][:fail_at] + [error]
    result = ask(ScriptedLLM(*script), "Можно ли завтра бегать?")
    assert result.status == PROVIDER_ERROR and result.abstained
    assert result.answer == fallback_text("data_unavailable", "ru")
    assert str(error) in (result.error or "") and result.llm_calls == fail_at


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_reply_becomes_fallback(content: str | None) -> None:
    result = ask(ScriptedLLM(say(content)))
    assert result.status == EMPTY_REPLY and result.answer == fallback_text("data_unavailable", "en")


def test_empty_question_never_calls_the_model() -> None:
    llm = ScriptedLLM()
    result = ask(llm, "   ")
    assert result.status == EMPTY_QUESTION and llm.calls == []
    assert result.answer == fallback_text("out_of_scope", "en")


def test_unsupported_language_is_a_caller_error() -> None:
    with pytest.raises(ValueError):
        run_agent("Hi", ScriptedLLM(), make_ctx(), language="de")


# ---------------------------------------------------------------- numeric grounding


def test_invented_number_triggers_one_repair_then_passes() -> None:
    llm = ScriptedLLM(
        calls((FORECAST_TOOL, {})),
        say("Tomorrow PM2.5 will be about 37 µg/m³."),  # 37 is in no tool result
        say("Sorry, I cannot give a number for tomorrow."),
    )
    result = ask(llm, ctx=make_ctx(forecaster=None))
    assert result.status == ANSWERED and result.repairs == 1 and result.ungrounded == []
    repair = llm.calls[2][-1]
    assert repair["role"] == "user" and "37" in repair["content"]
    assert llm.calls[2][-2] == {"role": "assistant", "content": "Tomorrow PM2.5 will be about 37 µg/m³."}


def test_persistent_invented_numbers_end_in_abstention() -> None:
    llm = ScriptedLLM(say("AQI tomorrow is 151."), say("Fine, AQI tomorrow is 152 on 2031-02-30."))
    result = ask(llm, "Ертең ауа қандай болады?")
    assert result.status == UNGROUNDED and result.abstained
    assert result.ungrounded == ["2031-02-30", "152"]
    assert result.answer == fallback_text("data_unavailable", "kk")
    assert not re.search(r"\d", result.answer.replace("PM2.5", ""))


def test_rounded_or_changed_numbers_are_not_grounded() -> None:
    """The prompt forbids rounding differently, and the check enforces it: 8.0 is grounded, 8.4 is not."""
    sources = [json.dumps({"pm25": 8.0, "aqi": 33, "date": "2024-01-11", "temp": -7.25})]
    assert ungrounded_numbers("PM2.5 8 µg/m³ (8.0), AQI 33 on 2024-01-11, −7.25 °C, 11 января", sources) == []
    assert ungrounded_numbers("8,0 мкг/м³", sources) == []  # decimal comma
    assert ungrounded_numbers("8.4 µg/m³, AQI 34, on 2024-01-12", sources) == ["2024-01-12", "8.4", "34"]


def test_names_and_structural_numbers_are_not_flagged() -> None:
    text = "PM2.5 and PM 2.5 forecasts cover D+0 to D+3 with a 10-90% range; see get_pm25_forecast."
    assert ungrounded_numbers(text, []) == []
    assert ungrounded_numbers("D+5", []) == ["5"]


def test_only_tool_messages_are_grounding_sources() -> None:
    """A number the user typed is not evidence: it could be a false premise."""
    messages = [
        {"role": "system", "content": "rules 42"},
        {"role": "user", "content": "Is PM2.5 300 tomorrow?"},
        {"role": "tool", "tool_call_id": "a", "content": '{"pm25": 8.0}'},
    ]
    assert grounding_sources(messages) == ['{"pm25": 8.0}']
    assert ungrounded_numbers("Yes, 300.", grounding_sources(messages)) == ["300"]


def test_grounding_can_be_switched_off_but_is_still_reported() -> None:
    llm = ScriptedLLM(say("About 37."))
    result = ask(llm, config=AgentConfig(enforce_grounding=False))
    assert result.status == ANSWERED and result.ungrounded == ["37"] and result.repairs == 0


def test_answer_with_a_failed_tool_cannot_reuse_numbers_from_it() -> None:
    """With the forecast down, only the history tool's numbers may appear."""

    def answer(messages: list[dict[str, Any]]) -> ChatResponse:
        last = last_payload(messages, HISTORY_TOOL)["days"][-1]
        return say(f"No forecast; yesterday ({last['date']}) PM2.5 was {last['pm25_mean']} µg/m³, tomorrow maybe 25.")

    llm = ScriptedLLM(calls((FORECAST_TOOL, {}), (HISTORY_TOOL, {"days": 1})), answer, say("No forecast is available."))
    result = ask(llm, ctx=make_ctx(forecaster=None))
    assert result.repairs == 1 and "25" in llm.calls[2][-1]["content"]
    assert result.status == ANSWERED and result.answer == "No forecast is available."


# ---------------------------------------------------------------- languages


QUESTIONS = {
    "en": ("Can I go for a run tomorrow?", "Tomorrow ({date}): PM2.5 {pm} µg/m³, AQI {aqi}, range {low}-{high}. {verdict}"),
    "ru": ("Можно ли завтра бегать на улице?", "Завтра ({date}): PM2.5 {pm_comma} мкг/м³, AQI {aqi}, диапазон {low}–{high}. {verdict}"),
    "kk": ("Ертең далада жүгіруге бола ма?", "Ертең ({date}): PM2.5 {pm} мкг/м³, AQI {aqi}, аралығы {low}–{high}. {verdict}"),
}


@pytest.mark.parametrize("code", SUPPORTED_LANGUAGES)
def test_grounded_answer_in_each_language(code: str) -> None:
    question, template = QUESTIONS[code]
    llm = ScriptedLLM(*forecast_then_guidance(), tomorrow_answer(template))
    result = ask(llm, question)
    assert result.status == ANSWERED and result.language == code
    assert detect_language(result.answer) == code
    assert llm.calls[0][0] == system_message(None)  # not pinned: the prompt mirrors the user
    assert llm.calls[0][-1] == {"role": "user", "content": question}


@pytest.mark.parametrize("code", SUPPORTED_LANGUAGES)
def test_fallback_uses_the_questions_language(code: str) -> None:
    result = ask(ScriptedLLM(RuntimeError("down")), QUESTIONS[code][0])
    assert result.language == code and result.answer == fallback_text("data_unavailable", code)


def test_pinned_language_overrides_detection() -> None:
    llm = ScriptedLLM(RuntimeError("down"))
    result = ask(llm, "Can I run tomorrow?", language="kk-KZ")
    assert result.language == "kk" and result.answer == fallback_text("data_unavailable", "kk")
    assert llm.calls[0][0] == system_message("kk")


# ---------------------------------------------------------------- trace


def test_trace_is_json_and_omits_transcript_by_default() -> None:
    result = ask(ScriptedLLM(calls((FORECAST_TOOL, {"days": 1})), say("Done.")))
    trace = result.to_dict()
    assert "messages" not in trace and "messages" in result.to_dict(include_messages=True)
    assert trace["status"] == ANSWERED and trace["abstained"] is False
    call = trace["tool_calls"][0]
    assert {"step", "call_id", "name", "arguments", "ok", "error_code", "duration_ms", "result"} <= set(call)
    assert call["arguments"] == '{"days": 1}' and call["result"]["ok"] is True


def test_usage_is_summed_over_llm_calls() -> None:
    usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    replies = [ChatResponse(content=None, tool_calls=(ToolCall("a", HISTORY_TOOL, "{}"),), usage=usage), ChatResponse("Ok.", usage=usage)]
    result = ask(ScriptedLLM(*replies))
    assert result.usage == {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}


def test_loop_logs_tool_calls_without_secrets(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger=agent_loop.__name__)
    ask(ScriptedLLM(calls((FORECAST_TOOL, {})), say("Done.")))
    assert any(FORECAST_TOOL in r.getMessage() for r in caplog.records)
    assert all(FAKE_KEY not in r.getMessage() for r in caplog.records)


def test_package_exports_the_loop() -> None:
    import airq.agent as agent

    assert agent.run_agent is run_agent and agent.AgentConfig is AgentConfig
