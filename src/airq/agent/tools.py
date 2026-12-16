"""The four agent tools: JSON schemas for the LLM plus the code that runs them.

Why this module exists: the agent must never invent numbers. Every number it can
quote comes from here, and here every number comes from `airq.aqi`, `airq.data`
or `airq.model`. No formula is repeated in this file. When an input is missing
(no dataset, no model, no weather, stale history, bad arguments), a tool returns
a structured error instead of a fallback value. The agent can then say "I don't
know" rather than guess.

Every tool returns a JSON-serialisable dict:
    {"ok": True, "tool": name, ...}  or
    {"ok": False, "tool": name, "error": {"code": ..., "message": ...}}
`execute_tool` never raises, so a single bad call cannot crash the agent loop.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

import pandas as pd

from airq.aqi import BANDS, CATEGORIES, GOOD, HAZARDOUS, MODERATE, UNHEALTHY, USG, VERY_UNHEALTHY
from airq.aqi import aqi_to_category, classify_pm25
from airq.config import HORIZONS, TIMEZONE
from airq.data import OpenMeteoError, daily_weather_forecast, load_daily, recent_history, to_records
from airq.model import QuantileForecaster, lead_label
from airq.model.features import TARGET

FORECAST_TOOL = "get_pm25_forecast"
HISTORY_TOOL = "get_pm25_history"
WEATHER_TOOL = "get_weather_outlook"
GUIDANCE_TOOL = "get_health_guidance"

MAX_LEADS = len(HORIZONS)  # D+0..D+3
MAX_HISTORY_DAYS = 31

PM25_SOURCE = (
    "Open-Meteo Air Quality API (CAMS global model analysis for Almaty), "
    "daily mean of hourly values; not ground-station measurements."
)
WEATHER_SOURCE = "Open-Meteo Forecast API, daily aggregates of hourly values for Almaty."
# Open-Meteo defaults, since our client sets no unit parameters. TO VERIFY against
# https://open-meteo.com/en/docs (wind_speed_unit default km/h).
WEATHER_UNITS: dict[str, str] = {
    "temp_mean": "°C",
    "temp_min": "°C",
    "temp_max": "°C",
    "rh_mean": "%",
    "precip_sum": "mm",
    "pressure_mean": "hPa",
    "wind_speed_mean": "km/h",
    "wind_dir_mean": "degrees, direction the wind blows from",
    "blh_mean": "m",
}
HISTORY_FIELDS: tuple[str, ...] = ("pm25_mean", "pm25_max", "aqi", "category", "temp_mean", "wind_speed_mean")
DISCLAIMER = (
    "General information based on the US EPA AQI categories, not medical advice. "
    "People with health conditions should follow their doctor's advice."
)


# ---------------------------------------------------------------- errors


class ToolError(Exception):
    """Carries a machine-readable code, so the agent and the eval can tell failure kinds apart."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


INVALID_ARGUMENTS = "invalid_arguments"
UNKNOWN_TOOL = "unknown_tool"
DATA_UNAVAILABLE = "data_unavailable"
MODEL_UNAVAILABLE = "model_unavailable"
WEATHER_UNAVAILABLE = "weather_unavailable"
STALE_DATA = "stale_data"
OUT_OF_RANGE = "out_of_range"
INTERNAL_ERROR = "internal_error"


def error_payload(tool: str, code: str, message: str) -> dict[str, Any]:
    """The instruction for the agent travels with the error, so the prompt cannot forget it."""
    return {
        "ok": False,
        "tool": tool,
        "error": {
            "code": code,
            "message": message,
            "instruction": "Do not estimate or invent values; tell the user this information is unavailable.",
        },
    }


# ---------------------------------------------------------------- context


class Forecaster(Protocol):
    """Shared by QuantileForecaster and PersistenceForecaster, so tests can pass either."""

    def predict(
        self,
        daily: pd.DataFrame,
        origins: Iterable[pd.Timestamp | str] | None = None,
        weather_forecast: pd.DataFrame | None = None,
    ) -> pd.DataFrame: ...


WeatherFetcher = Callable[[int], pd.DataFrame]


def almaty_today() -> date:
    """The user's "today" is the Almaty calendar day, not the server's or UTC's."""
    return pd.Timestamp.now(tz=TIMEZONE).date()


@dataclass
class ToolContext:
    """Everything the tools read, injected so tests run offline on synthetic data.

    `unavailable` keeps the reason a resource failed to load; tools pass it on
    in their error message instead of a bare "missing".
    """

    daily: pd.DataFrame | None = None
    forecaster: Forecaster | None = None
    fetch_weather: WeatherFetcher | None = daily_weather_forecast
    today: date = field(default_factory=almaty_today)
    unavailable: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_disk(
        cls,
        daily_path: Path | str | None = None,
        model_path: Path | str | None = None,
        fetch_weather: WeatherFetcher | None = daily_weather_forecast,
        today: date | None = None,
    ) -> ToolContext:
        """Load what exists; a missing file becomes an error the tools report, not a crash."""
        unavailable: dict[str, str] = {}
        daily = forecaster = None
        try:
            daily = load_daily(daily_path)
        except (OSError, ValueError, KeyError) as exc:
            unavailable["daily"] = f"daily dataset could not be loaded ({exc}); run the fetch step"
        try:
            forecaster = QuantileForecaster.load(model_path)
        except (OSError, ValueError, KeyError, EOFError) as exc:
            unavailable["model"] = f"forecast model could not be loaded ({exc}); run the train step"
        return cls(
            daily=daily,
            forecaster=forecaster,
            fetch_weather=fetch_weather,
            today=today or almaty_today(),
            unavailable=unavailable,
        )

    def require_daily(self) -> pd.DataFrame:
        if self.daily is None or self.daily.empty or TARGET not in self.daily.columns:
            reason = self.unavailable.get("daily", "no PM2.5 history is loaded")
            raise ToolError(DATA_UNAVAILABLE, reason)
        return self.daily

    def require_forecaster(self) -> Forecaster:
        if self.forecaster is None:
            raise ToolError(MODEL_UNAVAILABLE, self.unavailable.get("model", "no forecast model is loaded"))
        return self.forecaster

    def weather(self, days: int) -> pd.DataFrame:
        """Network and parsing failures become one error code for the agent."""
        if self.fetch_weather is None:
            raise ToolError(WEATHER_UNAVAILABLE, "no weather source is configured")
        try:
            frame = self.fetch_weather(days)
        except (OpenMeteoError, OSError, ValueError) as exc:
            raise ToolError(WEATHER_UNAVAILABLE, f"weather forecast could not be fetched: {exc}") from exc
        if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
            raise ToolError(WEATHER_UNAVAILABLE, "weather forecast came back empty")
        return frame


# ---------------------------------------------------------------- argument checks


def _int_arg(args: dict[str, Any], name: str, default: int, low: int, high: int) -> int:
    """LLMs send 3, 3.0 or "3"; accept whole numbers, reject bools and fractions."""
    value = args.get(name, default)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(INVALID_ARGUMENTS, f"'{name}' must be a whole number, got {value!r}")
    if not low <= value <= high:
        raise ToolError(INVALID_ARGUMENTS, f"'{name}' must be between {low} and {high}, got {value}")
    return value


def _number_arg(args: dict[str, Any], name: str) -> float | None:
    value = args.get(name)
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ToolError(INVALID_ARGUMENTS, f"'{name}' must be a number, got {value!r}") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(INVALID_ARGUMENTS, f"'{name}' must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ToolError(INVALID_ARGUMENTS, f"'{name}' must be a finite non-negative number, got {value}")
    return float(value)


def _date_arg(args: dict[str, Any], name: str) -> date | None:
    value = args.get(name)
    if value is None or value == "":
        return None
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise ToolError(INVALID_ARGUMENTS, f"'{name}' must be an ISO date YYYY-MM-DD, got {value!r}") from None


def _bool_arg(args: dict[str, Any], name: str, default: bool) -> bool:
    value = args.get(name, default)
    if not isinstance(value, bool):
        raise ToolError(INVALID_ARGUMENTS, f"'{name}' must be true or false, got {value!r}")
    return value


def _reject_unknown(args: dict[str, Any], allowed: Iterable[str]) -> None:
    """A misspelt argument silently ignored would answer a different question than asked."""
    extra = sorted(set(args) - set(allowed))
    if extra:
        raise ToolError(INVALID_ARGUMENTS, f"unknown argument(s): {', '.join(extra)}")


# ---------------------------------------------------------------- forecast


def _bound(value: Any) -> dict[str, Any] | None:
    """AQI of an interval end; None when the model has no interval (e.g. persistence)."""
    if value is None or pd.isna(value):
        return None
    result = classify_pm25(float(value))
    return {"pm25": round(result.pm25, 1), "aqi": result.aqi, "category": result.category}


def _forecast_records(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """Reuse `to_records` so forecast and history round and classify the same way."""
    frame = pd.DataFrame(
        {TARGET: rows["pm25"].to_numpy(float)},
        index=pd.DatetimeIndex(rows["target_date"], name="date"),
    )
    records = to_records(frame)
    for record, (_, row) in zip(records, rows.iterrows()):
        record["lead"] = lead_label(int(row["horizon"]))
        record["pm25"] = record.pop(TARGET)
        record["interval_10_90"] = {"low": _bound(row["q10"]), "high": _bound(row["q90"])}
    return records


def _forecast_origin(ctx: ToolContext, daily: pd.DataFrame) -> pd.Timestamp:
    """Origin is yesterday: today's PM2.5 is the D+0 target and must not be an input."""
    origin = pd.Timestamp(ctx.today - timedelta(days=1))
    if daily.index.max() < origin:
        last = daily.index.max().date().isoformat()
        raise ToolError(STALE_DATA, f"PM2.5 history ends on {last}; yesterday ({origin.date()}) is needed")
    if pd.isna(daily[TARGET].get(origin)):
        raise ToolError(STALE_DATA, f"PM2.5 for yesterday ({origin.date()}) is missing in the history")
    return origin


def _check_weather_covers(weather: pd.DataFrame, dates: Iterable[pd.Timestamp]) -> None:
    missing = [d.date().isoformat() for d in dates if d not in weather.index or weather.loc[d].isna().all()]
    if missing:
        raise ToolError(WEATHER_UNAVAILABLE, f"weather forecast is missing for {', '.join(missing)}")


def get_pm25_forecast(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Model forecast for D+0..D+(days-1), each with a 10-90 % interval and AQI category."""
    _reject_unknown(args, {"days"})
    days = _int_arg(args, "days", MAX_LEADS, 1, MAX_LEADS)
    daily = ctx.require_daily()
    forecaster = ctx.require_forecaster()
    origin = _forecast_origin(ctx, daily)
    weather = ctx.weather(MAX_LEADS)
    targets = [origin + pd.Timedelta(days=h) for h in HORIZONS[:days]]
    _check_weather_covers(weather, targets)
    raw = forecaster.predict(daily.loc[:origin], origins=[origin], weather_forecast=weather)
    rows = raw[raw["horizon"].isin(HORIZONS[:days])].sort_values("horizon")
    if len(rows) != days or rows["pm25"].isna().any():
        raise ToolError(MODEL_UNAVAILABLE, "the model returned no forecast for some requested days")
    trained = getattr(forecaster, "trained_until", None)
    return {
        "ok": True,
        "tool": FORECAST_TOOL,
        "today": ctx.today.isoformat(),
        "based_on_data_until": origin.date().isoformat(),
        "model_trained_until": None if trained is None else pd.Timestamp(trained).date().isoformat(),
        "unit": "µg/m³ (daily mean PM2.5)",
        "interval": "interval_10_90 is the model's 10th to 90th percentile (a nominal 80% range), not a guarantee",
        "source": PM25_SOURCE,
        "forecast": _forecast_records(rows),
    }


# ---------------------------------------------------------------- history


def get_pm25_history(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Observed daily PM2.5, AQI and category for the last `days` days up to `end_date`."""
    _reject_unknown(args, {"days", "end_date"})
    days = _int_arg(args, "days", 7, 1, MAX_HISTORY_DAYS)
    end = _date_arg(args, "end_date")
    daily = ctx.require_daily()
    first, last = daily.index.min().date(), daily.index.max().date()
    if end is not None and end >= ctx.today:
        raise ToolError(OUT_OF_RANGE, f"history covers complete past days only; {end} is not past (today is {ctx.today})")
    if end is not None and not first <= end <= last:
        raise ToolError(OUT_OF_RANGE, f"history is available from {first} to {last}, not for {end}")
    end = end or min(last, ctx.today - timedelta(days=1))
    records = recent_history(daily, days=days, end=end)
    if not records:
        raise ToolError(OUT_OF_RANGE, f"no history rows up to {end}")
    rows = [{"date": r["date"], **{k: r.get(k) for k in HISTORY_FIELDS}} for r in records]
    return {
        "ok": True,
        "tool": HISTORY_TOOL,
        "units": {"pm25_mean": "µg/m³", "pm25_max": "µg/m³ (highest hour)", "temp_mean": "°C", "wind_speed_mean": "km/h"},
        "source": PM25_SOURCE,
        "note": "null means too few valid hourly values that day; do not fill it in.",
        "available_from": first.isoformat(),
        "available_until": last.isoformat(),
        "days": rows,
    }


# ---------------------------------------------------------------- weather


def get_weather_outlook(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Daily weather forecast; calm, cold, shallow-mixing days are when smog builds up."""
    _reject_unknown(args, {"days"})
    days = _int_arg(args, "days", MAX_LEADS, 1, MAX_LEADS)
    frame = ctx.weather(days)
    frame = frame.loc[frame.index >= pd.Timestamp(ctx.today)].head(days)
    if frame.empty:
        raise ToolError(WEATHER_UNAVAILABLE, f"weather forecast has no rows from {ctx.today} on")
    columns = [c for c in WEATHER_UNITS if c in frame.columns]
    records = to_records(frame[columns])
    for record in records:
        offset = (date.fromisoformat(record["date"]) - ctx.today).days
        record["lead"] = f"D+{offset}"
    return {
        "ok": True,
        "tool": WEATHER_TOOL,
        "today": ctx.today.isoformat(),
        "units": {c: WEATHER_UNITS[c] for c in columns},
        "source": WEATHER_SOURCE,
        "days": records,
    }


# ---------------------------------------------------------------- guidance

# Qualitative wording only, no numbers: numbers come from `airq.aqi`.
# Adapted from the US EPA / AirNow AQI messages as we understand them.
# TO VERIFY against https://www.airnow.gov/aqi/aqi-basics/ before the defense.
SENSITIVE_GROUPS = (
    "children and teenagers, older adults, people with asthma or other lung disease, "
    "people with heart disease, pregnant people, and people who work or exercise hard outdoors"
)


@dataclass(frozen=True)
class Advice:
    verdict: str  # ok | caution | reduce | avoid
    text: str


ADVICE: dict[str, dict[str, Advice]] = {
    GOOD: {
        "general": Advice("ok", "Air quality is satisfactory. Outdoor activity is fine."),
        "sensitive": Advice("ok", "Air quality is satisfactory. Outdoor activity is fine."),
    },
    MODERATE: {
        "general": Advice("ok", "Outdoor activity is fine for most people."),
        "sensitive": Advice(
            "caution",
            "Unusually sensitive people should consider shorter or less intense outdoor exertion "
            "and watch for symptoms such as coughing or shortness of breath.",
        ),
    },
    USG: {
        "general": Advice("ok", "Most people can be active outdoors; take breaks if you notice symptoms."),
        "sensitive": Advice(
            "reduce",
            "Reduce prolonged or heavy outdoor exertion; take more breaks and choose lighter activities. "
            "People with asthma should keep their reliever medicine at hand.",
        ),
    },
    UNHEALTHY: {
        "general": Advice("reduce", "Reduce prolonged or heavy outdoor exertion; consider moving workouts indoors."),
        "sensitive": Advice("avoid", "Avoid prolonged or heavy outdoor exertion; move activities indoors or reschedule."),
    },
    VERY_UNHEALTHY: {
        "general": Advice("avoid", "Avoid prolonged or heavy outdoor exertion; move activities indoors."),
        "sensitive": Advice("avoid", "Avoid all physical activity outdoors; stay indoors with windows closed if possible."),
    },
    HAZARDOUS: {
        "general": Advice("avoid", "Avoid all physical activity outdoors; stay indoors with windows closed if possible."),
        "sensitive": Advice("avoid", "Remain indoors and keep activity levels low."),
    },
}


def aqi_thresholds() -> list[dict[str, Any]]:
    """The EPA table straight from `airq.aqi.BANDS`, so the agent can explain a category's range."""
    return [
        {
            "category": b.category,
            "aqi_low": b.i_low,
            "aqi_high": b.i_high,
            "pm25_low": b.c_low,
            "pm25_high": b.c_high,
        }
        for b in BANDS
    ]


def _resolve_category(args: dict[str, Any]) -> dict[str, Any]:
    """Exactly one of pm25, aqi or category: two could disagree, and we would not know which to trust."""
    pm25, aqi = _number_arg(args, "pm25"), _number_arg(args, "aqi")
    category = args.get("category")
    given = [k for k, v in (("pm25", pm25), ("aqi", aqi), ("category", category)) if v is not None]
    if len(given) > 1:
        raise ToolError(INVALID_ARGUMENTS, f"give only one of pm25, aqi, category; got {', '.join(given)}")
    if pm25 is not None:
        result = classify_pm25(pm25)
        return {"pm25": round(result.pm25, 1), "aqi": result.aqi, "category": result.category}
    if aqi is not None:
        return {"aqi": int(aqi) if aqi.is_integer() else aqi, "category": aqi_to_category(aqi)}
    if category is not None:
        match = next((c for c in CATEGORIES if c.lower() == str(category).strip().lower()), None)
        if match is None:
            raise ToolError(INVALID_ARGUMENTS, f"unknown category {category!r}; expected one of {list(CATEGORIES)}")
        return {"category": match}
    return {}


def get_health_guidance(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """General activity guidance for a category, plus the AQI threshold table.

    With no level given it returns the thresholds only, so "what does AQI 150 mean"
    and "what are the categories" are both one call.
    """
    _reject_unknown(args, {"pm25", "aqi", "category", "sensitive"})
    sensitive = _bool_arg(args, "sensitive", False)
    level = _resolve_category(args)
    payload: dict[str, Any] = {
        "ok": True,
        "tool": GUIDANCE_TOOL,
        "disclaimer": DISCLAIMER,
        "sensitive_groups": SENSITIVE_GROUPS,
        "thresholds": aqi_thresholds(),
        "pm25_unit": "µg/m³, 24-hour mean",
    }
    if level:
        group = "sensitive" if sensitive else "general"
        advice = ADVICE[level["category"]][group]
        payload.update(level=level, group=group, verdict=advice.verdict, guidance=advice.text)
    return payload


# ---------------------------------------------------------------- registry and schemas


ToolFn = Callable[[ToolContext, dict[str, Any]], dict[str, Any]]

TOOLS: dict[str, ToolFn] = {
    FORECAST_TOOL: get_pm25_forecast,
    HISTORY_TOOL: get_pm25_history,
    WEATHER_TOOL: get_weather_outlook,
    GUIDANCE_TOOL: get_health_guidance,
}


def _schema(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "additionalProperties": False},
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _schema(
        FORECAST_TOOL,
        "Forecast of daily mean PM2.5 in Almaty for today (D+0) and up to 3 days ahead (D+3), "
        "with a 10-90% range, US AQI and AQI category for each day. Use for any question about "
        "today's or future air quality.",
        {"days": {"type": "integer", "minimum": 1, "maximum": MAX_LEADS, "description": "Days from today, 1-4. Default 4."}},
    ),
    _schema(
        HISTORY_TOOL,
        "Past daily mean PM2.5 in Almaty with AQI and category, for complete past days. "
        "Use for 'how was the air yesterday/last week' and for comparisons.",
        {
            "days": {"type": "integer", "minimum": 1, "maximum": MAX_HISTORY_DAYS, "description": "Number of days. Default 7."},
            "end_date": {"type": "string", "format": "date", "description": "Last day, YYYY-MM-DD. Default: yesterday."},
        },
    ),
    _schema(
        WEATHER_TOOL,
        "Daily weather forecast for Almaty from today: temperature, humidity, precipitation, "
        "pressure, wind and mixing (boundary layer) height. Use to explain why air quality changes.",
        {"days": {"type": "integer", "minimum": 1, "maximum": MAX_LEADS, "description": "Days from today, 1-4. Default 4."}},
    ),
    _schema(
        GUIDANCE_TOOL,
        "General, non-medical outdoor-activity guidance for an air-quality level, and the AQI category "
        "threshold table. Give at most one of pm25, aqi or category; none returns the thresholds only.",
        {
            "pm25": {"type": "number", "minimum": 0, "description": "Daily mean PM2.5 in µg/m³."},
            "aqi": {"type": "number", "minimum": 0, "description": "US AQI value."},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "sensitive": {
                "type": "boolean",
                "description": "True for sensitive groups (children, older adults, asthma, heart or lung disease, pregnancy).",
            },
        },
    ),
]


def _parse_arguments(arguments: str | dict[str, Any] | None) -> dict[str, Any]:
    """OpenAI-style APIs pass arguments as a JSON string, sometimes empty."""
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ToolError(INVALID_ARGUMENTS, f"arguments are not valid JSON: {exc.msg}") from None
    if not isinstance(arguments, dict):
        raise ToolError(INVALID_ARGUMENTS, "arguments must be a JSON object")
    return arguments


def execute_tool(name: str, arguments: str | dict[str, Any] | None, ctx: ToolContext) -> dict[str, Any]:
    """Single entry point for the agent loop. Never raises: every failure becomes an error payload."""
    if name not in TOOLS:
        return error_payload(name, UNKNOWN_TOOL, f"unknown tool {name!r}; available: {sorted(TOOLS)}")
    try:
        return TOOLS[name](ctx, _parse_arguments(arguments))
    except ToolError as exc:
        return error_payload(name, exc.code, exc.message)
    except Exception as exc:  # noqa: BLE001 - the loop must survive any tool bug
        return error_payload(name, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
