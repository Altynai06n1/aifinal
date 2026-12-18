"""Hourly Open-Meteo data -> one row per Almaty calendar day.

Why daily: the product forecasts daily mean PM2.5 (D+0..D+3) and the agent talks
about days. Why explicit gaps: lag features shift by row, so a missing day must
be a NaN row, never a silently skipped one, or "yesterday" would point at the
wrong date. We never fill gaps from neighbouring days: that could carry the
target day's PM2.5 into its own features.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path 
from typing import Any

import numpy as np
import pandas as pd

from airq.aqi import classify_pm25
from airq.config import PROCESSED_DIR
from airq.data.openmeteo import (
    Session,
    fetch_air_quality,
    fetch_weather_archive,
    fetch_weather_forecast,
)

# A day needs this many valid hours of a variable, else that variable is NaN for
# the day: a mean of a few night hours would misrepresent a whole day.
MIN_HOURS = 18

# hourly variable -> [(daily column, aggregation)]
AGGREGATIONS: dict[str, list[tuple[str, str]]] = {
    "pm2_5": [("pm25_mean", "mean"), ("pm25_max", "max")],
    "temperature_2m": [("temp_mean", "mean"), ("temp_min", "min"), ("temp_max", "max")],
    "relative_humidity_2m": [("rh_mean", "mean")],
    "precipitation": [("precip_sum", "sum")],
    "surface_pressure": [("pressure_mean", "mean")],
    "wind_speed_10m": [("wind_speed_mean", "mean")],
    "boundary_layer_height": [("blh_mean", "mean")],
}
WIND_COLUMNS = ("wind_u_mean", "wind_v_mean", "wind_dir_mean")

DAILY_CSV = "daily.csv"


def _check_hourly(hourly: pd.DataFrame) -> None:
    if "time" not in hourly.columns:
        raise ValueError("hourly frame needs a 'time' column")
    if not pd.api.types.is_datetime64_any_dtype(hourly["time"]):
        raise ValueError("'time' must be datetime (local Almaty wall-clock time)")


def _aggregate_variable(by_day: Any, var: str, min_hours: int) -> pd.DataFrame:
    """Aggregate one variable and blank out days with too little coverage."""
    grouped = by_day[var]
    out = pd.DataFrame({name: grouped.agg(how) for name, how in AGGREGATIONS[var]})
    enough = grouped.count() >= min_hours
    out.loc[~enough, :] = np.nan
    if var == "pm2_5":
        out["pm25_hours"] = grouped.count().astype(int)
    return out


def _aggregate_wind(hourly: pd.DataFrame, days: pd.Series, min_hours: int) -> pd.DataFrame:
    """Average wind as vectors: the plain mean of 350° and 10° is 180°, which is wrong.

    u/v use the meteorological "blowing from" convention; the mean direction comes
    from unit vectors so a few strong gusts do not dominate it.
    """
    rad = np.deg2rad(hourly["wind_direction_10m"])
    speed = hourly.get("wind_speed_10m", pd.Series(np.nan, index=hourly.index))
    parts = pd.DataFrame(
        {
            "wind_u_mean": -speed * np.sin(rad),
            "wind_v_mean": -speed * np.cos(rad),
            "_su": np.sin(rad),
            "_cu": np.cos(rad),
        }
    ).groupby(days)
    means = parts.mean()
    direction = np.rad2deg(np.arctan2(means["_su"], means["_cu"])) % 360.0
    out = means[["wind_u_mean", "wind_v_mean"]].copy()
    out["wind_dir_mean"] = direction.round(6) % 360.0
    out.loc[parts["_su"].count() < min_hours, "wind_dir_mean"] = np.nan
    out.loc[parts["wind_u_mean"].count() < min_hours, ["wind_u_mean", "wind_v_mean"]] = np.nan
    return out


def hourly_to_daily(hourly: pd.DataFrame, min_hours: int = MIN_HOURS) -> pd.DataFrame:
    """Daily table indexed by local date ("date"), one row for every day in the span.

    Known variables are aggregated; unknown columns are ignored. Precipitation is
    the sum over the valid hours of a day that passes the coverage rule.
    """
    _check_hourly(hourly)
    if hourly.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    days = hourly["time"].dt.normalize().rename("date")
    by_day = hourly.groupby(days)
    parts = [_aggregate_variable(by_day, v, min_hours) for v in AGGREGATIONS if v in hourly]
    if "wind_direction_10m" in hourly:
        parts.append(_aggregate_wind(hourly, days, min_hours))
    daily = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=by_day.size().index)
    full = pd.date_range(days.min(), days.max(), freq="D", name="date")
    daily = daily.reindex(full)
    if "pm25_hours" in daily:
        daily["pm25_hours"] = daily["pm25_hours"].fillna(0).astype(int)
    return daily


def build_daily_dataset(
    start: date | str, end: date | str, session: Session | None = None
) -> pd.DataFrame:
    """Join daily PM2.5 and archived weather for [start, end], with a row for every date."""
    air = hourly_to_daily(fetch_air_quality(start, end, session))
    weather = hourly_to_daily(fetch_weather_archive(start, end, session))
    full = pd.date_range(pd.Timestamp(str(start)), pd.Timestamp(str(end)), freq="D", name="date")
    daily = air.join(weather, how="outer").reindex(full)
    if "pm25_hours" in daily:
        daily["pm25_hours"] = daily["pm25_hours"].fillna(0).astype(int)
    return daily


def daily_weather_forecast(days: int = 4, session: Session | None = None) -> pd.DataFrame:
    """Daily weather for D+0..D+(days-1): exogenous inputs for the forecast model."""
    return hourly_to_daily(fetch_weather_forecast(days, session))


def _default_path(path: Path | str | None) -> Path:
    return Path(path) if path is not None else PROCESSED_DIR / DAILY_CSV


def save_daily(daily: pd.DataFrame, path: Path | str | None = None) -> Path:
    """CSV so the dataset is easy to inspect and diff; dates written as ISO strings."""
    target = _default_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(target, index_label="date", date_format="%Y-%m-%d")
    return target


def load_daily(path: Path | str | None = None) -> pd.DataFrame:
    """Inverse of `save_daily`: DatetimeIndex named "date" with daily frequency."""
    daily = pd.read_csv(_default_path(path), index_col="date", parse_dates=["date"])
    daily.index = pd.DatetimeIndex(daily.index, freq="D", name="date")
    return daily


def _clean(value: Any) -> Any:
    """JSON-friendly numbers for tools: NaN -> None, floats to one decimal."""
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else round(float(value), 1)
    if isinstance(value, np.integer):
        return int(value)
    return value
 

def to_records(daily: pd.DataFrame) -> list[dict[str, Any]]:
    """Plain dicts for agent tools; adds AQI and category where PM2.5 is known.
 
    Built column-wise because `iterrows` upcasts a mixed row to float (24 -> 24.0).
    """
    columns = {col: daily[col].tolist() for col in daily.columns}
    records: list[dict[str, Any]] = []
    for i, day in enumerate(daily.index):
        record: dict[str, Any] = {"date": pd.Timestamp(day).date().isoformat()}
        record.update({col: _clean(values[i]) for col, values in columns.items()})
        if record.get("pm25_mean") is not None:
            result = classify_pm25(float(columns["pm25_mean"][i]))
            record["aqi"], record["category"] = result.aqi, result.category
        records.append(record)
    return records


def recent_history(
    daily: pd.DataFrame, days: int = 7, end: date | str | None = None
) -> list[dict[str, Any]]:
    """The last `days` days up to `end` (inclusive, default: last row), for the history tool."""
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")
    window = daily if end is None else daily.loc[: pd.Timestamp(str(end))]
    return to_records(window.tail(days))


def weather_outlook(days: int = 4, session: Session | None = None) -> list[dict[str, Any]]:
    """Daily weather records for D+0..D+(days-1), for the weather tool."""
    return to_records(daily_weather_forecast(days, session))
