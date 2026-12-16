"""Features for the direct multi-horizon PM2.5 forecast.

Row convention: one row per *origin* date t, the last complete day with
observations. Horizon h targets the daily mean PM2.5 on t+h; with origin =
yesterday, h=1 is today (D+0) and h=4 is D+3 (see `config.HORIZONS`).

Leakage rule: PM2.5 enters only through backward-looking operations on the
origin row (shift by k >= 0, trailing rolling windows). Nothing from t+1 on,
least of all the target day, can reach a feature. Weather for the target day is
allowed: at prediction time it comes from the Open-Meteo forecast. In training
we use the archive (reanalysis), the "perfect prognosis" assumption, which makes
backtests optimistic by the size of the weather-forecast error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "pm25_mean"
PM_MAX = "pm25_max"

# Daily weather columns produced by `airq.data.dataset.hourly_to_daily`.
WEATHER_COLUMNS: tuple[str, ...] = (
    "temp_mean",
    "temp_min",
    "temp_max",
    "rh_mean",
    "precip_sum",
    "pressure_mean",
    "wind_speed_mean",
    "wind_u_mean",
    "wind_v_mean",
    "blh_mean",
)
# Observed on the origin day: ventilation state the city is starting from.
ORIGIN_WEATHER_COLUMNS: tuple[str, ...] = ("temp_mean", "rh_mean", "wind_speed_mean", "blh_mean")

# Almaty central heating season, as (month, day), inclusive on both ends.
# TO VERIFY: we believe the city heating season runs roughly 15 Oct - 15 Apr,
# but the exact dates are set yearly by the akimat. The doy_sin/doy_cos features
# carry the smooth seasonal signal anyway; this flag only marks the step change.
HEATING_START = (10, 15)
HEATING_END = (4, 15)


def ensure_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day, sorted, with every expected column present.

    Lags shift by row, so a missing date must become an explicit NaN row, or
    "yesterday" would silently point at an older day.
    """
    if not isinstance(daily.index, pd.DatetimeIndex):
        raise ValueError("daily frame needs a DatetimeIndex of local dates")
    if daily.index.has_duplicates:
        raise ValueError("daily frame has duplicate dates")
    if not (daily.index == daily.index.normalize()).all():
        raise ValueError("daily index must hold dates at midnight, not timestamps")
    if TARGET not in daily.columns:
        raise ValueError(f"daily frame needs a '{TARGET}' column")
    out = daily.sort_index()
    if out.empty:
        return out
    full = pd.date_range(out.index.min(), out.index.max(), freq="D", name="date")
    out = out.reindex(full)
    for col in (PM_MAX, *WEATHER_COLUMNS):
        if col not in out.columns:
            out[col] = np.nan
    return out


def is_heating_season(dates: pd.DatetimeIndex) -> np.ndarray:
    """Coal and gas heating is the main winter PM2.5 source in Almaty."""
    month_day = dates.month * 100 + dates.day
    start = HEATING_START[0] * 100 + HEATING_START[1]
    end = HEATING_END[0] * 100 + HEATING_END[1]
    return np.asarray((month_day >= start) | (month_day <= end))


def _pm_history(data: pd.DataFrame) -> pd.DataFrame:
    """Persistence plus short- and long-memory context, all ending at the origin."""
    pm = data[TARGET]
    out = pd.DataFrame(
        {
            "pm_lag0": pm,
            "pm_lag1": pm.shift(1),
            "pm_lag2": pm.shift(2),
            "pm_lag6": pm.shift(6),
            "pm_max_lag0": data[PM_MAX],
            "pm_roll3": pm.rolling(3, min_periods=2).mean(),
            "pm_roll7": pm.rolling(7, min_periods=4).mean(),
            "pm_std7": pm.rolling(7, min_periods=4).std(),
            "pm_roll30": pm.rolling(30, min_periods=15).mean(),
        },
        index=data.index,
    )
    out["pm_diff1"] = out["pm_lag0"] - out["pm_lag1"]
    out["pm_anom30"] = out["pm_lag0"] - out["pm_roll30"]
    return out


def _origin_weather(data: pd.DataFrame) -> pd.DataFrame:
    return data[list(ORIGIN_WEATHER_COLUMNS)].add_prefix("obs_")


def _target_weather(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Weather on the target day: inversions follow cold, calm, shallow-mixing, high-pressure days.

    The changes against the origin day pick up frontal passages, which clean the basin.
    The precipitation total from origin+1 up to the target day measures wash-out.
    """
    out = data[list(WEATHER_COLUMNS)].shift(-horizon).add_prefix("tgt_")
    out["tgt_temp_range"] = out["tgt_temp_max"] - out["tgt_temp_min"]
    out["tgt_temp_change"] = out["tgt_temp_mean"] - data["temp_mean"]
    out["tgt_pressure_change"] = out["tgt_pressure_mean"] - data["pressure_mean"]
    precip = [data["precip_sum"].shift(-k) for k in range(1, horizon + 1)]
    out["precip_to_target"] = pd.concat(precip, axis=1).sum(axis=1, min_count=horizon)
    return out


def _calendar(index: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    """Calendar of the target day: known in advance, so always leakage-free."""
    target = index + pd.Timedelta(days=horizon)
    angle = 2 * np.pi * (target.dayofyear.to_numpy() - 1) / 365.25
    dow = target.dayofweek.to_numpy()
    return pd.DataFrame(
        {
            "doy_sin": np.sin(angle),
            "doy_cos": np.cos(angle),
            "dow": dow,
            "is_weekend": (dow >= 5).astype(int),
            "heating_season": is_heating_season(target).astype(int),
        },
        index=index,
    )


def make_features(daily: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Feature matrix indexed by origin date for one horizon (h >= 1)."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    data = ensure_daily(daily)
    parts = [
        _pm_history(data),
        _origin_weather(data),
        _target_weather(data, horizon),
        _calendar(data.index, horizon),
    ]
    return pd.concat(parts, axis=1).astype(float)


def make_target(daily: pd.DataFrame, horizon: int) -> pd.Series:
    """Daily mean PM2.5 on origin + h, aligned to the origin row."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    return ensure_daily(daily)[TARGET].shift(-horizon).rename("target")


def training_table(daily: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Rows with a known target. Missing features stay NaN: the boosting model handles them."""
    features = make_features(daily, horizon)
    target = make_target(daily, horizon)
    known = target.notna()
    return features.loc[known], target.loc[known]
