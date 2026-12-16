"""Rolling-origin backtest of the quantile forecaster against persistence.

Why rolling origin: a single train/test split scores one model on one season.
Refitting on an expanding window and forecasting forward day by day is how the
model is actually used, and it covers every season in the test span.

Leakage rules:
- Fold k is trained with `fit(end=train_end)`, where `train_end` is the fold's
  first origin. All PM2.5 up to an origin is known at that origin, so training
  targets never go past what a forecaster would have had.
- Before predicting, PM2.5 after the fold's last origin is blanked, and the
  features only look backward from each origin (tested in test_model.py).
- Target-day weather comes from the archive ("perfect prognosis"), not from a
  past forecast. Scores are therefore optimistic by the weather-forecast error.

Why a block bootstrap: errors on consecutive days are correlated (smog episodes
last several days). Resampling single days would make the CIs too narrow.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np
import pandas as pd

from airq.aqi import pm25_to_category
from airq.config import HORIZONS, RESULTS_DIR
from airq.model.baseline import PersistenceForecaster
from airq.model.features import PM_MAX, TARGET, ensure_daily, is_heating_season
from airq.model.quantile import QuantileForecaster

ML = "ml"
BASELINE = "persistence"
HEATING = "heating"
WARM = "warm"
ALL = "all"

DEFAULT_REFIT_EVERY = 30
DEFAULT_MIN_TRAIN_DAYS = 365
# PLAN.md asks for a backtest over at least two years.
DEFAULT_TEST_DAYS = 730
DEFAULT_BLOCK_DAYS = 7
DEFAULT_N_BOOT = 2000


class Forecaster(Protocol):
    def fit(self, daily: pd.DataFrame, end: pd.Timestamp | str | None = None) -> Any: ...

    def predict(
        self, daily: pd.DataFrame, origins: Any = None, weather_forecast: Any = None
    ) -> pd.DataFrame: ...


@dataclass(frozen=True)
class Fold:
    """One refit: train on data up to `train_end`, then forecast from each of `origins`."""

    train_end: pd.Timestamp
    origins: pd.DatetimeIndex


# ---------------------------------------------------------------- splits


def default_test_window(
    dates: pd.DatetimeIndex, test_days: int = DEFAULT_TEST_DAYS, max_horizon: int = max(HORIZONS)
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The last `test_days` origins that still have every horizon's target inside the data."""
    last_origin = dates.max() - pd.Timedelta(days=max_horizon)
    return last_origin - pd.Timedelta(days=test_days - 1), last_origin


def rolling_origin_folds(
    dates: pd.DatetimeIndex,
    test_start: pd.Timestamp | str,
    test_end: pd.Timestamp | str,
    refit_every: int = DEFAULT_REFIT_EVERY,
    min_train_days: int = DEFAULT_MIN_TRAIN_DAYS,
    max_horizon: int = max(HORIZONS),
) -> list[Fold]:
    """Consecutive blocks of daily origins, each with its expanding-window training cutoff.

    Origins whose D+3 target lies past the data are dropped, so every origin is
    scored on all horizons and the per-horizon sample sizes match.
    """
    if refit_every < 1:
        raise ValueError(f"refit_every must be >= 1, got {refit_every}")
    start, end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    end = min(end, dates.max() - pd.Timedelta(days=max_horizon))
    if (start - dates.min()).days < min_train_days:
        raise ValueError(
            f"test_start {start.date()} leaves less than {min_train_days} training days"
        )
    origins = pd.date_range(start, end, freq="D", name="origin")
    if origins.empty:
        raise ValueError("no origins in the test window")
    chunks = [origins[i : i + refit_every] for i in range(0, len(origins), refit_every)]
    return [Fold(train_end=chunk[0], origins=chunk) for chunk in chunks]


def mask_pm_after(daily: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Blank PM2.5 the forecaster could not have had, keeping weather for target days."""
    masked = daily.copy()
    later = masked.index > cutoff
    for col in (TARGET, PM_MAX):
        if col in masked.columns:
            masked.loc[later, col] = np.nan
    return masked


# ---------------------------------------------------------------- backtest


def _run_fold(
    daily: pd.DataFrame, fold: Fold, name: str, factory: Callable[[], Forecaster]
) -> pd.DataFrame:
    model = factory().fit(daily, end=fold.train_end)
    visible = mask_pm_after(daily, fold.origins.max())
    out = model.predict(visible, origins=fold.origins)
    return out.assign(model=name, train_end=fold.train_end)


def backtest(
    daily: pd.DataFrame,
    folds: list[Fold],
    ml_factory: Callable[[], Forecaster],
    baseline_factory: Callable[[], Forecaster] = PersistenceForecaster,
) -> pd.DataFrame:
    """Long table: one row per (model, origin, horizon), with the observed `actual`."""
    data = ensure_daily(daily)
    parts = [
        _run_fold(data, fold, name, factory)
        for fold in folds
        for name, factory in ((ML, ml_factory), (BASELINE, baseline_factory))
    ]
    out = pd.concat(parts, ignore_index=True)
    out["actual"] = data[TARGET].reindex(out["target_date"]).to_numpy()
    return out


def season_of(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Season of the *target* day: that is the air the user will breathe."""
    return np.where(is_heating_season(pd.DatetimeIndex(dates)), HEATING, WARM)


def pair_forecasts(long: pd.DataFrame) -> pd.DataFrame:
    """ML and persistence side by side. Only rows scored by both models are kept, so the comparison is paired."""
    keys = ["origin", "horizon", "lead", "target_date", "actual"]
    ml = long.loc[long["model"] == ML, keys + ["pm25", "q10", "q90"]]
    base = long.loc[long["model"] == BASELINE, ["origin", "horizon", "pm25"]]
    paired = ml.rename(columns={"pm25": "ml"}).merge(
        base.rename(columns={"pm25": "base"}), on=["origin", "horizon"], how="inner"
    )
    paired = paired.dropna(subset=["actual", "ml", "base"])
    paired["season"] = season_of(paired["target_date"])
    return paired.sort_values(["horizon", "origin"]).reset_index(drop=True)


# ---------------------------------------------------------------- metrics


def categories(values: np.ndarray) -> np.ndarray:
    """US EPA category per value, from the same module the agent and the app use."""
    return np.array([pm25_to_category(float(v)) for v in np.clip(values, 0.0, None)])


def skill(model_error: float, baseline_error: float) -> float:
    """1 - model/baseline: > 0 beats persistence, 1 is perfect. NaN if the baseline is already perfect."""
    if baseline_error == 0 or math.isnan(baseline_error):
        return math.nan
    return 1.0 - model_error / baseline_error


def score(paired: pd.DataFrame) -> dict[str, float]:
    """Point metrics for one group of paired rows."""
    actual = paired["actual"].to_numpy(float)
    ml, base = paired["ml"].to_numpy(float), paired["base"].to_numpy(float)
    q10, q90 = paired["q10"].to_numpy(float), paired["q90"].to_numpy(float)
    mae_ml, mae_base = np.mean(np.abs(ml - actual)), np.mean(np.abs(base - actual))
    rmse_ml = math.sqrt(np.mean((ml - actual) ** 2))
    rmse_base = math.sqrt(np.mean((base - actual) ** 2))
    true_cat = categories(actual)
    return {
        "n": int(len(actual)),
        "mae_ml": float(mae_ml),
        "mae_base": float(mae_base),
        "rmse_ml": rmse_ml,
        "rmse_base": rmse_base,
        "skill_mae": skill(mae_ml, mae_base),
        "skill_rmse": skill(rmse_ml, rmse_base),
        "aqi_acc_ml": float(np.mean(categories(ml) == true_cat)),
        "aqi_acc_base": float(np.mean(categories(base) == true_cat)),
        "coverage_10_90": float(np.mean((q10 <= actual) & (actual <= q90))),
        "width_10_90": float(np.mean(q90 - q10)),
    }


def _with_all_seasons(paired: pd.DataFrame) -> pd.DataFrame:
    """Each row once with season "all", and once more under its own season."""
    return pd.concat([paired.assign(season=ALL), paired], ignore_index=True)


def _grouped(paired: pd.DataFrame, fn: Callable[[pd.DataFrame], dict[str, float]]) -> pd.DataFrame:
    rows = []
    for (season, horizon, lead), group in _with_all_seasons(paired).groupby(
        ["season", "horizon", "lead"], sort=True
    ):
        rows.append({"season": season, "horizon": horizon, "lead": lead, **fn(group)})
    return pd.DataFrame(rows)


def metrics_table(paired: pd.DataFrame) -> pd.DataFrame:
    """Metrics per season (all / heating / warm) and horizon."""
    return _grouped(paired, score)


# ---------------------------------------------------------------- bootstrap


def block_bootstrap_indices(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block resamples of row positions, shape (n_boot, n)."""
    if n < 1:
        raise ValueError("cannot bootstrap an empty sample")
    block = max(1, min(block, n))
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)
    return idx[:, :n]


def bootstrap_gain(
    abs_err_ml: np.ndarray,
    abs_err_base: np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    block: int = DEFAULT_BLOCK_DAYS,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Paired CI for the MAE gain (baseline - ML, > 0 is better) and for the MAE skill score.

    Both models are resampled on the same days, so day-to-day difficulty cancels out.
    `p_no_gain` is the share of resamples where ML is not better: a rough one-sided check.
    """
    ml, base = np.asarray(abs_err_ml, float), np.asarray(abs_err_base, float)
    if ml.shape != base.shape:
        raise ValueError("paired errors must have the same shape")
    idx = block_bootstrap_indices(len(ml), block, n_boot, np.random.default_rng(seed))
    mae_ml, mae_base = ml[idx].mean(axis=1), base[idx].mean(axis=1)
    gains = mae_base - mae_ml
    with np.errstate(divide="ignore", invalid="ignore"):
        skills = np.where(mae_base > 0, 1.0 - mae_ml / mae_base, np.nan)
    tail = (1.0 - level) / 2 * 100
    gain_lo, gain_hi = np.percentile(gains, [tail, 100 - tail])
    skill_lo, skill_hi = (math.nan, math.nan)
    if np.isfinite(skills).any():
        skill_lo, skill_hi = np.nanpercentile(skills, [tail, 100 - tail])
    return {
        "mae_gain": float(base.mean() - ml.mean()),
        "mae_gain_lo": float(gain_lo),
        "mae_gain_hi": float(gain_hi),
        "skill_mae": skill(float(ml.mean()), float(base.mean())),
        "skill_mae_lo": float(skill_lo),
        "skill_mae_hi": float(skill_hi),
        "p_no_gain": float(np.mean(gains <= 0)),
    }


def bootstrap_table(
    paired: pd.DataFrame,
    n_boot: int = DEFAULT_N_BOOT,
    block: int = DEFAULT_BLOCK_DAYS,
    level: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap CIs per season and horizon. Rows are already in origin order within a horizon, so blocks follow time."""

    def one(group: pd.DataFrame) -> dict[str, float]:
        group = group.sort_values("origin")
        ml_err = np.abs(group["ml"] - group["actual"]).to_numpy()
        base_err = np.abs(group["base"] - group["actual"]).to_numpy()
        return {"n": len(group), **bootstrap_gain(ml_err, base_err, n_boot, block, level, seed)}

    table = _grouped(paired, one)
    table["level"] = level
    return table


# ---------------------------------------------------------------- orchestration and export


@dataclass
class EvaluationResult:
    """Everything one backtest produced, ready to export."""

    forecasts: pd.DataFrame
    metrics: pd.DataFrame
    bootstrap: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"forecasts": self.forecasts, "metrics": self.metrics, "bootstrap": self.bootstrap}


def evaluate(
    daily: pd.DataFrame,
    test_start: pd.Timestamp | str | None = None,
    test_end: pd.Timestamp | str | None = None,
    refit_every: int = DEFAULT_REFIT_EVERY,
    min_train_days: int = DEFAULT_MIN_TRAIN_DAYS,
    params: Mapping[str, Any] | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    block: int = DEFAULT_BLOCK_DAYS,
    seed: int = 0,
) -> EvaluationResult:
    """Full backtest: folds, forecasts from both models, metrics and bootstrap CIs.

    With no window given, the test span is the last two years of origins.
    """
    data = ensure_daily(daily)
    default_start, default_end = default_test_window(data.index)
    start = pd.Timestamp(test_start) if test_start is not None else default_start
    end = pd.Timestamp(test_end) if test_end is not None else default_end
    folds = rolling_origin_folds(data.index, start, end, refit_every, min_train_days)

    def ml_factory() -> QuantileForecaster:
        return QuantileForecaster(params=dict(params)) if params else QuantileForecaster()

    long = backtest(data, folds, ml_factory)
    paired = pair_forecasts(long)
    origins = folds[0].origins.min(), folds[-1].origins.max()
    meta = {
        "test_start": origins[0].date().isoformat(),
        "test_end": origins[1].date().isoformat(),
        "test_days": int((origins[1] - origins[0]).days + 1),
        "data_start": data.index.min().date().isoformat(),
        "data_end": data.index.max().date().isoformat(),
        "n_folds": len(folds),
        "refit_every": refit_every,
        "min_train_days": min_train_days,
        "n_paired_rows": int(len(paired)),
        "bootstrap": {"n_boot": n_boot, "block_days": block, "level": 0.95, "seed": seed},
        "weather": "archive (perfect prognosis): optimistic by the weather-forecast error",
        "seasons": "heating = target day in 15 Oct-15 Apr (TO VERIFY), warm = otherwise",
    }
    return EvaluationResult(
        forecasts=long,
        metrics=metrics_table(paired),
        bootstrap=bootstrap_table(paired, n_boot, block, seed=seed),
        meta=meta,
    )


def export_results(
    result: EvaluationResult, out_dir: Path | str | None = None, prefix: str = "forecast"
) -> list[Path]:
    """CSV per table plus a JSON summary, so results can be diffed and quoted by the agent/README."""
    target = Path(out_dir) if out_dir is not None else RESULTS_DIR
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in result.tables().items():
        path = target / f"{prefix}_{name}.csv"
        table.to_csv(path, index=False, float_format="%.4f", date_format="%Y-%m-%d")
        written.append(path)
    summary = {
        "meta": result.meta,
        "metrics": _records(result.metrics),
        "bootstrap": _records(result.bootstrap),
    }
    path = target / f"{prefix}_summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    written.append(path)
    return written


def _records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """pandas writes NaN as null and numpy scalars as plain numbers, which strict JSON needs."""
    return json.loads(table.to_json(orient="records", double_precision=4, date_format="iso"))
