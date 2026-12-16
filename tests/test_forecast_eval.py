"""Offline tests for the rolling-origin backtest, metrics, bootstrap and export.

Synthetic data and small models keep this fast. No number here is an evaluation result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airq.config import HORIZONS
from airq.evaluation.forecast_eval import (
    ALL,
    BASELINE,
    HEATING,
    ML,
    WARM,
    EvaluationResult,
    backtest,
    block_bootstrap_indices,
    bootstrap_gain,
    bootstrap_table,
    default_test_window,
    evaluate,
    export_results,
    mask_pm_after,
    metrics_table,
    pair_forecasts,
    rolling_origin_folds,
    score,
    skill,
)
from airq.model import QuantileForecaster
from test_model import FAST_PARAMS, synthetic_daily

TEST_START = pd.Timestamp("2023-09-01")
TEST_END = pd.Timestamp("2023-11-29")
REFIT = 30


def ml_factory() -> QuantileForecaster:
    return QuantileForecaster(params=dict(FAST_PARAMS))


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    return synthetic_daily()


@pytest.fixture(scope="module")
def folds(daily: pd.DataFrame) -> list:
    return rolling_origin_folds(daily.index, TEST_START, TEST_END, refit_every=REFIT)


@pytest.fixture(scope="module")
def long(daily: pd.DataFrame, folds: list) -> pd.DataFrame:
    return backtest(daily, folds, ml_factory)


@pytest.fixture(scope="module")
def paired(long: pd.DataFrame) -> pd.DataFrame:
    return pair_forecasts(long)


def paired_frame(actual, ml, base, q10=None, q90=None, horizon=1, start="2023-01-01") -> pd.DataFrame:
    """Hand-made paired rows with known metric values."""
    n = len(actual)
    origins = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame(
        {
            "origin": origins,
            "horizon": horizon,
            "lead": f"D+{horizon - 1}",
            "target_date": origins + pd.Timedelta(days=horizon),
            "actual": np.asarray(actual, float),
            "ml": np.asarray(ml, float),
            "base": np.asarray(base, float),
            "q10": np.asarray(q10 if q10 is not None else ml, float),
            "q90": np.asarray(q90 if q90 is not None else ml, float),
            "season": HEATING,
        }
    )


# ---------------------------------------------------------------- splits


def test_folds_train_before_their_origins(folds: list) -> None:
    for fold in folds:
        assert fold.train_end == fold.origins.min()
        assert (fold.origins >= fold.train_end).all()
    assert len(folds) == 3 and all(len(f.origins) == REFIT for f in folds)


def test_folds_cover_window_without_overlap(folds: list) -> None:
    origins = pd.DatetimeIndex(np.concatenate([f.origins for f in folds]))
    assert origins.is_unique and origins.is_monotonic_increasing
    assert origins.min() == TEST_START and origins.max() == TEST_END
    assert (origins[1:] - origins[:-1] == pd.Timedelta(days=1)).all()


def test_folds_drop_origins_without_all_targets(daily: pd.DataFrame) -> None:
    folds = rolling_origin_folds(daily.index, "2023-12-01", daily.index.max(), refit_every=10)
    last = folds[-1].origins.max()
    assert last == daily.index.max() - pd.Timedelta(days=max(HORIZONS))


def test_folds_need_enough_training(daily: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="training days"):
        rolling_origin_folds(daily.index, daily.index.min() + pd.Timedelta(days=100), TEST_END)
    with pytest.raises(ValueError, match="refit_every"):
        rolling_origin_folds(daily.index, TEST_START, TEST_END, refit_every=0)


def test_default_window_is_two_years_of_origins(daily: pd.DataFrame) -> None:
    start, end = default_test_window(daily.index)
    assert (end - start).days + 1 == 730
    assert end + pd.Timedelta(days=max(HORIZONS)) == daily.index.max()


def test_mask_pm_after_keeps_weather(daily: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2023-06-01")
    masked = mask_pm_after(daily, cutoff)
    assert masked.loc[masked.index > cutoff, ["pm25_mean", "pm25_max"]].isna().all().all()
    pd.testing.assert_series_equal(masked["temp_mean"], daily["temp_mean"])
    pd.testing.assert_frame_equal(masked.loc[:cutoff], daily.loc[:cutoff])


# ---------------------------------------------------------------- backtest


def test_backtest_ignores_pm25_after_each_origin(daily: pd.DataFrame, long: pd.DataFrame) -> None:
    # Poison PM2.5 from mid-window on. Every forecast issued up to that date must not
    # change: neither the training cutoff nor the features may see later PM2.5.
    cutoff = pd.Timestamp("2023-10-15")
    poisoned = daily.copy()
    poisoned.loc[poisoned.index > cutoff, ["pm25_mean", "pm25_max"]] = 9999.0
    folds = rolling_origin_folds(daily.index, TEST_START, TEST_END, refit_every=REFIT)
    again = backtest(poisoned, folds, ml_factory)
    cols = ["model", "origin", "horizon", "pm25", "q10", "q50", "q90", "train_end"]
    before = long.loc[long["origin"] <= cutoff, cols].reset_index(drop=True)
    after = again.loc[again["origin"] <= cutoff, cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_backtest_rows_and_actuals(daily: pd.DataFrame, long: pd.DataFrame) -> None:
    n_origins = (TEST_END - TEST_START).days + 1
    assert set(long["model"]) == {ML, BASELINE}
    assert len(long) == 2 * n_origins * len(HORIZONS)
    assert (long["train_end"] <= long["origin"]).all()
    expected = daily["pm25_mean"].reindex(long["target_date"]).to_numpy()
    np.testing.assert_array_equal(long["actual"].to_numpy(), expected)


def test_pairing_and_seasons(paired: pd.DataFrame) -> None:
    n_origins = (TEST_END - TEST_START).days + 1
    assert len(paired) == n_origins * len(HORIZONS)
    oct14 = paired["target_date"] == pd.Timestamp("2023-10-14")
    oct15 = paired["target_date"] == pd.Timestamp("2023-10-15")
    assert set(paired.loc[oct14, "season"]) == {WARM}
    assert set(paired.loc[oct15, "season"]) == {HEATING}


def test_pairing_drops_rows_missing_in_either_model(long: pd.DataFrame) -> None:
    broken = long.copy()
    first = broken.index[(broken["model"] == BASELINE)][0]
    broken.loc[first, "pm25"] = np.nan
    assert len(pair_forecasts(broken)) == len(pair_forecasts(long)) - 1


# ---------------------------------------------------------------- metrics


def test_score_known_values() -> None:
    frame = paired_frame(
        actual=[10, 20, 40, 60],
        ml=[12, 18, 40, 50],
        base=[20, 10, 20, 60],
        q10=[5, 19, 41, 40],
        q90=[15, 25, 50, 70],
    )
    s = score(frame)
    assert s["n"] == 4
    assert s["mae_ml"] == pytest.approx((2 + 2 + 0 + 10) / 4)
    assert s["mae_base"] == pytest.approx((10 + 10 + 20 + 0) / 4)
    assert s["rmse_ml"] == pytest.approx(np.sqrt((4 + 4 + 0 + 100) / 4))
    assert s["rmse_base"] == pytest.approx(np.sqrt((100 + 100 + 400 + 0) / 4))
    assert s["skill_mae"] == pytest.approx(1 - 3.5 / 10)
    # Categories: actual Moderate, Moderate, USG, Unhealthy.
    # ML: Moderate, Moderate, USG, USG -> 3/4. Base: Moderate, Moderate(10), Moderate, Unhealthy -> 3/4.
    assert s["aqi_acc_ml"] == pytest.approx(0.75)
    assert s["aqi_acc_base"] == pytest.approx(0.75)
    # Inside [q10, q90]: 10 in [5,15] yes, 20 in [19,25] yes, 40 in [41,50] no, 60 in [40,70] yes.
    assert s["coverage_10_90"] == pytest.approx(0.75)
    assert s["width_10_90"] == pytest.approx((10 + 6 + 9 + 30) / 4)


def test_skill_edge_cases() -> None:
    assert skill(5.0, 10.0) == pytest.approx(0.5)
    assert skill(10.0, 10.0) == 0.0
    assert skill(15.0, 10.0) == pytest.approx(-0.5)
    assert np.isnan(skill(1.0, 0.0))


def test_metrics_table_seasons_add_up(paired: pd.DataFrame) -> None:
    table = metrics_table(paired)
    assert set(table["season"]) == {ALL, HEATING, WARM}
    assert sorted(table["horizon"].unique().tolist()) == list(HORIZONS)
    for h in HORIZONS:
        rows = table[table["horizon"] == h].set_index("season")["n"]
        assert rows[ALL] == rows[HEATING] + rows[WARM]
    finite = table[["mae_ml", "mae_base", "coverage_10_90", "aqi_acc_ml"]]
    assert np.isfinite(finite.to_numpy()).all()
    assert table["coverage_10_90"].between(0, 1).all()


# ---------------------------------------------------------------- bootstrap


def test_block_indices_shape_and_contiguity() -> None:
    idx = block_bootstrap_indices(n=20, block=5, n_boot=50, rng=np.random.default_rng(1))
    assert idx.shape == (50, 20)
    assert idx.min() >= 0 and idx.max() < 20
    # Each block of 5 is a run of consecutive positions.
    blocks = idx.reshape(50, 4, 5)
    assert (np.diff(blocks, axis=2) == 1).all()
    with pytest.raises(ValueError):
        block_bootstrap_indices(0, 5, 10, np.random.default_rng(0))


def test_bootstrap_constant_gain_has_degenerate_ci() -> None:
    base = np.linspace(5, 15, 40)
    result = bootstrap_gain(base - 2.0, base, n_boot=200, block=5)
    assert result["mae_gain"] == pytest.approx(2.0)
    assert result["mae_gain_lo"] == pytest.approx(2.0)
    assert result["mae_gain_hi"] == pytest.approx(2.0)
    assert result["p_no_gain"] == 0.0


def test_bootstrap_identical_models_has_zero_gain() -> None:
    errors = np.abs(np.random.default_rng(3).normal(0, 5, 60))
    result = bootstrap_gain(errors, errors, n_boot=200)
    assert result["mae_gain"] == 0.0
    assert result["mae_gain_lo"] == result["mae_gain_hi"] == 0.0
    assert result["skill_mae"] == 0.0
    assert result["p_no_gain"] == 1.0


def test_bootstrap_ci_brackets_estimate_and_is_reproducible() -> None:
    rng = np.random.default_rng(7)
    base = np.abs(rng.normal(0, 10, 120))
    ml = np.abs(base - rng.normal(1.0, 3.0, 120))
    a = bootstrap_gain(ml, base, n_boot=500, seed=11)
    b = bootstrap_gain(ml, base, n_boot=500, seed=11)
    assert a == b
    assert a["mae_gain_lo"] <= a["mae_gain"] <= a["mae_gain_hi"]
    assert a["skill_mae_lo"] <= a["skill_mae"] <= a["skill_mae_hi"]
    assert a["mae_gain_lo"] < a["mae_gain_hi"]


def test_bootstrap_rejects_unpaired_input() -> None:
    with pytest.raises(ValueError, match="same shape"):
        bootstrap_gain(np.ones(3), np.ones(4))


def test_bootstrap_table_columns(paired: pd.DataFrame) -> None:
    table = bootstrap_table(paired, n_boot=100)
    assert set(table["season"]) == {ALL, HEATING, WARM}
    for col in ("mae_gain", "mae_gain_lo", "mae_gain_hi", "skill_mae_lo", "skill_mae_hi", "p_no_gain"):
        assert col in table.columns
    assert (table["mae_gain_lo"] <= table["mae_gain_hi"]).all()
    assert (table["level"] == 0.95).all()


# ---------------------------------------------------------------- orchestration and export


@pytest.fixture(scope="module")
def result(daily: pd.DataFrame) -> EvaluationResult:
    return evaluate(
        daily, test_start="2023-10-01", test_end="2023-11-29", refit_every=30, params=FAST_PARAMS, n_boot=100
    )


def test_evaluate_produces_tables_and_meta(result: EvaluationResult) -> None:
    assert result.meta["n_folds"] == 2
    assert result.meta["test_days"] == 60
    assert result.meta["n_paired_rows"] == 60 * len(HORIZONS)
    assert len(result.metrics) == len(result.bootstrap)
    assert set(result.tables()) == {"forecasts", "metrics", "bootstrap"}


def test_export_writes_csv_and_strict_json(result: EvaluationResult, tmp_path: Path) -> None:
    metrics = result.metrics.copy()
    metrics.loc[0, "skill_rmse"] = np.nan  # NaN must become null, not invalid JSON
    with_nan = EvaluationResult(result.forecasts, metrics, result.bootstrap, result.meta)
    paths = export_results(with_nan, tmp_path / "results")
    names = sorted(p.name for p in paths)
    assert names == [
        "forecast_bootstrap.csv",
        "forecast_forecasts.csv",
        "forecast_metrics.csv",
        "forecast_summary.json",
    ]
    metrics = pd.read_csv(tmp_path / "results" / "forecast_metrics.csv")
    assert len(metrics) == len(result.metrics)
    text = (tmp_path / "results" / "forecast_summary.json").read_text(encoding="utf-8")
    summary = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-strict JSON: {c}"))
    assert summary["meta"]["test_start"] == "2023-10-01"
    assert summary["metrics"][0]["skill_rmse"] is None
    assert isinstance(summary["metrics"][0]["horizon"], int)
