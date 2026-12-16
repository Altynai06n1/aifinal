"""Offline tests for the forecast layer: features, persistence baseline, quantile models.

All data is synthetic: winter-heavy PM2.5 driven by an AR(1) process plus
temperature and mixing height, so the models have a learnable signal.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from airq.config import HORIZONS
from airq.model import (
    FORECAST_COLUMNS,
    NotFittedError,
    PersistenceForecaster,
    QuantileForecaster,
    is_heating_season,
    lead_label,
    make_features,
    make_target,
    sort_quantiles,
    training_table,
)
from airq.model.features import WEATHER_COLUMNS
from airq.model.quantile import inference_frame

FAST_PARAMS = {"max_iter": 40, "learning_rate": 0.1, "max_leaf_nodes": 8, "min_samples_leaf": 10, "random_state": 0}
TRAIN_END = pd.Timestamp("2023-06-30")
ORIGINS = pd.DatetimeIndex(["2023-07-10", "2023-11-20", "2023-12-15"])


# ---------------------------------------------------------------- fixtures


def synthetic_daily(start: str = "2021-01-01", days: int = 3 * 365, seed: int = 0) -> pd.DataFrame:
    """Daily frame with the same columns as `airq.data.dataset.build_daily_dataset`."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days, freq="D", name="date")
    winter = np.cos(2 * np.pi * (index.dayofyear.to_numpy() - 1) / 365.25)
    temp = 10 - 14 * winter + rng.normal(0, 3, days)
    blh = np.clip(600 - 350 * winter + rng.normal(0, 120, days), 50, None)
    wind = rng.gamma(2.0, 1.2, days)
    ar = np.zeros(days)
    for i in range(1, days):
        ar[i] = 0.7 * ar[i - 1] + rng.normal(0, 0.3)
    log_pm = 2.6 + 1.0 * winter + ar - 0.0008 * (blh - 500) - 0.08 * wind
    pm = np.exp(log_pm)
    direction = rng.uniform(0, 2 * np.pi, days)
    return pd.DataFrame(
        {
            "pm25_mean": pm,
            "pm25_max": pm * rng.uniform(1.2, 2.0, days),
            "pm25_hours": 24,
            "temp_mean": temp,
            "temp_min": temp - 5,
            "temp_max": temp + 5,
            "rh_mean": np.clip(60 + 20 * winter + rng.normal(0, 8, days), 5, 100),
            "precip_sum": rng.exponential(0.5, days) * (rng.random(days) < 0.3),
            "pressure_mean": 915 + 5 * winter + rng.normal(0, 3, days),
            "wind_speed_mean": wind,
            "wind_u_mean": -wind * np.sin(direction),
            "wind_v_mean": -wind * np.cos(direction),
            "wind_dir_mean": np.rad2deg(direction),
            "blh_mean": blh,
        },
        index=index,
    )


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    return synthetic_daily()


@pytest.fixture(scope="module")
def fitted(daily: pd.DataFrame) -> QuantileForecaster:
    return QuantileForecaster(params=dict(FAST_PARAMS)).fit(daily, end=TRAIN_END)


def poison_pm_after(daily: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Absurd PM2.5 after `cutoff`: if any of it leaks, outputs at `cutoff` change."""
    poisoned = daily.copy()
    after = poisoned.index > cutoff
    poisoned.loc[after, "pm25_mean"] = 9999.0
    poisoned.loc[after, "pm25_max"] = 9999.0
    return poisoned


# ---------------------------------------------------------------- features


@pytest.mark.parametrize("horizon", HORIZONS)
def test_features_ignore_pm25_after_origin(daily: pd.DataFrame, horizon: int) -> None:
    origin = pd.Timestamp("2022-12-10")
    clean = make_features(daily, horizon).loc[:origin]
    leaked = make_features(poison_pm_after(daily, origin), horizon).loc[:origin]
    pd.testing.assert_frame_equal(clean, leaked)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_target_day_pm25_never_enters_its_own_row(daily: pd.DataFrame, horizon: int) -> None:
    origin = pd.Timestamp("2022-12-10")
    target_day = origin + pd.Timedelta(days=horizon)
    changed = daily.copy()
    changed.loc[target_day, ["pm25_mean", "pm25_max"]] = 5000.0
    before = make_features(daily, horizon).loc[origin]
    after = make_features(changed, horizon).loc[origin]
    pd.testing.assert_series_equal(before, after)


def test_no_feature_name_suggests_future_pm(daily: pd.DataFrame) -> None:
    columns = make_features(daily, 2).columns
    assert not [c for c in columns if c.startswith("tgt_pm")]
    assert {"pm_lag0", "pm_roll7", "tgt_temp_mean", "tgt_blh_mean", "heating_season"} <= set(columns)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_target_alignment(daily: pd.DataFrame, horizon: int) -> None:
    target = make_target(daily, horizon)
    origin = pd.Timestamp("2022-03-01")
    assert target.loc[origin] == daily.loc[origin + pd.Timedelta(days=horizon), "pm25_mean"]
    assert target.iloc[-horizon:].isna().all()


def test_lag_features_use_dates_not_rows(daily: pd.DataFrame) -> None:
    # Drop a date entirely: pm_lag1 for the day after must be NaN, not the day before the gap.
    gap = pd.Timestamp("2022-02-10")
    features = make_features(daily.drop(index=gap), 1)
    after = gap + pd.Timedelta(days=1)
    assert pd.isna(features.loc[after, "pm_lag1"])
    assert features.loc[after, "pm_lag0"] == daily.loc[after, "pm25_mean"]
    assert pd.isna(features.loc[after + pd.Timedelta(days=1), "pm_lag2"])


def test_target_weather_and_precip_window(daily: pd.DataFrame) -> None:
    origin = pd.Timestamp("2022-05-01")
    row = make_features(daily, 3).loc[origin]
    target_day = origin + pd.Timedelta(days=3)
    assert row["tgt_temp_mean"] == pytest.approx(daily.loc[target_day, "temp_mean"])
    window = daily.loc[origin + pd.Timedelta(days=1) : target_day, "precip_sum"].sum()
    assert row["precip_to_target"] == pytest.approx(window)
    assert row["obs_blh_mean"] == pytest.approx(daily.loc[origin, "blh_mean"])


def test_heating_season_flag() -> None:
    dates = pd.DatetimeIndex(["2023-01-15", "2023-04-15", "2023-04-16", "2023-07-01", "2023-10-14", "2023-10-15"])
    assert is_heating_season(dates).tolist() == [True, True, False, False, False, True]


def test_calendar_describes_target_day(daily: pd.DataFrame) -> None:
    origin = pd.Timestamp("2023-04-14")  # D+0 = Apr 15 (heating), D+1 = Apr 16 (not)
    assert make_features(daily, 1).loc[origin, "heating_season"] == 1
    assert make_features(daily, 2).loc[origin, "heating_season"] == 0


def test_training_table_drops_unknown_targets(daily: pd.DataFrame) -> None:
    features, target = training_table(daily, 4)
    assert len(features) == len(target) == len(daily) - 4
    assert target.notna().all()


def test_bad_inputs_rejected(daily: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        make_features(daily, 0)
    with pytest.raises(ValueError):
        make_features(daily.reset_index(), 1)
    with pytest.raises(ValueError):
        make_features(daily.drop(columns="pm25_mean"), 1)


# ---------------------------------------------------------------- persistence


def test_persistence_carries_last_value(daily: pd.DataFrame) -> None:
    origin = pd.Timestamp("2022-01-20")
    out = PersistenceForecaster().predict(daily, origins=[origin])
    assert list(out.columns) == list(FORECAST_COLUMNS)
    assert out["lead"].tolist() == ["D+0", "D+1", "D+2", "D+3"]
    assert (out["pm25"] == daily.loc[origin, "pm25_mean"]).all()
    assert out["q10"].isna().all() and out["q90"].isna().all()


def test_persistence_fills_short_gaps_only(daily: pd.DataFrame) -> None:
    data = daily.copy()
    data.loc["2022-01-18":"2022-01-20", "pm25_mean"] = np.nan
    last = daily.loc["2022-01-17", "pm25_mean"]
    short = PersistenceForecaster(max_gap_days=3).predict(data, origins=["2022-01-20"])
    assert (short["pm25"] == last).all()
    strict = PersistenceForecaster(max_gap_days=2).predict(data, origins=["2022-01-20"])
    assert strict["pm25"].isna().all()


def test_persistence_ignores_future(daily: pd.DataFrame) -> None:
    origin = pd.Timestamp("2022-11-01")
    model = PersistenceForecaster()
    clean = model.predict(daily, origins=[origin])
    leaked = model.predict(poison_pm_after(daily, origin), origins=[origin])
    pd.testing.assert_frame_equal(clean, leaked)


# ---------------------------------------------------------------- quantile forecaster


def test_forecast_shape_and_horizons(fitted: QuantileForecaster, daily: pd.DataFrame) -> None:
    out = fitted.predict(daily, origins=ORIGINS)
    assert list(out.columns) == list(FORECAST_COLUMNS)
    assert len(out) == len(ORIGINS) * len(HORIZONS)
    for origin, group in out.groupby("origin"):
        assert group["horizon"].tolist() == list(HORIZONS)
        assert group["lead"].tolist() == ["D+0", "D+1", "D+2", "D+3"]
        expected = [origin + pd.Timedelta(days=h) for h in HORIZONS]
        assert group["target_date"].tolist() == expected
    assert [lead_label(h) for h in HORIZONS] == ["D+0", "D+1", "D+2", "D+3"]


def test_default_origin_is_last_history_day(fitted: QuantileForecaster, daily: pd.DataFrame) -> None:
    history = daily.loc[:"2023-12-15"]
    out = fitted.predict(history)
    assert (out["origin"] == pd.Timestamp("2023-12-15")).all()
    assert out["target_date"].min() == pd.Timestamp("2023-12-16")


def test_quantiles_ordered_and_non_negative(fitted: QuantileForecaster, daily: pd.DataFrame) -> None:
    origins = daily.loc["2023-07-01":"2023-12-20"].index
    out = fitted.predict(daily, origins=origins)
    assert out[["q10", "q50", "q90"]].notna().all().all()
    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()
    assert (out["q10"] >= 0).all()
    assert np.array_equal(out["pm25"].to_numpy(), out["q50"].to_numpy())


def test_sort_quantiles_fixes_crossing() -> None:
    crossed = np.array([[30.0, 20.0, 10.0], [1.0, 2.0, 3.0]])
    assert sort_quantiles(crossed).tolist() == [[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]]


def test_interval_has_reasonable_coverage(fitted: QuantileForecaster, daily: pd.DataFrame) -> None:
    # Loose bounds: this checks that the interval means something, not that it is calibrated.
    origins = daily.loc["2023-07-01":"2023-12-27"].index
    out = fitted.predict(daily, origins=origins)
    actual = daily["pm25_mean"].reindex(out["target_date"]).to_numpy()
    inside = (out["q10"].to_numpy() <= actual) & (actual <= out["q90"].to_numpy())
    assert 0.5 <= inside.mean() <= 0.98


def test_predictions_ignore_pm25_after_origin(fitted: QuantileForecaster, daily: pd.DataFrame) -> None:
    for origin in ORIGINS:
        clean = fitted.predict(daily, origins=[origin])
        leaked = fitted.predict(poison_pm_after(daily, origin), origins=[origin])
        pd.testing.assert_frame_equal(clean, leaked)


def test_fit_end_hides_later_targets(daily: pd.DataFrame) -> None:
    a = QuantileForecaster(params=dict(FAST_PARAMS)).fit(daily, end=TRAIN_END)
    b = QuantileForecaster(params=dict(FAST_PARAMS)).fit(poison_pm_after(daily, TRAIN_END), end=TRAIN_END)
    assert a.trained_until == b.trained_until == TRAIN_END
    history = daily.loc[:TRAIN_END]
    pd.testing.assert_frame_equal(a.predict(history), b.predict(history))


def test_forecast_weather_feeds_target_day(daily: pd.DataFrame) -> None:
    origin = pd.Timestamp("2023-12-10")
    history = daily.loc[:origin]
    future = pd.date_range(origin + pd.Timedelta(days=1), periods=4, freq="D", name="date")
    forecast = pd.DataFrame({c: 1.0 for c in WEATHER_COLUMNS}, index=future)
    forecast["temp_mean"] = [-20.0, -21.0, -22.0, -23.0]
    forecast["pm25_mean"] = 9999.0  # must be ignored

    frame = inference_frame(history, forecast, max(HORIZONS))
    assert frame.loc[future, "pm25_mean"].isna().all()
    for h in HORIZONS:
        row = make_features(frame, h).loc[origin]
        assert row["tgt_temp_mean"] == forecast["temp_mean"].iloc[h - 1]
        assert row["pm_lag0"] == daily.loc[origin, "pm25_mean"]


def test_forecast_pm25_column_is_ignored(fitted: QuantileForecaster, daily: pd.DataFrame) -> None:
    origin = pd.Timestamp("2023-12-10")
    history = daily.loc[:origin]
    future = pd.date_range(origin + pd.Timedelta(days=1), periods=4, freq="D", name="date")
    forecast = daily.loc[future, list(WEATHER_COLUMNS)]
    with_pm = forecast.assign(pm25_mean=9999.0, pm25_max=9999.0)
    pd.testing.assert_frame_equal(
        fitted.predict(history, weather_forecast=forecast),
        fitted.predict(history, weather_forecast=with_pm),
    )


def test_origin_outside_history_rejected(fitted: QuantileForecaster, daily: pd.DataFrame) -> None:
    history = daily.loc[:"2023-12-10"]
    with pytest.raises(ValueError, match="outside"):
        fitted.predict(history, origins=["2023-12-11"])


def test_unfitted_model_refuses(daily: pd.DataFrame, tmp_path: Path) -> None:
    model = QuantileForecaster()
    with pytest.raises(NotFittedError):
        model.predict(daily)
    with pytest.raises(NotFittedError):
        model.save(tmp_path / "m.joblib")


def test_too_little_data_rejected(daily: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="training rows"):
        QuantileForecaster(params=dict(FAST_PARAMS)).fit(daily.iloc[:40])


def test_only_q10_q50_q90_supported() -> None:
    with pytest.raises(ValueError):
        QuantileForecaster(quantiles=(0.05, 0.5, 0.95))


# ---------------------------------------------------------------- serialization


def test_save_load_round_trip(fitted: QuantileForecaster, daily: pd.DataFrame, tmp_path: Path) -> None:
    path = fitted.save(tmp_path / "nested" / "model.joblib")
    loaded = QuantileForecaster.load(path)
    assert loaded.is_fitted
    assert loaded.trained_until == fitted.trained_until
    assert loaded.feature_names == fitted.feature_names
    assert loaded.n_train == fitted.n_train
    pd.testing.assert_frame_equal(
        fitted.predict(daily, origins=ORIGINS), loaded.predict(daily, origins=ORIGINS)
    )


def test_load_rejects_foreign_file(tmp_path: Path) -> None:
    path = tmp_path / "other.joblib"
    joblib.dump({"kind": "Something"}, path)
    with pytest.raises(ValueError, match="not a saved"):
        QuantileForecaster.load(path)


def test_load_rejects_old_format(fitted: QuantileForecaster, tmp_path: Path) -> None:
    path = fitted.save(tmp_path / "model.joblib")
    payload = joblib.load(path)
    payload["format"] = 0
    joblib.dump(payload, path)
    with pytest.raises(ValueError, match="format"):
        QuantileForecaster.load(path)


def test_feature_mismatch_fails_loudly(fitted: QuantileForecaster, daily: pd.DataFrame, tmp_path: Path) -> None:
    loaded = QuantileForecaster.load(fitted.save(tmp_path / "model.joblib"))
    loaded.feature_names[1] = loaded.feature_names[1][:-1]
    with pytest.raises(ValueError, match="retrain"):
        loaded.predict(daily, origins=ORIGINS)
