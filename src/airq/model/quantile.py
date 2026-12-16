"""Direct multi-horizon quantile forecaster: one gradient-boosting model per (horizon, quantile).

Why direct, not recursive: feeding a D+0 prediction back in as a lag compounds
errors, and the quantiles of a recursive chain are not the quantiles of the
target. Why quantile loss: the product shows a 10-90 % range. The point forecast
is the median (q50). It minimises absolute error, which is the headline metric,
and it is not dragged up by rare smoke episodes the way a mean would be.

Models are fitted on log1p(PM2.5). Quantiles are unchanged by a monotone
transform, so this is exact. It also keeps every forecast non-negative and
lets the trees work in relative, not absolute, terms.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from airq.config import HORIZONS, MODELS_DIR, QUANTILES
from airq.model.features import ensure_daily, make_features, training_table, WEATHER_COLUMNS
from airq.model.schema import combine, forecast_rows, resolve_origins

DEFAULT_PARAMS: dict[str, Any] = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "random_state": 0,
}
# Below this, a quantile tree model would mostly memorise noise.
MIN_TRAIN_ROWS = 60
FORMAT_VERSION = 1
MODEL_FILE = "pm25_quantile.joblib"


class NotFittedError(RuntimeError):
    """Predicting before `fit` (or `load`) would otherwise fail with an obscure KeyError."""


def sort_quantiles(values: np.ndarray) -> np.ndarray:
    """Separately fitted quantile models can cross, and an interval with q10 > q90 is meaningless.

    Sorting each row ("monotone rearrangement", Chernozhukov et al. 2010) is the
    standard fix. It changes nothing when the models do not cross.
    """
    return np.sort(values, axis=1)


def _weather_frame(weather_forecast: pd.DataFrame) -> pd.DataFrame:
    """Only weather is taken from a forecast frame. Any PM2.5 column in it is dropped."""
    if not isinstance(weather_forecast.index, pd.DatetimeIndex):
        raise ValueError("weather_forecast needs a DatetimeIndex of local dates")
    columns = [c for c in WEATHER_COLUMNS if c in weather_forecast.columns]
    return weather_forecast[columns]


def inference_frame(
    history: pd.DataFrame, weather_forecast: pd.DataFrame | None, max_horizon: int
) -> pd.DataFrame:
    """History extended to cover every target day, with forecast weather taking priority.

    In a backtest, history already holds archive weather for the target days.
    In production, those rows exist only in `weather_forecast`.
    """
    data = ensure_daily(history)
    end = data.index.max() + pd.Timedelta(days=max_horizon)
    if weather_forecast is not None and not weather_forecast.empty:
        end = max(end, weather_forecast.index.max())
    data = data.reindex(pd.date_range(data.index.min(), end, freq="D", name="date"))
    if weather_forecast is not None and not weather_forecast.empty:
        data.update(_weather_frame(weather_forecast))
    return data


@dataclass
class QuantileForecaster:
    """Train, predict, save and load the per-horizon quantile models as one object."""

    horizons: tuple[int, ...] = HORIZONS
    quantiles: tuple[float, ...] = QUANTILES
    params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    models: dict[int, dict[float, HistGradientBoostingRegressor]] = field(default_factory=dict)
    feature_names: dict[int, list[str]] = field(default_factory=dict)
    n_train: dict[int, int] = field(default_factory=dict)
    trained_until: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        if tuple(self.quantiles) != (0.1, 0.5, 0.9):
            raise ValueError("the output format has q10/q50/q90; quantiles must be (0.1, 0.5, 0.9)")
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError(f"horizons must be >= 1, got {self.horizons}")

    @property
    def is_fitted(self) -> bool:
        return all(h in self.models for h in self.horizons)

    def _fit_one(self, features: pd.DataFrame, target: pd.Series, q: float) -> HistGradientBoostingRegressor:
        model = HistGradientBoostingRegressor(loss="quantile", quantile=q, **self.params)
        return model.fit(features, np.log1p(target.clip(lower=0.0)))

    def fit(self, daily: pd.DataFrame, end: pd.Timestamp | str | None = None) -> QuantileForecaster:
        """Train on data up to `end` inclusive, both features and targets.

        Cutting the frame at `end` before the target shift means no target after
        `end` is ever seen. A rolling-origin backtest relies on this.
        """
        data = ensure_daily(daily)
        if end is not None:
            data = data.loc[: pd.Timestamp(end)]
        for h in self.horizons:
            features, target = training_table(data, h)
            if len(target) < MIN_TRAIN_ROWS:
                raise ValueError(f"horizon {h}: {len(target)} training rows, need >= {MIN_TRAIN_ROWS}")
            self.models[h] = {q: self._fit_one(features, target, q) for q in self.quantiles}
            self.feature_names[h] = list(features.columns)
            self.n_train[h] = len(target)
        self.trained_until = data.index.max()
        return self

    def _predict_horizon(self, frame: pd.DataFrame, origins: pd.DatetimeIndex, h: int) -> pd.DataFrame:
        features = make_features(frame, h).reindex(origins)
        if list(features.columns) != self.feature_names[h]:
            raise ValueError(f"horizon {h}: features differ from training; retrain the model")
        raw = np.column_stack([self.models[h][q].predict(features) for q in self.quantiles])
        values = sort_quantiles(np.clip(np.expm1(raw), 0.0, None))
        return forecast_rows(origins, h, values[:, 1], values)

    def predict(
        self,
        daily: pd.DataFrame,
        origins: Iterable[pd.Timestamp | str] | None = None,
        weather_forecast: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Forecast rows (origin x horizon) in the format of `schema.FORECAST_COLUMNS`.

        `daily` is the history and should end on the last complete day. That day is
        the default origin. `weather_forecast` holds daily weather for the target days.
        """
        if not self.is_fitted:
            raise NotFittedError("call fit() or load() before predict()")
        history = ensure_daily(daily)
        index = resolve_origins(history, origins)
        frame = inference_frame(history, weather_forecast, max(self.horizons))
        return combine([self._predict_horizon(frame, index, h) for h in self.horizons])

    def save(self, path: Path | str | None = None) -> Path:
        """Joblib file with metadata, so a stale or foreign file fails loudly on load."""
        if not self.is_fitted:
            raise NotFittedError("nothing to save: the model is not fitted")
        target = Path(path) if path is not None else MODELS_DIR / MODEL_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": FORMAT_VERSION,
            "kind": type(self).__name__,
            "sklearn_version": sklearn.__version__,
            "horizons": tuple(self.horizons),
            "quantiles": tuple(self.quantiles),
            "params": dict(self.params),
            "models": self.models,
            "feature_names": self.feature_names,
            "n_train": self.n_train,
            "trained_until": self.trained_until,
        }
        joblib.dump(payload, target)
        return target

    @classmethod
    def load(cls, path: Path | str | None = None) -> QuantileForecaster:
        """Only load files this project wrote: joblib unpickles, which can run code."""
        source = Path(path) if path is not None else MODELS_DIR / MODEL_FILE
        payload = joblib.load(source)
        if not isinstance(payload, dict) or payload.get("kind") != cls.__name__:
            raise ValueError(f"{source} is not a saved {cls.__name__}")
        if payload.get("format") != FORMAT_VERSION:
            raise ValueError(f"{source}: format {payload.get('format')}, expected {FORMAT_VERSION}")
        return cls(
            horizons=tuple(payload["horizons"]),
            quantiles=tuple(payload["quantiles"]),
            params=payload["params"],
            models=payload["models"],
            feature_names=payload["feature_names"],
            n_train=payload["n_train"],
            trained_until=payload["trained_until"],
        )
