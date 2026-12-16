"""Persistence baseline: every horizon gets the last observed daily mean.

This is the "same as yesterday" baseline from PLAN.md. The ML model must beat
it to be worth anything. It has no uncertainty model, so q10 and q90 are NaN,
not a fake zero-width interval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from airq.config import HORIZONS
from airq.model.features import TARGET, ensure_daily
from airq.model.schema import combine, forecast_rows, resolve_origins


@dataclass(frozen=True)
class PersistenceForecaster:
    """`max_gap_days` limits how stale a carried value may be; None carries it forever."""

    horizons: tuple[int, ...] = HORIZONS
    max_gap_days: int | None = 3

    def fit(self, daily: pd.DataFrame, end: pd.Timestamp | str | None = None) -> PersistenceForecaster:
        """Nothing to learn; here so the baseline can stand in for the ML model."""
        return self

    def predict(
        self,
        daily: pd.DataFrame,
        origins: Iterable[pd.Timestamp | str] | None = None,
        weather_forecast: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """`weather_forecast` is accepted and ignored, to keep the signature shared."""
        data = ensure_daily(daily)
        index = resolve_origins(data, origins)
        carried = data[TARGET].ffill(limit=self.max_gap_days).reindex(index).to_numpy(float)
        nan = np.full_like(carried, np.nan)
        quantiles = np.column_stack([nan, carried, nan])
        return combine([forecast_rows(index, h, carried, quantiles) for h in self.horizons])
