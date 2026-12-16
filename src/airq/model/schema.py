"""Shared forecast output format, so the ML model and the baseline can be swapped in an evaluation."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

FORECAST_COLUMNS: tuple[str, ...] = (
    "origin",
    "horizon",
    "lead",
    "target_date",
    "pm25",
    "q10",
    "q50",
    "q90",
)


def lead_label(horizon: int) -> str:
    """User-facing name: the origin is yesterday, so h=1 is today, "D+0"."""
    return f"D+{horizon - 1}"


def resolve_origins(
    history: pd.DataFrame, origins: Iterable[pd.Timestamp | str] | None
) -> pd.DatetimeIndex:
    """Default to the last day of history, i.e. the last complete day.

    An origin after the end of history would mean forecasting from data we do not have.
    """
    if history.empty:
        raise ValueError("cannot forecast from an empty history")
    if origins is None:
        return pd.DatetimeIndex([history.index.max()], name="origin")
    index = pd.DatetimeIndex([pd.Timestamp(o) for o in origins], name="origin")
    if index.empty:
        raise ValueError("origins is empty")
    outside = index[(index < history.index.min()) | (index > history.index.max())]
    if len(outside):
        raise ValueError(f"origins outside the history: {[d.date().isoformat() for d in outside]}")
    return index


def forecast_rows(
    origins: pd.DatetimeIndex, horizon: int, point: np.ndarray, quantiles: np.ndarray
) -> pd.DataFrame:
    """One horizon's rows. `quantiles` has three columns: q10, q50, q90."""
    return pd.DataFrame(
        {
            "origin": origins,
            "horizon": horizon,
            "lead": lead_label(horizon),
            "target_date": origins + pd.Timedelta(days=horizon),
            "pm25": point,
            "q10": quantiles[:, 0],
            "q50": quantiles[:, 1],
            "q90": quantiles[:, 2],
        },
        columns=list(FORECAST_COLUMNS),
    )


def combine(parts: list[pd.DataFrame]) -> pd.DataFrame:
    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["origin", "horizon"], kind="stable")
        .reset_index(drop=True)
    )
