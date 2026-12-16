"""Tests for PM2.5 -> AQI conversion. Offline, no fixtures needed."""
from __future__ import annotations

import math

import pytest

from airq.aqi import (
    AQI_MAX,
    BANDS,
    CATEGORIES,
    GOOD,
    HAZARDOUS,
    MODERATE,
    UNHEALTHY,
    USG,
    VERY_UNHEALTHY,
    AqiResult,
    aqi_to_category,
    classify_pm25,
    pm25_to_aqi,
    pm25_to_category,
    truncate_pm25,
)


@pytest.mark.parametrize(
    ("pm25", "aqi", "category"),
    [
        (0.0, 0, GOOD),
        (9.0, 50, GOOD),
        (9.1, 51, MODERATE),
        (35.4, 100, MODERATE),
        (35.5, 101, USG),
        (55.4, 150, USG),
        (55.5, 151, UNHEALTHY),
        (125.4, 200, UNHEALTHY),
        (125.5, 201, VERY_UNHEALTHY),
        (225.4, 300, VERY_UNHEALTHY),
        (225.5, 301, HAZARDOUS),
        (325.4, 500, HAZARDOUS),
    ],
)
def test_band_edges(pm25: float, aqi: int, category: str) -> None:
    assert pm25_to_aqi(pm25) == aqi
    assert pm25_to_category(pm25) == category
    assert aqi_to_category(aqi) == category


def test_interpolation_inside_band() -> None:
    assert pm25_to_aqi(4.5) == 25  # halfway through Good: exactly 25
    assert pm25_to_aqi(12.0) == 56  # 51 + (12.0 - 9.1) * 49 / 26.3 = 56.40


def test_zero_is_good() -> None:
    assert classify_pm25(0) == AqiResult(pm25=0.0, aqi=0, category=GOOD)


def test_truncation_not_rounding() -> None:
    # 9.09 truncates to 9.0 (Good), it must not round up to 9.1 (Moderate).
    assert truncate_pm25(9.09) == 9.0
    assert pm25_to_category(9.09) == GOOD
    assert pm25_to_aqi(35.49) == 100


def test_float_noise_does_not_drop_a_band() -> None:
    assert truncate_pm25(0.1 + 0.2) == 0.3
    assert truncate_pm25(35.4) == 35.4


def test_above_table_is_capped_hazardous() -> None:
    for value in (325.5, 400.0, 1000.0):
        assert pm25_to_aqi(value) == AQI_MAX
        assert pm25_to_category(value) == HAZARDOUS
    assert aqi_to_category(750) == HAZARDOUS


def test_aqi_is_monotonic() -> None:
    values = [pm25_to_aqi(c / 10) for c in range(0, 4000)]
    assert all(a <= b for a, b in zip(values, values[1:]))
    assert values[0] == 0 and values[-1] == AQI_MAX


def test_accepts_numpy_and_int() -> None:
    np = pytest.importorskip("numpy")
    assert pm25_to_aqi(np.float64(35.5)) == 101
    assert pm25_to_aqi(np.int64(9)) == 50
    assert pm25_to_aqi(9) == 50


@pytest.mark.parametrize("bad", [-0.1, -100.0, math.nan, math.inf, -math.inf])
def test_invalid_values_raise_value_error(bad: float) -> None:
    with pytest.raises(ValueError):
        pm25_to_aqi(bad)
    with pytest.raises(ValueError):
        pm25_to_category(bad)


@pytest.mark.parametrize("bad", [None, "35", True, [35.0]])
def test_invalid_types_raise_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        pm25_to_aqi(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-1, math.nan])
def test_aqi_to_category_rejects_invalid(bad: float) -> None:
    with pytest.raises(ValueError):
        aqi_to_category(bad)


def test_table_is_contiguous_and_ordered() -> None:
    assert tuple(b.category for b in BANDS) == CATEGORIES
    for prev, nxt in zip(BANDS, BANDS[1:]):
        assert nxt.c_low == pytest.approx(prev.c_high + 0.1)
        assert nxt.i_low == prev.i_high + 1
