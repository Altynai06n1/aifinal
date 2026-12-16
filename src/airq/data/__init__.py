"""Data layer: Open-Meteo client and the daily Almaty dataset."""
from airq.data.dataset import (
    MIN_HOURS,
    build_daily_dataset,
    daily_weather_forecast,
    hourly_to_daily,
    load_daily,
    recent_history,
    save_daily,
    to_records,
    weather_outlook,
)
from airq.data.openmeteo import (
    OpenMeteoError,
    fetch_air_quality,
    fetch_weather_archive,
    fetch_weather_forecast,
    parse_hourly,
)

__all__ = [
    "MIN_HOURS",
    "OpenMeteoError",
    "build_daily_dataset",
    "daily_weather_forecast",
    "fetch_air_quality",
    "fetch_weather_archive",
    "fetch_weather_forecast",
    "hourly_to_daily",
    "load_daily",
    "parse_hourly",
    "recent_history",
    "save_daily",
    "to_records",
    "weather_outlook",
]
