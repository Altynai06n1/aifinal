"""Project-wide constants and paths."""
from __future__ import annotations

import os
from pathlib import Path  

ALMATY_LAT = 43.2389
ALMATY_LON = 76.8897
TIMEZONE = "Asia/Almaty"

ROOT = Path(os.environ.get("AIRQ_ROOT", Path(__file__).resolve().parents[2]))
RAW_DIR = ROOT / "data" / "raw" 
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models" 
RESULTS_DIR = ROOT / "results"
EVAL_DIR = ROOT / "eval"

HISTORY_START = os.environ.get("AIRQ_HISTORY_START", "2023-01-01")

# Origin = last complete day (yesterday). h=1 is today, h=2 tomorrow, h=3 and h=4 the next two days.
HORIZONS = (1, 2, 3, 4)
QUANTILES = (0.1, 0.5, 0.9)

# LLM client defaults. Endpoint, key and model come only from the environment
# (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL; see .env.example), read in airq.agent.provider.
LLM_TIMEOUT_S = 60.0
LLM_MAX_RETRIES = 2
LLM_TEMPERATURE = 0.0  # Low temperature, so the eval sees stable tool calls from run to run.
