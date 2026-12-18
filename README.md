# Almaty Air: PM2.5 forecasting assistant

Almaty sits in a mountain basin. In winter, temperature inversions trap smoke from coal
heating, and fine particulate matter (PM2.5) often reaches "Unhealthy" levels. Raw numbers
(µg/m³, wind, boundary layer height) are easy to find; turning them into a decision is not.
*Can I run tomorrow morning? Can my child play outside on Saturday?*

Almaty Air does two things:

1. **Forecast.** Daily mean PM2.5 for Almaty for **today and the next three days (D+0..D+3)**,
   each with a **10–90 % interval** (quantile gradient-boosting models), converted to the
   US EPA AQI and its category.
2. **Assistant.** An LLM agent that answers plain-language questions in **Russian, Kazakh or
   English**. It calls **4 tools** and never invents numbers: every number in an answer must
   appear in a tool result, and the agent loop checks this in code before replying.

| Tool | What it returns |
|---|---|
| `get_pm25_forecast` | D+0..D+3 median PM2.5, 10–90 % range, AQI and category per day |
| `get_pm25_history` | observed daily PM2.5 (mean, max), AQI, category for up to 31 past days |
| `get_weather_outlook` | daily weather forecast: temperature, humidity, wind, precipitation, pressure, boundary layer height |
| `get_health_guidance` | the fixed activity-guidance verdict for a category, plus the AQI threshold table |

**Activity guidance policy.** The verdict is not written by the LLM. It comes from a fixed
table in `src/airq/agent/tools.py`, keyed by AQI category and by group (general public or
sensitive groups: children, older adults, people with asthma, lung or heart disease, pregnant
people, people who exercise hard outdoors):

| AQI category | General public | Sensitive groups |
|---|---|---|
| Good | ok | ok |
| Moderate | ok | caution |
| Unhealthy for Sensitive Groups | ok | reduce |
| Unhealthy | reduce | avoid |
| Very Unhealthy | avoid | avoid |
| Hazardous | avoid | avoid |

You can use it from a **CLI** (`python -m airq ...`) or a local **Streamlit app**.

---

## Setup on a clean machine

You need **Python 3.10 or newer** and git. All data APIs are free and need no key. Only the
assistant needs an LLM endpoint.

```bash
git clone <repo-url> almaty-air
cd almaty-air

python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### LLM settings (`.env`)

Copy `.env.example` to `.env` and fill in the values. `.env` is git-ignored; never commit keys.

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

| Variable | Meaning |
|---|---|
| `LLM_BASE_URL` | any OpenAI-compatible endpoint (OpenRouter, Anthropic's OpenAI-compatible endpoint, local Ollama) |
| `LLM_API_KEY` | key for that endpoint (`ollama` for a local Ollama) |
| `LLM_MODEL` | model name at that endpoint |
| `AIRQ_HISTORY_START` | first day to download (default `2023-01-01`) |

`.env.example` has ready-made blocks for OpenRouter, Anthropic and Ollama. Optional tuning:
`LLM_TIMEOUT`, `LLM_MAX_RETRIES`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`.

### Check the install (offline)

```bash
pytest -q
```

The tests need **no network, no LLM and no API key**. They use synthetic data, the fixture
world in `eval/`, and a scripted fake LLM. Tests that touch the network or a real LLM client fail on purpose.

---

## Command line

Every step is one subcommand: `python -m airq COMMAND` (or `airq COMMAND` after installing).
Add `--help` to any command for all its options.

| Command | What it does |
|---|---|
| `python -m airq fetch` | download hourly PM2.5 and weather from Open-Meteo, save `data/processed/daily.csv` |
| `python -m airq train` | train the quantile models on the cached history, save `models/pm25_quantile.joblib` |
| `python -m airq eval-forecast` | rolling-origin backtest vs persistence; writes `results/forecast_*` |
| `python -m airq forecast` | print the D+0..D+3 forecast (needs `fetch` + `train` and internet for the weather forecast) |
| `python -m airq ask "Can I run tomorrow?"` | ask the assistant (needs `.env`) |
| `python -m airq eval-agent` | run the 24-question agent evaluation; writes `results/agent_eval_*` |

The full live pipeline:

```bash
python -m airq fetch            # a few minutes; Open-Meteo, no key
python -m airq train
python -m airq forecast
python -m airq ask --show-tools "Можно ли ребёнку погулять на улице в субботу?"
```

### Offline options (no data, no model, no network)

`--fixture` uses the fixed demo world in `eval/fixture_world.json`. It is **synthetic data**
with "today" fixed at Thursday 2026-01-15, so a demo always shows the same thing.

```bash
python -m airq forecast --fixture            # table
python -m airq forecast --fixture --json     # raw tool result
python -m airq ask --fixture --show-tools "Is it OK to go for a run tomorrow morning?"   # needs only the LLM
python -m airq eval-agent --check            # validate the question set against the fixture world; no LLM
```

Errors you can fix (no dataset yet, no model, missing LLM settings, network failure) print
one line such as `error: no cached dataset at ...; run python -m airq fetch first`, with
exit code 1 and no traceback.

---

## Streamlit app

```bash
streamlit run app/streamlit_app.py
```

The sidebar has a **Data source** switch:

- **Demo (offline fixture world)**, the default. It runs on a clean machine with no data,
  model or internet. A yellow banner says the data is synthetic.
- **Live (cached data + trained model)**. It needs `fetch` and `train` first, and internet
  for the Open-Meteo weather forecast. If something is missing, the page says what to run.

The page shows:

- **Forecast cards** for D+0..D+3: the median (p50), the 10–90 % range, and the AQI and category
  as a badge in EPA colors. When the range spans two categories, the card says so.
- **Chart**: the last 21 observed days, the forecast median with its 10–90 % band, and the
  WHO 24-hour guideline line. Missing days show as a gap; they are never filled in.
- **Disclaimers**: the data is CAMS model output, forecasts are estimates, and the guidance
  is not medical advice.
- **Chat** with the assistant (needs `.env`). Each answer shows the guidance verdict and an
  expandable list of the tool calls with their raw results. You can pin the reply language in the sidebar.
  Without LLM settings the chat is disabled, with a hint; the forecast still works.

The app reads its numbers through the same agent tools as the CLI, so the cards, the chart, the
CLI and the assistant always show the same values.

---

## Evaluation

All numbers come from running the commands below; they are written to `results/`.
This README quotes no results. Read them from the files after a run.

### Forecast backtest

```bash
python -m airq eval-forecast                 # default: test origins over the last two years
python -m airq eval-forecast --test-start 2024-01-01 --refit-every 30 --n-boot 2000 --seed 0
```

- **Method:** rolling-origin backtest. The model is refit every `--refit-every` days on data
  up to the origin only, then forecasts D+0..D+3. The forecast never sees the target day's PM2.5.
- **Baseline:** persistence ("same as yesterday").
- **Metrics per lead time, overall and by season:** MAE, RMSE, AQI-category accuracy, skill
  score vs persistence (`1 − MAE_model / MAE_persistence`), coverage of the 10–90 % interval
  (should be near 0.8), and a bootstrap confidence interval for the MAE gain.
- **Output:** `results/forecast_*.csv` and `results/forecast_summary.json`.

### Agent evaluation (24 questions)

```bash
python -m airq eval-agent --check            # offline sanity check of the question set
python -m airq eval-agent                    # agent and no-tools baseline (needs .env)
python -m airq eval-agent --systems agent --ids q01 q02
```

- **Questions:** `eval/agent_questions.jsonl`, 24 questions: 8 in Russian, 8 in Kazakh,
  8 in English. They cover activity, forecast, history, comparison, weather and out-of-range
  dates. They include one day with missing data and three questions beyond D+3, where the
  right answer is "I don't know".
- **World:** `eval/fixture_world.json`, so every run sees the same data.
- **Systems:** the agent with tools vs **the same LLM without tools** (baseline).
- **Automatic metrics:** verdict accuracy (read from the answer text, per language),
  verdict accuracy of the guidance tool (diagnostic), tool recall, number grounding (share of
  numbers in answers that appear in a tool result), key-number recall, language match, and mean
  LLM and tool calls.
- **Output:** `results/agent_eval_answers.jsonl`, `results/agent_eval_summary.json`,
  `results/agent_eval_summary.md`.
- **Manual rubric:** `eval/rubric.md` defines a 0–2 scale for clarity, usefulness, uncertainty,
  language quality and safety tone, with two blinded raters per language and Cohen's kappa.
  The manual scoring was **not carried out** in this version; only the automatic metrics above are reported.
- **How the reported run was made:** model `nvidia/nemotron-3.5-lightning:free` (OpenRouter),
  run in 5 parts because of the free limit of 50 requests per day, then combined with
  `python -m airq eval-agent --merge results/part_a1 ... results/part_b2`. See `DECISIONS.md`.

---

## Data sources and credits

- **PM2.5:** [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api),
  hourly `pm2_5` for Almaty from the **CAMS** global atmospheric composition model
  (Copernicus Atmosphere Monitoring Service). Daily means need at least 18 valid hours.
- **Weather:** [Open-Meteo](https://open-meteo.com/) Historical Weather (archive) API for
  training and Forecast API for prediction.
- **AQI:** US EPA PM2.5 breakpoints (24-hour mean, table revised in 2024) and EPA category
  colors, in `src/airq/aqi.py`. The guidance wording is adapted from EPA / AirNow AQI messages.
- **WHO guideline:** WHO global air quality guidelines (2021), 24-hour mean PM2.5 guideline
  level of 15 µg/m³, drawn on the app chart.

Open-Meteo data is CC BY 4.0. CAMS data © Copernicus / ECMWF.

## Limitations

- **Model data, not ground stations.** The PM2.5 "observations" are CAMS model analysis
  (about 0.4° resolution), not measurements in Almaty. They can differ a lot from local sensors,
  especially in winter smog. Checking against ground stations (e.g. AirKaz) is a stretch goal.
- **Reanalysis weather in training, forecast weather in use.** The model is trained and
  backtested with archive weather ("perfect prognosis"), but in use it gets forecast
  weather. Real accuracy is therefore somewhat worse than the backtest shows, by the
  weather-forecast error.
- **Daily means only.** No hourly forecast, so the assistant cannot tell a clean morning from a smoggy evening.
- **Uncertainty is nominal.** The 10–90 % range is the model's estimate. The real value
  falls outside it on some days. The backtest reports the actual coverage.
- **Not medical advice.** The guidance is general information based on EPA categories.
  People with health conditions should follow their doctor's advice.
- **LLM dependence.** Answer wording depends on the chosen LLM. The grounding check
    stops invented numbers, but cannot guarantee good phrasing. It also rejects some harmless
    numbers such as dates and years (4 of 24 answers in the reported run), so the agent sometimes
    refuses instead of answering.

---

## Team

| Member | Area | Main paths |
|---|---|---|
| **Yermukhanbet Yerassyl** | Data pipeline, features, forecast model, forecast evaluation, AQI | `src/airq/data/`, `src/airq/model/`, `src/airq/evaluation/forecast_eval.py`, `src/airq/aqi.py` |
| **Massimbay Altynai** | LLM agent: tools, provider, agent loop, guidance policy, multilingual prompt | `src/airq/agent/` |
| **Ualkan Serik** | CLI, Streamlit app, agent evaluation set and runner, README | `src/airq/cli.py`, `app/`, `eval/`, `src/airq/evaluation/agent_eval.py` |

Shared: `PLAN.md`, `DECISIONS.md`, `REFLECTION.md`. Coding assistant: Claude Code (see `CLAUDE.md`, logs in `agent-logs/`).

## Project layout

```
app/streamlit_app.py      Streamlit UI (Demo / Live)
eval/                     fixture world, 24 agent questions, manual rubric
src/airq/aqi.py           PM2.5 -> AQI and category (EPA)
src/airq/data/            Open-Meteo client, daily dataset
src/airq/model/           features, quantile models, persistence baseline
src/airq/agent/           tools, provider, prompts, agent loop
src/airq/evaluation/      forecast backtest, agent evaluation
src/airq/cli.py           python -m airq ...
tests/                    offline tests (pytest -q)
results/                  evaluation outputs (produced only by the CLI)
```
