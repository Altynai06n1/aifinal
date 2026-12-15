# PLAN Almaty Air: PM2.5 forecasting assistant

## Problem and user

Almaty has some of the worst winter air in Central Asia: the city sits in a basin
under the mountains, winter inversions trap smoke from coal heating, and PM2.5
regularly climbs into "Unhealthy" levels. Residents can find raw numbers
(µg/m³, wind speed, boundary layer height) but struggle to turn them into a
decision: *Is it OK to run tomorrow morning? Should my child play outside on
Saturday? Do I need a mask for a walk tonight?*

**Target users:** an Almaty resident without a background in air quality: runners,
parents, people with asthma, anyone who plans outdoor time.

## Product

1. **Forecast:** daily mean PM2.5 for today and the next three days (D+0..D+3) with an uncertainty range
   (10th–90th percentile), from an ML model trained on Almaty history.
2. **Assistant:** an LLM agent that answers plain-language questions in Russian,
   Kazakh or English. It calls tools (forecast, recent history, weather,
   activity guidance) and never invents numbers.
3. **UI:** a local Streamlit app (chart and chat) and a CLI.

## AI features and how we measure them

| Feature | Measurement | Baseline |
|---|---|---|
| PM2.5 forecast model (gradient boosting, quantile models) | Rolling-origin backtest over ≥ 2 years: MAE, RMSE, AQI-category accuracy, skill score, bootstrap CI on the MAE gain | **"Same as yesterday"** (persistence): tomorrow = today |
| LLM agent with tool use | 24 fixed questions (ru/kk/en) over a fixed fixture world: verdict accuracy, correct tool use, number grounding, answer language | The same LLM **without tools** |

## Data and APIs (all free, no key)

- Open-Meteo Air Quality API: hourly `pm2_5` for Almaty (CAMS global model).
- Open-Meteo Historical Weather API (archive): temperature, humidity, wind,
  precipitation, pressure, boundary layer height if offered.
- Open-Meteo Forecast API: the same weather variables for the next days.
- LLM: any OpenAI-compatible endpoint (OpenRouter, Anthropic's
  OpenAI-compatible endpoint, or a local Ollama). Key in `.env`, never in git.

Known risk: the PM2.5 "observations" are CAMS model analysis, not ground
stations. We say so in the README and treat station validation as a stretch goal.

## Agentic tool

Claude Code (paid) as the main coding agent. Instructions in `CLAUDE.md`.
Strong model for planning and review, routine edits in short focused sessions.

## MVP (checkpoint)

- `fetch` → `train` → `predict` works end to end for D+1.
- Agent answers "Is it safe to run tomorrow?" using at least the forecast tool.
- One test per module.

## Full scope (code freeze)

- Horizons today..D+3 with intervals; forecast backtest vs persistence.
- Four agent tools; agent evaluation vs no-tools baseline.
- Streamlit app; README that runs from a clean machine; tests in CI style.

## Stretch goals

1. Validate against ground-station data (e.g. AirKaz sensors) instead of CAMS.
2. Hourly forecast for the next 24 h (morning vs evening advice).

## Who does what

| Member | Area | Main paths |
|---|---|---|
| **Yermukhanbet Yerassyl** | Data pipeline, features, forecast model, forecast evaluation | `src/airq/data/`, `src/airq/model/`, `src/airq/evaluation/forecast_eval.py`, `src/airq/aqi.py` |
| **Massimbay Altynai** | LLM agent: tools, provider, agent loop, safety prompt | `src/airq/agent/` |
| **Ualkan Serik** | CLI, Streamlit app, agent evaluation set and runner, README | `src/airq/cli.py`, `app/`, `eval/`, `src/airq/evaluation/agent_eval.py` |

Shared: PLAN.md, DECISIONS.md, REFLECTION.md, tests for one's own module.

## Plan

| Steps | Yermukhanbet Yerassyl | Massimbay Altynai | Ualkan Serik |
|---|---|---|---|
| 1 | Open-Meteo client, daily dataset | Tool schemas, provider wrapper | CLI skeleton, question set draft |
| 2 | First model, persistence baseline | Agent loop, scripted fake LLM for tests | Agent eval runner |
| 3 | Horizons 1–3, quantiles, backtest | Guidance policy, multilingual prompt | Streamlit app |
| 4 | Bootstrap CI, seasonal breakdown | Error handling, step limit | README from clean machine |
| 5 | Freeze, results, defense prep | Freeze, results, defense prep | Freeze, results, backup video |