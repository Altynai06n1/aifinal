# Instructions for the coding agent (Claude Code)

## Project
Almaty Air: PM2.5 forecast for Almaty (D+1..D+3) plus an LLM agent that answers
plain-language questions using tools. See PLAN.md for scope and ownership.

## Stack
- Python ≥ 3.10, `src/` layout, package `airq`.
- pandas, numpy, scikit-learn (HistGradientBoostingRegressor), requests,
  openai SDK (used only as an OpenAI-compatible client), streamlit, pytest.
- No new dependencies without asking. Prefer the standard library.

## Rules
- **Never** put API keys, tokens or passwords in code, tests, logs or commits.
  Read them from environment variables (`.env` is git-ignored; `.env.example` documents names).
- Tests must run **offline**: no network, no real LLM. Use the synthetic data
  fixtures in `tests/conftest.py` and `ScriptedLLM`.
- Never report evaluation numbers that you did not compute by running the code.
  Results go to `results/` and are produced only by `python -m airq ...` commands.
- The forecast must never use information from the target day's PM2.5
  (no leakage). Every new feature needs a sentence in DECISIONS.md on why it
  is available at prediction time.
- The agent must not invent numbers. Every number in an answer must come from a tool.
- Keep functions small and typed. Docstrings say *why*, not *what*.
- Run `pytest -q` before you say a task is done, and show the output.

## Workflow
1. Read PLAN.md and the relevant module before editing.
2. For anything larger than one file, propose a short plan first and wait.
3. One concern per commit; message in the imperative ("Add quantile models").
4. When you are unsure about domain facts (AQI breakpoints, API variables),
   say so instead of guessing; we check the source.