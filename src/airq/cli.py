"""Command line for Almaty Air: one entry point for the data, model, forecast and agent steps.

Why one CLI: PLAN.md requires that every number in results/ comes from a
`python -m airq ...` command, so each pipeline step needs a stable, scriptable
command. Each subcommand stays thin and calls the library: the CLI holds no
formulas, so the CLI, the app and the eval cannot drift apart.

Subcommands:
    fetch          download PM2.5 + weather history and cache data/processed/daily.csv
    train          fit the quantile models on the cached history and save them
    eval-forecast  rolling-origin backtest vs persistence, written to results/
    forecast       print the D+0..D+3 forecast (--fixture: offline demo world)
    ask            ask the agent a question (--fixture: the offline demo world as data)
    eval-agent     run the agent evaluation (--check: offline question-set check,
                   --merge: combine a run done in parts)

Expected failures (no cached data, no model, no LLM settings, network errors)
are turned into one short "error: ..." line with a hint for the next step and
exit code 1, never a traceback.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

from airq import __version__
from airq.config import HISTORY_START, MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, ROOT, TIMEZONE

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

DEFAULT_DATA = PROCESSED_DIR / "daily.csv"
DEFAULT_MODEL = MODELS_DIR / "pm25_quantile.joblib"


class CliError(Exception):
    """An expected failure the user can fix; printed as one line, without a traceback."""


# ---------------------------------------------------------------- helpers


def load_env() -> None:
    """Load `.env` from the project root, then the current directory; real env vars win.

    Only `ask` and `eval-agent` need it (LLM settings), but `AIRQ_HISTORY_START`
    may live there too, so it is loaded once before any command runs.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # Declared dependency; tolerate a bare environment anyway.
        return
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(override=False)


def _safe_console() -> None:
    """Output carries µ, ³ and Kazakh letters, which a legacy Windows code page cannot encode.

    An interactive console already writes Unicode. Piped or redirected output
    falls back to the locale code page, so it is switched to UTF-8; anything
    still unencodable is replaced rather than crashing the command.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        if stream.isatty():
            reconfigure(errors="replace")
        else:
            reconfigure(encoding="utf-8", errors="replace")


def _yesterday_almaty() -> date:
    """The last complete Almaty day: the forecast origin and the natural end of history."""
    return pd.Timestamp.now(tz=TIMEZONE).date() - timedelta(days=1)


def _iso_date(text: str) -> date:
    """argparse type: a clear message for a typo instead of a failed request later."""
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a date like 2024-01-31, got {text!r}") from None


def _fmt(value: Any, digits: int = 1) -> str:
    """Missing values print as an em dash, so a NaN never looks like a measured number."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Plain fixed-width table: no extra dependency for a few lines of output."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths))]
    lines.append("  ".join("-" * w for w in widths))
    lines.extend("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)
    return "\n".join(lines)


def _load_daily_or_fail(path: Path) -> pd.DataFrame:
    from airq.data import load_daily

    if not path.exists():
        raise CliError(f"no cached dataset at {path}; run `python -m airq fetch` first")
    try:
        return load_daily(path)
    except (ValueError, KeyError) as exc:
        raise CliError(f"cached dataset {path} could not be read ({exc}); run `python -m airq fetch` again") from exc


# ---------------------------------------------------------------- fetch


def cmd_fetch(args: argparse.Namespace) -> int:
    """Download history up to yesterday: today is incomplete and would be a misleading mean."""
    from airq.data import OpenMeteoError, build_daily_dataset, save_daily

    start: date = args.start
    end: date = args.end or _yesterday_almaty()
    if start > end:
        raise CliError(f"--start {start} is after --end {end}")
    print(f"Fetching Almaty PM2.5 and weather for {start} .. {end} from Open-Meteo ...")
    try:
        daily = build_daily_dataset(start, end)
    except OpenMeteoError as exc:
        raise CliError(f"Open-Meteo request failed: {exc}") from exc
    path = save_daily(daily, args.out)
    pm = daily["pm25_mean"] if "pm25_mean" in daily else pd.Series(dtype=float)
    print(f"Saved {len(daily)} days to {path}")
    print(f"  days with PM2.5: {int(pm.notna().sum())}, missing: {int(pm.isna().sum())}")
    if pm.notna().any():
        print(f"  last day with PM2.5: {pm.last_valid_index().date()}")
    return EXIT_OK


# ---------------------------------------------------------------- train


def cmd_train(args: argparse.Namespace) -> int:
    """Train on all cached history; the backtest (eval-forecast) is what measures quality."""
    from airq.model import QuantileForecaster

    daily = _load_daily_or_fail(args.data)
    print(f"Training quantile models on {args.data} ({daily.index.min().date()} .. {daily.index.max().date()}) ...")
    try:
        model = QuantileForecaster().fit(daily)
    except ValueError as exc:
        raise CliError(f"training failed: {exc}") from exc
    path = model.save(args.model)
    print(f"Saved model to {path}")
    print(f"  trained until: {pd.Timestamp(model.trained_until).date()}")
    rows = [[f"h={h}", str(model.n_train[h])] for h in sorted(model.n_train)]
    print(_table(["horizon", "training rows"], rows))
    return EXIT_OK


# ---------------------------------------------------------------- eval-forecast


def cmd_eval_forecast(args: argparse.Namespace) -> int:
    """Run the backtest and print the headline rows; full tables go to results/."""
    from airq.evaluation.forecast_eval import evaluate, export_results

    daily = _load_daily_or_fail(args.data)
    print("Running rolling-origin backtest (ML quantile model vs persistence); this can take a few minutes ...")
    try:
        result = evaluate(
            daily,
            test_start=args.test_start,
            test_end=args.test_end,
            refit_every=args.refit_every,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    except ValueError as exc:
        raise CliError(f"backtest failed: {exc}") from exc
    for path in export_results(result, args.out):
        print(f"wrote {path}")
    meta = result.meta
    print(f"\nTest origins {meta['test_start']} .. {meta['test_end']} ({meta['n_folds']} folds), season = all:")
    overall = result.metrics[result.metrics["season"] == "all"].sort_values("horizon")
    rows = [
        [
            str(r["lead"]),
            str(int(r["n"])),
            _fmt(r["mae_ml"], 2),
            _fmt(r["mae_base"], 2),
            _fmt(r["skill_mae"], 3),
            _fmt(r["aqi_acc_ml"], 3),
            _fmt(r["aqi_acc_base"], 3),
            _fmt(r["coverage_10_90"], 3),
        ]
        for _, r in overall.iterrows()
    ]
    headers = ["lead", "n", "MAE ml", "MAE persist", "skill", "AQI acc ml", "AQI acc persist", "cover 10-90"]
    print(_table(headers, rows))
    print(f"\nNote: {meta['weather']}.")
    return EXIT_OK


# ---------------------------------------------------------------- forecast and ask: shared context


def _fixture_context() -> Any:
    """The fixed offline world from eval/: synthetic data, no files, no model, no network."""
    from airq.evaluation.agent_eval import WORLD_PATH, build_context, load_world

    if not WORLD_PATH.exists():
        raise CliError(f"fixture world not found at {WORLD_PATH}")
    return build_context(load_world(WORLD_PATH))


def _tool_context(args: argparse.Namespace) -> Any:
    """Real context loads what exists; anything missing becomes a tool error with a hint."""
    from airq.agent import ToolContext

    if args.fixture:
        return _fixture_context()
    return ToolContext.from_disk(daily_path=args.data, model_path=args.model)


# ---------------------------------------------------------------- forecast


def _print_forecast(result: dict[str, Any], fixture: bool) -> None:
    """Human view of the forecast tool result: the same numbers the agent sees."""
    label = " (FIXTURE DEMO WORLD, synthetic data)" if fixture else ""
    print(f"Almaty PM2.5 forecast{label}")
    print(f"  today: {result['today']}, based on data until {result['based_on_data_until']}, "
          f"model trained until {result['model_trained_until'] or '—'}")
    rows = []
    for rec in result["forecast"]:
        interval = rec["interval_10_90"]
        low = _fmt(interval["low"]["pm25"]) if interval["low"] else "—"
        high = _fmt(interval["high"]["pm25"]) if interval["high"] else "—"
        rows.append([rec["lead"], rec["date"], _fmt(rec["pm25"]), f"{low} - {high}",
                     _fmt(rec.get("aqi")), rec.get("category") or "—"])
    print(_table(["lead", "date", "PM2.5", "10-90% range", "AQI", "category"], rows))
    print(f"\nUnit: {result['unit']}. {result['interval']}.")
    print(f"Source: {result['source']}")


def cmd_forecast(args: argparse.Namespace) -> int:
    """Goes through the agent's forecast tool, so CLI and agent report identical numbers."""
    from airq.agent import execute_tool
    from airq.agent.tools import FORECAST_TOOL

    ctx = _tool_context(args)
    result = execute_tool(FORECAST_TOOL, {"days": args.days}, ctx)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return EXIT_OK if result.get("ok") else EXIT_ERROR
    if not result.get("ok"):
        error = result.get("error", {})
        raise CliError(f"forecast unavailable [{error.get('code')}]: {error.get('message')}")
    _print_forecast(result, args.fixture)
    return EXIT_OK


# ---------------------------------------------------------------- ask


def _provider() -> Any:
    """LLM settings come only from the environment / .env; a missing one fails before any request."""
    from airq.agent import OpenAIChatProvider
    from airq.agent.provider import ProviderConfigError

    try:
        return OpenAIChatProvider.from_env()
    except ProviderConfigError as exc:
        raise CliError(f"{exc} (see .env.example for LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)") from exc


def _print_answer(result: Any, show_tools: bool) -> None:
    print(result.answer)
    if show_tools or result.abstained:
        print()
        print(f"[status: {result.status}, LLM calls: {result.llm_calls}, tools: {', '.join(result.tools_used) or 'none'}]")
        if show_tools:
            for call in result.tool_calls:
                state = "ok" if call.ok else f"error {call.error_code}"
                print(f"  - {call.name}({call.arguments}) -> {state}")
        if result.error:
            print(f"[error: {result.error}]")


def cmd_ask(args: argparse.Namespace) -> int:
    """One question, one bounded agent run. An abstention is a valid answer; a provider failure is not."""
    from airq.agent import PROVIDER_ERROR, run_agent

    question = " ".join(args.question).strip()
    if not question:
        raise CliError("the question is empty")
    provider = _provider()
    ctx = _tool_context(args)
    if args.fixture:
        print(f"(using the fixture demo world: synthetic data, 'today' = {ctx.today})\n")
    try:
        result = run_agent(question, provider, ctx, language=args.lang)
    except ValueError as exc:  # unsupported --lang is a caller error, raised before any LLM call
        raise CliError(str(exc)) from exc
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str))
    else:
        _print_answer(result, args.show_tools)
    return EXIT_ERROR if result.status == PROVIDER_ERROR else EXIT_OK


# ---------------------------------------------------------------- eval-agent


def cmd_eval_agent(args: argparse.Namespace) -> int:
    """Delegates to the eval module, which owns the run and the result files."""
    from airq.evaluation import agent_eval

    argv = ["--questions", str(args.questions), "--world", str(args.world), "--out", str(args.out)]
    argv += ["--systems", *args.systems]
    if args.ids:
        argv += ["--ids", *args.ids]
    if args.check:
        argv.append("--check")
    if args.merge:
        if args.check or args.ids:
            raise CliError("--merge cannot be combined with --check or --ids")
        missing = [str(d) for d in args.merge if not Path(d).is_dir()]
        if missing:
            raise CliError(f"result folder(s) not found: {', '.join(missing)}")
        argv += ["--merge", *map(str, args.merge)]
    for path, what in ((args.questions, "question set"), (args.world, "fixture world")):
        if not Path(path).exists():
            raise CliError(f"{what} not found at {path}")
    # Fail fast on missing LLM settings; --check and --merge make no LLM call.
    provider = None if args.check or args.merge else _provider()
    return agent_eval.main(argv, provider=provider)


# ---------------------------------------------------------------- parser


def _add_data_model(parser: argparse.ArgumentParser, model: bool = True) -> None:
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help=f"cached daily CSV (default: {DEFAULT_DATA})")
    if model:
        parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"model file (default: {DEFAULT_MODEL})")


def _add_fixture(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fixture", action="store_true",
        help="use the fixed offline demo world (eval/fixture_world.json) instead of cached data and model",
    )


def build_parser() -> argparse.ArgumentParser:
    from airq.agent import SUPPORTED_LANGUAGES
    from airq.evaluation.agent_eval import QUESTIONS_PATH, SYSTEMS, WORLD_PATH

    parser = argparse.ArgumentParser(
        prog="python -m airq", description="Almaty Air: PM2.5 forecast and an LLM assistant with tools."
    )
    parser.add_argument("--version", action="version", version=f"airq {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    p = sub.add_parser("fetch", help="download PM2.5 and weather history from Open-Meteo")
    # Read after load_env(): airq.config captured HISTORY_START before .env was loaded.
    history_start = os.environ.get("AIRQ_HISTORY_START", HISTORY_START)
    p.add_argument("--start", type=_iso_date, default=history_start,
                   help=f"first day (default: AIRQ_HISTORY_START = {history_start})")
    p.add_argument("--end", type=_iso_date, default=None, help="last day (default: yesterday in Almaty)")
    p.add_argument("--out", type=Path, default=DEFAULT_DATA, help=f"output CSV (default: {DEFAULT_DATA})")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("train", help="train the PM2.5 quantile models on the cached history")
    _add_data_model(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval-forecast", help="backtest the model against persistence; writes results/")
    _add_data_model(p, model=False)
    p.add_argument("--out", type=Path, default=RESULTS_DIR, help=f"results folder (default: {RESULTS_DIR})")
    p.add_argument("--test-start", type=_iso_date, default=None, help="first test origin (default: last two years)")
    p.add_argument("--test-end", type=_iso_date, default=None, help="last test origin")
    p.add_argument("--refit-every", type=int, default=30, help="days between refits (default: 30)")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default: 2000)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_eval_forecast)

    p = sub.add_parser("forecast", help="print the PM2.5 forecast for today and the next three days")
    _add_data_model(p)
    _add_fixture(p)
    p.add_argument("--days", type=int, choices=range(1, 5), default=4, metavar="{1..4}",
                   help="how many days from today (default: 4, i.e. D+0..D+3)")
    p.add_argument("--json", action="store_true", help="print the raw tool result as JSON")
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("ask", help="ask the assistant a question (needs LLM settings in .env)")
    p.add_argument("question", nargs="+", help="the question, e.g. \"Can I run tomorrow morning?\"")
    _add_data_model(p)
    _add_fixture(p)
    p.add_argument("--lang", choices=SUPPORTED_LANGUAGES, default=None, help="reply language (default: as asked)")
    p.add_argument("--show-tools", action="store_true", help="also print which tools the agent called")
    p.add_argument("--json", action="store_true", help="print the full agent trace as JSON")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval-agent", help="evaluate the agent vs the no-tools baseline on the fixture world")
    p.add_argument("--check", action="store_true", help="offline: only validate the question set; no LLM")
    p.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    p.add_argument("--world", type=Path, default=WORLD_PATH)
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    p.add_argument("--ids", nargs="+", help="only these question ids")
    p.add_argument("--merge", nargs="+", type=Path, metavar="DIR",
                   help="combine result folders of a run done in parts (e.g. results/part_a1 ...); no LLM")
    p.set_defaults(func=cmd_eval_agent)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m airq` and the `airq` console script."""
    _safe_console()
    load_env()
    args = build_parser().parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    try:
        return func(args)
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    raise SystemExit(main())
