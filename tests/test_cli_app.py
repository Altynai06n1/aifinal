"""Offline tests for the CLI and the Streamlit app.

Why: the CLI and the app are what users touch first, so they must parse arguments
predictably, show the same numbers as the agent tools, fail with one readable line
instead of a traceback, and render the Demo mode without data files, a model,
an LLM or the network.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from airq import cli
from airq.agent.provider import ChatResponse, ToolCall
from airq.agent.tools import FORECAST_TOOL, GUIDANCE_TOOL
from airq.evaluation.agent_eval import WORLD_PATH, load_world

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
LLM_ENV = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
WORLD = load_world(WORLD_PATH)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No Open-Meteo, no real LLM client, and no developer `.env` leaking into a test."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr("requests.Session.get", refuse)
    monkeypatch.setattr("openai.OpenAI", refuse)
    monkeypatch.setattr(cli, "load_env", lambda: None)
    for name in LLM_ENV:
        monkeypatch.delenv(name, raising=False)


class ScriptedProvider:
    """A fake `ChatProvider` that replays fixed replies, like `ScriptedLLM` in test_agent.py."""

    def __init__(self, *replies: ChatResponse) -> None:
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages: Any, tools: Any = None) -> ChatResponse:
        self.calls += 1
        if not self.replies:
            raise AssertionError("ScriptedProvider ran out of replies")
        return self.replies.pop(0)


def _run_tomorrow_script() -> ScriptedProvider:
    """Forecast + guidance, then an answer whose numbers all appear in the fixture's tool results."""
    tool_calls = (
        ToolCall("call_0", FORECAST_TOOL, json.dumps({"days": 2})),
        ToolCall("call_1", GUIDANCE_TOOL, json.dumps({"category": "Very Unhealthy", "sensitive": False})),
    )
    answer = (
        "No, avoid running tomorrow (2026-01-16). The forecast is 138.2 µg/m³ "
        "(10–90 % range 96.4–181.0), AQI 214, Very Unhealthy. This is not medical advice."
    )
    return ScriptedProvider(
        ChatResponse(content=None, tool_calls=tool_calls, finish_reason="tool_calls"),
        ChatResponse(content=answer, finish_reason="stop"),
    )


# ================================================================ CLI: argument parsing


def test_subcommands_map_to_their_handlers() -> None:
    parser = cli.build_parser()
    expected = {
        "fetch": cli.cmd_fetch,
        "train": cli.cmd_train,
        "eval-forecast": cli.cmd_eval_forecast,
        "forecast": cli.cmd_forecast,
        "eval-agent": cli.cmd_eval_agent,
    }
    for command, handler in expected.items():
        args = parser.parse_args([command])
        assert args.command == command
        assert args.func is handler
    args = parser.parse_args(["ask", "Can", "I", "run?"])
    assert args.func is cli.cmd_ask
    assert args.question == ["Can", "I", "run?"]


def test_forecast_and_ask_options_parse() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["forecast", "--fixture", "--days", "2", "--json"])
    assert (args.fixture, args.days, args.json) == (True, 2, True)
    args = parser.parse_args(["forecast"])
    assert (args.fixture, args.days) == (False, 4)
    args = parser.parse_args(["ask", "--fixture", "--lang", "kk", "--show-tools", "Бүгін?"])
    assert (args.fixture, args.lang, args.show_tools) == (True, "kk", True)
    args = parser.parse_args(["fetch", "--start", "2024-01-01", "--end", "2024-02-01"])
    assert str(args.start) == "2024-01-01" and str(args.end) == "2024-02-01"


@pytest.mark.parametrize(
    "argv",
    [
        [],  # a subcommand is required
        ["unknown"],
        ["forecast", "--days", "5"],  # beyond D+3
        ["fetch", "--start", "01.01.2024"],  # not an ISO date
        ["ask", "--lang", "de", "hi"],  # unsupported language
        ["ask"],  # question missing
    ],
)
def test_bad_arguments_exit_with_usage_error(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == cli.EXIT_USAGE
    assert "Traceback" not in capsys.readouterr().err


# ================================================================ CLI: fixture forecast


def test_fixture_forecast_prints_the_fixture_numbers(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["forecast", "--fixture"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "FIXTURE DEMO WORLD" in out
    assert f"today: {WORLD['today']}" in out
    for row in WORLD["forecast"]:
        assert row["date"] in out
        assert f"{row['p50']:.1f}" in out
        assert f"{row['p10']:.1f} - {row['p90']:.1f}" in out
    assert "Very Unhealthy" in out  # D+1 = 138.2 µg/m³
    assert "CAMS" in out


def test_fixture_forecast_json_matches_world(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["forecast", "--fixture", "--days", "2", "--json"]) == cli.EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["today"] == WORLD["today"]
    assert result["based_on_data_until"] == WORLD["forecast_origin"]
    assert [r["lead"] for r in result["forecast"]] == ["D+0", "D+1"]
    for record, row in zip(result["forecast"], WORLD["forecast"]):
        assert record["pm25"] == row["p50"]
        assert record["interval_10_90"]["low"]["pm25"] == row["p10"]
        assert record["interval_10_90"]["high"]["pm25"] == row["p90"]


def test_fixture_ask_uses_the_agent_and_shows_tools(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_provider", _run_tomorrow_script)
    assert cli.main(["ask", "--fixture", "--show-tools", "Can I run tomorrow?"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "avoid running tomorrow" in out
    assert "status: answered" in out
    assert f"{FORECAST_TOOL}(" in out and f"{GUIDANCE_TOOL}(" in out


# ================================================================ CLI: clean errors


def test_train_without_fetched_data_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = tmp_path / "model.joblib"
    code = cli.main(["train", "--data", str(tmp_path / "missing.csv"), "--model", str(model)])
    captured = capsys.readouterr()
    assert code == cli.EXIT_ERROR
    assert captured.err.startswith("error: no cached dataset")
    assert "python -m airq fetch" in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    assert not model.exists()


def test_ask_without_llm_settings_fails_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["ask", "--fixture", "Can I run tomorrow?"])
    err = capsys.readouterr().err
    assert code == cli.EXIT_ERROR
    assert err.startswith("error:") and ".env.example" in err
    assert "Traceback" not in err


def test_live_forecast_without_data_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["forecast", "--data", str(tmp_path / "none.csv"), "--model", str(tmp_path / "none.joblib")])
    err = capsys.readouterr().err
    assert code == cli.EXIT_ERROR
    assert err.startswith("error: forecast unavailable [data_unavailable]")


def test_eval_agent_merge_needs_no_llm_settings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A one-question set and one part per system: the CLI merges them without `.env`."""
    from airq.agent.loop import ANSWERED, AgentResult
    from airq.evaluation import agent_eval as ev

    question = next(q for q in ev.load_questions() if q.expected_outcome == "abstain_out_of_range")
    line = next(l for l in ev.QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if f'"{question.id}"' in l)
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(line + "\n", encoding="utf-8")
    parts = []
    for system in ev.SYSTEMS:
        result = AgentResult(question=question.question, answer="I can only forecast up to D+3.",
                             status=ANSWERED, language=question.lang)
        rows = [ev.score_answer(question, system, result)]
        parts.append(tmp_path / f"part_{system}")
        ev.export_results(rows, ev.summarize(rows, {"model": "m"}), parts[-1])

    out = tmp_path / "merged"
    argv = ["eval-agent", "--questions", str(questions_path), "--out", str(out), "--merge", *map(str, parts)]
    assert cli.main(argv) == cli.EXIT_OK
    summary = json.loads((out / "agent_eval_summary.json").read_text(encoding="utf-8"))
    assert list(summary["systems"]) == list(ev.SYSTEMS) and summary["meta"]["model"] == "m"

    assert cli.main([*argv, str(tmp_path / "nope")]) == cli.EXIT_ERROR
    assert "result folder(s) not found" in capsys.readouterr().err


# ================================================================ Streamlit app: helpers


def _load_app_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("almaty_air_app", APP_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chart_has_history_forecast_band_and_who_line() -> None:
    app = _load_app_module()
    from airq.agent import execute_tool
    from airq.agent.tools import HISTORY_TOOL
    from airq.evaluation.agent_eval import build_context

    ctx = build_context(WORLD)
    forecast = execute_tool(FORECAST_TOOL, {"days": 4}, ctx)
    history = execute_tool(HISTORY_TOOL, {"days": 21}, ctx)
    fig = app.forecast_figure(history, forecast)
    ax = fig.axes[0]
    labels = ax.get_legend_handles_labels()[1]
    assert "Observed daily mean (CAMS)" in labels
    assert "Forecast median (p50)" in labels
    assert "Forecast 10–90 % range" in labels
    assert any(label.startswith("WHO 24-h guideline") for label in labels)
    assert ax.collections, "the uncertainty band is drawn"
    observed = next(line for line in ax.get_lines() if line.get_label().startswith("Observed"))
    assert len(observed.get_ydata()) == 21


def test_category_badge_names_the_category() -> None:
    app = _load_app_module()
    assert app.category_badge(None) == "—"
    badge = app.category_badge("Very Unhealthy", 214)
    assert "AQI 214 · Very Unhealthy" in badge
    assert app.AQI_COLORS["Very Unhealthy"] in badge


# ================================================================ Streamlit app: Demo mode rendering


def _app_test() -> Any:
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP_PATH), default_timeout=60)


def _all_markdown(at: Any) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_demo_mode_renders_cards_chart_and_disclaimers() -> None:
    at = _app_test().run()
    assert not at.exception
    assert at.title[0].value.endswith("Almaty Air")
    assert at.sidebar.radio[0].value.startswith("Demo")
    assert "Demo mode" in at.warning[0].value
    metrics = [m.value for m in at.metric]
    assert metrics == [f"{row['p50']:.1f} µg/m³" for row in WORLD["forecast"]]
    captions = "\n".join(c.value for c in at.caption)
    assert f"10–90 %: {WORLD['forecast'][1]['p10']:.1f} – {WORLD['forecast'][1]['p90']:.1f} µg/m³" in captions
    assert "AQI 214 · Very Unhealthy" in _all_markdown(at)
    disclaimer = at.info[0].value
    assert "CAMS" in disclaimer and "not medical advice" in disclaimer and "estimates" in disclaimer
    assert not at.error


def test_demo_mode_chat_is_disabled_without_llm_settings() -> None:
    at = _app_test().run()
    assert not at.exception
    assert at.chat_input[0].disabled
    assert any("LLM_BASE_URL" in i.value for i in at.info)


def test_demo_mode_chat_shows_answer_tool_calls_and_verdict() -> None:
    at = _app_test()
    at.session_state["llm_provider"] = _run_tomorrow_script()
    at.run()
    at.chat_input[0].set_value("Can I run tomorrow?").run()
    assert not at.exception
    text = _all_markdown(at)
    assert "avoid running tomorrow" in text
    assert "Guidance verdict" in text and "Avoid" in text
    assert at.expander[0].label.startswith("Tool calls (2)")
    assert len(at.session_state["chat"]) == 2
