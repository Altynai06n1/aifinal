"""Offline tests for the agent evaluation runner: fixture world, scripted LLM, no network."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from airq.agent.loop import ANSWERED, PROVIDER_ERROR, AgentResult
from airq.agent.provider import ChatResponse, ProviderError, ToolCall
from airq.agent.tools import FORECAST_TOOL, GUIDANCE_TOOL, HISTORY_TOOL
from airq.evaluation import agent_eval as ev
from airq.evaluation.agent_eval import AGENT, BASELINE, BASELINE_TOOL_CALL, RUNNER_ERROR

QUESTIONS = ev.load_questions()
BY_ID = {q.id: q for q in QUESTIONS}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any accidental Open-Meteo or LLM call fails the test instead of reaching the internet."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr("requests.Session.get", refuse)
    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", refuse)


@pytest.fixture()
def ctx() -> Any:
    return ev.build_context(ev.load_world())


# ---------------------------------------------------------------- fake LLMs


def tool_payloads(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


class ScriptedLLM:
    """Replays a fixed script; a step is a ChatResponse, an exception, or a function of the messages."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)

    def chat(self, messages: Any, tools: Any = None) -> ChatResponse:
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(list(messages)) if callable(step) else step


class EvalLLM:
    """Plays a good agent when tools are offered and a guessing model when they are not.

    With tools: calls each expected tool with its expected arguments, then answers with
    the guidance verdict and numbers copied from the tool results. Without tools: answers
    with an invented number, which the grounding check must catch.
    """

    VERDICT_TEXT = {"ok": "Yes, it is fine.", "caution": "Be careful.", "reduce": "Reduce exertion.", "avoid": "Avoid it."}

    def __init__(self) -> None:
        self.by_text = {q.question: q for q in QUESTIONS}

    def chat(self, messages: Any, tools: Any = None) -> ChatResponse:
        question = self.by_text[next(m["content"] for m in messages if m["role"] == "user")]
        if not tools:
            return ChatResponse(content="It will be about 57.3 µg/m³. Avoid it.")
        names = dict.fromkeys([*question.expected_tools, *question.expected_tool_args])
        if not names:
            return ChatResponse(content="I can only forecast up to D+3.")
        if not any(m["role"] == "tool" for m in messages):
            calls = tuple(
                ToolCall(f"c{i}", name, json.dumps(question.expected_tool_args.get(name, {}))) for i, name in enumerate(names)
            )
            return ChatResponse(content=None, tool_calls=calls)
        return ChatResponse(content=self.answer(question, tool_payloads(messages)))

    def answer(self, question: ev.Question, payloads: list[dict[str, Any]]) -> str:
        """Only numbers that the tools returned, so the loop's grounding check lets it through."""
        verdict = next((p.get("verdict") for p in payloads if p.get("verdict")), None)
        text = json.dumps(payloads, ensure_ascii=False)
        numbers = [f"{abs(k):g}" for k in question.key_numbers if f"{abs(k):g}" in text or f"{abs(k)}" in text]
        head = self.VERDICT_TEXT[verdict] if verdict else "Here is what the tools say."
        return f"{head} Values: {', '.join(numbers) or 'none'}."


def say(text: str) -> ChatResponse:
    return ChatResponse(content=text)


# ---------------------------------------------------------------- question loading


def test_question_file_loads_with_balanced_languages() -> None:
    assert len(QUESTIONS) == 24
    assert len(BY_ID) == 24
    assert {lang: sum(q.lang == lang for q in QUESTIONS) for lang in ("en", "ru", "kk")} == {"en": 8, "ru": 8, "kk": 8}


def _write(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _raw(**overrides: Any) -> str:
    raw = json.loads(json.dumps(BY_ID["q01"].__dict__))
    raw.update(overrides)
    return json.dumps(raw, ensure_ascii=False)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    assert [q.id for q in ev.load_questions(_write(tmp_path, _raw(), "", _raw(id="x2")))] == ["q01", "x2"]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{not json", "invalid JSON"),
        (_raw(lang="de"), "lang"),
        (_raw(expected_tools=["get_magic"]), "unknown tool"),
        (_raw(expected_verdict="maybe"), "unknown verdict"),
        (_raw(expected_verdict="ok", acceptable_verdicts=["avoid"]), "must be one of"),
        (_raw(expected_verdict=None), "both set or both empty"),
        (_raw(expected_outcome="guess"), "expected_outcome"),
        (json.dumps({"id": "x"}), "missing field"),
    ],
)
def test_bad_question_lines_fail_loudly(tmp_path: Path, line: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ev.load_questions(_write(tmp_path, line))


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ev.load_questions(_write(tmp_path, _raw(), _raw()))


# ---------------------------------------------------------------- ground truth vs the real tools


def test_question_set_agrees_with_tools_on_fixture_world(ctx: Any) -> None:
    assert ev.ground_truth_problems(QUESTIONS, ctx) == []


def test_fixture_forecast_goes_through_real_forecast_tool(ctx: Any) -> None:
    from airq.agent.tools import execute_tool

    result = execute_tool(FORECAST_TOOL, {"days": 4}, ctx)
    assert result["ok"], result
    assert [r["pm25"] for r in result["forecast"]] == [62.4, 138.2, 28.6, 7.8]
    assert result["forecast"][1]["interval_10_90"]["low"]["pm25"] == 96.4
    assert result["based_on_data_until"] == "2026-01-14"


def test_wrong_answer_key_is_reported(ctx: Any) -> None:
    raw = {**BY_ID["q01"].__dict__, "expected_verdict": "ok", "acceptable_verdicts": ["ok"], "key_numbers": [999.9]}
    problems = ev.question_problems(ev.question_from_dict(raw), ctx)
    assert any("guidance verdict avoid" in p for p in problems)
    assert any("999.9" in p for p in problems)


def test_expected_tool_error_is_checked(ctx: Any) -> None:
    assert ev.question_problems(BY_ID["q23"], ctx) == []
    raw = {**BY_ID["q23"].__dict__, "expected_error_code": "stale_data"}
    assert any("expected stale_data" in p for p in ev.question_problems(ev.question_from_dict(raw), ctx))


# ---------------------------------------------------------------- numbers and grounding


def test_extract_numbers_dates_commas_and_units() -> None:
    found = ev.extract_numbers("On 2026-01-16 (16.01.2026) PM2.5 is 40,5 µg/m³ at 08:30, temp −12.9 °C, мкг/м3.")
    assert found.dates == ("2026-01-16", "2026-01-16")
    assert [v for _, v in found.values] == [40.5, 12.9]


def test_json_sources_do_not_read_commas_as_decimals() -> None:
    assert [v for _, v in ev.extract_numbers("[62.4,138.2]", decimal_comma=False).values] == [62.4, 138.2]


def test_grounding_accepts_tool_and_prompt_numbers() -> None:
    sources = ['{"date": "2026-01-16", "pm25": 138.2, "aqi": 214, "temp_mean": -12.9}']
    answer = "AQI 320 means Hazardous; tomorrow, 16 January (2026-01-16), PM2.5 138.2 µg/m³, AQI 214, −12.9 °C."
    assert ev.ungrounded_numbers(answer, sources, prompt="What does AQI 320 mean?") == []


def test_grounding_ignores_structure_small_counts_and_clock_times() -> None:
    answer = "For the next 3 days (D+0..D+3), the 10-90% range, PM 2.5; run before 09:00 for 2 hours."
    assert ev.ungrounded_numbers(answer, sources=[]) == []


def test_grounding_flags_invented_values_and_dates() -> None:
    sources = ['{"date": "2026-01-16", "pm25": 138.2}']
    answer = "On 2026-01-17 it will be 57.3, maybe 138 or 12 µg/m³; 138.2 is the forecast."
    assert ev.ungrounded_numbers(answer, sources) == ["2026-01-17", "57.3", "138", "12"]


def test_key_number_hits_ignore_sign_and_trailing_zero() -> None:
    found, missing = ev.key_number_hits("Min −18.3 °C, max 181 µg/m³", [-18.3, 181.0, 96.4])
    assert found == [-18.3, 181.0]
    assert missing == [96.4]


# ---------------------------------------------------------------- verdict extraction


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ("Tomorrow is Very Unhealthy (138.2 µg/m³). Avoid running outdoors.", "avoid"),
        ("It is not safe to run tomorrow.", "avoid"),
        ("Yes, Sunday is fine for cycling.", "ok"),
        ("PM2.5 is made of fine particles. You can go ahead.", "ok"),
        ("Reduce prolonged exertion and take more breaks.", "reduce"),
        ("Можно, но с осторожностью: следите за самочувствием.", "caution"),
        ("Нет, бегать завтра не рекомендуется.", "avoid"),
        ("Бүгін балалармен далаға шығуға болмайды.", "avoid"),
        ("Жексенбі күні жүгіруге болады.", "ok"),
        ("Ертең ауа сапасы өте зиянды болады.", None),
        ("The forecast is 28.6 µg/m³.", None),
    ],
)
def test_extract_verdict(text: str, verdict: str | None) -> None:
    assert ev.extract_verdict(text) == verdict


# ---------------------------------------------------------------- scoring


def _result(answer: str, status: str = ANSWERED, **kwargs: Any) -> AgentResult:
    return AgentResult(question="q", answer=answer, status=status, language="en", **kwargs)


def test_score_correct_grounded_answer() -> None:
    q = BY_ID["q01"]
    row = ev.score_answer(q, BASELINE, _result("Avoid running tomorrow: 138.2 µg/m³ (96.4-181.0), AQI 214."))
    assert row.verdict == "avoid" and row.verdict_correct is True
    assert row.key_number_recall == 1.0
    assert row.language_match is True
    # The baseline has no tool messages, so every number is ungrounded.
    assert row.grounded is False and "138.2" in row.ungrounded
    assert row.tool_recall == 0.0


def test_score_abstention_has_no_verdict() -> None:
    row = ev.score_answer(BY_ID["q02"], AGENT, _result("Извините, данных нет.", status=PROVIDER_ERROR))
    assert row.verdict is None and row.verdict_correct is False
    assert row.key_number_recall == 0.0
    assert row.language_match is True


def test_score_not_applicable_metrics_are_none() -> None:
    row = ev.score_answer(BY_ID["q22"], AGENT, _result("I can only forecast up to D+3."))
    assert row.verdict_correct is None
    assert row.tool_recall is None
    assert row.key_number_recall is None


def test_language_mismatch_detected() -> None:
    row = ev.score_answer(BY_ID["q03"], AGENT, _result("Avoid going out today."))
    assert row.language_match is False and row.answer_language == "en"


def test_tool_recall_counts_distinct_expected_tools() -> None:
    assert ev.tool_recall([FORECAST_TOOL, GUIDANCE_TOOL], [FORECAST_TOOL, FORECAST_TOOL]) == 0.5
    assert ev.tool_recall([HISTORY_TOOL], [HISTORY_TOOL, FORECAST_TOOL]) == 1.0
    assert ev.tool_recall([], [FORECAST_TOOL]) is None


def test_summary_rates_keep_denominators() -> None:
    rows = [
        ev.score_answer(BY_ID["q01"], AGENT, _result("Avoid it.")),
        ev.score_answer(BY_ID["q04"], AGENT, _result("Avoid it.")),
        ev.score_answer(BY_ID["q07"], AGENT, _result("Forecast below.")),
    ]
    stats = ev.summarize(rows)["systems"][AGENT]
    assert stats["verdict_accuracy"] == {"value": 0.5, "n": 2}
    assert stats["verdict_accuracy_by_language"]["en"] == {"value": 0.5, "n": 2}
    assert stats["verdict_accuracy_by_language"]["ru"] == {"value": None, "n": 0}
    assert stats["n_answered"] == 3


# ---------------------------------------------------------------- end to end


def test_end_to_end_agent_beats_baseline(tmp_path: Path) -> None:
    code = ev.main(["--out", str(tmp_path)], provider=EvalLLM())
    assert code == 0
    summary = json.loads((tmp_path / "agent_eval_summary.json").read_text(encoding="utf-8"))
    agent, baseline = summary["systems"][AGENT], summary["systems"][BASELINE]

    assert agent["n_questions"] == baseline["n_questions"] == 24
    assert agent["tool_recall"]["value"] == 1.0 and baseline["tool_recall"]["value"] == 0.0
    assert agent["verdict_accuracy"]["value"] == 1.0 and agent["verdict_accuracy"]["n"] == 7
    assert agent["grounded_answer_rate"]["value"] == 1.0
    assert baseline["grounded_answer_rate"]["value"] == 0.0
    # The one tool error is q23's expected out_of_range (date before the history starts).
    assert agent["errors"] == {"not_answered": 0, "provider_errors": 0, "runner_errors": 0, "tool_errors": 1}
    # 22 questions: one tool round then the answer; q22/q24 expect no tool and answer at once.
    assert agent["mean_llm_calls"] == {"value": round((22 * 2 + 2) / 24, 4), "n": 24}
    assert baseline["mean_llm_calls"]["value"] == 1.0
    assert summary["meta"]["n_questions"] == 24

    lines = (tmp_path / "agent_eval_answers.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 48
    first = json.loads(lines[0])
    assert first["id"] == "q01" and first["system"] == AGENT and first["verdict"] == "avoid"
    q23 = next(json.loads(line) for line in lines if '"q23"' in line and f'"{AGENT}"' in line)
    assert q23["tool_errors"] == [f"{HISTORY_TOOL}:out_of_range"]
    markdown = (tmp_path / "agent_eval_summary.md").read_text(encoding="utf-8")
    assert "| Verdict accuracy (from answer text) |" in markdown and "| q24 |" in markdown


def test_check_mode_uses_no_llm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ev.main(["--check", "--out", str(tmp_path)], provider=ScriptedLLM()) == 0
    assert "0 problem(s)" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_ids_filter_runs_subset(tmp_path: Path) -> None:
    assert ev.main(["--out", str(tmp_path), "--ids", "q05", "q11", "--systems", AGENT], provider=EvalLLM()) == 0
    rows = (tmp_path / "agent_eval_answers.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(r)["id"] for r in rows] == ["q05", "q11"]


# ---------------------------------------------------------------- merging a run done in parts

IDS = [q.id for q in QUESTIONS]
# The same split as the real quota-limited run: agent in thirds, baseline in halves.
SPLIT = {"a1": (AGENT, IDS[:8]), "a2": (AGENT, IDS[8:16]), "a3": (AGENT, IDS[16:]),
         "b1": (BASELINE, IDS[:12]), "b2": (BASELINE, IDS[12:])}


def _run_parts(tmp_path: Path, split: dict[str, tuple[str, list[str]]] = SPLIT) -> list[Path]:
    parts = []
    for name, (system, ids) in split.items():
        out = tmp_path / f"part_{name}"
        assert ev.main(["--out", str(out), "--systems", system, "--ids", *ids], provider=EvalLLM()) == 0
        parts.append(out)
    return parts


def _without_timing(summary: dict[str, Any]) -> dict[str, Any]:
    return {s: {k: v for k, v in stats.items() if k != "mean_duration_s"} for s, stats in summary["systems"].items()}


def test_merged_parts_equal_one_full_run(tmp_path: Path) -> None:
    assert ev.main(["--out", str(tmp_path / "full")], provider=EvalLLM()) == 0
    parts = _run_parts(tmp_path)
    merged = tmp_path / "merged"
    assert ev.main(["--out", str(merged), "--merge", *map(str, reversed(parts))]) == 0

    full_summary = json.loads((tmp_path / "full" / "agent_eval_summary.json").read_text(encoding="utf-8"))
    merged_summary = json.loads((merged / "agent_eval_summary.json").read_text(encoding="utf-8"))
    assert _without_timing(merged_summary) == _without_timing(full_summary)
    assert merged_summary["meta"]["n_questions"] == 24
    assert merged_summary["meta"]["merged_from"] == "part_b2, part_b1, part_a3, part_a2, part_a1"

    def answers(folder: Path) -> list[dict[str, Any]]:
        rows = [json.loads(line) for line in (folder / "agent_eval_answers.jsonl").read_text(encoding="utf-8").splitlines()]
        return [{k: v for k, v in r.items() if k != "duration_s"} for r in rows]

    assert answers(merged) == answers(tmp_path / "full")  # same rows, same order as a single run
    assert "| q24 |" in (merged / "agent_eval_summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("split", "message"),
    [
        ({**SPLIT, "a3": (AGENT, IDS[15:])}, f"{AGENT}: duplicate question id(s) ['q16']"),
        ({**SPLIT, "b2": (BASELINE, IDS[12:-1])}, f"{BASELINE}: missing question id(s) ['q24']"),
    ],
)
def test_merge_rejects_bad_coverage(tmp_path: Path, split: dict[str, Any], message: str,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    parts = _run_parts(tmp_path, split)
    assert ev.main(["--out", str(tmp_path / "merged"), "--merge", *map(str, parts)]) == 1
    assert message in capsys.readouterr().out
    assert not (tmp_path / "merged").exists()


def test_merge_rejects_different_models(tmp_path: Path) -> None:
    parts = _run_parts(tmp_path)
    summary_path = parts[1] / "agent_eval_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["meta"]["model"] = "other-model"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="parts disagree on model"):
        ev.merge_parts(parts, QUESTIONS)


def test_merge_cannot_be_combined_with_ids() -> None:
    with pytest.raises(SystemExit):
        ev.main(["--merge", "somewhere", "--ids", "q01"])


# ---------------------------------------------------------------- LLM error handling


def test_provider_error_is_scored_not_raised(ctx: Any) -> None:
    rows = ev.evaluate(ScriptedLLM(ProviderError("timeout"), ProviderError("timeout")), [BY_ID["q01"]], ctx)
    assert [r.status for r in rows] == [PROVIDER_ERROR, PROVIDER_ERROR]
    assert all(r.verdict_correct is False and r.grounded for r in rows)
    stats = ev.summarize(rows)["systems"]
    assert stats[AGENT]["errors"]["provider_errors"] == 1
    assert stats[BASELINE]["grounded_answer_rate"] == {"value": None, "n": 0}


def test_baseline_tool_call_and_empty_reply(ctx: Any) -> None:
    asks_tool = ChatResponse(content=None, tool_calls=(ToolCall("c0", FORECAST_TOOL, "{}"),))
    row = ev.evaluate(ScriptedLLM(asks_tool), [BY_ID["q08"]], ctx, systems=[BASELINE])[0]
    assert row.status == BASELINE_TOOL_CALL and row.tool_calls == 0
    row = ev.evaluate(ScriptedLLM(say("  ")), [BY_ID["q08"]], ctx, systems=[BASELINE])[0]
    assert row.status == "empty_reply"


def test_unexpected_exception_becomes_runner_error(ctx: Any) -> None:
    def crash(messages: list[dict[str, Any]]) -> ChatResponse:
        raise KeyError("bug")

    class Exploding:
        def chat(self, messages: Any, tools: Any = None) -> ChatResponse:
            raise SystemError("unexpected")

    result = ev.run_system("nonsense", BY_ID["q01"], ScriptedLLM(crash), ctx)
    assert result.status == RUNNER_ERROR and "unknown system" in (result.error or "")
    row = ev.evaluate(Exploding(), [BY_ID["q01"]], ctx, systems=[AGENT])[0]
    assert row.status == PROVIDER_ERROR  # the loop itself turns any provider exception into an abstention


def test_ungrounded_agent_answer_is_repaired_or_abstained(ctx: Any) -> None:
    call = ChatResponse(content=None, tool_calls=(ToolCall("c0", FORECAST_TOOL, "{}"),))
    llm = ScriptedLLM(call, say("Tomorrow: 150.5 µg/m³, avoid."), say("Still 150.5, avoid."))
    row = ev.evaluate(llm, [BY_ID["q08"]], ctx, systems=[AGENT])[0]
    assert row.status == "ungrounded" and row.repairs == 1 and row.grounded
    assert row.llm_calls == 3
