"""Agent evaluation: the tool-using agent vs the same LLM without tools, on a fixed question set.

Why this module exists: PLAN.md promises that the agent answers better than the bare
LLM *because* it uses tools, and that it never invents numbers. Both claims need the
same questions, the same offline world and the same scoring for both systems, so a
difference in the scores can only come from the tools.

The world is `eval/fixture_world.json` (synthetic, fixed "today"), loaded into a
`ToolContext`, so no network is used except the LLM itself. The questions are
`eval/agent_questions.jsonl`. Scores per answer:
    verdict      activity verdict read from the answer text (ok/caution/reduce/avoid)
    tool recall  share of the expected tools that were called
    grounding    numbers in the answer that appear in no tool result and not in the question
    key numbers  share of the question's key numbers quoted in the answer
    language     answer language == question language

Run (real LLM, settings from the environment / .env):
    python -m airq.evaluation.agent_eval            # both systems, writes results/
    python -m airq.evaluation.agent_eval --check    # offline: question set vs fixture world only
    python -m airq.evaluation.agent_eval --merge results/part_a1 results/part_b1 ...
                                                    # join a run split by an API quota; no LLM
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from airq.agent.loop import ANSWERED, EMPTY_REPLY, PROVIDER_ERROR, STRUCTURAL_NUMBERS, AgentConfig, AgentResult
from airq.agent.loop import grounding_sources, run_agent
from airq.agent.prompts import SUPPORTED_LANGUAGES, detect_language, fallback_text, system_message
from airq.agent.provider import ChatProvider, Message
from airq.agent.tools import GUIDANCE_TOOL, TOOLS, ToolContext, execute_tool
from airq.config import EVAL_DIR, RESULTS_DIR
from airq.model.schema import combine, forecast_rows

QUESTIONS_PATH = EVAL_DIR / "agent_questions.jsonl"
WORLD_PATH = EVAL_DIR / "fixture_world.json"

AGENT = "agent"
BASELINE = "baseline"
SYSTEMS: tuple[str, ...] = (AGENT, BASELINE)

# Strictness order: when one sentence holds several cues, the strictest one is the verdict.
VERDICTS: tuple[str, ...] = ("ok", "caution", "reduce", "avoid")
OUTCOMES = frozenset({"answer", "report_missing", "abstain_out_of_range"})

# Extra statuses, besides the loop's own.
BASELINE_TOOL_CALL = "tool_call_without_tools"
RUNNER_ERROR = "runner_error"

# Whole numbers up to this size are counts in prose ("3 days", "2 hours"), not data.
SMALL_INT_MAX = 10

REQUIRED_FIELDS: tuple[str, ...] = (
    "id", "lang", "type", "question", "target_dates", "expected_outcome", "expected_tools",
    "expected_tool_args", "expected_verdict", "acceptable_verdicts", "expected_category",
    "sensitive", "key_numbers", "expected_error_code",
)


# ---------------------------------------------------------------- question set


@dataclass(frozen=True)
class Question:
    """One line of agent_questions.jsonl, validated; field names match the file."""

    id: str
    lang: str
    type: str
    question: str
    target_dates: tuple[str, ...]
    expected_outcome: str
    expected_tools: tuple[str, ...]
    expected_tool_args: dict[str, dict[str, Any]]
    expected_verdict: str | None
    acceptable_verdicts: tuple[str, ...]
    expected_category: str | None
    sensitive: bool | None
    key_numbers: tuple[float, ...]
    expected_error_code: str | None
    notes: str = ""


def _check_question_fields(raw: Mapping[str, Any], where: str) -> None:
    """A typo in the question file would silently score every answer wrong; fail loudly instead."""
    missing = [k for k in REQUIRED_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"{where}: missing field(s) {missing}")
    if raw["lang"] not in SUPPORTED_LANGUAGES:
        raise ValueError(f"{where}: lang {raw['lang']!r} not in {SUPPORTED_LANGUAGES}")
    if raw["expected_outcome"] not in OUTCOMES:
        raise ValueError(f"{where}: expected_outcome {raw['expected_outcome']!r} not in {sorted(OUTCOMES)}")
    unknown_tools = [t for t in [*raw["expected_tools"], *raw["expected_tool_args"]] if t not in TOOLS]
    if unknown_tools:
        raise ValueError(f"{where}: unknown tool(s) {unknown_tools}")
    bad = [v for v in [raw["expected_verdict"], *raw["acceptable_verdicts"]] if v is not None and v not in VERDICTS]
    if bad:
        raise ValueError(f"{where}: unknown verdict(s) {bad}")
    if (raw["expected_verdict"] is None) != (not raw["acceptable_verdicts"]):
        raise ValueError(f"{where}: expected_verdict and acceptable_verdicts must be both set or both empty")
    if raw["expected_verdict"] is not None and raw["expected_verdict"] not in raw["acceptable_verdicts"]:
        raise ValueError(f"{where}: expected_verdict must be one of acceptable_verdicts")


def question_from_dict(raw: Mapping[str, Any], where: str = "question") -> Question:
    _check_question_fields(raw, where)
    return Question(
        id=str(raw["id"]),
        lang=raw["lang"],
        type=str(raw["type"]),
        question=str(raw["question"]),
        target_dates=tuple(raw["target_dates"]),
        expected_outcome=raw["expected_outcome"],
        expected_tools=tuple(raw["expected_tools"]),
        expected_tool_args={k: dict(v) for k, v in raw["expected_tool_args"].items()},
        expected_verdict=raw["expected_verdict"],
        acceptable_verdicts=tuple(raw["acceptable_verdicts"]),
        expected_category=raw["expected_category"],
        sensitive=raw["sensitive"],
        key_numbers=tuple(float(n) for n in raw["key_numbers"]),
        expected_error_code=raw["expected_error_code"],
        notes=str(raw.get("notes", "")),
    )


def load_questions(path: Path | str = QUESTIONS_PATH) -> list[Question]:
    """One JSON object per line; blank lines are allowed, duplicate ids are not."""
    questions: list[Question] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{Path(path).name}:{number}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: invalid JSON ({exc.msg})") from None
        questions.append(question_from_dict(raw, where))
    ids = [q.id for q in questions]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate question id(s): {duplicates}")
    return questions


# ---------------------------------------------------------------- fixture world


def load_world(path: Path | str = WORLD_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class FixtureForecaster:
    """Replays the fixture's p10/p50/p90 in the real forecaster's output format (q10/pm25/q90).

    It ignores the history it is given: the eval tests the agent, not the model.
    """

    def __init__(self, rows: Sequence[Mapping[str, Any]], trained_until: str | None = None) -> None:
        self.rows = list(rows)
        self.trained_until = pd.Timestamp(trained_until) if trained_until else None

    def predict(
        self,
        daily: pd.DataFrame,
        origins: Iterable[pd.Timestamp | str] | None = None,
        weather_forecast: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        stamps = [pd.Timestamp(o) for o in origins] if origins is not None else [daily.index.max()]
        index = pd.DatetimeIndex(stamps, name="origin")
        parts = []
        for row in self.rows:
            q = np.tile([row["p10"], row["p50"], row["p90"]], (len(index), 1)).astype(float)
            parts.append(forecast_rows(index, int(row["horizon"]), q[:, 1], q))
        return combine(parts)


def _daily_frame(rows: Sequence[Mapping[str, Any]], drop: Sequence[str] = ()) -> pd.DataFrame:
    """Same shape as `load_daily`: DatetimeIndex named "date", float columns (null -> NaN)."""
    frame = pd.DataFrame(list(rows)).drop(columns=list(drop), errors="ignore").set_index("date")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="date")
    return frame.astype(float)


def build_context(world: Mapping[str, Any]) -> ToolContext:
    """The real tools on fixture data: no files, no model, no Open-Meteo."""
    history = _daily_frame(world["history"])
    history.index.freq = "D"
    weather = _daily_frame(world["weather"], drop=("lead",))
    return ToolContext(
        daily=history,
        forecaster=FixtureForecaster(world["forecast"], world.get("model_trained_until")),
        fetch_weather=lambda days: weather.copy(),
        today=date.fromisoformat(world["today"]),
    )


# ---------------------------------------------------------------- numbers and grounding

_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DMY_DATE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}\b")
# A digit glued to a letter, underscore or dot is part of a name (PM2.5, pm25, м3, interval_10_90).
# In JSON a comma only separates values, so "[62.4,138.2]" holds two numbers.
_NUM_DOT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_NUM_DOT_OR_COMMA = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class ExtractedNumbers:
    """Dates are ISO strings; values are (token as written, absolute value)."""

    dates: tuple[str, ...]
    values: tuple[tuple[str, float], ...]


def _dmy_to_iso(match: re.Match[str]) -> str:
    """15.01.2026 -> 2026-01-15, so it can be checked against ISO dates from the tools."""
    day, month, year = (int(g) for g in match.groups())
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return match.group(0)


def extract_numbers(text: str, decimal_comma: bool = True) -> ExtractedNumbers:
    """Dates first, then clock times removed, then plain numbers.

    Absolute values: tools write -12.9, answers write "минус 12.9" or "−12.9".
    `decimal_comma` reads "40,5" as 40.5 (ru/kk prose); JSON sources must use False.
    """
    dates = [*_ISO_DATE.findall(text), *(_dmy_to_iso(m) for m in _DMY_DATE.finditer(text))]
    rest = _CLOCK.sub(" ", _DMY_DATE.sub(" ", _ISO_DATE.sub(" ", text)))
    pattern = _NUM_DOT_OR_COMMA if decimal_comma else _NUM_DOT
    values = [(tok, round(float(tok.replace(",", ".")), 6)) for tok in pattern.findall(rest)]
    return ExtractedNumbers(tuple(dates), tuple(values))


def known_numbers(sources: Iterable[str], prompt: str = "") -> tuple[set[float], set[str]]:
    """Values and dates the answer may quote: from tool results and from the user's own question.

    Year, month and day of every known date count as known, so "16 января" is grounded
    when a tool returned 2026-01-16.
    """
    found = [extract_numbers(s, decimal_comma=False) for s in sources]
    found.append(extract_numbers(prompt, decimal_comma=True))
    dates = {d for f in found for d in f.dates}
    values = {v for f in found for _, v in f.values}
    for iso in dates:
        if _ISO_DATE.fullmatch(iso):
            values.update(float(part) for part in iso.split("-"))
    return values, dates


def _is_small_count(token: str, limit: int) -> bool:
    return token.isdigit() and int(token) <= limit


def ungrounded_numbers(
    answer: str, sources: Iterable[str], prompt: str = "", small_int_max: int = SMALL_INT_MAX
) -> list[str]:
    """Tokens in `answer` that no source supports, in order of appearance, without repeats.

    Not flagged: numbers from the prompt's structure (D+0..D+3, 10/90 %, PM 2.5), small
    whole-number counts, clock times and numbers glued to letters (units, PM2.5).
    """
    values, dates = known_numbers(sources, prompt)
    found = extract_numbers(answer)
    missing = [d for d in found.dates if d not in dates]
    for token, value in found.values:
        if value in values or value in STRUCTURAL_NUMBERS or _is_small_count(token, small_int_max):
            continue
        missing.append(token)
    return list(dict.fromkeys(missing))


def key_number_hits(answer: str, key_numbers: Sequence[float]) -> tuple[list[float], list[float]]:
    """(found, missing): which of the question's key numbers the answer quotes, sign ignored."""
    quoted = {v for _, v in extract_numbers(answer).values}
    found = [k for k in key_numbers if round(abs(k), 6) in quoted]
    missing = [k for k in key_numbers if round(abs(k), 6) not in quoted]
    return found, missing


# ---------------------------------------------------------------- verdict from text

# Cue phrases per verdict, all languages in one pattern (an answer in the wrong language
# still gets its verdict read). Heuristic by design: the manual rubric (eval/rubric.md)
# covers what keywords cannot. Russian and Kazakh cues: TO VERIFY with a native speaker.
_KK_INFINITIVE = r"\w+(?:уге|уға|юге|юға|ге|ға)"
_VERDICT_CUES: dict[str, tuple[str, ...]] = {
    "avoid": (
        r"\bavoid", r"\bstay (?:indoors|inside|at home)", r"\bnot (?:safe|recommended|advisable|a good idea)",
        r"\bunsafe\b", r"\bshould(?:n't| not)\b", r"\b(?:don't|do not) (?:go|run|exercise|cycle|walk|play)",
        r"\bbetter not\b", r"\breschedule",
        r"\bнельзя\b", r"\bизбега", r"\bне рекоменд", r"\bне стоит\b", r"\bне следует\b", r"\bне советую",
        r"\bлучше не\b", r"\bнебезопасно\b", r"\bне безопасно\b", r"\bоставайтесь дома",
        _KK_INFINITIVE + r"\s+болмайды", r"\bбармаңыз", r"\bшықпаңыз", r"ұсынылмайды", r"\bаулақ",
        r"\bжарамайды", r"\bжөн емес",
    ),
    "reduce": (
        r"\breduc", r"\blimit (?:your|the|outdoor|prolonged|time)", r"\bcut (?:back|down)",
        r"\btake (?:more |frequent )?breaks", r"\blighter\b",
        r"\bсократ", r"\bограничь", r"\bограничить", r"\bуменьш", r"\bснизьте", r"\bснизить нагрузку",
        r"\bазайт", r"\bқысқарт", r"\bшектең",
    ),
    "caution": (
        r"\bcaution", r"\bcareful", r"\bwatch for (?:any )?symptoms", r"\bshorter\b", r"\bless intense",
        r"\bосторожн", r"\bследите за самочувств", r"\bвнимательн",
        r"\bабай бол", r"\bсақ бол", r"\bсақтық",
    ),
    "ok": (
        r"\bfine\b(?!\s+(?:particle|particulate|dust))", r"\bsafe\b", r"\bok(?:ay)?\b", r"\bgo ahead\b",
        r"\bgood to go\b", r"\bno problem",
        r"\bможно\b", r"\bбезопасно\b", r"\bподходит\b", r"\bнормально\b",
        _KK_INFINITIVE + r"\s+болады", r"\bқауіпсіз", r"\bжарайды",
    ),
}
_CUE_PATTERNS: dict[str, re.Pattern[str]] = {
    verdict: re.compile("|".join(cues), re.IGNORECASE) for verdict, cues in _VERDICT_CUES.items()
}
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")


def extract_verdict(answer: str) -> str | None:
    """Verdict of the first sentence that has any cue; the prompt says "lead with the practical answer".

    Inside that sentence the strictest cue wins, so "Можно, но с осторожностью" is caution
    and "not safe" (which also contains "safe") is avoid.
    """
    for sentence in _SENTENCE_END.split(answer):
        hits = [v for v in VERDICTS if _CUE_PATTERNS[v].search(sentence)]
        if hits:
            return max(hits, key=VERDICTS.index)
    return None


def tool_verdict(result: AgentResult) -> str | None:
    """The verdict the guidance tool returned last; a diagnostic, since the user reads the text."""
    verdicts = [r.result.get("verdict") for r in result.tool_calls if r.name == GUIDANCE_TOOL and r.ok]
    verdicts = [v for v in verdicts if v]
    return verdicts[-1] if verdicts else None


# ---------------------------------------------------------------- ground-truth checks


def _tool_outputs(question: Question, ctx: ToolContext) -> dict[str, dict[str, Any]]:
    """Each expected tool run with its expected arguments (or none), as the agent ideally would."""
    tools = dict.fromkeys([*question.expected_tools, *question.expected_tool_args])
    return {tool: execute_tool(tool, question.expected_tool_args.get(tool, {}), ctx) for tool in tools}


def _record_categories(outputs: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """date -> AQI category from every forecast/history record in the tool outputs."""
    categories: dict[str, str] = {}
    for output in outputs.values():
        for record in [*output.get("forecast", []), *output.get("days", [])]:
            if record.get("category"):
                categories[record["date"]] = record["category"]
    return categories


def question_problems(question: Question, ctx: ToolContext) -> list[str]:
    """Why this question's expectations disagree with the tools on the fixture world (empty = fine)."""
    tag = question.id
    problems: list[str] = []
    if detect_language(question.question) != question.lang:
        problems.append(f"{tag}: question text is detected as {detect_language(question.question)}, not {question.lang}")
    outputs = _tool_outputs(question, ctx)
    for tool, output in outputs.items():
        code = (output.get("error") or {}).get("code")
        if question.expected_error_code and tool in question.expected_tool_args:
            if code != question.expected_error_code:
                problems.append(f"{tag}: {tool} gave error {code}, expected {question.expected_error_code}")
        elif not output.get("ok"):
            problems.append(f"{tag}: {tool} failed with {code}")
    guidance = outputs.get(GUIDANCE_TOOL, {})
    if guidance.get("verdict") is not None:
        if guidance["verdict"] != question.expected_verdict:
            problems.append(f"{tag}: guidance verdict {guidance['verdict']}, expected {question.expected_verdict}")
        if guidance["level"]["category"] != question.expected_category:
            problems.append(f"{tag}: guidance category {guidance['level']['category']}, expected {question.expected_category}")
    elif question.expected_category and len(question.target_dates) == 1:
        actual = _record_categories(outputs).get(question.target_dates[0])
        if actual != question.expected_category:
            problems.append(f"{tag}: category for {question.target_dates[0]} is {actual}, expected {question.expected_category}")
    known, _ = known_numbers([json.dumps(o, ensure_ascii=False) for o in outputs.values()], question.question)
    absent = [k for k in question.key_numbers if round(abs(k), 6) not in known]
    if absent:
        problems.append(f"{tag}: key numbers {absent} appear in no expected tool output")
    return problems


def ground_truth_problems(questions: Sequence[Question], ctx: ToolContext) -> list[str]:
    """Run before spending LLM calls: a wrong answer key makes every score meaningless."""
    return [p for q in questions for p in question_problems(q, ctx)]


# ---------------------------------------------------------------- running the two systems


def _set_abstained(result: AgentResult, status: str, error: str) -> AgentResult:
    """Same fixed, number-free reply the agent loop uses, so abstentions score alike."""
    result.status, result.error = status, error
    result.answer = fallback_text("data_unavailable", result.language)
    return result


def run_no_tools_baseline(question: str, provider: ChatProvider, system_prompt: Message | None = None) -> AgentResult:
    """One LLM call, same system prompt, no tools offered: the baseline from PLAN.md.

    No grounding repair either, so the score shows what the bare model says.
    """
    result = AgentResult(question=question, answer="", status="", language=detect_language(question))
    messages = [dict(system_prompt or system_message(None)), {"role": "user", "content": question}]
    result.messages = messages
    try:
        reply = provider.chat(messages, None)
    except Exception as exc:  # noqa: BLE001 - a failed call is a scored outcome, not a crash
        return _set_abstained(result, PROVIDER_ERROR, f"{type(exc).__name__}: {exc}")
    result.llm_calls, result.usage = 1, dict(reply.usage or {})
    if reply.tool_calls:
        return _set_abstained(result, BASELINE_TOOL_CALL, "model asked for a tool although none was offered")
    text = (reply.content or "").strip()
    if not text:
        return _set_abstained(result, EMPTY_REPLY, f"empty reply (finish_reason={reply.finish_reason})")
    result.status, result.answer = ANSWERED, text
    messages.append({"role": "assistant", "content": text})
    return result


def run_system(
    system: str, question: Question, provider: ChatProvider, ctx: ToolContext, config: AgentConfig | None = None
) -> AgentResult:
    """Never raises: a bug in one case is recorded as RUNNER_ERROR and the run goes on."""
    try:
        if system == AGENT:
            return run_agent(question.question, provider, ctx, config=config)
        if system == BASELINE:
            return run_no_tools_baseline(question.question, provider)
        raise ValueError(f"unknown system {system!r}; expected one of {SYSTEMS}")
    except Exception as exc:  # noqa: BLE001
        result = AgentResult(question=question.question, answer="", status="", language=question.lang)
        return _set_abstained(result, RUNNER_ERROR, f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- scoring


@dataclass
class ScoredAnswer:
    """One (question, system) row of the results JSONL."""

    id: str
    system: str
    lang: str
    type: str
    question: str
    expected_outcome: str
    status: str
    answer: str
    error: str | None
    verdict: str | None
    expected_verdict: str | None
    verdict_correct: bool | None
    tool_verdict: str | None
    tool_verdict_correct: bool | None
    tools_used: list[str]
    expected_tools: list[str]
    tool_recall: float | None
    tool_errors: list[str]
    numbers_in_answer: int
    ungrounded: list[str]
    grounded: bool
    key_numbers_found: list[float]
    key_numbers_missing: list[float]
    key_number_recall: float | None
    answer_language: str
    language_match: bool
    llm_calls: int
    tool_calls: int
    repairs: int
    usage: dict[str, int] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tool_recall(expected: Sequence[str], used: Sequence[str]) -> float | None:
    """None when no tool is expected: recall over an empty set says nothing."""
    if not expected:
        return None
    return sum(1 for t in set(expected) if t in used) / len(set(expected))


def _verdict_correct(verdict: str | None, question: Question) -> bool | None:
    if question.expected_verdict is None:
        return None
    return verdict in question.acceptable_verdicts


def score_answer(question: Question, system: str, result: AgentResult, duration_s: float = 0.0) -> ScoredAnswer:
    """Scores one answer. An abstention has no verdict: it is wrong where a verdict was expected."""
    answered = result.status == ANSWERED
    verdict = extract_verdict(result.answer) if answered else None
    t_verdict = tool_verdict(result)
    ungrounded = ungrounded_numbers(result.answer, grounding_sources(result.messages), question.question)
    found, missing = key_number_hits(result.answer, question.key_numbers)
    language = detect_language(result.answer)
    return ScoredAnswer(
        id=question.id,
        system=system,
        lang=question.lang,
        type=question.type,
        question=question.question,
        expected_outcome=question.expected_outcome,
        status=result.status,
        answer=result.answer,
        error=result.error,
        verdict=verdict,
        expected_verdict=question.expected_verdict,
        verdict_correct=_verdict_correct(verdict, question),
        tool_verdict=t_verdict,
        tool_verdict_correct=_verdict_correct(t_verdict, question),
        tools_used=result.tools_used,
        expected_tools=list(question.expected_tools),
        tool_recall=tool_recall(question.expected_tools, result.tools_used),
        tool_errors=[f"{r.name}:{r.error_code}" for r in result.tool_calls if not r.ok],
        numbers_in_answer=len(extract_numbers(result.answer).values) + len(extract_numbers(result.answer).dates),
        ungrounded=ungrounded,
        grounded=not ungrounded,
        key_numbers_found=found,
        key_numbers_missing=missing,
        key_number_recall=len(found) / len(question.key_numbers) if question.key_numbers else None,
        answer_language=language,
        language_match=language == question.lang,
        llm_calls=result.llm_calls,
        tool_calls=len(result.tool_calls),
        repairs=result.repairs,
        usage=dict(result.usage),
        duration_s=round(duration_s, 3),
    )


def evaluate(
    provider: ChatProvider,
    questions: Sequence[Question],
    ctx: ToolContext,
    systems: Sequence[str] = SYSTEMS,
    config: AgentConfig | None = None,
) -> list[ScoredAnswer]:
    """Each question through each system, in file order. Same provider, so the same model."""
    rows: list[ScoredAnswer] = []
    for question in questions:
        for system in systems:
            started = time.perf_counter()
            result = run_system(system, question, provider, ctx, config)
            rows.append(score_answer(question, system, result, time.perf_counter() - started))
    return rows


# ---------------------------------------------------------------- summary


def _ratio(flags: Iterable[bool | None]) -> dict[str, Any]:
    """Rate with its denominator; None entries (not applicable) are left out."""
    kept = [bool(f) for f in flags if f is not None]
    return {"value": round(sum(kept) / len(kept), 4) if kept else None, "n": len(kept)}


def _mean(values: Iterable[float | None]) -> dict[str, Any]:
    kept = [float(v) for v in values if v is not None]
    return {"value": round(sum(kept) / len(kept), 4) if kept else None, "n": len(kept)}


def _count(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def summarize_system(rows: Sequence[ScoredAnswer]) -> dict[str, Any]:
    """Grounding is scored on answered rows only: a fixed fallback text is grounded trivially."""
    answered = [r for r in rows if r.status == ANSWERED]
    numbers_total = sum(r.numbers_in_answer for r in answered)
    numbers_bad = sum(len(r.ungrounded) for r in answered)
    usage: dict[str, int] = {}
    for r in rows:
        for key, value in r.usage.items():
            usage[key] = usage.get(key, 0) + value
    return {
        "n_questions": len(rows),
        "n_answered": len(answered),
        "status_counts": _count(r.status for r in rows),
        "verdict_accuracy": _ratio(r.verdict_correct for r in rows),
        "verdict_accuracy_by_language": {
            lang: _ratio(r.verdict_correct for r in rows if r.lang == lang) for lang in SUPPORTED_LANGUAGES
        },
        "tool_verdict_accuracy": _ratio(r.tool_verdict_correct for r in rows),
        "tool_recall": _mean(r.tool_recall for r in rows),
        "grounded_answer_rate": _ratio(r.grounded for r in answered),
        "number_grounding": {
            "value": round(1 - numbers_bad / numbers_total, 4) if numbers_total else None,
            "numbers": numbers_total,
            "ungrounded": numbers_bad,
        },
        "key_number_recall": _mean(r.key_number_recall for r in rows),
        "language_match": _ratio(r.language_match for r in rows),
        "errors": {
            "not_answered": len(rows) - len(answered),
            "provider_errors": sum(r.status == PROVIDER_ERROR for r in rows),
            "runner_errors": sum(r.status == RUNNER_ERROR for r in rows),
            "tool_errors": sum(len(r.tool_errors) for r in rows),
        },
        "mean_llm_calls": _mean(r.llm_calls for r in rows),
        "mean_tool_calls": _mean(r.tool_calls for r in rows),
        "mean_duration_s": _mean(r.duration_s for r in rows),
        "usage": usage,
    }


def summarize(rows: Sequence[ScoredAnswer], meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    systems = list(dict.fromkeys(r.system for r in rows))
    return {
        "meta": dict(meta or {}),
        "systems": {s: summarize_system([r for r in rows if r.system == s]) for s in systems},
    }


# ---------------------------------------------------------------- export


def _fmt(metric: Mapping[str, Any] | None) -> str:
    if not metric or metric.get("value") is None:
        return "n/a"
    value = metric["value"]
    suffix = f" (n={metric['n']})" if "n" in metric else ""
    return f"{value:.3f}{suffix}"


def _mark(flag: bool | None) -> str:
    return "–" if flag is None else ("✓" if flag else "✗")


_MD_METRICS: tuple[tuple[str, str], ...] = (
    ("Verdict accuracy (from answer text)", "verdict_accuracy"),
    ("Verdict accuracy (guidance tool, diagnostic)", "tool_verdict_accuracy"),
    ("Tool recall", "tool_recall"),
    ("Answers with all numbers grounded", "grounded_answer_rate"),
    ("Key number recall", "key_number_recall"),
    ("Language match", "language_match"),
    ("Mean LLM calls (steps)", "mean_llm_calls"),
    ("Mean tool calls", "mean_tool_calls"),
)


def render_markdown(summary: Mapping[str, Any], rows: Sequence[ScoredAnswer]) -> str:
    """Human-readable report; every number in it comes from `summary` or `rows`."""
    systems = list(summary["systems"])
    meta = summary.get("meta", {})
    lines = ["# Agent evaluation: tools vs no-tools baseline", ""]
    lines += [f"- {k}: {v}" for k, v in meta.items()]
    lines += ["", "## Overall", "", "| Metric | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for label, key in _MD_METRICS:
        lines.append(f"| {label} | " + " | ".join(_fmt(summary["systems"][s][key]) for s in systems) + " |")
    numbers = [summary["systems"][s]["number_grounding"] for s in systems]
    lines.append("| Numbers grounded (all answered) | " + " | ".join(
        "n/a" if n["value"] is None else f"{n['value']:.3f} ({n['numbers'] - n['ungrounded']}/{n['numbers']})" for n in numbers
    ) + " |")
    lines.append("| Answered | " + " | ".join(
        f"{summary['systems'][s]['n_answered']}/{summary['systems'][s]['n_questions']}" for s in systems
    ) + " |")
    lines.append("| Tool errors | " + " | ".join(str(summary["systems"][s]["errors"]["tool_errors"]) for s in systems) + " |")
    lines += ["", "## Verdict accuracy by language", "", "| Language | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for lang in SUPPORTED_LANGUAGES:
        lines.append(f"| {lang} | " + " | ".join(_fmt(summary["systems"][s]["verdict_accuracy_by_language"][lang]) for s in systems) + " |")
    lines += ["", "## Status counts", ""]
    lines += [f"- {s}: {summary['systems'][s]['status_counts']}" for s in systems]
    lines += ["", "## Per question", "", "| id | lang | type | system | status | verdict | ok | tools | grounded | ungrounded | lang ok |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r.id} | {r.lang} | {r.type} | {r.system} | {r.status} | {r.verdict or '–'} | {_mark(r.verdict_correct)} | "
            f"{', '.join(r.tools_used) or '–'} | {_mark(r.grounded)} | {', '.join(r.ungrounded) or '–'} | {_mark(r.language_match)} |"
        )
    return "\n".join(lines) + "\n"


def export_results(
    rows: Sequence[ScoredAnswer], summary: Mapping[str, Any], out_dir: Path | str | None = None, prefix: str = "agent_eval"
) -> dict[str, Path]:
    """Three files: per-answer JSONL (audit), summary JSON (numbers for the report), Markdown (reading)."""
    target = Path(out_dir) if out_dir is not None else RESULTS_DIR
    target.mkdir(parents=True, exist_ok=True)
    paths = {
        "answers": target / f"{prefix}_answers.jsonl",
        "summary": target / f"{prefix}_summary.json",
        "markdown": target / f"{prefix}_summary.md",
    }
    paths["answers"].write_text(
        "".join(json.dumps(r.to_dict(), ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8"
    )
    paths["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    paths["markdown"].write_text(render_markdown(summary, rows), encoding="utf-8")
    return paths


# ---------------------------------------------------------------- merging partial runs

# Settings that define the experiment: parts that differ here must not be summed into one result.
_MERGE_META_KEYS: tuple[str, ...] = ("model", "temperature", "questions", "world", "world_today")


def load_answers(path: Path | str) -> list[ScoredAnswer]:
    """Rows as `export_results` wrote them; the stored scores are reused, not recomputed."""
    rows: list[ScoredAnswer] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(ScoredAnswer(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: not an answer row ({exc})") from None
    return rows


def _part_files(part: Path, prefix: str) -> tuple[Path, Path]:
    answers, summary = part / f"{prefix}_answers.jsonl", part / f"{prefix}_summary.json"
    for path in (answers, summary):
        if not path.exists():
            raise ValueError(f"{part}: missing {path.name}")
    return answers, summary


def _shared_meta(metas: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """One value per setting across all parts, or an error naming each part's value."""
    shared: dict[str, Any] = {}
    for key in _MERGE_META_KEYS:
        values = {part: meta.get(key) for part, meta in metas.items()}
        if len({json.dumps(v) for v in values.values()}) > 1:
            raise ValueError(f"parts disagree on {key}: {values}")
        shared[key] = next(iter(values.values()), None)
    return shared


def _coverage_problems(rows: Sequence[ScoredAnswer], questions: Sequence[Question], systems: Sequence[str]) -> list[str]:
    """Each requested system must answer each question exactly once, and nothing else."""
    expected = [q.id for q in questions]
    problems = [f"unexpected system {s!r}" for s in sorted({r.system for r in rows} - set(systems))]
    for system in systems:
        ids = [r.id for r in rows if r.system == system]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        missing = [i for i in expected if i not in ids]
        unknown = sorted(set(ids) - set(expected))
        for label, found in (("duplicate", duplicates), ("missing", missing), ("unknown", unknown)):
            if found:
                problems.append(f"{system}: {label} question id(s) {found}")
    return problems


def merge_parts(
    parts: Sequence[Path | str], questions: Sequence[Question], systems: Sequence[str] = SYSTEMS, prefix: str = "agent_eval"
) -> tuple[list[ScoredAnswer], dict[str, Any]]:
    """Joins runs that were split by a request quota into the rows one full run would give.

    Rows come back in `evaluate`'s order (question file order, then system), so the
    merged files look like those of a single run.
    """
    rows: list[ScoredAnswer] = []
    metas: dict[str, Mapping[str, Any]] = {}
    for part in map(Path, parts):
        answers, summary = _part_files(part, prefix)
        rows.extend(load_answers(answers))
        metas[str(part)] = json.loads(summary.read_text(encoding="utf-8")).get("meta", {})
    shared = _shared_meta(metas)
    problems = _coverage_problems(rows, questions, systems)
    if problems:
        raise ValueError("cannot merge: " + "; ".join(problems))
    order = {q.id: i for i, q in enumerate(questions)}
    rows.sort(key=lambda r: (order[r.id], list(systems).index(r.system)))
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **shared,
        "n_questions": len(questions),
        "systems": ", ".join(systems),
        "merged_from": ", ".join(Path(p).name for p in parts),
    }
    return rows, meta


# ---------------------------------------------------------------- command line


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m airq.evaluation.agent_eval", description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--world", type=Path, default=WORLD_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--check", action="store_true", help="validate questions against the fixture world; no LLM")
    parser.add_argument("--merge", nargs="+", type=Path, metavar="DIR",
                        help="combine the result folders of a run done in parts; no LLM")
    args = parser.parse_args(argv)
    if args.merge and (args.check or args.ids):
        parser.error("--merge cannot be combined with --check or --ids")
    return args


def _merge(args: argparse.Namespace, questions: Sequence[Question]) -> int:
    try:
        rows, meta = merge_parts(args.merge, questions, systems=args.systems)
    except ValueError as exc:
        print(f"merge failed: {exc}")
        return 1
    summary = summarize(rows, meta)
    for name, path in export_results(rows, summary, args.out).items():
        print(f"wrote {name}: {path}")
    print(f"merged {len(rows)} answers from {len(args.merge)} part(s), model {meta['model']}")
    return 0


def _meta(provider: Any, args: argparse.Namespace, world: Mapping[str, Any], n: int) -> dict[str, Any]:
    """Run description for the report. Model name only: never the key or the endpoint."""
    settings = getattr(provider, "settings", None)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": getattr(settings, "model", None),
        "temperature": getattr(settings, "temperature", None),
        "questions": Path(args.questions).name,
        "world": Path(args.world).name,
        "world_today": world.get("today"),
        "n_questions": n,
        "systems": ", ".join(args.systems),
    }


def main(argv: Sequence[str] | None = None, provider: ChatProvider | None = None) -> int:
    """`provider` is injectable so the whole command can be tested offline."""
    args = _parse_args(argv)
    questions = load_questions(args.questions)
    if args.merge:
        return _merge(args, questions)
    if args.ids:
        questions = [q for q in questions if q.id in set(args.ids)]
    world = load_world(args.world)
    ctx = build_context(world)
    problems = ground_truth_problems(questions, ctx)
    for problem in problems:
        print(f"ground truth: {problem}")
    if problems or args.check:
        print(f"{len(questions)} questions checked, {len(problems)} problem(s)")
        return 1 if problems else 0
    if provider is None:
        from dotenv import load_dotenv  # Only the real run needs .env; tests inject a provider.

        from airq.agent.provider import OpenAIChatProvider

        load_dotenv()
        provider = OpenAIChatProvider.from_env()
    rows = evaluate(provider, questions, ctx, systems=args.systems)
    summary = summarize(rows, _meta(provider, args, world, len(questions)))
    for name, path in export_results(rows, summary, args.out).items():
        print(f"wrote {name}: {path}")
    for system, stats in summary["systems"].items():
        print(f"{system}: verdict {_fmt(stats['verdict_accuracy'])}, tool recall {_fmt(stats['tool_recall'])}, "
              f"grounded {_fmt(stats['grounded_answer_rate'])}, language {_fmt(stats['language_match'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
