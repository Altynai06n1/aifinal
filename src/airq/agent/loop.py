"""Bounded tool-calling loop: question in, grounded answer (or a safe abstention) out.

Why this module exists: the model decides which tools to call, but the loop
decides how far it may go. It caps the LLM calls per question and the tool calls
per step, runs every call through `tools.execute_tool` (which never raises), and
turns any provider failure into a fixed, number-free reply instead of an exception.

Before an answer is returned, every number in it is checked against the tool
results of the same conversation. An answer with an ungrounded number gets one
chance to be rewritten; if it still has one, the loop abstains. So "the agent
never invents numbers" is enforced in code, not only asked for in the prompt.

Every run returns an `AgentResult` with a structured trace (one record per tool
call, LLM call count, token usage, status). The CLI, the app and the eval
read the same trace.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from airq.agent.prompts import detect_language, fallback_text, normalize_language, system_message
from airq.agent.provider import ChatProvider, ChatResponse, Message, ToolCall, tool_result_message
from airq.agent.tools import MAX_LEADS, TOOL_SCHEMAS, ToolContext, error_payload, execute_tool

logger = logging.getLogger(__name__)

# Statuses. Only ANSWERED means the model's own text reached the user.
ANSWERED = "answered"
MAX_STEPS = "max_steps"
PROVIDER_ERROR = "provider_error"
EMPTY_REPLY = "empty_reply"
UNGROUNDED = "ungrounded"
EMPTY_QUESTION = "empty_question"

TOO_MANY_TOOL_CALLS = "too_many_tool_calls"

# Numbers the prompt itself defines (leads D+0..D+3, the 10th/90th percentiles, "PM 2.5"),
# so "I can forecast up to D+3" is not flagged when no tool was called.
STRUCTURAL_NUMBERS: frozenset[float] = frozenset({*map(float, range(MAX_LEADS)), 10.0, 90.0, 2.5})

# A digit glued to a letter, underscore or dot is part of a name (PM2.5, pm25, interval_10_90).
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:\.\d+)?")
_NUMBER_DECIMAL_COMMA = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

_REPAIR_TEMPLATE = (
    "Your previous answer contains numbers that do not appear in any tool result: {numbers}. "
    "Rewrite the answer in the same language using only numbers copied from tool results, "
    "call a tool if you need data, or say that the information is unavailable."
)


# ---------------------------------------------------------------- configuration and trace


@dataclass(frozen=True)
class AgentConfig:
    """Limits per question. `max_steps` counts LLM calls, so the cost of one question is bounded."""

    max_steps: int = 6
    max_tool_calls_per_step: int = 6
    enforce_grounding: bool = True
    grounding_retries: int = 1

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.max_tool_calls_per_step < 1:
            raise ValueError(f"max_tool_calls_per_step must be >= 1, got {self.max_tool_calls_per_step}")
        if self.grounding_retries < 0:
            raise ValueError(f"grounding_retries must be >= 0, got {self.grounding_retries}")


@dataclass
class ToolCallRecord:
    """One executed (or refused) tool call; `result` is exactly what the model saw."""

    step: int
    call_id: str
    name: str
    arguments: str
    ok: bool
    error_code: str | None
    duration_ms: float
    result: dict[str, Any]


@dataclass
class AgentResult:
    """The answer plus everything needed to audit it. `messages` is the full transcript."""

    question: str
    answer: str
    status: str
    language: str
    llm_calls: int = 0
    repairs: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)
    error: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.status != ANSWERED

    @property
    def tools_used(self) -> list[str]:
        return [r.name for r in self.tool_calls]

    def to_dict(self, include_messages: bool = False) -> dict[str, Any]:
        """JSON-ready trace for logs and the eval; the transcript is opt-in because it is long."""
        data = asdict(self)
        data["abstained"] = self.abstained
        if not include_messages:
            data.pop("messages")
        return data


# ---------------------------------------------------------------- numeric grounding


def _numbers(text: str, decimal_comma: bool) -> set[float]:
    """Absolute values: tools write -7.25, answers write "минус 7.25" or "−7.25"."""
    pattern = _NUMBER_DECIMAL_COMMA if decimal_comma else _NUMBER
    return {round(float(m.replace(",", ".")), 6) for m in pattern.findall(text)}


def grounding_sources(messages: Sequence[Message]) -> list[str]:
    """Only tool results count as sources: not the user's question and not the model's earlier text."""
    return [str(m.get("content") or "") for m in messages if m.get("role") == "tool"]


def ungrounded_numbers(answer: str, sources: Sequence[str]) -> list[str]:
    """Numbers and ISO dates in `answer` that no source contains, in order of appearance.

    The answer side reads "40,5" as 40.5 (Russian/Kazakh decimal comma). The sources
    are JSON, where a comma separates values, so they are read with a dot only.
    """
    source_text = "\n".join(sources)
    known = _numbers(source_text, decimal_comma=False) | STRUCTURAL_NUMBERS
    known_dates = set(_DATE.findall(source_text))
    missing = [d for d in _DATE.findall(answer) if d not in known_dates]
    for token in _NUMBER_DECIMAL_COMMA.findall(_DATE.sub(" ", answer)):
        if round(float(token.replace(",", ".")), 6) not in known:
            missing.append(token)
    return list(dict.fromkeys(missing))


# ---------------------------------------------------------------- tool dispatch


def _tool_content(result: dict[str, Any]) -> str:
    """Strict JSON for the model; `default=str` so an odd value cannot crash the loop."""
    return json.dumps(result, ensure_ascii=False, default=str)


def run_tool_call(call: ToolCall, ctx: ToolContext, step: int, allowed: bool = True) -> ToolCallRecord:
    """Refused calls still produce a record and a result: the API needs a reply for every call id."""
    started = time.perf_counter()
    if allowed:
        result = execute_tool(call.name, call.arguments, ctx)
    else:
        result = error_payload(call.name, TOO_MANY_TOOL_CALLS, "too many tool calls in one step; this call was not run")
    error = result.get("error") if isinstance(result.get("error"), dict) else None
    record = ToolCallRecord(
        step=step,
        call_id=call.id,
        name=call.name,
        arguments=call.arguments,
        ok=bool(result.get("ok")),
        error_code=error.get("code") if error else None,
        duration_ms=round((time.perf_counter() - started) * 1000, 3),
        result=result,
    )
    logger.info("tool %s step=%d ok=%s error=%s", call.name, step, record.ok, record.error_code)
    return record


def _run_tool_calls(reply: ChatResponse, ctx: ToolContext, step: int, cap: int) -> list[ToolCallRecord]:
    return [run_tool_call(call, ctx, step, allowed=i < cap) for i, call in enumerate(reply.tool_calls)]


# ---------------------------------------------------------------- loop


def _add_usage(total: dict[str, int], usage: dict[str, int] | None) -> None:
    for key, value in (usage or {}).items():
        total[key] = total.get(key, 0) + value


def _abstain(result: AgentResult, status: str, kind: str = "data_unavailable", error: str | None = None) -> AgentResult:
    """A fixed reply with no numbers: it cannot be wrong about the air."""
    result.status, result.answer, result.error = status, fallback_text(kind, result.language), error
    logger.warning("agent abstained: status=%s error=%s", status, error)
    return result


def _start_messages(question: str, language: str | None, history: Sequence[Message]) -> list[Message]:
    return [system_message(language), *(dict(m) for m in history), {"role": "user", "content": question}]


def run_agent(
    question: str,
    provider: ChatProvider,
    ctx: ToolContext,
    *,
    language: str | None = None,
    history: Sequence[Message] = (),
    config: AgentConfig | None = None,
    tools: Sequence[Message] = TOOL_SCHEMAS,
) -> AgentResult:
    """Answer one question with at most `config.max_steps` LLM calls. Never raises on model or tool failure.

    `language` pins the reply language; None mirrors the user, and fallbacks use the
    language detected from the question. An unsupported `language` is a caller bug
    and raises ValueError before any LLM call.
    """
    config = config or AgentConfig()
    pinned = normalize_language(language)
    result = AgentResult(question=question, answer="", status="", language=pinned or detect_language(question))
    if not question.strip():
        return _abstain(result, EMPTY_QUESTION, kind="out_of_scope")
    messages = result.messages = _start_messages(question, pinned, history)

    for step in range(1, config.max_steps + 1):
        try:
            reply = provider.chat(messages, tools)
        except Exception as exc:  # noqa: BLE001 - any provider failure becomes a safe reply
            return _abstain(result, PROVIDER_ERROR, error=f"{type(exc).__name__}: {exc}")
        result.llm_calls += 1
        _add_usage(result.usage, reply.usage)

        if reply.tool_calls:
            messages.append(reply.assistant_message())
            for record in _run_tool_calls(reply, ctx, step, config.max_tool_calls_per_step):
                result.tool_calls.append(record)
                messages.append(tool_result_message(record.call_id, _tool_content(record.result)))
            continue

        text = (reply.content or "").strip()
        if not text:
            return _abstain(result, EMPTY_REPLY, error=f"empty reply (finish_reason={reply.finish_reason})")
        messages.append({"role": "assistant", "content": text})
        result.ungrounded = ungrounded_numbers(text, grounding_sources(messages))
        if not result.ungrounded or not config.enforce_grounding:
            result.status, result.answer = ANSWERED, text
            return result
        if result.repairs >= config.grounding_retries or step == config.max_steps:
            return _abstain(result, UNGROUNDED, error=f"ungrounded numbers: {', '.join(result.ungrounded)}")
        result.repairs += 1
        messages.append({"role": "user", "content": _REPAIR_TEMPLATE.format(numbers=", ".join(result.ungrounded))})

    return _abstain(result, MAX_STEPS, error=f"no final answer within {config.max_steps} LLM calls")
