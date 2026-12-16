"""OpenAI-compatible chat client with tool calling, behind a small interface.

Why this module exists: the agent loop should not know which vendor it talks to
(OpenRouter, Anthropic's OpenAI-compatible endpoint, a local Ollama), and tests
must run with no network and no real LLM. The loop depends only on the
`ChatProvider` protocol; `OpenAIChatProvider` is the one real implementation and
takes an injected client, so a test can pass a fake.

Settings come from environment variables, never from code (see .env.example):
    LLM_BASE_URL, LLM_API_KEY, LLM_MODEL       required
    LLM_TIMEOUT, LLM_MAX_RETRIES, LLM_TEMPERATURE, LLM_MAX_TOKENS   optional
This module does not read `.env` itself. The entry point (CLI or app) loads it,
so importing the package never has hidden side effects.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from airq.config import LLM_MAX_RETRIES, LLM_TEMPERATURE, LLM_TIMEOUT_S

Message = dict[str, Any]

ENV_BASE_URL = "LLM_BASE_URL"
ENV_API_KEY = "LLM_API_KEY"
ENV_MODEL = "LLM_MODEL"
ENV_TIMEOUT = "LLM_TIMEOUT"
ENV_MAX_RETRIES = "LLM_MAX_RETRIES"
ENV_TEMPERATURE = "LLM_TEMPERATURE"
ENV_MAX_TOKENS = "LLM_MAX_TOKENS"


class ProviderConfigError(ValueError):
    """Bad or missing settings: raised before any request, so misconfiguration fails fast."""


class ProviderError(RuntimeError):
    """A request failed or the reply was unusable. Never carries the API key."""


# ---------------------------------------------------------------- settings


@dataclass(frozen=True)
class LLMSettings:
    """`api_key` is excluded from repr, so printing or logging the settings cannot leak it."""

    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout: float = LLM_TIMEOUT_S
    max_retries: int = LLM_MAX_RETRIES
    temperature: float = LLM_TEMPERATURE
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in ("base_url", "model", "api_key"):
            if not str(getattr(self, name) or "").strip():
                raise ProviderConfigError(f"LLM setting '{name}' is empty; set it in the environment or .env")
        if self.timeout <= 0:
            raise ProviderConfigError(f"timeout must be positive, got {self.timeout}")
        if self.max_retries < 0:
            raise ProviderConfigError(f"max_retries must be >= 0, got {self.max_retries}")
        if not 0.0 <= self.temperature <= 2.0:
            raise ProviderConfigError(f"temperature must be in [0, 2], got {self.temperature}")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ProviderConfigError(f"max_tokens must be positive, got {self.max_tokens}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMSettings:
        """`env` is injectable so tests never depend on the developer's real environment."""
        env = os.environ if env is None else env
        return cls(
            base_url=env.get(ENV_BASE_URL, "").strip(),
            model=env.get(ENV_MODEL, "").strip(),
            api_key=env.get(ENV_API_KEY, "").strip(),
            timeout=_env_number(env, ENV_TIMEOUT, LLM_TIMEOUT_S, float),
            max_retries=_env_number(env, ENV_MAX_RETRIES, LLM_MAX_RETRIES, int),
            temperature=_env_number(env, ENV_TEMPERATURE, LLM_TEMPERATURE, float),
            max_tokens=_env_number(env, ENV_MAX_TOKENS, None, int),
        )


def _env_number(env: Mapping[str, str], name: str, default: Any, kind: type) -> Any:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return kind(raw)
    except ValueError:
        raise ProviderConfigError(f"{name} must be a {kind.__name__}, got {raw!r}") from None


# ---------------------------------------------------------------- response types


@dataclass(frozen=True)
class ToolCall:
    """`arguments` stays the raw JSON string: `tools.execute_tool` parses it and reports bad JSON."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatResponse:
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    model: str | None = None
    usage: dict[str, int] | None = None

    def assistant_message(self) -> Message:
        """The reply in the shape the API expects back in `messages`, so tool results can follow it."""
        message: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return message


def tool_result_message(call_id: str, content: str) -> Message:
    """Tool output goes back as a `tool` message keyed by the call id the model gave."""
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class ChatProvider(Protocol):
    """What the agent loop needs. A scripted fake satisfies it in tests."""

    def chat(self, messages: Sequence[Message], tools: Sequence[Message] | None = None) -> ChatResponse: ...


# ---------------------------------------------------------------- OpenAI-compatible provider


class OpenAIChatProvider:
    """Wraps `client.chat.completions.create`; any OpenAI-compatible endpoint works.

    `client` is injected in tests. When it is None, a real `openai.OpenAI` client
    is built on first use, so constructing the provider never touches the network.
    """

    def __init__(self, settings: LLMSettings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, client: Any | None = None) -> OpenAIChatProvider:
        return cls(LLMSettings.from_env(env), client=client)

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # Imported lazily, so offline tests never need a real client.

            self._client = OpenAI(
                base_url=self.settings.base_url,
                api_key=self.settings.api_key,
                timeout=self.settings.timeout,
                max_retries=self.settings.max_retries,
            )
        return self._client

    def build_request(self, messages: Sequence[Message], tools: Sequence[Message] | None = None) -> dict[str, Any]:
        """Kept separate from `chat` so tests can check the exact payload without a client."""
        if not messages:
            raise ProviderError("at least one message is required")
        request: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [dict(m) for m in messages],
            "temperature": self.settings.temperature,
        }
        if self.settings.max_tokens is not None:
            request["max_tokens"] = self.settings.max_tokens
        if tools:
            request["tools"] = list(tools)
            request["tool_choice"] = "auto"
        return request

    def chat(self, messages: Sequence[Message], tools: Sequence[Message] | None = None) -> ChatResponse:
        request = self.build_request(messages, tools)
        try:
            raw = self.client.chat.completions.create(**request)
        except Exception as exc:  # noqa: BLE001 - SDK, HTTP and network errors all mean "no answer"
            raise ProviderError(self._safe(f"LLM request failed: {type(exc).__name__}: {exc}")) from None
        return parse_response(raw)

    def _safe(self, text: str) -> str:
        """Some HTTP errors echo request headers; the key must never reach logs or the user."""
        key = self.settings.api_key
        return text.replace(key, "***") if key else text


# ---------------------------------------------------------------- parsing


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """SDK objects use attributes, raw JSON and some fakes use dict keys; accept both."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_tool_call(raw: Any, index: int) -> ToolCall:
    function = _get(raw, "function")
    name = _get(function, "name") if function is not None else None
    if not name:
        raise ProviderError(f"tool call #{index} has no function name")
    arguments = _get(function, "arguments")
    if arguments is None:
        arguments = ""
    elif not isinstance(arguments, str):  # Some local servers send a parsed object.
        arguments = json.dumps(arguments, ensure_ascii=False)
    # Some local servers omit ids, but the follow-up tool message must reference one.
    call_id = _get(raw, "id") or f"call_{index}"
    return ToolCall(id=str(call_id), name=str(name), arguments=arguments)


def _parse_usage(raw: Any) -> dict[str, int] | None:
    if raw is None:
        return None
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    usage = {k: _get(raw, k) for k in keys}
    return {k: int(v) for k, v in usage.items() if isinstance(v, int)} or None


def parse_response(raw: Any) -> ChatResponse:
    """Turn an OpenAI-style completion into a `ChatResponse`, or fail loudly if it has no choice."""
    choices = _get(raw, "choices") or []
    if not choices:
        raise ProviderError("LLM response contains no choices")
    choice = choices[0]
    message = _get(choice, "message")
    if message is None:
        raise ProviderError("LLM response choice has no message")
    raw_calls = _get(message, "tool_calls") or []
    return ChatResponse(
        content=_get(message, "content"),
        tool_calls=tuple(_parse_tool_call(c, i) for i, c in enumerate(raw_calls)),
        finish_reason=_get(choice, "finish_reason"),
        model=_get(raw, "model"),
        usage=_parse_usage(_get(raw, "usage")),
    )
