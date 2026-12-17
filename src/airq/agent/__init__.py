"""LLM agent for Almaty Air: tools, OpenAI-compatible provider, system prompt and the bounded loop.

Entry points (CLI, app, eval) import from here, so they do not depend on the module layout.
"""
from airq.agent.loop import (
    ANSWERED,
    EMPTY_QUESTION, 
    EMPTY_REPLY,
    MAX_STEPS,
    PROVIDER_ERROR,
    UNGROUNDED,
    AgentConfig,
    AgentResult,
    ToolCallRecord,
    run_agent,
    ungrounded_numbers,
)
from airq.agent.prompts import SUPPORTED_LANGUAGES, build_system_prompt, detect_language
from airq.agent.provider import ChatProvider, ChatResponse, OpenAIChatProvider, ProviderError, ToolCall
from airq.agent.tools import TOOL_SCHEMAS, ToolContext, execute_tool

__all__ = [
    "ANSWERED",
    "EMPTY_QUESTION",
    "EMPTY_REPLY",
    "MAX_STEPS",
    "PROVIDER_ERROR",
    "UNGROUNDED",
    "AgentConfig", 
    "AgentResult",
    "ChatProvider",
    "ChatResponse",
    "OpenAIChatProvider",
    "ProviderError",
    "SUPPORTED_LANGUAGES",
    "TOOL_SCHEMAS",
    "ToolCall",
    "ToolCallRecord",
    "ToolContext",
    "build_system_prompt",
    "detect_language",
    "execute_tool",
    "run_agent",
    "ungrounded_numbers",
]
