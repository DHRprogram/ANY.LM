"""Pydantic models matching the Anthropic Messages API.

Reference: https://docs.anthropic.com/en/api/messages

Only the fields the gateway actually reads are modelled as strict types;
everything else is accepted via ``model_config = ConfigDict(extra="allow")``
so we stay forward-compatible with Claude Code and other clients.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ── Request models ──────────────────────────────────────────────────


class TextBlock(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["text"] = "text"
    text: str


class ToolUseBlock(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class ToolResultBlock(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str | list[dict[str, Any]] = ""
    is_error: bool = False


class Message(BaseModel):
    """A single entry in the ``messages`` array."""

    model_config = ConfigDict(extra="allow")
    role: Literal["user", "assistant"]
    content: str | list[TextBlock | ToolUseBlock | ToolResultBlock | dict[str, Any]]


class ToolDefinition(BaseModel):
    """One tool in the ``tools`` array."""

    model_config = ConfigDict(extra="allow")
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class MessagesRequest(BaseModel):
    """POST /v1/messages request body."""

    model_config = ConfigDict(extra="allow")

    model: str = "arena/default"
    messages: list[Message] = Field(default_factory=list)
    system: str | list[dict[str, Any]] | None = None
    max_tokens: int = 4096
    stream: bool = False
    tools: list[ToolDefinition] = Field(default_factory=list)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: list[str] | None = None


# ── Response models ─────────────────────────────────────────────────


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class ResponseTextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ResponseToolUseBlock(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class MessagesResponse(BaseModel):
    """Anthropic Messages API response object."""

    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: list[ResponseTextBlock | ResponseToolUseBlock]
    model: str
    stop_reason: str | None = "end_turn"
    stop_sequence: str | None = None
    usage: Usage = Field(default_factory=Usage)
