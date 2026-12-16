"""Trajex common schema (shared contract - see Trajex_SWE_Smith_Schema_Guide.pdf)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: Any = None
    extra: dict[str, Any] = Field(default_factory=dict)


class RequestRecord(BaseModel):
    context: list[Message] = Field(default_factory=list)
    response: Message | None = None


class SessionLog(BaseModel):
    session_id: str
    requests: list[RequestRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MalformedRecord(BaseModel):
    location: str
    reason: str
