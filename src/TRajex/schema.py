from typing import Any
from pydantic import BaseModel, Field


class Message(BaseModel):
    """
    Represents an individual message exchanged
    between an agent and its environment.
    """

    role: str
    content: Any = None

    # Stores agent-specific fields that don't
    # belong to the common message structure.
    extra: dict[str, Any] = Field(default_factory=dict)


class RequestRecord(BaseModel):
    """
    Represents one assistant request-response cycle.

    Context contains all messages preceding
    the assistant response.
    """

    context: list[Message] = Field(default_factory=list)
    response: Message | None = None


class SessionLog(BaseModel):
    """
    Represents an entire agent execution session.
    """

    session_id: str
    requests: list[RequestRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MalformedRecord(BaseModel):
    """
    Represents a record that could not be parsed.
    """

    location: str
    reason: str
