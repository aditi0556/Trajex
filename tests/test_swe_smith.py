import json
import pytest

from TRajex.loaders.swe_smith import (
    parse_message,
    parse_record,
    build_requests,
)
from TRajex.schema import Message


def test_parse_message():
    raw = {
        "role": "assistant",
        "content": "Hello",
        "thought": "Planning",
        "agent": "main",
    }

    message = parse_message(raw)

    assert message.role == "assistant"
    assert message.content == "Hello"
    assert message.extra["thought"] == "Planning"
    assert message.extra["agent"] == "main"


def test_tool_call_preservation():
    raw = {
        "role": "assistant",
        "content": "Running command",
        "tool_calls": [
            {
                "id": "call_123",
                "type": "function",
            }
        ],
    }

    message = parse_message(raw)

    assert message.extra["tool_calls"][0]["id"] == "call_123"


def test_build_requests():
    messages = [
        Message(role="user", content="Fix this bug"),
        Message(role="assistant", content="Inspecting code"),
        Message(role="tool", content="File found"),
        Message(role="assistant", content="Bug fixed"),
    ]

    requests = build_requests(messages)

    assert len(requests) == 2

    assert requests[0].response.content == "Inspecting code"
    assert len(requests[0].context) == 1

    assert requests[1].response.content == "Bug fixed"
    assert len(requests[1].context) == 3


def test_final_unanswered_request():
    messages = [
        Message(role="user", content="Fix this"),
        Message(role="assistant", content="Working"),
        Message(role="tool", content="Result"),
    ]

    requests = build_requests(messages)

    assert len(requests) == 2
    assert requests[-1].response is None


def test_parse_record():
    raw = {
        "traj_id": "test-001",
        "instance_id": "instance-001",
        "resolved": True,
        "model": "test-model",
        "patch": "sample patch",
        "messages": json.dumps([
            {"role": "user", "content": "Fix bug"},
            {"role": "assistant", "content": "Done"},
        ]),
    }

    session = parse_record(raw)

    assert session.session_id == "test-001"
    assert session.metadata["resolved"] is True
    assert len(session.requests) == 1


def test_invalid_message():
    with pytest.raises(ValueError):
        parse_message({"content": "Missing role"})
