"""Loader: SWE-agent ``.traj`` files  ->  Trajex common schema.

Mapping (mirrors the SWE-smith loader contract)
-----------------------------------------------
session_id      <- replay_config.problem_statement.id   (fallback: file stem)
messages        <- top-level ``history`` (full chronological conversation)
Message.role    <- history[i]["role"]
Message.content <- history[i]["content"]   (str | list[dict] | None, kept as-is)
Message.extra   <- every other key (thought, action, tool_calls, tool_call_ids,
                   agent, message_type, cache_control, thinking_blocks, ...)
                   + ``swe_agent_step`` (per-step execution_time/state/extra_info,
                   attached to assistant messages when steps align)
SessionLog.metadata <- instance_id, patch (info.submission), exit_status, model,
                   model_stats, swe_agent_version/hash, swe_rex_version, ...

Request boundary rule (same as SWE-smith)
-----------------------------------------
Every assistant message is the ``response`` of one RequestRecord; its ``context``
is every message before it. If messages remain after the last assistant message
(e.g. the final tool observation), one extra record is added with those messages
as context and ``response=None``.

Why ``history`` and not ``trajectory[*].query``?  ``history`` is the one complete,
deduplicated message list; each ``trajectory[i].query`` is just the prefix of it
that was sent to the model at step i (and the final assistant reply / tool output
are not in any ``query``).

Malformed policy: any problem that prevents a faithful conversion (bad JSON,
missing/empty ``history``, a message without a string ``role``) yields ONE
MalformedRecord for the file, with a source location and reason. We never emit a
half-converted session, because dropping a message would corrupt every later
context.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

from trajex.schema import MalformedRecord, Message, RequestRecord, SessionLog

SOURCE_FORMAT = "swe-agent"
_MESSAGE_CORE_KEYS = ("role", "content")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_dict(value: Any) -> dict[str, Any]:
    """``replay_config`` is stored as a JSON *string*; tolerate dict/garbage."""
    if isinstance(value, dict): # isinstance() checks the type of an object
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _dig(obj: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _file_stem(source: str) -> str:
    return Path(source).stem if source else "unknown"


def _convert_message(raw: Any, location: str) -> Message | MalformedRecord:
    if not isinstance(raw, dict):
        return MalformedRecord(
            location=location, reason=f"message is {type(raw).__name__}, expected object"
        )
    role = raw.get("role")
    if not isinstance(role, str) or not role:
        return MalformedRecord(location=location, reason="message has missing or non-string 'role'")
    extra = {k: v for k, v in raw.items() if k not in _MESSAGE_CORE_KEYS}
    return Message(role=role, content=raw.get("content"), extra=extra)


def _attach_step_info(messages: list[Message], steps: Any) -> int | None:
    """Attach per-step data to assistant messages, only if counts line up 1:1."""
    if not isinstance(steps, list):
        return None
    assistants = [m for m in messages if m.role == "assistant"]
    if len(assistants) != len(steps):
        return len(steps)  # misaligned -> don't guess, just report step count
    for idx, (msg, step) in enumerate(zip(assistants, steps)):
        if not isinstance(step, dict):
            continue
        msg.extra["swe_agent_step"] = {
            "index": idx,
            "execution_time": step.get("execution_time"),
            "state": step.get("state"),
            "extra_info": step.get("extra_info"),
        }
    return len(steps)


def _build_requests(messages: list[Message]) -> list[RequestRecord]:
    requests: list[RequestRecord] = []
    last_assistant = -1
    for i, msg in enumerate(messages):
        if msg.role == "assistant":
            requests.append(RequestRecord(context=messages[:i], response=msg))
            last_assistant = i
    trailing = messages[last_assistant + 1 :]
    if trailing:
        requests.append(RequestRecord(context=list(messages), response=None))
    return requests


def _build_metadata(data: dict[str, Any], session_id: str, source: str, num_steps: int | None) -> dict[str, Any]:
    info = data.get("info") if isinstance(data.get("info"), dict) else {}
    cfg = _as_dict(data.get("replay_config"))
    known_info = {
        "submission", "exit_status", "model_stats",
        "swe_agent_version", "swe_agent_hash", "swe_rex_version",
    }
    meta: dict[str, Any] = {
        "source_format": SOURCE_FORMAT,
        "source_path": source,
        "instance_id": session_id,
        "patch": info.get("submission"),
        "exit_status": info.get("exit_status"),
        "model": _dig(cfg, "agent", "model", "name"),
        "model_stats": info.get("model_stats"),
        "swe_agent_version": info.get("swe_agent_version"),
        "swe_agent_hash": info.get("swe_agent_hash"),
        "swe_rex_version": info.get("swe_rex_version"),
        "agent_name": _dig(cfg, "agent", "name") or data.get("environment"),
        "problem_statement": _dig(cfg, "problem_statement", "text"),
        "num_steps": num_steps,
    }
    leftover = {k: v for k, v in info.items() if k not in known_info}
    if leftover:
        meta["info_extra"] = leftover
    return meta


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def parse_swe_agent(data: Any, source: str = "<memory>") -> SessionLog | MalformedRecord:
    """Convert an already-decoded ``.traj`` JSON object."""
    if not isinstance(data, dict):
        return MalformedRecord(location=source, reason=f"top level is {type(data).__name__}, expected object")

    history = data.get("history")
    if not isinstance(history, list):
        return MalformedRecord(location=f"{source}#history", reason="'history' missing or not a list")
    if not history:
        return MalformedRecord(location=f"{source}#history", reason="'history' is empty")

    messages: list[Message] = []
    for i, raw in enumerate(history):
        converted = _convert_message(raw, f"{source}#history[{i}]")
        if isinstance(converted, MalformedRecord):
            return converted
        messages.append(converted)

    cfg = _as_dict(data.get("replay_config"))
    sid = _dig(cfg, "problem_statement", "id")
    session_id = str(sid) if sid else _file_stem(source)

    num_steps = _attach_step_info(messages, data.get("trajectory"))
    return SessionLog(
        session_id=session_id,
        requests=_build_requests(messages),
        metadata=_build_metadata(data, session_id, source, num_steps),
    )


def load_swe_agent_traj(path: str | Path) -> SessionLog | MalformedRecord:
    """Load one ``.traj`` file. Raises FileNotFoundError if the path is wrong."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        return MalformedRecord(location=f"{path}:{exc.lineno}:{exc.colno}", reason=f"invalid JSON: {exc.msg}")
    except UnicodeDecodeError as exc:
        return MalformedRecord(location=str(path), reason=f"not valid UTF-8: {exc}")
    return parse_swe_agent(data, source=str(path))


def iter_swe_agent_dir(root: str | Path) -> Iterator[SessionLog | MalformedRecord]:
    """Yield a result for every ``*.traj`` under ``root`` (recursive, sorted)."""
    root = Path(root)
    files: Iterable[Path] = [root] if root.is_file() else sorted(root.rglob("*.traj"))
    for f in files:
        yield load_swe_agent_traj(f)


# --------------------------------------------------------------------------- #
# CLI:  python -m trajex.loaders.swe_agent <file-or-dir> [--out out.jsonl]
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert SWE-agent .traj files to the Trajex schema.")
    ap.add_argument("path", help="a .traj file, or a directory searched recursively")
    ap.add_argument("--out", help="write valid sessions as JSON Lines to this file")
    ap.add_argument("--show-malformed", action="store_true", help="print each malformed record")
    args = ap.parse_args(argv)

    valid = malformed = total_requests = 0
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for result in iter_swe_agent_dir(args.path):
            if isinstance(result, SessionLog):
                valid += 1
                total_requests += len(result.requests)
                if out:
                    out.write(result.model_dump_json() + "\n")
            else:
                malformed += 1
                if args.show_malformed:
                    print(f"MALFORMED {result.location}: {result.reason}", file=sys.stderr)
    finally:
        if out:
            out.close()

    print(f"sessions valid={valid} malformed={malformed} request_records={total_requests}")
    return 0 if malformed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
