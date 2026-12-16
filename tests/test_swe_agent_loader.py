import copy
import json
from pathlib import Path

import pytest

from trajex.loaders.swe_agent import (
    iter_swe_agent_dir,
    load_swe_agent_traj,
    main,
    parse_swe_agent,
)
from trajex.schema import MalformedRecord, SessionLog

SAMPLE = Path(__file__).parent / "data" / "59dd5a.traj"


@pytest.fixture(scope="module")
def raw():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


@pytest.fixture()
def session():
    result = load_swe_agent_traj(SAMPLE)
    assert isinstance(result, SessionLog)
    return result


def mini(history, **extra):
    """Minimal synthetic .traj dict."""
    return {"history": history, **extra}


SYS = {"role": "system", "content": "sys"}
USR = {"role": "user", "content": "task"}
AST = {"role": "assistant", "content": "", "action": "ls", "tool_calls": [{"id": "c1"}]}
TOOL = {"role": "tool", "content": "out", "tool_call_ids": ["c1"]}


# ------------------------- real sample ------------------------------------ #
def test_session_id_comes_from_problem_statement(session):
    assert session.session_id == "59dd5a"


def test_request_count_and_final_record(session):
    # 9 assistant messages -> 9 requests, + 1 trailing record (final tool output)
    assert len(session.requests) == 10
    assert all(r.response is not None and r.response.role == "assistant" for r in session.requests[:-1])
    last = session.requests[-1]
    assert last.response is None
    assert len(last.context) == 20 and last.context[-1].role == "tool"


def test_context_is_cumulative_prefix(session):
    for n, req in enumerate(session.requests[:-1]):
        assert len(req.context) == 2 + 2 * n
        assert req.context[0].role == "system" and req.context[1].role == "user"
        assert req.context[-1].role in ("user", "tool")


def test_matches_trajectory_query_lengths(raw, session):
    """history-derived contexts must equal what SWE-agent logged as each step's query."""
    for step, req in zip(raw["trajectory"], session.requests):
        assert len(step["query"]) == len(req.context)
        assert step["action"] == req.response.extra["action"]


def test_message_fields_and_extra_preserved(raw, session):
    resp = session.requests[0].response
    assert resp.role == "assistant"
    assert resp.content == ""
    for key in ("thought", "action", "tool_calls", "agent", "message_type", "thinking_blocks"):
        assert key in resp.extra
    tool_msg = session.requests[1].context[3]
    assert tool_msg.role == "tool"
    assert isinstance(tool_msg.content, list)  # list-of-blocks content kept as-is
    assert tool_msg.extra["tool_call_ids"]


def test_tool_call_ids_stay_recoverable(session):
    msgs = session.requests[-1].context
    for i, m in enumerate(msgs):
        if m.role == "assistant":
            call_ids = {c["id"] for c in m.extra["tool_calls"]}
            assert call_ids == set(msgs[i + 1].extra["tool_call_ids"])


def test_cache_control_kept_in_extra(session):
    ctx = session.requests[-1].context
    assert any("cache_control" in m.extra for m in ctx)


def test_step_info_attached(session):
    step = session.requests[0].response.extra["swe_agent_step"]
    assert step["index"] == 0
    assert step["execution_time"] > 0
    assert step["state"] == {"working_dir": "/trajex-hello-world"}


def test_metadata(session):
    m = session.metadata
    assert m["instance_id"] == "59dd5a"
    assert m["exit_status"] == "submitted"
    assert m["patch"].startswith("diff --git a/README.md")
    assert m["model"] == "gemini/gemini-3.5-flash-lite"
    assert m["model_stats"]["api_calls"] == 9
    assert m["swe_agent_version"] == "1.1.0"
    assert m["num_steps"] == 9
    assert "edited_files30" in m["info_extra"]


def test_json_round_trip(session):
    again = SessionLog.model_validate_json(session.model_dump_json())
    assert again == session


# ------------------------- edge cases ------------------------------------- #
def test_ending_on_assistant_has_no_trailing_record():
    s = parse_swe_agent(mini([SYS, USR, AST]), "x.traj")
    assert isinstance(s, SessionLog)
    assert len(s.requests) == 1 and s.requests[0].response is not None


def test_unfinished_request_gets_response_none():
    s = parse_swe_agent(mini([SYS, USR, AST, TOOL]), "x.traj")
    assert [r.response is None for r in s.requests] == [False, True]


def test_no_assistant_at_all_is_one_unanswered_request():
    s = parse_swe_agent(mini([SYS, USR]), "x.traj")
    assert len(s.requests) == 1 and s.requests[0].response is None


@pytest.mark.parametrize("content", ["text", None, [{"type": "text", "text": "hi"}], {"weird": 1}])
def test_unusual_content_types_pass_through(content):
    s = parse_swe_agent(mini([SYS, {"role": "user", "content": content}, AST]), "x.traj")
    assert s.requests[0].context[1].content == content


def test_missing_content_key_becomes_none():
    s = parse_swe_agent(mini([SYS, {"role": "user"}, AST]), "x.traj")
    assert s.requests[0].context[1].content is None


def test_session_id_falls_back_to_file_stem():
    s = parse_swe_agent(mini([SYS, USR, AST]), "/some/dir/abc123.traj")
    assert s.session_id == "abc123"


def test_replay_config_may_be_dict_or_garbage():
    cfg = {"problem_statement": {"id": "from-dict"}}
    assert parse_swe_agent(mini([SYS, USR, AST], replay_config=cfg), "x.traj").session_id == "from-dict"
    assert parse_swe_agent(mini([SYS, USR, AST], replay_config="{not json"), "foo.traj").session_id == "foo"


def test_missing_info_and_trajectory_is_ok():
    s = parse_swe_agent(mini([SYS, USR, AST]), "x.traj")
    assert s.metadata["patch"] is None and s.metadata["num_steps"] is None


def test_misaligned_steps_are_not_attached(raw):
    d = copy.deepcopy(raw)
    d["trajectory"].pop()
    s = parse_swe_agent(d, "x.traj")
    assert all("swe_agent_step" not in r.response.extra for r in s.requests if r.response)
    assert s.metadata["num_steps"] == 8


@pytest.mark.parametrize(
    "bad, fragment",
    [
        ([], "top level"),
        ({}, "'history' missing"),
        ({"history": "nope"}, "'history' missing"),
        ({"history": []}, "empty"),
        ({"history": [SYS, "oops"]}, "expected object"),
        ({"history": [SYS, {"content": "no role"}]}, "'role'"),
        ({"history": [SYS, {"role": 5}]}, "'role'"),
    ],
)
def test_malformed_inputs(bad, fragment):
    result = parse_swe_agent(bad, "x.traj")
    assert isinstance(result, MalformedRecord)
    assert fragment in result.reason
    assert result.location.startswith("x.traj")


def test_malformed_message_reports_index():
    r = parse_swe_agent({"history": [SYS, USR, {"content": "x"}]}, "x.traj")
    assert r.location == "x.traj#history[2]"


def test_invalid_json_file_reports_position(tmp_path):
    p = tmp_path / "broken.traj"
    p.write_text('{"history": [', encoding="utf-8")
    r = load_swe_agent_traj(p)
    assert isinstance(r, MalformedRecord) and "invalid JSON" in r.reason
    assert str(p) in r.location


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_swe_agent_traj(tmp_path / "nope.traj")


# ------------------------- directory + CLI -------------------------------- #
@pytest.fixture()
def shard(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "good.traj").write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "bad.traj").write_text("{oops", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("x", encoding="utf-8")
    return tmp_path


def test_iter_dir_counts(shard):
    results = list(iter_swe_agent_dir(shard))
    assert sum(isinstance(r, SessionLog) for r in results) == 1
    assert sum(isinstance(r, MalformedRecord) for r in results) == 1


def test_cli_reports_counts_and_writes_jsonl(shard, capsys, tmp_path):
    out = tmp_path / "out.jsonl"
    code = main([str(shard), "--out", str(out), "--show-malformed"])
    captured = capsys.readouterr()
    assert code == 1  # one malformed file -> non-zero exit
    assert "valid=1 malformed=1 request_records=10" in captured.out
    assert "MALFORMED" in captured.err
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and SessionLog.model_validate_json(lines[0]).session_id == "59dd5a"


def test_cli_clean_run_exits_zero(capsys):
    assert main([str(SAMPLE)]) == 0
    assert "valid=1 malformed=0 request_records=10" in capsys.readouterr().out
