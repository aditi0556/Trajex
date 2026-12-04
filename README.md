# Trajex

A trajectory-native data management prototype for AI agent execution data.

Agent runs leave trajectories (messages, tool calls, tool results, configuration and
telemetry) that usually sit in JSONL files, vector stores and observability tools.
Trajex aims to ingest raw agent logs, rebuild the session > turn > step hierarchy,
store text with prefix-aware deduplication, answer order-sensitive queries, run an LLM
judge as a query operator, and record provenance so judgments can be cached and
invalidated safely.


## Architecture

The design is a pipeline of layers. Each layer builds on the one before it.

```
Raw agent logs (JSONL datasets, own agent runs)
        |
Loaders and parsers
        |
Hierarchy reconstructor
        |
Trajectory IR
        |
        +-- Prefix-aware storage
        +-- Telemetry tables
        |
Query layer
        |
Cost-based planner
        |
Semantic operator: LLM_JUDGE
        |
Lineage store and semantic cache
        |
        +-- Replay viewer
        +-- Benchmark harness
        +-- Final report
```

### Layers

| Layer | Responsibility |
|---|---|
| Loaders and parsers | Read SWE-agent, SWE-smith and own agent runs; normalize each to a common request-log schema; report malformed records. |
| Hierarchy reconstructor | Rebuild session, turn, step and message structure from flat requests, using session IDs or shared context hashes; detect forks and subagents. |
| Trajectory IR | One normalized model of sessions, turns, steps, messages, tool calls, telemetry and lineage edges. Everything downstream reads the IR, never raw logs. |
| Prefix-aware storage | Store each message once as a content-addressed blob. Each request is a delta on its parent: pointer, divergence position and new messages. |
| Telemetry tables | Columnar latency, TTFT, token, cache-hit, retry and error data, joined to steps. |
| Query layer | SQL plus operators for subtree traversal, order-preserving sequence matching, role filtering and context reconstruction. |
| Cost-based planner | Order cheap relational filters before expensive LLM calls, using measured selectivity and cost. |
| Semantic operator | `LLM_JUDGE(context, criterion)` returns a verdict, rationale and confidence as relational columns. Judges are swappable behind a provider interface. |
| Lineage store and cache | Record the provenance of every judgment. The cache is keyed on input hash, judge model and criterion version, and re-evaluates only affected results on change. |
| Replay viewer | Web UI for the session tree, step-by-step replay and links from judgments to evidence. |
| Benchmark harness | Run every test against the baselines (JSONL+zstd, PostgreSQL) from fixed seeds. |

### Design decisions

- **IR first:** one model decouples log formats from every consumer, so a new dataset needs one loader.
- **Build on DuckDB:** a from-scratch engine is out of scope.
- **Content addressing:** requests become short lists of references.
- **Delta chains:** a request records where it diverges from its parent instead of assuming pure append.
- **Deterministic first, LLM second:** structural and telemetry filters run before any judge call.
- **Judgments are data:** stored with provenance, so they can be reused, audited and invalidated.
- **Baselines are part of the product:** every claim is compared with JSONL+zstd and PostgreSQL.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Or with Docker (runs the tests):

```bash
docker compose up --build
```

## Loading SWE-smith

Download a Parquet file from
[SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories)
into `data/`. The `tool` split keeps structured tool calls, so prefer it over `xml` and `ticks`.

```bash
python -m TRajex.loaders.swe_smith data/<file>.parquet --limit 100
```

```python
from TRajex.loaders.swe_smith import load_swe_smith
from TRajex.schema import MalformedRecord

for item in load_swe_smith("data/<file>.parquet"):
    if isinstance(item, MalformedRecord):
        print(item.location, item.reason)
    else:
        print(item.session_id, len(item.requests))
```

### Mapping

The loader sets the session level only. It produces flat requests; turns and steps are
rebuilt from them by the hierarchy reconstructor, which is not implemented yet.

| SWE-smith | Request log |
|---|---|
| `traj_id` | `session_id` |
| turn, step | not set by the loader (hierarchy reconstructor) |
| each assistant message | one `RequestRecord`; `context` is all earlier messages |
| messages after the last assistant message | a final request with `response=None` |
| `instance_id`, `resolved`, `model`, `patch` | `SessionLog.metadata` |
| other message keys (`thought`, `action`, ...) | `Message.extra` |

## Layout

```
src/TRajex/schema.py              request-log schema
src/TRajex/loaders/swe_smith.py   SWE-smith loader
tests/                                 tests and synthetic fixtures
data/                                  local datasets (git-ignored)
```

## Testing and baselines

Unit tests run with `pytest`, and in CI with GitHub Actions. The current tests cover the
SWE-smith loader using synthetic rows.

Benchmarking is planned against two baselines:

- **JSONL + Zstandard** with Python scripts
- **PostgreSQL** with recursive CTEs

| Area | What is measured | Compared with |
|---|---|---|
| Storage | Compression ratio, ingest throughput, session-replay latency | JSONL+zstd, PostgreSQL |
| Query performance | Latency of the fixed Q1-Q9 query set, with result order verified | Recursive CTEs, Python scripts |
| Hierarchy reconstruction | Accuracy of inferred sessions, turns and forks | Ground-truth IDs |
| Pushdown | LLM calls, tokens and cost saved | No planner reordering |
| Judge quality | Cohen's kappa on about 100 labeled steps, per judge model | Human labels |
| Cache and lineage | Hit rate, results re-evaluated after a change, stale answers | Plain semantic cache |

One command will rerun every benchmark from fixed seeds and datasets.

## Roadmap

- [x] **v0.1** - Common request-log schema and SWE-smith loader
- [ ] **v0.2** - SWE-agent and own-run loaders, JSONL+zstd and PostgreSQL baselines, prefix-mutation analysis
- [ ] **v0.3** - Hierarchy reconstructor and Trajectory IR
- [ ] **v0.4** - Prefix-aware storage and telemetry tables
- [ ] **v0.5** - Query layer
- [ ] **v0.6** - `LLM_JUDGE` operator and cost-based planner
- [ ] **v0.7** - Lineage store and semantic cache
- [ ] **v0.8** - Evaluation, replay viewer and final report

## Acknowledgements

- Zheng & Yang, *TrajectoryDB: A New Database for Agent Trajectories [Vision]*, PVLDB 2027
  (arXiv:2609.07782), on which this project is based.
- [SWE-smith](https://github.com/SWE-bench/SWE-smith) and its
  [trajectories dataset](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories).
- [SWE-agent](https://github.com/SWE-agent/SWE-agent), which generated those trajectories.

## Contact

| Name | Roll number |
|---|---|
| Aditi Sinha | 241CS202 |
| Kshama Jaychand | 241CS234 |
