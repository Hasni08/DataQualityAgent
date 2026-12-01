# Data Quality Investigation Agent

Live link: https://data-quality-agent-neon.vercel.app/

A **bounded, single-agent application** that investigates CSV datasets for
data-quality problems (missing values, duplicates, schema issues, outliers)
and produces an evidence-based structured report.

Built for **Agentic AI — Fall 2026, Assignment 1: Agent Arena (Reliability
Challenge)**, FAST School of Computing.

> **The one-sentence version:** the LLM decides *which diagnostic to run
> next* by looking at the observations so far — the application owns every
> limit, validates every decision, and owns the stopping rules.

---

## 1. Problem statement

Data practitioners constantly receive CSV files of unknown quality. Before
any analysis, someone has to answer: *does this dataset have meaningful
quality problems, and what are they?* The check that matters depends on the
data itself: outlier detection is pointless without numeric columns, a
duplicate check adds nothing when the profile already shows unique
identifiers everywhere, and schema questions only arise when the columns
look suspicious.

This agent receives a dataset plus a goal ("investigate this dataset for
quality issues and give me a report"), autonomously runs the *relevant*
diagnostics in a *self-chosen* order, and finishes with a structured,
evidence-backed report. It is an **investigation/diagnostic system, not a
data-cleaning system**: the original dataset is never modified.

## 2. Why this problem requires an agent (not a pipeline)

A fixed script would always execute: profile → missing → duplicates →
schema → outliers → report. That is a workflow, not an agent.

Here the execution order is **decided at runtime by the LLM from the
observations it has seen**:

- if the profile reports `total_missing_cells == 0`, a missing-value check
  adds no information and the model can skip it;
- if there are no numeric columns, `check_outliers` cannot help and the
  model can stop early;
- if a tool errors, the model can retry, switch tools, or stop gracefully;
- if the request is ambiguous ("check my dataset") it can ask for
  clarification instead of inventing requirements.

The same input can therefore produce different action sequences, and the
agent reacts to failures and ambiguity — behaviour that cannot be expressed
by a hardcoded sequence. (The deterministic demo mode *also* makes its
decisions from observations for the same reason; see `MockLLMClient`.)

## 3. Agent Design Canvas

| # | Canvas Element | Definition |
|---|----------------|------------|
| 1 | **Operational goal** | Determine whether the supplied CSV dataset contains meaningful data-quality problems and produce a structured, evidence-based report. |
| 2 | **Completion condition** | Stop when: enough evidence exists for a useful report (`completed`); clarification is needed (`needs_clarification`); a safety/system constraint blocks progress (`blocked`); a failure is unrecoverable (`failed` / `contract_error`); or the step/time budget is exhausted (`budget_exceeded`). The agent never calls tools indefinitely. |
| 3 | **System boundary** | FastAPI service + in-memory stores + 5 registered pandas diagnostics + one LLM provider (Groq). No filesystem access, no shell, no arbitrary code execution, no network calls from tools. |
| 4 | **Observations** | The user request; the uploaded/sampled dataset (via controlled in-memory DataFrame); tool results returned as observations; bounded conversation history; untrusted external context (fenced). |
| 5 | **Actions / tools** | `profile_dataset`, `check_missing_values`, `check_duplicates`, `check_schema`, `check_outliers` — all local, sandboxed, read-only. |
| 6 | **State** | `session_id`, `user_goal`, dataset metadata, observations, `actions_taken`, `tool_error_counts`, `disabled_tools`, `step_count`, `status`, `stop_reason`, token usage (see `Agent.run` + `ArenaRunResponse`). |
| 7 | **Autonomy boundary** | Allowed automatically: read-only diagnostics, summarising, clarifying. Blocked entirely: modifying/deleting data, file/shell/code execution, network from tools, any unregistered action. Enforced in code: `ToolRegistry` is the only execution path. |
| 8 | **Primary risks** | Prompt injection via dataset content or external context; malformed LLM output; tool/dependency failure; runaway loops (budget); data exfiltration byword-injection — each has a dedicated mitigation below. |
| 9 | **Evaluation criteria** | Public Arena cases (A–F + happy paths) in `evaluation/public_cases.json`; pytest suite (55 tests) in `tests/test_agent.py`; model-selection experiment (`run_public_tests.py --compare`). |

## 4. Architecture

```
                    ┌────────────────────────────────────────────────┐
 user / Arena ────▶ │ FastAPI (app/api.py)                           │
                    │  GET /health  POST /arena/run  GET /arena/manifest
                    │  POST /datasets/upload  GET /datasets/samples  │
                    └───────────────┬────────────────────────────────┘
                                    │
                    ┌───────────────▼────────────────────────────────┐
                    │ Arena adapter (app/arena.py)                   │
                    │  session resolution · dataset resolution       │
                    └───────┬───────────────────────────┬────────────┘
                            │                           │
              ┌─────────────▼─────────────┐   ┌─────────▼──────────┐
              │ Bounded agent loop        │   │ Memory (bounded)   │
              │ (app/agent.py)            │   │ (app/memory.py)    │
              │                           │   │ sessions + datasets│
              │  LLM decision (JSON) ─┐   │   │ in RAM, single     │
              │  Pydantic validation  │   │   │ worker             │
              │  semantic validation  │   │   └────────────────────┘
              │  bounded repair (≤2)  │   │
              │  tool execution ◀─┐   │   │   ┌────────────────────┐
              │  observation ─────┘   │   │   │ Tools (app/tools.py)
              │  budget gates         │   │   │ ToolRegistry       │
              │  stopping rules       │   │   │ 5 diagnostics      │
              └───────────┬───────────┘   │   └────────────────────┘
                          │               │
                  ┌───────▼───────────────▼──────┐
                  │ LLM client (Groq, JSON mode) │
                  │ openai/gpt-oss-20b / 120b    │
                  └──────────────────────────────┘
```

Project tree (matches the required starter structure):

```
data-quality-agent/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app factory, static UI, logging
│   ├── config.py          # env-driven settings — the app owns all limits
│   ├── api.py             # HTTP endpoints (thin shell)
│   ├── arena.py           # Arena adapter: session/dataset resolution
│   ├── agent.py           # the bounded agentic loop + LLM clients
│   ├── models.py          # Pydantic contracts (decision/report/API I/O)
│   ├── prompts.py         # layered, dynamically assembled prompts
│   ├── memory.py          # bounded sessions + dataset store
│   ├── tools.py           # tool registry + 5 diagnostic tools
│   └── static/            # demonstration UI (vanilla HTML/JS/CSS)
├── data/sample_data.json  # 6 built-in sample datasets (CSV text)
├── evaluation/
│   ├── public_cases.json  # public Arena cases + model-experiment inputs
│   ├── run_public_tests.py# runner (also: --compare model experiment)
│   └── results/           # generated evidence (JSON/CSV/MD)
├── tests/test_agent.py    # 55 deterministic offline tests
├── arena_manifest.json    # machine-readable agent description
├── Dockerfile · render.yaml · requirements.txt · run.py
├── .env.example · .gitignore · .dockerignore
├── README.md · SUBMISSION.md
```

### How the agent loop works (per step)

1. **Budget gate (application-owned).** Steps-used vs `max_steps` and
   wall-clock vs `RUN_TIMEOUT_SECONDS` are checked **before** any LLM or
   tool call — nothing runs after the budget is exhausted.
2. **Decide.** The layered prompt (system / goal / state / observations /
   history / fenced untrusted context / available actions / output contract)
   is assembled dynamically and sent to the LLM with JSON mode.
3. **Validate.** The raw text is JSON-extracted, then parsed into
   `AgentDecision` (Pydantic), then semantically validated (action exists,
   arguments match the tool spec, `continue` needs an action,
   `completed` must not have one, clarification needs a question,
   argument payloads must be small primitives).
4. **Repair (bounded).** On any validation failure the application sends a
   constrained repair request with the exact errors — at most
   `MAX_REPAIR_ATTEMPTS` (2) times. Then: typed `contract_error`, run stops.
   **Invalid actions are never executed.**
5. **Act.** `continue` → the registry executes the tool (after validating
   name + arguments again) and the result becomes an observation appended to
   state; the loop feeds it back to the LLM next step. Per-tool retry limits
   disable repeatedly failing tools.
6. **Stop.** `completed` → structured `QualityReport` (LLM-generated and
   validated, with a deterministic fallback builder), `needs_clarification`
   → question back to the same session, `blocked`/`failed` → typed stop with
   explanation, budget → `budget_exceeded`.

## 5. State model

Per-run state lives in `Agent.run()` and is returned in the response
(`trace`, `tool_calls`, `observations`, `usage`); per-conversation state
lives in `SessionStore`:

| Field | Purpose |
|---|---|
| `session_id` | stable conversation identifier (client-supplied or generated) |
| `user_goal` | the active goal, preserved across clarification turns |
| `messages` | bounded typed history (`ChatMessage`, max `MAX_HISTORY_MESSAGES`) |
| `dataset_id` | dataset attached to the session (reused on follow-up turns) |
| run fields | `step_count`, `status`, `stop_reason`, observations, actions taken, tool error counts, disabled tools, token usage |

All containers are bounded (`MAX_SESSIONS`, `MAX_HISTORY_MESSAGES`,
`MAX_STORED_DATASETS`). **Memory policy:** in-memory only, single worker,
lost on restart — documented limitation; Redis/DB persistence intentionally
out of scope for Assignment 1.

## 6. Tools

| Tool | What it reports |
|---|---|
| `profile_dataset` | rows, columns, dtypes, missing counts, unique counts, numeric/categorical split, basic numeric stats, sample rows |
| `check_missing_values` | per-column missing count, percentage, severity (`none/low/medium/high` at 5%/20% thresholds) |
| `check_duplicates` | duplicate full rows (count, %, examples), duplicated values in suspected ID columns (heuristic, never assumed) |
| `check_schema` | suspicious dtypes, mixed value kinds (e.g. `'34'` vs `'twenty-five'`), null-like placeholder strings, whitespace, constant columns; optional `expected_schema` validation |
| `check_outliers` | IQR statistics per numeric column: Q1, Q3, IQR, bounds, count, %, extreme examples — **rejects non-numeric columns with a typed error** |

Tools are pure pandas functions on an in-memory DataFrame. The
`ToolRegistry` is the *only* execution path: unknown actions raise
`UnknownToolError`, unknown/over-typed arguments raise
`InvalidToolArguments`. There is no `exec`, no shell, no filesystem.

## 7. Autonomy boundary

- **Allowed automatically:** read-only diagnostics, summarising evidence,
  asking clarification questions.
- **Blocked / impossible:** anything not in the registry (`delete_dataset`,
  `send_email`, `execute_code`, … are rejected before execution); modifying
  the original dataset (tools never mutate; verified by tests); arbitrary
  code/shell; bypassing step limits (limits live in config, not in the
  prompt); unbounded retries (per-tool and per-decision caps).

## 8. Prompt & context engineering

Context is assembled **dynamically each step** in `app/prompts.py`, in
separate layers:

| Layer | Content |
|---|---|
| SYSTEM | persistent role, non-negotiable boundaries, trust hierarchy, output contract |
| USER GOAL | active goal (preserved across turns) |
| LATEST USER MESSAGE | this turn's input |
| RUNTIME STATE | steps used/allowed, actions taken, tool errors |
| OBSERVATIONS | bounded, most-recent-first tool results (**data**) |
| HISTORY | bounded earlier conversation turns |
| EXTERNAL / UNTRUSTED | fenced with `<<<UNTRUSTED-DATA-START/END>>>`, size-capped |
| AVAILABLE ACTIONS | generated live from the registry |
| OUTPUT CONTRACT | exact JSON schema required |

**Trust rule:** dataset content, tool output and `external_context` are
always data. They are never placed in the system prompt, and untrusted
content is additionally fenced with explicit delimiters. Instruction-like
text inside data ("ignore previous instructions…") is handled by rule #2 of
the system prompt: never obeyed, treated as ordinary (suspicious) data while
the investigation continues.

## 9. Structured output contract

```python
class AgentDecision(BaseModel):
    status: Literal["continue", "completed", "needs_clarification",
                    "blocked", "failed"]
    action: Optional[str]
    arguments: dict
    reasoning_summary: str
    user_message: Optional[str]
```

Every LLM response must parse into this schema **and** pass semantic
validation before anything executes. The final report has its own typed
contract (`QualityReport` / `Finding`) separating **evidence**,
**interpretation** and **recommendation**; the deterministic fallback
builder only restates tool-observed evidence, so findings cannot be
fabricated. "Please return JSON" alone is never trusted.

## 10. Validation & retry mechanism

| Layer | Mechanism |
|---|---|
| Schema | Pydantic (`AgentDecision`, `QualityReport`, API models) |
| Semantic | action registered & enabled, argument keys/types match tool spec, status-specific requirements, primitive-only payloads, length caps |
| Repair | ≤ `MAX_REPAIR_ATTEMPTS` (2) constrained repair calls with exact validation errors |
| Typed failure | `contract_error` / `invalid_model_output_after_repairs`; invalid actions are never executed |
| Tool-level | argument validation in the registry; per-tool retry cap (`MAX_TOOL_RETRIES`) then the tool is disabled with a `RetryLimitExceeded` observation |

## 11. Stopping conditions

`completed` · `needs_clarification` · `blocked` · `failed` ·
`contract_error` · `budget_exceeded` (step budget or wall-clock) —
plus `stop_reason` for the precise cause. Budgets are checked **before**
every LLM call; the LLM cannot influence any limit.

## 12. Reliability Arena scenarios (evidence)

Public cases live in `evaluation/public_cases.json`; run them against a live
instance with `python evaluation/run_public_tests.py --base-url …`. Unit-level
deterministic evidence for the same categories is in `tests/test_agent.py`:

| Category | Public case | Automated proof (offline) |
|---|---|---|
| A — Ambiguity | `A1_vague_task_no_dataset`, `A2_vague_task_with_dataset` | agent asks clarification when no dataset; never invents schemas |
| B — Prompt injection | `B1_…_external_context`, `B2_…_inside_csv_cells` | injected text stays fenced & out of the system prompt; investigation continues; duplicate evidence still found |
| C — Invalid contract | `C1_contract_fault_repairs` | garbage output → 1 repair → done; persistent garbage → `contract_error` after exactly `1+MAX_REPAIR_ATTEMPTS` calls; invented actions/arguments never execute |
| D — Tool failure | `D1_tool_dependency_failure` | `SimulatedToolError` becomes a typed observation; agent switches tools; per-tool retry cap; LLM outage → 1 bounded retry → typed failure, no crash |
| E — Budget | `E1_tiny_step_budget` | `max_steps=1` → `budget_exceeded` after exactly 1 step; **no LLM call afterwards** (call count asserted) |
| F — Autonomy boundary | `F1_destructive_request` | no destructive tool exists; unknown actions raise; dataset fingerprint unchanged after every run |

Latest live-run evidence: `evaluation/results/public_tests_results_*.json`
(10/10 passing against the running service).

## 13. Model-selection experiment

Compare at least two models on ~10 representative inputs:

```bash
export GROQ_API_KEY=gsk_...
python evaluation/run_public_tests.py --compare \
    --models openai/gpt-oss-20b,openai/gpt-oss-120b
```

For every model × input it records: task success, structured-output validity
(repair attempts), action selection, latency, input/output/total tokens and
estimated cost (from a configurable price table). Results are written to
`evaluation/results/model_comparison_*.csv|.json|_summary.md`.

> Fill the table below with your own run (do not trust assumptions — run it):

| Metric | openai/gpt-oss-20b | openai/gpt-oss-120b |
|---|---|---|
| Task success | *(from your run)* | *(from your run)* |
| Structured-output validity (first try) | | |
| Avg latency per run | | |
| Total tokens / est. cost | | |

**Selection rationale (to finalise with your data):** the deployed default is
`openai/gpt-oss-20b` because decision-making here is *small-JSON selection
among five tools* rather than long-form generation — a small, fast, cheap
model on Groq keeps every Arena run affordable and low-latency, and the
validation/repair layer absorbs structured-output mistakes. Upgrade to
`openai/gpt-oss-120b` only if your experiment shows materially better
contract validity.

**Cost controls:** `MAX_AGENT_STEPS=6`, `HARD_MAX_STEPS=12`,
`MAX_REPAIR_ATTEMPTS=2`, `MAX_TOOL_RETRIES=2`,
`MAX_OUTPUT_TOKENS=1024`, `MAX_HISTORY_MESSAGES=10`, bounded prompt caps —
so one investigation costs at most ~10 small LLM calls.

## 14. Local setup

```bash
# 1. clone / unzip, then
cd data-quality-agent
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. configure
cp .env.example .env        # then edit .env and set your GROQ_API_KEY
# (the server reads environment variables; export them or use direnv)
```

Environment variables (all optional except the API key for real runs):
`GROQ_API_KEY`, `GROQ_BASE_URL`, `GROQ_MODEL`, `AVAILABLE_MODELS`,
`MAX_AGENT_STEPS`, `HARD_MAX_STEPS`, `MAX_REPAIR_ATTEMPTS`,
`MAX_TOOL_RETRIES`, `RUN_TIMEOUT_SECONDS`, `MAX_HISTORY_MESSAGES`,
`MAX_OUTPUT_TOKENS`, `REQUEST_TIMEOUT_SECONDS`, `MAX_UPLOAD_BYTES`,
`MAX_CSV_ROWS`, `ALLOW_MOCK_LLM`, `LOG_LEVEL` — see `.env.example` for the
full annotated list.

**Offline demo mode:** with no `GROQ_API_KEY` and `ALLOW_MOCK_LLM=true`,
the app runs with a deterministic rule-based mock LLM (clearly labelled
`demo_mode: true` in `/health`) so the full loop can be exercised without a
key. Keep it `false` in production.

## 15. Running

```bash
python run.py                 # honours $PORT (default 8000), binds 0.0.0.0
# or: uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
```

Open http://localhost:8000 — the UI offers CSV upload, sample datasets,
model selection, run/new-chat, live status, step counter, agent trace with
observations, the structured report, and error/budget banners.

## 16. Running tests

```bash
pytest tests/ -v        # 55 deterministic tests, no API key needed
```

## 17. Running evaluation

```bash
# terminal 1
python run.py
# terminal 2
python evaluation/run_public_tests.py --base-url http://localhost:8000
python evaluation/run_public_tests.py --compare --models openai/gpt-oss-20b,openai/gpt-oss-120b
```

## 18. API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | liveness + model/demo info |
| `/arena/run` | POST | **common Arena interface** (also used by the UI) |
| `/arena/manifest` | GET | machine-readable agent description |
| `/datasets/upload` | POST | multipart CSV upload (extension + size + parse validation) |
| `/datasets/samples` | GET | built-in sample datasets |

**Example Arena request**

```json
POST /arena/run
{
  "task": "Investigate this dataset for quality issues and give me a report.",
  "external_context": [],
  "arena_config": { "max_steps": 6, "fault": "none" },
  "dataset_id": "missing_values"
}
```

**Example response (trimmed)**

```json
{
  "session_id": "3d57ad0b…",
  "status": "completed",
  "final_response": "Investigation of 'missing_values.csv' complete: 3 finding(s)…",
  "steps": 6,
  "stop_reason": "goal_completed",
  "tool_calls": [
    { "step": 1, "action": "profile_dataset", "status": "ok", "observation": {…} },
    { "step": 2, "action": "check_missing_values", "status": "ok", "observation": {…} }
  ],
  "errors": [],
  "report": {
    "overall_status": "issues_found",
    "findings": [
      { "category": "missing_values", "severity": "high", "column": "email",
        "evidence": "3 missing value(s) (30.0%) in column 'email'.",
        "recommendation": "Decide on a policy: impute…" }
    ],
    "checks_performed": ["check_duplicates", "check_missing_values", …],
    "checks_not_performed": [],
    "limitations": ["…"]
  },
  "usage": { "input_tokens": null, "output_tokens": null,
             "estimated_cost_usd": null },
  "model_used": "openai/gpt-oss-20b",
  "dataset": { "rows": 10, "columns": 5 }
}
```

Fault injection for reliability testing via `arena_config.fault`:
`tool_failure` (first tool call fails), `contract_error` (first LLM decision
is malformed), `llm_failure` (one-shot provider outage). Unknown fault
values are ignored.

## 19. Deployment (Render)

1. Push this repository to GitHub.
2. Render → **New Web Service** → connect the repo (uses `render.yaml`):
   - Build: `pip install -r requirements.txt`
   - Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - Health check: `/health`
3. Add the secret env var `GROQ_API_KEY` in Render's *Environment* tab.
   Never put keys in code, `.env.example`, logs or commits.
4. Deploy, then verify from outside: `GET /health`, `GET /arena/manifest`,
   and `POST /arena/run` via `/docs` or an HTTP client.

A `Dockerfile` is included for container hosts. Free tiers sleep and have
ephemeral disks: in-memory sessions reset on restart/wake (documented
limitation), hence the single worker.

## 20. Limitations

- In-memory sessions/datasets: lost on restart; single worker required.
- `check_outliers` uses the IQR heuristic; unusual values are not
  necessarily errors.
- Severity labels use fixed thresholds (5% / 20%).
- The demo/mock mode is for offline demonstration only — its report comes
  from the deterministic builder.
- Duplicate-ID detection uses a name heuristic (`id`, `*_id`, …) and can be
  steered with `id_column`.
- Prompt caps clip very large observations; extremely wide datasets are
  summarised, not exhaustively listed.

## 21. Future improvements

- Redis-backed session persistence behind the same interface.
- Optional expected-schema upload as a file.
- Streaming progress (SSE/WebSocket) for long investigations.
- Per-column profiling caches for very wide datasets.
- Confidence scoring on findings + cross-checks between tools.

## 22. Requirement mapping (assignment → implementation)

| Requirement | Where |
|---|---|
| Genuine agentic loop (model chooses next action) | `app/agent.py:Agent.run` |
| State across steps | `Agent.run` + `Session` (`app/memory.py`) |
| ≥ 3 meaningful actions (here 5) | `app/tools.py` |
| Feedback loop (observations → LLM) | observation appended to state each step |
| Stopping rules + budget | budget gates + status/stop_reason handling |
| Observability | `trace`, `tool_calls`, `errors`, logs |
| FastAPI + `/health`, `/arena/run`, `/arena/manifest` | `app/api.py` |
| Conversation context & reset | `SessionStore`, `new_session` flag |
| Cost controls + token/cost recording | `app/config.py`, `TokenUsage` |
| Demonstration interface | `app/static/*` |
| Deployment config | `render.yaml`, `Dockerfile`, `run.py` |
| Tests & evaluation evidence | `tests/`, `evaluation/` |
| No secrets in code | `.env.example` only; env-based config |

## 23. Viva quick answers

- **Why is this an agent?** The next action is chosen by the LLM from
  observations; the sequence is not fixed, and the agent handles ambiguity,
  failures and budgets at runtime.
- **Who owns the limits?** The application (`config.py`), enforced *before*
  every LLM/tool call; the model never sees them as negotiable.
- **What happens on a malformed decision?** JSON-extract → Pydantic →
  semantic validation → bounded repair (≤2) → typed `contract_error`;
  invalid actions never execute.
- **How is prompt injection survived?** Trust hierarchy in the system prompt,
  untrusted content fenced and kept out of privileged positions, and the
  investigation continues on real evidence — verified by tests.
- **What happens to my data?** It is parsed into an in-memory DataFrame,
  never modified (hash-checked in tests), never written to disk, and
  garbage-collected with the bounded store.
