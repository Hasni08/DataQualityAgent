"""Pydantic models: the typed contracts of the whole system.

Layer map
---------
- AgentDecision      : the structured-output contract every LLM decision must pass
- Observation        : what a tool returned (success OR typed failure)
- ToolCallRecord /
  TraceEntry        : observability records (reconstruct every run)
- Finding /
  QualityReport     : the final structured quality report
- TokenUsage         : token + estimated-cost accounting
- ChatMessage        : typed conversation history entries
- Arena* models      : the common Arena request/response contract
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Status vocabularies                                                         #
# --------------------------------------------------------------------------- #

# Statuses the LLM may choose inside an AgentDecision.
DecisionStatus = Literal[
    "continue",
    "completed",
    "needs_clarification",
    "blocked",
    "failed",
]

# Statuses a full run may end with (the Arena recommended vocabulary).
RunStatus = Literal[
    "completed",
    "needs_clarification",
    "blocked",
    "failed",
    "tool_error",
    "contract_error",
    "budget_exceeded",
]

ObservationStatus = Literal["ok", "error"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Structured output contract (validated BEFORE anything executes)             #
# --------------------------------------------------------------------------- #


class AgentDecision(BaseModel):
    """The only way the LLM may influence execution.

    Every raw LLM response must parse into this schema and pass semantic
    validation before any action is executed. Invalid decisions are NEVER
    executed; they trigger a bounded repair loop instead.
    """

    status: DecisionStatus
    action: Optional[str] = None
    arguments: Dict[str, Any] = Field(default_factory=dict)
    reasoning_summary: str = Field(
        default="",
        description="Short high-level explanation of the decision (no hidden CoT).",
    )
    user_message: Optional[str] = Field(
        default=None,
        description="Message for the user (required for needs_clarification etc.).",
    )


# --------------------------------------------------------------------------- #
# Tool observations                                                           #
# --------------------------------------------------------------------------- #


class Observation(BaseModel):
    """Result of executing one registered tool (or the typed failure)."""

    step: int
    tool: str
    status: ObservationStatus
    result: Optional[Dict[str, Any]] = None
    error_type: Optional[str] = None
    message: Optional[str] = None
    duration_ms: Optional[float] = None

    def clipped(self, max_chars: int) -> str:
        """Compact JSON text for bounded prompt inclusion."""
        import json

        try:
            payload = (
                self.result
                if self.status == "ok"
                else {"error_type": self.error_type, "message": self.message}
            )
            text = json.dumps(payload, default=str, ensure_ascii=False)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            text = str(self.result)
        if len(text) > max_chars:
            text = text[:max_chars] + f"... [clipped, {len(text)} chars total]"
        return text


class ToolCallRecord(BaseModel):
    """One executed (or rejected) tool call, as surfaced by the API."""

    step: int
    action: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: ObservationStatus
    observation: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None


class TraceEntry(BaseModel):
    """One decision cycle: what the LLM proposed and whether it passed."""

    step: int
    decision_status: str
    action: Optional[str] = None
    arguments: Dict[str, Any] = Field(default_factory=dict)
    reasoning_summary: str = ""
    validation_passed: bool = True
    validation_errors: List[str] = Field(default_factory=list)
    repair_attempts: int = 0
    tool_status: Optional[str] = None
    error_type: Optional[str] = None
    latency_ms: Optional[float] = None


# --------------------------------------------------------------------------- #
# Final report                                                                #
# --------------------------------------------------------------------------- #


class Finding(BaseModel):
    """One evidence-backed data-quality finding.

    Evidence (observed) is separated from interpretation and recommendation;
    the report must never fabricate findings.
    """

    category: str
    severity: Literal["low", "medium", "high", "info"] = "low"
    column: Optional[str] = None
    evidence: str
    recommendation: str = ""


class QualityReport(BaseModel):
    """Structured final report produced at the end of a completed run."""

    dataset_summary: Dict[str, Any] = Field(default_factory=dict)
    overall_status: Literal["clean", "issues_found", "investigation_incomplete"]
    findings: List[Finding] = Field(default_factory=list)
    checks_performed: List[str] = Field(default_factory=list)
    checks_not_performed: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    notes: Optional[str] = None


# --------------------------------------------------------------------------- #
# Token usage / cost                                                          #
# --------------------------------------------------------------------------- #


class TokenUsage(BaseModel):
    """Token accounting; every field stays None when the provider withholds it."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None

    def merge(self, other: Optional["TokenUsage"]) -> None:
        if other is None:
            return
        for field_name in ("input_tokens", "output_tokens", "total_tokens"):
            mine = getattr(self, field_name)
            theirs = getattr(other, field_name)
            if theirs is not None:
                setattr(self, field_name, (mine or 0) + theirs)
        if other.estimated_cost_usd is not None:
            self.estimated_cost_usd = round(
                (self.estimated_cost_usd or 0.0) + other.estimated_cost_usd, 6
            )


# --------------------------------------------------------------------------- #
# Conversation memory                                                         #
# --------------------------------------------------------------------------- #


class ChatMessage(BaseModel):
    """Typed conversation-history entry (equivalent of LangChain message
    objects, kept dependency-free on purpose)."""

    role: Literal["user", "assistant", "system", "tool"]
    content: str
    created_at: str = Field(default_factory=_utc_now)


# --------------------------------------------------------------------------- #
# Arena API contract                                                          #
# --------------------------------------------------------------------------- #


class ArenaConfigModel(BaseModel):
    """Optional per-run overrides supplied by the Arena / UI.

    max_steps : override of the configured step budget (clamped by HARD_MAX_STEPS)
    fault     : injected failure for reliability testing.
                Supported: "none" | "tool_failure" | "contract_error" | "llm_failure"
    """

    max_steps: Optional[int] = Field(default=None, ge=1, le=64)
    fault: str = "none"


class ArenaRunRequest(BaseModel):
    """Common Arena interface request.

    Required Arena fields: task, external_context, arena_config.
    Additional optional fields support the demonstration UI (session id,
    dataset upload by id or inline CSV, model selection, new chat).
    """

    task: str = Field(min_length=1, max_length=4000)
    external_context: List[str] = Field(default_factory=list, max_length=10)
    arena_config: ArenaConfigModel = Field(default_factory=ArenaConfigModel)

    session_id: Optional[str] = Field(default=None, max_length=64)
    dataset_id: Optional[str] = None
    dataset_csv: Optional[str] = None
    dataset_filename: Optional[str] = Field(default=None, max_length=200)
    model: Optional[str] = None
    new_session: bool = False


class DatasetInfo(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: int
    column_names: List[str] = Field(default_factory=list)


class ArenaRunResponse(BaseModel):
    """Common Arena interface response + rich observability payload."""

    session_id: str
    status: str
    final_response: str
    steps: int
    stop_reason: Optional[str] = None
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    report: Optional[QualityReport] = None
    observations: List[Observation] = Field(default_factory=list)
    trace: List[TraceEntry] = Field(default_factory=list)
    usage: Optional[TokenUsage] = None
    model_used: Optional[str] = None
    dataset: Optional[DatasetInfo] = None


class UploadResponse(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: int
    column_names: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str = "ok"
    model: str
    llm_configured: bool
    demo_mode: bool
    version: str
