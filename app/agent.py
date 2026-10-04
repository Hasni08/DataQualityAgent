"""The bounded agent loop.

Control flow (the system — not the model — owns validation and stopping):

    user request
        -> build state
        -> LLM proposes a decision (JSON)
        -> extract JSON  -> Pydantic validation -> semantic validation
        -> (invalid? bounded repair loop, max MAX_REPAIR_ATTEMPTS)
        -> still invalid? typed contract_error, STOP
        -> valid: status decides what happens
             continue            -> execute registered tool -> observation -> loop
             completed           -> build structured report -> stop
             needs_clarification -> return question to user -> stop
             blocked / failed    -> stop gracefully
        -> budget exhausted (steps/time)? -> budget_exceeded, STOP
        -> LLM unreachable? one bounded retry, then typed failure

Every decision, validation outcome, tool call and stop reason is recorded in
a per-run trace so any run can be reconstructed afterwards (observability).
"""

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import Settings
from app.models import (
    AgentDecision,
    ChatMessage,
    DatasetInfo,
    Finding,
    Observation,
    QualityReport,
    TokenUsage,
    ToolCallRecord,
    TraceEntry,
)
from app.prompts import (
    build_decision_messages,
    build_repair_messages,
    build_report_messages,
)
from app.tools import (
    InvalidToolArguments,
    SimulatedToolError,
    ToolRegistry,
    UnknownToolError,
)

logger = logging.getLogger("dq_agent.agent")

# Faults the Arena may inject through arena_config.fault.
SUPPORTED_FAULTS = {"none", "tool_failure", "contract_error", "llm_failure"}


# --------------------------------------------------------------------------- #
# Typed agent errors                                                          #
# --------------------------------------------------------------------------- #


class AgentError(Exception):
    """Base class for agent-level failures."""


class LLMError(AgentError):
    """The LLM provider failed (network, timeout, non-200 response)."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class SimulatedLLMError(LLMError):
    """Injected LLM outage used by Arena fault testing."""


class ContractViolation(AgentError):
    """The model repeatedly produced decisions that failed validation."""

    def __init__(self, errors: List[str]):
        super().__init__("; ".join(errors) or "unknown contract violation")
        self.errors = errors


# --------------------------------------------------------------------------- #
# JSON extraction                                                             #
# --------------------------------------------------------------------------- #

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(text: str) -> Dict[str, Any]:
    """Pull the first JSON object out of a raw LLM response.

    Handles markdown fences and leading prose, but anything that does not
    contain a parseable JSON object raises ValueError (which the repair
    loop treats as a validation failure).
    """
    if not text or not str(text).strip():
        raise ValueError("The model returned an empty response.")

    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    match = _JSON_OBJECT_RE.search(cleaned)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    raise ValueError("The response did not contain a valid JSON object.")


# --------------------------------------------------------------------------- #
# LLM clients                                                                 #
# --------------------------------------------------------------------------- #


# Ceiling for the polite wait between retryable attempts. Kept small so a
# single run still finishes far inside RUN_TIMEOUT_SECONDS.
_MAX_BACKOFF_SECONDS = 10.0


class GroqLLMClient:
    """Groq chat-completions client (OpenAI-compatible, JSON mode).

    `complete()` returns (content, usage_dict) and performs a small number of
    bounded retries on transient provider errors only (429/5xx/network).
    Retries wait politely before re-sending: the provider's Retry-After hint
    when given (capped), otherwise a short exponential backoff. Free-tier
    429s therefore recover automatically whenever the limit window resets
    within the cap.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = httpx.Client(
            timeout=settings.request_timeout_seconds,
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        )

    def complete(
        self,
        state_view: Dict[str, Any],  # unused here; part of the shared interface
        messages: List[Dict[str, str]],
        model: str,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        last_error: Optional[LLMError] = None
        attempts = self.settings.llm_max_retries + 1
        for attempt in range(attempts):
            try:
                return self._request(messages, model)
            except LLMError as exc:
                if not exc.retryable:
                    raise
                last_error = exc
                if attempt >= attempts - 1:
                    logger.warning("Transient LLM error (%s); no attempts left.", exc)
                    break
                retry_after = getattr(exc, "retry_after", None)
                if retry_after is not None:
                    # Honour the provider's Retry-After hint exactly (capped),
                    # including an explicit 0 ("retry immediately").
                    delay = min(retry_after, _MAX_BACKOFF_SECONDS)
                else:
                    delay = min(2.0 * (attempt + 1), _MAX_BACKOFF_SECONDS)
                logger.warning(
                    "Transient LLM error (%s); retrying in %.1fs within policy.",
                    exc,
                    delay,
                )
                time.sleep(delay)
        raise last_error or LLMError("LLM call failed.", retryable=False)

    def _request(self, messages: List[Dict[str, str]], model: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_completion_tokens": self.settings.max_output_tokens,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        if self.settings.reasoning_effort:
            # Optional param for reasoning models; removed automatically if
            # the provider rejects it.
            payload["reasoning_effort"] = self.settings.reasoning_effort

        url = f"{self.settings.groq_base_url.rstrip('/')}/chat/completions"
        try:
            response = self._client.post(url, json=payload)
        except httpx.RequestError as exc:
            raise LLMError(
                f"Provider connection error: {type(exc).__name__}", retryable=True
            ) from exc

        # Retry once without optional params if the provider rejects them.
        if response.status_code == 400:
            body = response.text
            optional_keys = [
                key for key in ("response_format", "reasoning_effort") if key in body
            ]
            if optional_keys:
                for key in optional_keys:
                    payload.pop(key, None)
                logger.info("Provider rejected optional params %s; retrying without them.", optional_keys)
                try:
                    response = self._client.post(url, json=payload)
                except httpx.RequestError as exc:
                    raise LLMError(
                        f"Provider connection error: {type(exc).__name__}", retryable=True
                    ) from exc

        if response.status_code == 429:
            # Rate limit. Surface the provider's own explanation (which limit,
            # which window) and honour its Retry-After hint if present.
            error = LLMError(
                f"Provider rate limit (HTTP 429): {response.text[:200]}",
                retryable=True,
            )
            retry_after = response.headers.get("retry-after")
            try:
                error.retry_after = (
                    min(float(retry_after), _MAX_BACKOFF_SECONDS)
                    if retry_after
                    else None
                )
            except (TypeError, ValueError):
                error.retry_after = None
            raise error
        if response.status_code in (500, 502, 503, 504):
            raise LLMError(
                f"Provider returned HTTP {response.status_code}: "
                f"{response.text[:200]}",
                retryable=True,
            )
        if response.status_code != 200:
            raise LLMError(
                f"Provider returned HTTP {response.status_code}: {response.text[:200]}",
                retryable=False,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("Provider returned non-JSON body.", retryable=True) from exc

        try:
            message = data["choices"][0]["message"]
            content = message.get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                f"Unexpected provider response shape: {str(data)[:200]}",
                retryable=False,
            ) from exc

        usage = data.get("usage") or None
        return content, usage


class UnconfiguredLLMClient:
    """Used when no GROQ_API_KEY is set and mock mode is disabled.

    Every call raises a typed LLMError so /arena/run answers with a clean
    `failed` status instead of crashing.
    """

    def complete(
        self,
        state_view: Dict[str, Any],
        messages: List[Dict[str, str]],
        model: str,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        raise LLMError(
            "No LLM provider is configured on the server. Set the GROQ_API_KEY "
            "environment variable (or ALLOW_MOCK_LLM=true for offline demo mode).",
            retryable=False,
        )


class MockLLMClient:
    """Deterministic rule-based stand-in for tests and offline demos.

    It mirrors the real client interface but decides from `state_view`
    (the same structured snapshot the prompt is built from). It is
    deliberately observation-driven, e.g. it only calls check_missing_values
    when the profile reported missing cells, and it never reads the dataset
    content itself — dataset text is data, and the mock never obeys it.

    Test hooks:
      - fail_next_n: return non-JSON garbage n times (contract repair tests)
      - script:      list of canned responses popped one per call
    """

    def __init__(self) -> None:
        self.calls = 0
        self.fail_next_n = 0
        self.script: List[str] = []
        self.last_messages: Optional[List[Dict[str, str]]] = None
        self.last_decision_messages: Optional[List[Dict[str, str]]] = None

    def complete(
        self,
        state_view: Dict[str, Any],
        messages: List[Dict[str, str]],
        model: str,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        self.calls += 1
        self.last_messages = messages
        if state_view.get("mode") != "report":
            self.last_decision_messages = messages

        if self.script:
            return self.script.pop(0), None
        if self.fail_next_n > 0:
            self.fail_next_n -= 1
            return "Sorry — I cannot produce structured output right now.", None

        mode = state_view.get("mode", "decide")
        if mode == "report":
            # Force the deterministic report builder to be exercised.
            return "MOCK-REPORT: handled by the deterministic fallback builder.", None

        decision = self._decide(state_view)
        return json.dumps(decision), None

    # --------------------------- decision rules --------------------------- #

    def _decide(self, state_view: Dict[str, Any]) -> Dict[str, Any]:
        if not state_view.get("dataset_present"):
            return {
                "status": "needs_clarification",
                "action": None,
                "arguments": {},
                "reasoning_summary": (
                    "No dataset is loaded for this session, so no investigation can start."
                ),
                "user_message": (
                    "No dataset is loaded yet. Please upload a CSV file (or send CSV "
                    "text) and tell me what you would like me to check."
                ),
            }

        done = set(state_view.get("actions_done") or [])
        disabled = set(state_view.get("disabled_tools") or [])
        observations = state_view.get("observations") or []

        def ok_result(tool: str) -> Dict[str, Any]:
            for obs in reversed(observations):
                if obs.get("tool") == tool and obs.get("status") == "ok":
                    return obs.get("result") or {}
            return {}

        if "profile_dataset" not in done and "profile_dataset" not in disabled:
            return {
                "status": "continue",
                "action": "profile_dataset",
                "arguments": {},
                "reasoning_summary": (
                    "Start with a structural profile to see what kinds of checks make sense."
                ),
                "user_message": None,
            }

        profile = ok_result("profile_dataset")
        total_missing = int(profile.get("total_missing_cells") or 0)
        numeric_columns = profile.get("numeric_columns") or []

        if (
            total_missing > 0
            and "check_missing_values" not in done
            and "check_missing_values" not in disabled
        ):
            return {
                "status": "continue",
                "action": "check_missing_values",
                "arguments": {},
                "reasoning_summary": (
                    f"The profile reports {total_missing} missing cells; quantify them per column."
                ),
                "user_message": None,
            }

        if "check_duplicates" not in done and "check_duplicates" not in disabled:
            return {
                "status": "continue",
                "action": "check_duplicates",
                "arguments": {},
                "reasoning_summary": "Duplicate rows are a common quality issue; check next.",
                "user_message": None,
            }

        if "check_schema" not in done and "check_schema" not in disabled:
            return {
                "status": "continue",
                "action": "check_schema",
                "arguments": {},
                "reasoning_summary": "Look for schema-level problems such as mixed types.",
                "user_message": None,
            }

        if numeric_columns and "check_outliers" not in done and "check_outliers" not in disabled:
            return {
                "status": "continue",
                "action": "check_outliers",
                "arguments": {"columns": numeric_columns[:6]},
                "reasoning_summary": "Numeric columns exist; run the IQR outlier diagnostic.",
                "user_message": None,
            }

        return {
            "status": "completed",
            "action": None,
            "arguments": {},
            "reasoning_summary": (
                "Enough evidence has been collected from the executed checks; "
                "produce the final report."
            ),
            "user_message": None,
        }


# --------------------------------------------------------------------------- #
# Semantic validation (beyond schema)                                         #
# --------------------------------------------------------------------------- #


def semantic_validate(
    decision: AgentDecision,
    registry: ToolRegistry,
    disabled_tools: Optional[set] = None,
) -> List[str]:
    """Check that a schema-valid decision actually makes sense to execute.

    Rules (from the assignment):
      - "continue" requires a valid, registered, enabled action
      - "completed" must not request an action
      - unknown actions / unknown arguments are rejected
      - "needs_clarification" requires a user question
      - "blocked"/"failed" require an explanation
      - argument values must be small primitives (no smuggled code)
    """
    errors: List[str] = []
    disabled_tools = disabled_tools or set()

    if decision.status == "continue":
        if not decision.action:
            errors.append('Status "continue" requires an "action".')
        else:
            if not registry.has(decision.action):
                errors.append(
                    f'Unknown action "{decision.action}". Registered actions: {registry.names()}.'
                )
            elif decision.action in disabled_tools:
                errors.append(
                    f'Action "{decision.action}" is disabled for the rest of this run '
                    f"(retry limit reached). Choose a different action."
                )
            else:
                errors.extend(registry.validate_arguments(decision.action, decision.arguments))
    elif decision.status == "completed":
        if decision.action:
            errors.append('Status "completed" must not include an "action".')
    elif decision.status == "needs_clarification":
        if decision.action:
            errors.append('Status "needs_clarification" must not include an "action".')
        if not (decision.user_message or "").strip():
            errors.append(
                'Status "needs_clarification" requires "user_message" (the question to ask).'
            )
    elif decision.status in ("blocked", "failed"):
        if decision.action:
            errors.append(f'Status "{decision.status}" must not include an "action".')
        if not ((decision.user_message or "") + decision.reasoning_summary).strip():
            errors.append(
                f'Status "{decision.status}" requires an explanation in '
                f'"user_message" or "reasoning_summary".'
            )

    # Argument payload hygiene: only small primitive payloads are ever allowed.
    for key, value in (decision.arguments or {}).items():
        if value is None or isinstance(value, (set, tuple)):
            errors.append(f'Argument "{key}" has an unsupported value type.')
            continue
        if isinstance(value, dict):
            # One nested level of primitive values is allowed (e.g. expected_schema).
            for inner_key, inner_value in value.items():
                if not isinstance(inner_key, str):
                    errors.append(f'Argument "{key}" must only have string keys.')
                elif isinstance(inner_value, (dict, list)) or inner_value is None:
                    errors.append(
                        f'Argument "{key}.{inner_key}" is too deeply nested '
                        f"(only primitive values are allowed)."
                    )
                elif isinstance(inner_value, str) and len(inner_value) > 200:
                    errors.append(
                        f'Argument "{key}.{inner_key}" is too long (max 200 characters).'
                    )
            continue
        if isinstance(value, list):
            if len(value) > 50:
                errors.append(f'Argument "{key}" has too many items (max 50).')
            for index, item in enumerate(value):
                if not isinstance(item, (str, int, float, bool)):
                    errors.append(f'Argument "{key}[{index}]" must be a primitive value.')
                elif isinstance(item, str) and len(item) > 200:
                    errors.append(
                        f'Argument "{key}[{index}]" is too long (max 200 characters).'
                    )
            continue
        if isinstance(value, str) and len(value) > 200:
            errors.append(f'Argument "{key}" is too long (max 200 characters).')

    return errors


# --------------------------------------------------------------------------- #
# Deterministic report fallback                                               #
# --------------------------------------------------------------------------- #


def build_deterministic_report(
    observations: List[Observation],
    registry: ToolRegistry,
    dataset_info: Optional[DatasetInfo],
) -> QualityReport:
    """Assemble the QualityReport directly from tool observations.

    Used when the LLM report fails validation (or in mock demo mode). It only
    restates evidence produced by the tools, so it cannot fabricate findings.
    """
    findings: List[Finding] = []
    checks_performed: List[str] = []
    dataset_summary: Dict[str, Any] = {}
    limitations = [
        "Investigation only — the original dataset was never modified.",
        "Outlier detection uses the transparent IQR heuristic; unusual values are "
        "not necessarily errors.",
        "Missing-value severity labels use fixed thresholds (5% / 20%).",
        "In-memory session state is lost when the service restarts.",
    ]

    for obs in observations:
        if obs.status != "ok" or obs.result is None:
            continue
        checks_performed.append(obs.tool)
        result = obs.result

        if obs.tool == "profile_dataset":
            dataset_summary = {
                "filename": dataset_info.filename if dataset_info else None,
                "rows": result.get("rows"),
                "columns": result.get("columns"),
                "total_missing_cells": result.get("total_missing_cells"),
            }
        elif obs.tool == "check_missing_values":
            for item in result.get("column_report", [])[:12]:
                if item.get("severity") in ("low", "medium", "high"):
                    pct = item.get("missing_pct", 0)
                    findings.append(
                        Finding(
                            category="missing_values",
                            severity=item["severity"],
                            column=item["column"],
                            evidence=(
                                f"{item['missing_count']} missing value(s) "
                                f"({pct}%) in column '{item['column']}'."
                            ),
                            recommendation=(
                                "Decide on a policy: impute where statistically safe, "
                                "or flag/exclude affected records."
                            ),
                        )
                    )
        elif obs.tool == "check_duplicates":
            if result.get("duplicate_rows", 0) > 0:
                pct = result.get("duplicate_pct", 0)
                severity = "high" if pct >= 10 else ("medium" if pct >= 2 else "low")
                findings.append(
                    Finding(
                        category="duplicates",
                        severity=severity,
                        column=None,
                        evidence=(
                            f"{result['duplicate_rows']} duplicate row(s) "
                            f"({pct}% of {result.get('rows')} rows)."
                        ),
                        recommendation="De-duplicate or investigate the source of repeated records.",
                    )
                )
            for id_report in result.get("suspected_id_columns", [])[:3]:
                if id_report.get("duplicated_value_count", 0) > 0:
                    findings.append(
                        Finding(
                            category="duplicates",
                            severity="medium",
                            column=id_report["column"],
                            evidence=(
                                f"Column '{id_report['column']}' (suspected ID) has "
                                f"{id_report['duplicated_value_count']} repeated value(s); "
                                f"examples: {id_report.get('examples', [])}."
                            ),
                            recommendation=(
                                "Verify whether the ID column should be unique; duplicated "
                                "identifiers usually indicate data-entry or join problems."
                            ),
                        )
                    )
        elif obs.tool == "check_schema":
            for issue in result.get("issues", [])[:10]:
                severity = {
                    "mixed_types": "medium",
                    "mixed_value_kinds": "medium",
                    "null_like_strings": "medium",
                    "type_mismatch": "high",
                    "missing_expected_column": "high",
                    "whitespace": "low",
                    "constant_column": "low",
                }.get(issue.get("issue", ""), "low")
                findings.append(
                    Finding(
                        category="schema_issue",
                        severity=severity,  # type: ignore[arg-type]
                        column=issue.get("column"),
                        evidence=issue.get("detail", "Schema anomaly detected."),
                        recommendation=(
                            "Normalise the column (consistent types, real nulls instead of "
                            "placeholder strings) before using it in downstream work."
                        ),
                    )
                )
        elif obs.tool == "check_outliers":
            for item in result.get("columns_analyzed", [])[:12]:
                if item.get("suspected_outliers", 0) > 0:
                    findings.append(
                        Finding(
                            category="outliers",
                            severity="low",
                            column=item["column"],
                            evidence=(
                                f"{item['suspected_outliers']} suspected outlier(s) "
                                f"({item.get('outlier_pct', 0)}%) in '{item['column']}' "
                                f"using IQR bounds [{item.get('lower_bound')}, "
                                f"{item.get('upper_bound')}]."
                            ),
                            recommendation=(
                                "Inspect these values manually to decide whether they are "
                                "errors or genuine extreme observations."
                            ),
                        )
                    )

    # Deduplicate repeated (category, column) findings, keeping the first.
    seen = set()
    unique_findings: List[Finding] = []
    for finding in findings:
        key = (finding.category, finding.column)
        if key not in seen:
            seen.add(key)
            unique_findings.append(finding)

    if observations and len(checks_performed) == 0:
        overall_value = "investigation_incomplete"
    elif unique_findings:
        overall_value = "issues_found"
    else:
        overall_value = "clean"

    checks_not_performed = [name for name in registry.names() if name not in checks_performed]

    return QualityReport(
        dataset_summary=dataset_summary,
        overall_status=overall_value,
        findings=unique_findings,
        checks_performed=sorted(set(checks_performed)),
        checks_not_performed=checks_not_performed,
        limitations=limitations,
        notes=(
            "Report assembled deterministically from validated tool observations "
            "(LLM report generation was unavailable or failed validation)."
        ),
    )


# --------------------------------------------------------------------------- #
# The agent                                                                   #
# --------------------------------------------------------------------------- #


class Agent:
    """Bounded single-agent core. The LLM proposes; the application disposes."""

    def __init__(self, llm: Any, registry: ToolRegistry, settings: Settings):
        self.llm = llm
        self.registry = registry
        self.settings = settings

    # ------------------------------ public API ---------------------------- #

    def run(
        self,
        *,
        user_goal: str,
        user_message: str,
        df: Any = None,
        dataset_info: Optional[DatasetInfo] = None,
        external_context: Optional[List[str]] = None,
        arena_config: Optional[Any] = None,
        model: Optional[str] = None,
        history: Optional[List[ChatMessage]] = None,
    ) -> Dict[str, Any]:
        """Execute one bounded investigation run and return the result dict."""
        started = time.monotonic()

        # ---- resolve limits (application-owned, request may only shrink) ----
        max_steps = self.settings.max_agent_steps
        fault = "none"
        if arena_config is not None:
            requested_steps = getattr(arena_config, "max_steps", None)
            if requested_steps:
                max_steps = min(int(requested_steps), self.settings.hard_max_steps)
            fault = getattr(arena_config, "fault", "none") or "none"
        if fault not in SUPPORTED_FAULTS:
            logger.warning("Unsupported fault '%s' ignored.", fault)
            fault = "none"
        max_steps = max(1, min(max_steps, self.settings.hard_max_steps))
        model_used = model or self.settings.default_model

        # ---- mutable run state -------------------------------------------
        step_count = 0
        observations: List[Observation] = []
        tool_calls: List[ToolCallRecord] = []
        trace: List[TraceEntry] = []
        errors: List[str] = []
        actions_done: List[str] = []
        tool_error_counts: Dict[str, int] = {}
        disabled_tools: set = set()
        usage = TokenUsage()
        repair_total = 0

        run_status = "running"
        stop_reason: Optional[str] = None
        final_response = ""
        report: Optional[QualityReport] = None

        # Fault bookkeeping: each injected fault fires at most once per run.
        fault_tool_consumed = False
        fault_contract_consumed = False
        fault_llm_consumed = False

        dataset_summary = self._dataset_summary(dataset_info)

        def build_view(mode: str = "decide") -> Dict[str, Any]:
            return {
                "mode": mode,
                "user_goal": user_goal,
                "user_message": user_message,
                "dataset_present": df is not None,
                "dataset_summary": dataset_summary,
                "steps_used": step_count,
                "max_steps": max_steps,
                "actions_done": list(actions_done),
                "observations": [
                    {
                        "step": obs.step,
                        "tool": obs.tool,
                        "status": obs.status,
                        "clipped_result": obs.clipped(self.settings.max_observation_chars),
                        # full structured result (mock/decision helpers; the
                        # prompt itself only receives the clipped text)
                        "result": obs.result,
                    }
                    for obs in observations
                ],
                "tool_errors": dict(tool_error_counts),
                "disabled_tools": sorted(disabled_tools),
                "history": [
                    {"role": m.role, "content": m.content}
                    for m in (history or [])
                ],
                "external_context": external_context or [],
                "run_status": run_status,
                "max_external_context_chars": self.settings.max_external_context_chars,
            }

        # ------------------------------ loop ------------------------------ #
        while True:
            # 1) Budget gate — checked BEFORE any LLM/tool call.
            elapsed = time.monotonic() - started
            if step_count >= max_steps:
                run_status = "budget_exceeded"
                stop_reason = "max_steps_reached"
                final_response = (
                    f"Stopped after using the full step budget ({max_steps} steps) "
                    f"before the investigation could finish."
                )
                break
            if elapsed > self.settings.run_timeout_seconds:
                run_status = "budget_exceeded"
                stop_reason = "run_time_limit"
                final_response = (
                    "Stopped because the wall-clock run-time limit was reached."
                )
                break

            # 2) Decide (with bounded repair; typed failures bubble up).
            decide_started = time.monotonic()
            contract_fault_now = fault == "contract_error" and not fault_contract_consumed
            llm_fault_now = fault == "llm_failure" and not fault_llm_consumed
            try:
                decision, repair_attempts = self._decide_with_repair(
                    state_view=build_view(),
                    model=model_used,
                    contract_fault_once=contract_fault_now,
                    llm_fault_once=llm_fault_now,
                    usage_sink=usage,
                )
            except ContractViolation as exc:
                fault_contract_consumed = True
                repair_total += self.settings.max_repair_attempts
                run_status = "contract_error"
                stop_reason = "invalid_model_output_after_repairs"
                errors.append(
                    "contract_error: the model output failed validation after "
                    f"{self.settings.max_repair_attempts} repair attempt(s): "
                    + "; ".join(exc.errors[:4])
                )
                final_response = (
                    "The investigation stopped because the model repeatedly produced "
                    "invalid decisions. This is a typed contract failure — no invalid "
                    "action was executed."
                )
                break
            except LLMError as first_error:
                fault_llm_consumed = True  # the injected/provider fault fired once
                # 3) One bounded retry for provider-level dependency failure.
                errors.append(f"llm_error (first attempt): {first_error}")
                logger.warning("LLM error (%s); one bounded retry follows.", first_error)
                try:
                    decision, repair_attempts = self._decide_with_repair(
                        state_view=build_view(),
                        model=model_used,
                        contract_fault_once=False,
                        llm_fault_once=False,
                        usage_sink=usage,
                    )
                except ContractViolation as exc:
                    run_status = "contract_error"
                    stop_reason = "invalid_model_output_after_repairs"
                    errors.append("contract_error after LLM retry: " + "; ".join(exc.errors[:4]))
                    final_response = (
                        "The investigation stopped because the model repeatedly produced "
                        "invalid decisions."
                    )
                    break
                except LLMError as second_error:
                    errors.append(f"llm_error (retry): {second_error}")
                    run_status = "failed"
                    stop_reason = "llm_error"
                    final_response = (
                        "The model provider is unavailable. The run stopped gracefully; "
                        "please try again later."
                    )
                    break
            finally:
                # Injected faults fire at most once per run.
                if contract_fault_now:
                    fault_contract_consumed = True
                if llm_fault_now:
                    fault_llm_consumed = True

            step_count += 1
            latency_ms = round((time.monotonic() - decide_started) * 1000, 1)
            repair_total += repair_attempts

            trace.append(
                TraceEntry(
                    step=step_count,
                    decision_status=decision.status,
                    action=decision.action,
                    arguments=decision.arguments,
                    reasoning_summary=decision.reasoning_summary[:400],
                    validation_passed=True,
                    repair_attempts=repair_attempts,
                    latency_ms=latency_ms,
                )
            )
            logger.info(
                "agent step=%s decision=%s action=%s repairs=%s",
                step_count,
                decision.status,
                decision.action,
                repair_attempts,
            )

            # 4) Act on the (now validated) decision.
            if decision.status == "continue":
                observation, record = self._execute(
                    step=step_count,
                    decision=decision,
                    df=df,
                    tool_error_counts=tool_error_counts,
                    disabled_tools=disabled_tools,
                    fault_tool_active=fault == "tool_failure" and not fault_tool_consumed,
                )
                if fault == "tool_failure" and observation.error_type == "SimulatedToolError":
                    fault_tool_consumed = True
                observations.append(observation)
                tool_calls.append(record)
                if decision.action:
                    actions_done.append(decision.action)
                trace[-1].tool_status = observation.status
                trace[-1].error_type = observation.error_type
                continue  # feedback loop: the LLM sees the observation next turn

            elif decision.status == "completed":
                run_status = "completed"
                stop_reason = "goal_completed"
                report = self._build_report(
                    build_view(mode="report"),
                    observations,
                    dataset_info,
                    model_used,
                )
                final_response = self._completed_summary(report)
                break

            elif decision.status == "needs_clarification":
                run_status = "needs_clarification"
                stop_reason = "awaiting_user_input"
                final_response = decision.user_message or (
                    "I need more information before I can continue."
                )
                break

            elif decision.status == "blocked":
                run_status = "blocked"
                stop_reason = "agent_requested_block"
                final_response = decision.user_message or decision.reasoning_summary or (
                    "The request is outside what this agent is allowed to do."
                )
                errors.append("blocked: " + (decision.reasoning_summary or "")[:200])
                break

            else:  # failed
                run_status = "failed"
                stop_reason = "agent_reported_failure"
                final_response = decision.user_message or decision.reasoning_summary or (
                    "The investigation failed."
                )
                errors.append("failed: " + (decision.reasoning_summary or "")[:200])
                break

        return {
            "status": run_status,
            "final_response": final_response,
            "steps": step_count,
            "stop_reason": stop_reason,
            "tool_calls": tool_calls,
            "errors": errors,
            "report": report,
            "observations": observations,
            "trace": trace,
            "usage": usage,
            "model_used": model_used,
            "repair_attempts_total": repair_total,
        }

    # ---------------------------- internals ------------------------------- #

    def _decide_with_repair(
        self,
        state_view: Dict[str, Any],
        model: str,
        contract_fault_once: bool,
        llm_fault_once: bool,
        usage_sink: TokenUsage,
    ) -> Tuple[AgentDecision, int]:
        """One decision cycle: LLM call -> validation -> bounded repair.

        Returns (decision, repair_attempts). Raises ContractViolation when
        the repair budget is exhausted, or LLMError when the provider fails.
        """
        registry = self.registry
        disabled = set(state_view.get("disabled_tools") or [])
        messages = build_decision_messages(
            state_view,
            registry.specs(),
            max_observation_chars=self.settings.max_observation_chars,
            max_history_chars=self.settings.max_history_chars,
            max_external_items=self.settings.max_external_context_items,
        )

        repair_attempts = 0
        corrupt_next = contract_fault_once  # corrupt only the FIRST response
        llm_fault_pending = llm_fault_once
        while True:
            raw = self._llm_complete(
                state_view,
                messages,
                model,
                corrupt_response=corrupt_next,
                llm_fault_pending=llm_fault_pending,
                usage_sink=usage_sink,
            )
            corrupt_next = False
            llm_fault_pending = False
            try:
                data = extract_json_object(raw)
                decision = AgentDecision.model_validate(data)
                semantic_errors = semantic_validate(decision, registry, disabled)
                if not semantic_errors:
                    return decision, repair_attempts
                errors = semantic_errors
            except ValueError as exc:  # JSON extraction failure
                errors = [str(exc)]
            except Exception as exc:  # Pydantic ValidationError and friends
                errors = [f"Schema validation failed: {exc}"]

            # Bounded repair: 1..MAX_REPAIR_ATTEMPTS extra calls, then typed failure.
            if repair_attempts >= self.settings.max_repair_attempts:
                raise ContractViolation(errors)
            repair_attempts += 1
            logger.info("Decision rejected (%s); requesting repair %s.", errors[:2], repair_attempts)
            messages = build_repair_messages(messages, raw, errors)

    def _llm_complete(
        self,
        state_view: Dict[str, Any],
        messages: List[Dict[str, str]],
        model: str,
        corrupt_response: bool,
        llm_fault_pending: bool,
        usage_sink: TokenUsage,
    ) -> str:
        """Call the LLM, applying Arena fault injection and usage accounting.

        Per-run data (usage) flows through `usage_sink`, never through agent
        instance attributes, so a single Agent instance stays safe for
        concurrent runs.
        """
        # Fault D-LLM: simulate a one-shot provider outage.
        if llm_fault_pending:
            raise SimulatedLLMError(
                "Simulated LLM outage injected via arena_config.fault='llm_failure'."
            )

        # Fault C: corrupt the first decision to exercise the repair path.
        if corrupt_response:
            return "Oops — here is my plain-text answer without any JSON at all."

        content, provider_usage = self.llm.complete(state_view, messages, model)

        if provider_usage:
            input_tokens = provider_usage.get("prompt_tokens")
            output_tokens = provider_usage.get("completion_tokens")
            total = provider_usage.get("total_tokens")
            usage_sink.merge(
                TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total,
                    estimated_cost_usd=self.settings.cost_for(
                        model, input_tokens or 0, output_tokens or 0
                    ),
                )
            )
        return content

    def _execute(
        self,
        step: int,
        decision: AgentDecision,
        df: Any,
        tool_error_counts: Dict[str, int],
        disabled_tools: set,
        fault_tool_active: bool,
    ) -> Tuple[Observation, ToolCallRecord]:
        """Execute one validated tool call and wrap the outcome as observation.

        Never raises: every failure becomes a typed error observation the
        agent can react to on the next turn.
        """
        action = decision.action or ""
        started = time.monotonic()

        # Bounded per-tool retry policy (application-owned).
        if action in disabled_tools or tool_error_counts.get(action, 0) >= self.settings.max_tool_retries:
            disabled_tools.add(action)
            message = (
                f"Tool '{action}' already failed {tool_error_counts.get(action, 0)} time(s) "
                f"this run and is now disabled. Choose a different action."
            )
            return self._error_observation(step, action, "RetryLimitExceeded", message, started)

        # Dataset precondition: tools need a loaded dataset.
        if df is None:
            message = (
                "No dataset is loaded for this session. Ask the user to provide a CSV "
                "instead of calling tools."
            )
            return self._error_observation(step, action, "NoDatasetLoaded", message, started)

        # Fault D: inject a one-time dependency failure.
        if fault_tool_active:
            message = (
                "Simulated dependency failure injected via arena_config.fault='tool_failure'."
            )
            return self._error_observation(step, action, "SimulatedToolError", message, started)

        try:
            result = self.registry.execute(action, df, decision.arguments)
            duration = round((time.monotonic() - started) * 1000, 1)
            observation = Observation(
                step=step,
                tool=action,
                status="ok",
                result=result,
                duration_ms=duration,
            )
            record = ToolCallRecord(
                step=step,
                action=action,
                arguments=decision.arguments,
                status="ok",
                observation=result,
                duration_ms=duration,
            )
            return observation, record
        except UnknownToolError as exc:
            # Autonomy boundary enforcement (never executed anything).
            return self._error_observation(step, action, "UnknownToolError", str(exc), started)
        except InvalidToolArguments as exc:
            tool_error_counts[action] = tool_error_counts.get(action, 0) + 1
            return self._error_observation(step, action, "InvalidToolArguments", str(exc), started)
        except SimulatedToolError as exc:
            tool_error_counts[action] = tool_error_counts.get(action, 0) + 1
            return self._error_observation(step, action, "SimulatedToolError", str(exc), started)
        except Exception as exc:  # any other tool crash -> typed observation
            logger.exception("Tool %s crashed", action)
            tool_error_counts[action] = tool_error_counts.get(action, 0) + 1
            return self._error_observation(
                step, action, type(exc).__name__, str(exc)[:300], started
            )

    def _error_observation(
        self,
        step: int,
        action: str,
        error_type: str,
        message: str,
        started: float,
    ) -> Tuple[Observation, ToolCallRecord]:
        duration = round((time.monotonic() - started) * 1000, 1)
        observation = Observation(
            step=step,
            tool=action or "(unknown)",
            status="error",
            error_type=error_type,
            message=message,
            duration_ms=duration,
        )
        record = ToolCallRecord(
            step=step,
            action=action or "(unknown)",
            arguments={},
            status="error",
            error=f"{error_type}: {message}",
            duration_ms=duration,
        )
        return observation, record

    def _build_report(
        self,
        report_view: Dict[str, Any],
        observations: List[Observation],
        dataset_info: Optional[DatasetInfo],
        model: str,
    ) -> QualityReport:
        """Try LLM report generation, fall back to the deterministic builder."""
        checks_performed = sorted({obs.tool for obs in observations if obs.status == "ok"})
        checks_not_performed = [n for n in self.registry.names() if n not in checks_performed]
        try:
            messages = build_report_messages(
                report_view, checks_not_performed, self.settings.max_observation_chars
            )
            raw, _usage = self.llm.complete(report_view, messages, model)
            data = extract_json_object(raw)
            report = QualityReport.model_validate(data)
            # Trust but verify: keep the registry-derived check lists honest.
            report.checks_performed = checks_performed
            report.checks_not_performed = checks_not_performed
            return report
        except Exception as exc:  # noqa: BLE001 - fallback must always work
            logger.warning("LLM report generation failed (%s); using deterministic builder.", exc)
            return build_deterministic_report(observations, self.registry, dataset_info)

    @staticmethod
    def _completed_summary(report: QualityReport) -> str:
        """User-facing one-paragraph summary of the completed report."""
        summary = report.dataset_summary or {}
        name = summary.get("filename") or "the dataset"
        if report.overall_status == "clean":
            return (
                f"Investigation of '{name}' complete: no significant data-quality "
                f"issues were found by the checks performed ({', '.join(report.checks_performed)})."
            )
        if report.overall_status == "investigation_incomplete":
            return (
                f"Investigation of '{name}' ended before any check could complete. "
                f"See errors and limitations for details."
            )
        categories = sorted({f.category for f in report.findings})
        return (
            f"Investigation of '{name}' complete: {len(report.findings)} finding(s) "
            f"in {len(categories)} category/categories ({', '.join(categories)}). "
            f"The structured report below lists evidence and recommendations."
        )

    @staticmethod
    def _dataset_summary(dataset_info: Optional[DatasetInfo]) -> str:
        if dataset_info is None:
            return "(no dataset loaded)"
        return (
            f"file='{dataset_info.filename}', rows={dataset_info.rows}, "
            f"columns={dataset_info.columns}, "
            f"column_names={dataset_info.column_names[:25]}"
        )