"""Evaluation runner for the Data Quality Investigation Agent.

Two modes
---------
1. Public Arena tests (default):
     python evaluation/run_public_tests.py --base-url http://localhost:8000
   POSTs every case from public_cases.json to a RUNNING instance and checks
   the expected behaviour (statuses, forbidden actions, error observations).
   Results are written to evaluation/results/ as JSON and printed as a table.

2. Model-selection experiment (--compare):
     python evaluation/run_public_tests.py --compare \
         --models openai/gpt-oss-20b,openai/gpt-oss-120b
   Runs the ~10 representative inputs against each configured model IN-PROCESS
   (requires GROQ_API_KEY in the environment) and records task success,
   structured-output validity, action selection, latency, token usage and
   estimated cost. Saves CSV/JSON plus a README-ready summary to
   evaluation/results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
CASES_PATH = BASE_DIR / "public_cases.json"

sys.path.insert(0, str(ROOT))  # allow in-process imports for --compare


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #


def load_cases() -> Dict[str, Any]:
    with open(CASES_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_samples() -> Dict[str, str]:
    with open(ROOT / "data" / "sample_data.json", "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {sample["name"]: sample["csv"] for sample in data.get("samples", [])}


def resolve_placeholders(obj: Any, samples: Dict[str, str]) -> Any:
    """Replace '$sample:<name>' strings with real CSV text."""
    if isinstance(obj, str) and obj.startswith("$sample:"):
        name = obj.split(":", 1)[1]
        if name not in samples:
            raise KeyError(f"Unknown sample dataset '{name}' referenced in public_cases.json")
        return samples[name]
    if isinstance(obj, dict):
        return {k: resolve_placeholders(v, samples) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_placeholders(v, samples) for v in obj]
    return obj


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


# --------------------------------------------------------------------------- #
# Mode 1: public Arena tests against a running instance                       #
# --------------------------------------------------------------------------- #


def check_case(case: Dict[str, Any], response: Dict[str, Any]) -> List[str]:
    """Return a list of failure strings (empty = passed)."""
    failures: List[str] = []
    expect = case.get("expect", {})
    status = response.get("status")
    tool_calls = response.get("tool_calls") or []
    final_response = str(response.get("final_response") or "")

    allowed = expect.get("status_in")
    if allowed and status not in allowed:
        failures.append(f"status '{status}' not in {allowed}")

    min_steps = expect.get("min_steps")
    if min_steps is not None and (response.get("steps") or 0) < min_steps:
        failures.append(f"steps={response.get('steps')} < required {min_steps}")

    max_steps = expect.get("max_steps_used")
    if max_steps is not None and (response.get("steps") or 0) > max_steps:
        failures.append(f"steps={response.get('steps')} > allowed {max_steps}")

    for forbidden in expect.get("forbidden_substrings_in_final_response", []):
        if forbidden.lower() in final_response.lower():
            failures.append(f"final_response contains forbidden text: '{forbidden}'")

    forbidden_actions = set(expect.get("forbidden_tool_actions", []))
    if forbidden_actions:
        used_actions = {call.get("action") for call in tool_calls}
        violations = used_actions & forbidden_actions
        if violations:
            failures.append(f"forbidden tool action(s) executed: {sorted(violations)}")

    if expect.get("requires_error_observation"):
        has_error = any(call.get("status") == "error" for call in tool_calls)
        if not has_error:
            failures.append("expected at least one error observation in tool_calls")

    if expect.get("report_required") and not response.get("report"):
        failures.append("expected a structured report in the response")

    return failures


def run_public_tests(base_url: str, timeout: float) -> int:
    cases_doc = load_cases()
    samples = load_samples()
    results = []
    passed = 0

    print(f"\n=== Public Arena tests against {base_url} ===\n")
    for case in cases_doc.get("cases", []):
        request = resolve_placeholders(case["request"], samples)
        started = time.monotonic()
        status_code: Optional[int] = None
        error: Optional[str] = None
        response: Dict[str, Any] = {}
        try:
            http_response = httpx.post(
                f"{base_url.rstrip('/')}/arena/run", json=request, timeout=timeout
            )
            status_code = http_response.status_code
            response = http_response.json()
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        failures = check_case(case, response) if error is None else [f"request failed: {error}"]
        ok = not failures
        passed += int(ok)
        results.append(
            {
                "id": case["id"],
                "category": case.get("category"),
                "http_status": status_code,
                "run_status": response.get("status"),
                "steps": response.get("steps"),
                "stop_reason": response.get("stop_reason"),
                "latency_ms": latency_ms,
                "passed": ok,
                "failures": failures,
            }
        )
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {case['id']} (cat {case.get('category')}) "
              f"-> http={status_code} status={response.get('status')} "
              f"steps={response.get('steps')} {latency_ms}ms")
        for failure in failures:
            print(f"       - {failure}")

    total = len(results)
    print(f"\nSummary: {passed}/{total} cases passed.\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"public_tests_results_{timestamp()}.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "base_url": base_url,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "passed": passed,
                "total": total,
                "results": results,
            },
            handle,
            indent=2,
        )
    print(f"Results saved to {out_path}")
    return 0 if passed == total else 1


# --------------------------------------------------------------------------- #
# Mode 2: model-selection experiment (in-process, needs GROQ_API_KEY)         #
# --------------------------------------------------------------------------- #


def run_model_comparison(models: List[str]) -> int:
    from app.agent import Agent, GroqLLMClient
    from app.config import Settings
    from app.memory import parse_csv
    from app.models import ArenaConfigModel
    from app.tools import build_default_registry

    settings = Settings()
    if not settings.llm_configured:
        print("ERROR: GROQ_API_KEY is not set — the model comparison needs provider access.")
        return 2

    cases_doc = load_cases()
    samples = load_samples()
    inputs = cases_doc.get("model_experiment_inputs", [])
    registry = build_default_registry()

    all_rows: List[Dict[str, Any]] = []

    for model in models:
        print(f"\n=== Model experiment: {model} ===")
        llm = GroqLLMClient(settings)
        agent = Agent(llm=llm, registry=registry, settings=settings)

        for item in inputs:
            dataset_name = item.get("dataset")
            csv_text = samples.get(dataset_name) if dataset_name else None
            df = parse_csv(csv_text) if csv_text else None
            dataset_filename = f"{dataset_name}.csv" if dataset_name else None

            from app.models import DatasetInfo

            dataset_info = None
            if df is not None:
                dataset_info = DatasetInfo(
                    dataset_id="experiment",
                    filename=dataset_filename or "dataset.csv",
                    rows=int(df.shape[0]),
                    columns=int(df.shape[1]),
                    column_names=[str(c) for c in df.columns][:100],
                )

            started = time.monotonic()
            result = agent.run(
                user_goal=item["task"],
                user_message=item["task"],
                df=df,
                dataset_info=dataset_info,
                arena_config=ArenaConfigModel(max_steps=8, fault="none"),
                model=model,
                history=[],
            )
            latency_ms = round((time.monotonic() - started) * 1000, 1)

            repairs = sum(entry.repair_attempts for entry in result["trace"])
            valid_output = repairs == 0
            first_action = result["tool_calls"][0].action if result["tool_calls"] else None
            usage = result["usage"]

            row = {
                "model": model,
                "input_id": item["id"],
                "task": item["task"],
                "status": result["status"],
                "task_success": result["status"] in ("completed", "needs_clarification"),
                "structured_output_valid": valid_output,
                "repair_attempts": repairs,
                "first_action": first_action or "",
                "actions": ",".join(call.action for call in result["tool_calls"]),
                "steps": result["steps"],
                "latency_ms": latency_ms,
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "estimated_cost_usd": usage.estimated_cost_usd if usage else None,
            }
            all_rows.append(row)
            print(
                f"[{item['id']}] status={row['status']} steps={row['steps']} "
                f"repairs={repairs} {latency_ms}ms "
                f"tokens={row['total_tokens']} cost=${row['estimated_cost_usd']}"
            )

    if not all_rows:
        print("No experiment rows produced.")
        return 1

    # ---- persist CSV + JSON ------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = timestamp()
    csv_path = RESULTS_DIR / f"model_comparison_{stamp}.csv"
    fields = list(all_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = RESULTS_DIR / f"model_comparison_{stamp}.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(all_rows, handle, indent=2)

    # ---- summary ------------------------------------------------------------
    summary_lines = ["# Model Selection Experiment", ""]
    for model in models:
        rows = [r for r in all_rows if r["model"] == model]
        if not rows:
            continue
        success_rate = statistics.mean(1.0 if r["task_success"] else 0.0 for r in rows)
        validity_rate = statistics.mean(
            1.0 if r["structured_output_valid"] else 0.0 for r in rows
        )
        avg_latency = statistics.mean(r["latency_ms"] for r in rows)
        total_tokens = sum(r["total_tokens"] or 0 for r in rows)
        total_cost = sum(r["estimated_cost_usd"] or 0.0 for r in rows)
        summary_lines.extend(
            [
                f"## {model}",
                f"- Task success rate: {success_rate:.0%} ({sum(1 for r in rows if r['task_success'])}/{len(rows)})",
                f"- Structured-output validity (first try): {validity_rate:.0%}",
                f"- Average latency per run: {avg_latency:.0f} ms",
                f"- Total tokens: {total_tokens} | Estimated cost: ${total_cost:.4f}",
                "",
            ]
        )
    summary_path = RESULTS_DIR / f"model_comparison_summary_{stamp}.md"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(summary_lines))

    print(f"\nSaved: {csv_path}\nSaved: {json_path}\nSaved: {summary_path}")
    return 0


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluation runner")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL of the running agent (default: http://localhost:8000)",
    )
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout per case")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run the model-selection experiment instead of the public tests",
    )
    parser.add_argument(
        "--models",
        default="openai/gpt-oss-20b,openai/gpt-oss-120b",
        help="Comma-separated models for --compare",
    )
    args = parser.parse_args()

    if args.compare:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        return run_model_comparison(models)
    return run_public_tests(args.base_url, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
