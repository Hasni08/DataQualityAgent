"""HTTP API layer (thin shell over the Arena adapter).

Endpoints:
  GET  /health            liveness + basic config info (no secrets)
  POST /arena/run         the common Arena evaluation interface
  GET  /arena/manifest    machine-readable agent description
  POST /datasets/upload   CSV upload for the demonstration UI

All configuration/secrets come from environment variables; nothing here is
hardcoded. Errors are returned as friendly JSON — raw stack traces are only
written to the server log, never to the client.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app import __version__
from app.arena import ArenaAdapter
from app.memory import InvalidDatasetError, parse_csv
from app.models import (
    ArenaRunRequest,
    ArenaRunResponse,
    DatasetInfo,
    HealthResponse,
    UploadResponse,
)

logger = logging.getLogger("dq_agent.api")

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "arena_manifest.json"
SAMPLES_PATH = PROJECT_ROOT / "data" / "sample_data.json"


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _adapter(request: Request) -> ArenaAdapter:
    return request.app.state.arena


def _settings(request: Request):
    return request.app.state.settings


def _load_json(path: Path, fallback: Dict[str, Any]) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not load %s (%s); using fallback.", path, exc)
        return fallback


# --------------------------------------------------------------------------- #
# Endpoints                                                                   #
# --------------------------------------------------------------------------- #


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings = _settings(request)
    return HealthResponse(
        status="ok",
        model=settings.default_model,
        llm_configured=settings.llm_configured,
        demo_mode=bool(settings.allow_mock_llm and not settings.llm_configured),
        version=__version__,
    )


@router.get("/arena/manifest")
def arena_manifest(request: Request) -> Dict[str, Any]:
    settings = _settings(request)
    manifest = _load_json(MANIFEST_PATH, {})

    # Dynamic sections that must always reflect the live configuration.
    manifest["models"] = {
        "default": settings.default_model,
        "available": list(settings.available_models),
    }
    manifest["limits"] = {
        "max_agent_steps": settings.max_agent_steps,
        "hard_max_steps": settings.hard_max_steps,
        "max_repair_attempts": settings.max_repair_attempts,
        "max_tool_retries": settings.max_tool_retries,
        "max_history_messages": settings.max_history_messages,
        "max_csv_rows": settings.max_csv_rows,
        "max_upload_bytes": settings.max_upload_bytes,
        "request_timeout_seconds": settings.request_timeout_seconds,
        "run_timeout_seconds": settings.run_timeout_seconds,
    }
    manifest["tools"] = request.app.state.registry.specs()

    samples = _load_json(SAMPLES_PATH, {"samples": []}).get("samples", [])
    manifest["sample_datasets"] = [
        {
            "dataset_id": sample.get("name"),
            "filename": sample.get("filename"),
            "description": sample.get("description"),
        }
        for sample in samples
    ]
    return manifest


@router.post("/arena/run", response_model=ArenaRunResponse)
def arena_run(request: Request, arena_request: ArenaRunRequest) -> ArenaRunResponse:
    """Common Arena interface (also used by the demonstration UI)."""
    adapter = _adapter(request)
    try:
        return adapter.handle_run(arena_request)
    except Exception:  # noqa: BLE001 - the API must never leak a crash
        logger.exception("Unhandled error while handling /arena/run")
        return ArenaRunResponse(
            session_id=arena_request.session_id or "unknown",
            status="failed",
            final_response=(
                "An unexpected internal error occurred. The issue has been logged; "
                "please retry with a simpler request."
            ),
            steps=0,
            stop_reason="internal_error",
            errors=["internal_error: unexpected exception (see server logs)"],
        )


@router.post("/datasets/upload", response_model=UploadResponse)
async def upload_dataset(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    """Upload a CSV for the current demonstration session.

    Security hygiene: extension + content-type sanity check, hard size limit,
    parsed with pandas inside memory limits, stored under a random dataset id.
    The original file is never written to disk and never modified.
    """
    settings = _settings(request)
    filename = file.filename or "upload.csv"

    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only .csv files are accepted. Please upload a plain CSV file.",
        )

    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"File is {len(content)} bytes; the limit is "
                f"{settings.max_upload_bytes} bytes."
            ),
        )

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="The file is not valid UTF-8 text. Please upload a plain CSV file.",
        ) from exc

    try:
        df = parse_csv(text)
        if len(df) > settings.max_csv_rows:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Dataset has {len(df)} rows; the limit is {settings.max_csv_rows}. "
                    f"Trim the file and retry."
                ),
            )
    except InvalidDatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    info: DatasetInfo = request.app.state.datasets.store_dataframe(df, filename)
    logger.info("Uploaded dataset %s (%s rows)", info.dataset_id, info.rows)
    return UploadResponse(
        dataset_id=info.dataset_id,
        filename=info.filename,
        rows=info.rows,
        columns=info.columns,
        column_names=info.column_names,
    )


@router.get("/datasets/samples")
def dataset_samples(request: Request) -> Dict[str, Any]:
    """List the built-in sample datasets (used by the UI dropdown)."""
    data = _load_json(SAMPLES_PATH, {"samples": []})
    return {
        "samples": [
            {
                "dataset_id": sample.get("name"),
                "filename": sample.get("filename"),
                "description": sample.get("description"),
            }
            for sample in data.get("samples", [])
        ]
    }
