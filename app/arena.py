"""Arena adapter.

This module is the glue between the common Arena HTTP contract
(POST /arena/run) and the agent core. It owns:

  - session resolution (multi-turn conversations with a stable session id)
  - dataset resolution (inline CSV, uploaded dataset, built-in sample, or the
    dataset already attached to the session)
  - invoking the bounded agent loop
  - assembling the ArenaRunResponse

Keeping this logic here makes `api.py` a thin HTTP shell and makes the Arena
contract easy to test in isolation.
"""

import logging
from typing import Dict, List, Optional, Tuple

from app.agent import Agent
from app.config import Settings
from app.memory import DatasetStore, InvalidDatasetError, Session, SessionStore
from app.models import (
    ArenaRunRequest,
    ArenaRunResponse,
    DatasetInfo,
    Observation,
    TokenUsage,
    TraceEntry,
)
from app.tools import ToolRegistry

logger = logging.getLogger("dq_agent.arena")


class ArenaAdapter:
    """Stateful adapter wired to the shared stores and the agent."""

    def __init__(
        self,
        settings: Settings,
        agent: Agent,
        registry: ToolRegistry,
        sessions: SessionStore,
        datasets: DatasetStore,
    ):
        self.settings = settings
        self.agent = agent
        self.registry = registry
        self.sessions = sessions
        self.datasets = datasets

    # ------------------------------------------------------------------ #
    # Main entry point used by POST /arena/run                            #
    # ------------------------------------------------------------------ #

    def handle_run(self, request: ArenaRunRequest) -> ArenaRunResponse:
        # 1) Resolve (or create) the conversation session.
        session = self.sessions.get_or_create(request.session_id, request.new_session)

        # 2) Resolve the dataset for this turn.
        try:
            df, dataset_info = self._resolve_dataset(request, session)
        except InvalidDatasetError as exc:
            logger.info("Invalid dataset from request: %s", exc)
            return ArenaRunResponse(
                session_id=session.session_id,
                status="failed",
                final_response=f"The dataset could not be used: {exc}",
                steps=0,
                stop_reason="invalid_dataset",
                errors=[f"invalid_dataset: {exc}"],
            )

        # 3) Preserve the user goal across clarification turns.
        user_goal = session.user_goal or request.task.strip()
        session.user_goal = user_goal

        # 4) Run the bounded agent loop.
        history = session.history()
        model_used = self.settings.resolve_model(request.model)
        result = self.agent.run(
            user_goal=user_goal,
            user_message=request.task,
            df=df,
            dataset_info=dataset_info,
            external_context=request.external_context,
            arena_config=request.arena_config,
            model=model_used,
            history=history,
        )

        # 5) Record the exchange in the bounded conversation history.
        session.add_message("user", request.task)
        session.add_message("assistant", result["final_response"])
        if dataset_info is not None:
            session.dataset_id = dataset_info.dataset_id

        # 6) Assemble the response.
        response = ArenaRunResponse(
            session_id=session.session_id,
            status=result["status"],
            final_response=result["final_response"],
            steps=result["steps"],
            stop_reason=result["stop_reason"],
            tool_calls=result["tool_calls"],
            errors=result["errors"],
            report=result["report"],
            observations=result["observations"],
            trace=result["trace"],
            usage=result["usage"],
            model_used=result["model_used"],
            dataset=dataset_info,
        )
        logger.info(
            "arena run session=%s status=%s steps=%s stop=%s",
            response.session_id,
            response.status,
            response.steps,
            response.stop_reason,
        )
        return response

    # ------------------------------------------------------------------ #
    # Dataset resolution                                                  #
    # ------------------------------------------------------------------ #

    def _resolve_dataset(
        self,
        request: ArenaRunRequest,
        session: Session,
    ) -> Tuple[Optional[object], Optional[DatasetInfo]]:
        """Priority: inline CSV > dataset_id > session's stored dataset."""
        # An explicitly provided but empty/invalid CSV must fail as
        # invalid_dataset rather than silently meaning "no dataset".
        if request.dataset_csv is not None:
            size = len(request.dataset_csv.encode("utf-8"))
            if size > self.settings.max_upload_bytes:
                raise InvalidDatasetError(
                    f"Inline dataset is {size} bytes; the limit is "
                    f"{self.settings.max_upload_bytes} bytes."
                )
            df = _parse_with_row_limit(request.dataset_csv, self.settings.max_csv_rows)
            info = self.datasets.store_dataframe(
                df, request.dataset_filename or "inline-upload.csv"
            )
            return df, info

        if request.dataset_id:
            entry = self.datasets.get(request.dataset_id)
            if entry is None:
                raise InvalidDatasetError(
                    f"Unknown dataset_id '{request.dataset_id}'. Upload a dataset "
                    f"or pick one of the built-in samples."
                )
            return entry["df"], self._info_from_entry(request.dataset_id, entry)

        if session.dataset_id:
            entry = self.datasets.get(session.dataset_id)
            if entry is not None:
                return entry["df"], self._info_from_entry(session.dataset_id, entry)

        return None, None

    @staticmethod
    def _info_from_entry(dataset_id: str, entry: Dict[str, object]) -> DatasetInfo:
        df = entry["df"]
        return DatasetInfo(
            dataset_id=dataset_id,
            filename=str(entry.get("filename", "dataset.csv")),
            rows=int(df.shape[0]),
            columns=int(df.shape[1]),
            column_names=[str(c) for c in df.columns][:100],
        )


def _parse_with_row_limit(text: str, max_rows: int):
    """Parse CSV text and enforce the row limit (memory safety)."""
    from app.memory import parse_csv

    df = parse_csv(text)
    if len(df) > max_rows:
        raise InvalidDatasetError(
            f"Dataset has {len(df)} rows; the limit is {max_rows}. "
            f"Trim the file and retry."
        )
    return df
