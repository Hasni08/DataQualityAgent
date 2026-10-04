"""Bounded in-memory session + dataset storage.

Design notes (documented in the README as required by the assignment):
- History is stored as *typed* ChatMessage objects (the equivalent of
  LangChain message objects, without the dependency).
- Sessions and datasets live in-process only: they are lost on restart, and
  the deployment runs a single worker. Redis/DB persistence is optional and
  intentionally not used for Assignment 1.
- All containers are bounded: MAX_SESSIONS sessions, MAX_HISTORY_MESSAGES
  messages per session, MAX_STORED_DATASETS datasets.
"""

import io
import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from app.models import ChatMessage, DatasetInfo


class InvalidDatasetError(Exception):
    """Raised for user-facing dataset problems (friendly, typed message)."""


def parse_csv(text: str) -> pd.DataFrame:
    """Parse CSV text into a DataFrame with typed, user-friendly failures."""
    if text is None or not text.strip():
        raise InvalidDatasetError("Dataset is empty. Provide a CSV with a header row and data.")
    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError as exc:
        raise InvalidDatasetError("Dataset is empty (no rows could be read).") from exc
    except pd.errors.ParserError:
        # Retry once with automatic separator detection / python engine.
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as exc:
            raise InvalidDatasetError(
                "The file could not be parsed as CSV. Check the delimiter, "
                "quoting and that every row has the same number of columns."
            ) from exc
    except UnicodeDecodeError as exc:
        raise InvalidDatasetError(
            "The file is not valid UTF-8 text. Please upload a plain CSV file."
        ) from exc

    if df.empty:
        raise InvalidDatasetError("Dataset has a header but no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


class Session:
    """One conversation: bounded history + pointers to the active goal/dataset."""

    def __init__(self, session_id: str, max_history_messages: int = 10):
        self.session_id = session_id
        self.max_history_messages = max_history_messages
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.last_active = datetime.now(timezone.utc)
        self.messages: List[ChatMessage] = []
        self.user_goal: Optional[str] = None
        self.dataset_id: Optional[str] = None

    def touch(self) -> None:
        self.last_active = datetime.now(timezone.utc)

    def add_message(self, role: str, content: str) -> ChatMessage:
        message = ChatMessage(role=role, content=content)  # type: ignore[arg-type]
        self.messages.append(message)
        # Bound the history: keep only the most recent N messages.
        if len(self.messages) > self.max_history_messages:
            self.messages = self.messages[-self.max_history_messages:]
        self.touch()
        return message

    def history(self) -> List[ChatMessage]:
        return list(self.messages)


class SessionStore:
    """Thread-safe bounded map of session_id -> Session."""

    def __init__(self, max_sessions: int = 200, max_history_messages: int = 10):
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()
        self.max_sessions = max_sessions
        self.max_history_messages = max_history_messages

    def create(self, session_id: Optional[str] = None) -> Session:
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                # Evict the least recently active session.
                oldest_id = min(self._sessions, key=lambda s: self._sessions[s].last_active)
                del self._sessions[oldest_id]
            session = Session(
                session_id=session_id or uuid.uuid4().hex,
                max_history_messages=self.max_history_messages,
            )
            self._sessions[session.session_id] = session
            return session

    def get(self, session_id: str) -> Optional[Session]:
        with self._lock:
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: Optional[str], new_session: bool = False) -> Session:
        """Resolve the session for a request.

        - new_session=True or no id -> fresh session
        - known id -> existing session (continues the conversation)
        - unknown id -> new session created *with that id* so clients that
          persisted an id across a server restart keep working.
        """
        if new_session or not session_id:
            return self.create()
        with self._lock:
            existing = self._sessions.get(session_id)
        if existing is not None:
            existing.touch()
            return existing
        return self.create(session_id=session_id)

    def reset(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)


class DatasetStore:
    """Thread-safe bounded store of parsed datasets (uploaded + built-in samples)."""

    def __init__(self, max_datasets: int = 50):
        self._datasets: Dict[str, Dict[str, object]] = {}
        self._protected: set = set()
        self._lock = threading.Lock()
        self.max_datasets = max_datasets

    def store_dataframe(
        self,
        df: pd.DataFrame,
        filename: str,
        dataset_id: Optional[str] = None,
        protected: bool = False,
    ) -> DatasetInfo:
        with self._lock:
            if dataset_id is None:
                dataset_id = uuid.uuid4().hex
                while dataset_id in self._datasets:  # pragma: no cover - unlikely
                    dataset_id = uuid.uuid4().hex
            if len(self._datasets) >= self.max_datasets:
                # Evict an arbitrary non-protected entry (samples are protected).
                for key in list(self._datasets):
                    if key not in self._protected:
                        del self._datasets[key]
                        break
                else:  # pragma: no cover - all-protected fallback
                    del self._datasets[next(iter(self._datasets))]
            self._datasets[dataset_id] = {
                "df": df,
                "filename": filename,
            }
            if protected:
                self._protected.add(dataset_id)
            return DatasetInfo(
                dataset_id=dataset_id,
                filename=filename,
                rows=int(df.shape[0]),
                columns=int(df.shape[1]),
                column_names=[str(c) for c in df.columns][:100],
            )

    def get(self, dataset_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            entry = self._datasets.get(dataset_id)
            if entry is None:
                return None
            return {"df": entry["df"], "filename": entry["filename"]}

    def count(self) -> int:
        with self._lock:
            return len(self._datasets)
