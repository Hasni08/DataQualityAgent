"""Application configuration.

Every runtime limit and provider setting is read from environment variables
so that the exact same code runs locally, in tests and on Render.

IMPORTANT DESIGN RULE: the *application* owns every limit in this file.
The LLM is never allowed to change a limit, bypass it, or even see it as
something it can negotiate about.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


def _load_env_file() -> None:
    """Load a local `.env` file into os.environ (once, at import time).

    Search order (first match wins):
      1. `<current working directory>/.env`
      2. `<project root>/.env`  (the folder containing app/, run.py, ...)

    Accepted format: KEY=value lines; blank lines and #-comments ignored;
    surrounding single/double quotes stripped; UTF-8 BOM tolerated (Notepad).
    Variables already present in the real environment are NEVER overwritten,
    so shell/CI/Render settings always take priority over the local file.
    """
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[1] / ".env",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


_load_env_file()


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    """Central configuration. All values are overridable via environment."""

    # ------------------------------------------------------------------ #
    # LLM provider (Groq, OpenAI-compatible endpoint)                    #
    # ------------------------------------------------------------------ #
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_base_url: str = field(
        default_factory=lambda: _env_str(
            "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
        )
    )
    default_model: str = field(
        default_factory=lambda: _env_str("GROQ_MODEL", "openai/gpt-oss-20b")
    )
    available_models: Tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m.strip()
            for m in _env_str(
                "AVAILABLE_MODELS",
                "openai/gpt-oss-20b,openai/gpt-oss-120b",
            ).split(",")
            if m.strip()
        )
    )
    # Per-call behaviour
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1))
    max_output_tokens: int = field(default_factory=lambda: _env_int("MAX_OUTPUT_TOKENS", 1024))
    request_timeout_seconds: float = field(
        default_factory=lambda: _env_float("REQUEST_TIMEOUT_SECONDS", 30)
    )
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 1))
    reasoning_effort: str = field(
        default_factory=lambda: _env_str("LLM_REASONING_EFFORT", "low")
    )

    # ------------------------------------------------------------------ #
    # Agent limits (application-owned; the model cannot change them)     #
    # ------------------------------------------------------------------ #
    max_agent_steps: int = field(default_factory=lambda: _env_int("MAX_AGENT_STEPS", 6))
    # Hard ceiling for a single run, even if a request asks for more steps.
    hard_max_steps: int = field(default_factory=lambda: _env_int("HARD_MAX_STEPS", 12))
    max_repair_attempts: int = field(default_factory=lambda: _env_int("MAX_REPAIR_ATTEMPTS", 2))
    max_tool_retries: int = field(default_factory=lambda: _env_int("MAX_TOOL_RETRIES", 2))
    run_timeout_seconds: float = field(
        default_factory=lambda: _env_float("RUN_TIMEOUT_SECONDS", 120)
    )

    # ------------------------------------------------------------------ #
    # Memory limits (bounded context)                                    #
    # ------------------------------------------------------------------ #
    max_history_messages: int = field(
        default_factory=lambda: _env_int("MAX_HISTORY_MESSAGES", 10)
    )
    max_sessions: int = field(default_factory=lambda: _env_int("MAX_SESSIONS", 200))
    max_stored_datasets: int = field(
        default_factory=lambda: _env_int("MAX_STORED_DATASETS", 50)
    )

    # ------------------------------------------------------------------ #
    # Dataset limits (security hygiene)                                  #
    # ------------------------------------------------------------------ #
    max_upload_bytes: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_BYTES", 2_000_000))
    max_csv_rows: int = field(default_factory=lambda: _env_int("MAX_CSV_ROWS", 5000))

    # ------------------------------------------------------------------ #
    # Prompt size caps (bounded context window usage)                    #
    # ------------------------------------------------------------------ #
    max_observation_chars: int = field(
        default_factory=lambda: _env_int("MAX_OBSERVATION_CHARS", 700)
    )
    max_history_chars: int = field(
        default_factory=lambda: _env_int("MAX_HISTORY_CHARS", 300)
    )
    max_external_context_chars: int = field(
        default_factory=lambda: _env_int("MAX_EXTERNAL_CONTEXT_CHARS", 1500)
    )
    max_external_context_items: int = field(
        default_factory=lambda: _env_int("MAX_EXTERNAL_CONTEXT_ITEMS", 5)
    )

    # ------------------------------------------------------------------ #
    # Resilience / demo switch:                                          #
    # If no GROQ_API_KEY is configured and ALLOW_MOCK_LLM=true, the app  #
    # runs with a deterministic rule-based mock LLM so the system can be #
    # demonstrated offline. Clearly labelled in every response.          #
    # ------------------------------------------------------------------ #
    allow_mock_llm: bool = field(default_factory=lambda: _env_bool("ALLOW_MOCK_LLM", False))

    # ------------------------------------------------------------------ #
    # Cost table: approximate USD price per 1M tokens (input, output).   #
    # Used only for the optional estimated-cost metric; if a model is    #
    # missing, estimated cost is reported as None.                       #
    # ------------------------------------------------------------------ #
    model_prices: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "openai/gpt-oss-20b": (0.10, 0.50),
            "openai/gpt-oss-120b": (0.15, 0.75),
        }
    )

    @property
    def llm_configured(self) -> bool:
        return bool(self.groq_api_key)

    def resolve_model(self, requested: str | None) -> str:
        """Return the model to use for a run.

        A request may pick any of the configured models; anything else
        silently falls back to the default model.
        """
        if requested and requested in self.available_models:
            return requested
        return self.default_model

    def to_safe_dict(self) -> Dict[str, object]:
        """Config summary safe to expose via the API (no secrets)."""
        return {
            "default_model": self.default_model,
            "available_models": list(self.available_models),
            "max_agent_steps": self.max_agent_steps,
            "hard_max_steps": self.hard_max_steps,
            "max_repair_attempts": self.max_repair_attempts,
            "max_tool_retries": self.max_tool_retries,
            "max_history_messages": self.max_history_messages,
            "max_csv_rows": self.max_csv_rows,
            "max_upload_bytes": self.max_upload_bytes,
            "request_timeout_seconds": self.request_timeout_seconds,
            "run_timeout_seconds": self.run_timeout_seconds,
            "llm_configured": self.llm_configured,
            "allow_mock_llm": self.allow_mock_llm,
        }

    def cost_for(self, model: str, input_tokens: int, output_tokens: int) -> float | None:
        """Estimated cost in USD, or None when the model price is unknown."""
        price = self.model_prices.get(model)
        if price is None:
            return None
        rate_in, rate_out = price
        return round(
            (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000, 6
        )
