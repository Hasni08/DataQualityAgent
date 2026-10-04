"""FastAPI application factory.

Wires together: settings (env), the tool registry, the LLM client
(Groq / mock / unconfigured), the bounded agent, the Arena adapter,
the in-memory stores, CORS, logging, and the static demonstration UI.

`create_app()` is a factory so that tests can inject a mock LLM client and
custom settings while production uses the real provider.
"""

import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.agent import Agent, GroqLLMClient, MockLLMClient, UnconfiguredLLMClient
from app.api import router
from app.arena import ArenaAdapter
from app.config import Settings
from app.memory import DatasetStore, SessionStore
from app.tools import build_default_registry

logger = logging.getLogger("dq_agent.main")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _configure_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Keep noisy third-party loggers reasonably quiet.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def _select_llm(settings: Settings):
    """Choose the LLM client from configuration.

    1. GROQ_API_KEY set  -> real Groq client
    2. ALLOW_MOCK_LLM=true (and no key) -> deterministic mock, labelled DEMO MODE
    3. otherwise         -> unconfigured client that answers with a typed
                            failure instead of crashing
    """
    if settings.llm_configured:
        logger.info("LLM: Groq client with model %s", settings.default_model)
        return GroqLLMClient(settings)
    if settings.allow_mock_llm:
        logger.warning(
            "LLM: no GROQ_API_KEY configured - running in DEMO MODE with the "
            "deterministic mock client (clearly labelled in responses)."
        )
        return MockLLMClient()
    logger.warning("LLM: no GROQ_API_KEY configured and mock mode disabled.")
    return UnconfiguredLLMClient()


def create_app(settings: Optional[Settings] = None, llm: Optional[object] = None) -> FastAPI:
    """Build the FastAPI application.

    settings: override configuration (tests)
    llm:      inject an LLM client (tests); defaults to configuration-based choice
    """
    _configure_logging()
    settings = settings or Settings()

    registry = build_default_registry()
    llm_client = llm if llm is not None else _select_llm(settings)
    agent = Agent(llm=llm_client, registry=registry, settings=settings)

    sessions = SessionStore(
        max_sessions=settings.max_sessions,
        max_history_messages=settings.max_history_messages,
    )
    datasets = DatasetStore(max_datasets=settings.max_stored_datasets)
    _load_sample_datasets(datasets)

    arena = ArenaAdapter(
        settings=settings,
        agent=agent,
        registry=registry,
        sessions=sessions,
        datasets=datasets,
    )

    app = FastAPI(
        title="Data Quality Investigation Agent",
        version=__version__,
        description=(
            "Bounded single-agent application that investigates CSV datasets "
            "for data-quality problems. Arena interface: POST /arena/run."
        ),
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.agent = agent
    app.state.sessions = sessions
    app.state.datasets = datasets
    app.state.arena = arena

    # The demonstration UI may be hosted elsewhere during development.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(str(STATIC_DIR / "index.html"))

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request, exc):  # noqa: ANN001
        logger.exception("Unhandled exception on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error (details are in the server log)."},
        )

    logger.info(
        "Data Quality Investigation Agent ready (model=%s, llm_configured=%s, demo=%s)",
        settings.default_model,
        settings.llm_configured,
        bool(settings.allow_mock_llm and not settings.llm_configured),
    )
    return app


def _load_sample_datasets(datasets: DatasetStore) -> None:
    """Register the built-in sample datasets (data/sample_data.json)."""
    path = Path(__file__).resolve().parents[1] / "data" / "sample_data.json"
    try:
        import json

        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        for sample in data.get("samples", []):
            name = sample.get("name")
            csv_text = sample.get("csv", "")
            try:
                from app.memory import parse_csv

                df = parse_csv(csv_text)
                datasets.store_dataframe(
                    df, sample.get("filename", f"{name}.csv"),
                    dataset_id=name, protected=True,
                )
                logger.info("Loaded sample dataset '%s' (%s rows)", name, len(df))
            except Exception as exc:  # noqa: BLE001 - one bad sample must not kill startup
                logger.warning("Sample dataset '%s' could not be loaded: %s", name, exc)
    except (OSError, ValueError) as exc:
        logger.warning("Could not load sample datasets from %s: %s", path, exc)


# Module-level app instance used by uvicorn (app.main:app) and Render.
app = create_app()
