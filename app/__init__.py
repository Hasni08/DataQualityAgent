"""Data Quality Investigation Agent — a bounded, single-agent application.

The package layout intentionally follows the course starter scaffold:

    app/
      main.py      FastAPI app factory + static file serving
      config.py    Environment-driven settings (the application owns all limits)
      api.py       HTTP endpoints (/health, /arena/run, /arena/manifest, upload)
      agent.py     The bounded agentic loop + LLM clients (Groq / mock)
      models.py    Pydantic schemas (decisions, observations, report, API I/O)
      prompts.py   Layered prompt/context engineering
      memory.py    Bounded in-memory sessions + dataset store
      tools.py     The five registered diagnostic tools + registry
      arena.py     Arena adapter helpers (fault injection, trace building)
      static/      Minimal demonstration UI (vanilla HTML/JS/CSS)
"""

__version__ = "1.0.0"
