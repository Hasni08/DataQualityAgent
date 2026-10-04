"""Local / platform entry point.

Render (and most hosts) inject the PORT environment variable; the app must
bind to 0.0.0.0. A single worker is intentional: conversation sessions are
kept in memory (documented in the README).
"""

import os

import uvicorn

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        workers=1,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
