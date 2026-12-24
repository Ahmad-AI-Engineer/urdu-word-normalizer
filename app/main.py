"""
app/main.py — FastAPI application entry point.

Start with:
    uvicorn app.main:app --reload
"""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

# ── Ensure project root is in sys.path ────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import APP_VERSION, OPENROUTER_MODEL, HOST, PORT
from app.routes import router

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("urdu_stemmer")


# ── Startup / shutdown ────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup banner
    print()
    print("=" * 50)
    print(f"  Urdu Stemmer Demo  v{APP_VERSION}")
    print(f"  Model : {OPENROUTER_MODEL}")
    print(f"  URL   : http://{HOST}:{PORT}")
    print("=" * 50)
    print()
    yield
    # (shutdown — nothing special needed)


# ── Application ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Urdu Stemmer Demo",
    description="AI-powered Urdu morphological stemming via OpenRouter.",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Static files
_STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

# Routes
app.include_router(router)


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=True)
