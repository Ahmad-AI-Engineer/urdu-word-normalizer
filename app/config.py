"""
app/config.py — Centralised application configuration.

All version strings and environment variables are read here.
OPENROUTER_API_KEY is never passed to the frontend.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (one level above this file)
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")

# ── Application version ──────────────────────────────────────────────────────
APP_VERSION: str = os.getenv("APP_VERSION", "1.0.0")

# ── Model & API ──────────────────────────────────────────────────────────────
OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini")

# ── Demo limits ───────────────────────────────────────────────────────────────
MAX_DEMO_WORDS: int = int(os.getenv("MAX_DEMO_WORDS", "20"))

# ── Server configuration ──────────────────────────────────────────────────────
HOST: str = os.getenv("HOST", "127.0.0.1")
PORT: int = int(os.getenv("PORT", "8000"))

# ── Paths ─────────────────────────────────────────────────────────────────────
results_env = os.getenv("RESULTS_DIR", "").strip()
RESULTS_DIR: Path = Path(results_env) if results_env else (_ROOT / "results")

demo_runs_env = os.getenv("DEMO_RUNS_DIR", "").strip()
DEMO_RUNS_DIR: Path = Path(demo_runs_env) if demo_runs_env else (RESULTS_DIR / "demo_runs")

latest_run_env = os.getenv("LATEST_RUN_PATH", "").strip()
LATEST_RUN_PATH: Path = Path(latest_run_env) if latest_run_env else (RESULTS_DIR / "latest_demo_run.json")

# Ensure base results directory exists
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
