"""
app/routes.py — FastAPI route definitions.

Routes
------
GET  /              → Render index.html (Jinja2 template)
POST /api/stem      → Stem Urdu text; return JSON
GET  /api/health    → Application / model status
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.config import (
    APP_VERSION,
    OPENROUTER_MODEL,
    MAX_DEMO_WORDS,
    DEMO_RUNS_DIR,
    LATEST_RUN_PATH,
)

logger = logging.getLogger("urdu_stemmer")

# ── Templates ─────────────────────────────────────────────────────────────────
_TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

router = APIRouter()


# ── Request / response schemas ────────────────────────────────────────────────

class StemRequest(BaseModel):
    text: str


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_version": APP_VERSION,
            "model": OPENROUTER_MODEL,
            "max_words": MAX_DEMO_WORDS,
        },
    )


@router.post("/api/stem")
async def stem(body: StemRequest):
    from app.services.stemmer_service import stem_text

    try:
        result = stem_text(
            body.text,
            max_words=MAX_DEMO_WORDS,
            runs_dir=DEMO_RUNS_DIR,
            latest_path=LATEST_RUN_PATH,
            app_version=APP_VERSION,
        )
        return JSONResponse(content=result)

    except ValueError as exc:
        # User-facing validation errors (no Urdu input, word limit exceeded, etc.)
        return JSONResponse(
            status_code=400,
            content={"error": str(exc), "success": False},
        )

    except RuntimeError as exc:
        # Downstream API errors with friendly messages
        err_msg = str(exc)
        logger.error("Stemmer RuntimeError: %s", err_msg, exc_info=True)

        friendly = _friendly_error(err_msg)
        return JSONResponse(
            status_code=502,
            content={"error": friendly, "success": False},
        )

    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error in /api/stem: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "An unexpected error occurred. Please try again.", "success": False},
        )


@router.get("/api/health")
async def health():
    token_ok = _check_token()
    return {
        "status": "ok" if token_ok else "degraded",
        "token_configured": token_ok,
        "model": OPENROUTER_MODEL,
        "version": APP_VERSION,
        "max_demo_words": MAX_DEMO_WORDS,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _check_token() -> bool:
    import os
    token = os.getenv("OPENROUTER_API_KEY", "").strip()
    return bool(token) and token != "your_openrouter_key"


def _friendly_error(msg: str) -> str:
    m = msg.lower()
    if "402" in m or "credit" in m:
        return (
            "OpenRouter credits are exhausted or unavailable. "
            "Check your OpenRouter billing balance."
        )
    if "429" in m or "rate limit" in m or "rate limited" in m:
        return "The model service is temporarily busy. Please try again shortly."
    if "400" in m:
        return "The request was rejected by the model service."
    if "403" in m or "401" in m:
        return "Authentication with the model service failed."
    if "404" in m:
        return "The model endpoint could not be found."
    if "connection" in m or "unable to reach" in m or "network" in m:
        return "Unable to reach the model service. Check your network connection."
    if "malformed" in m or "unexpected response" in m or "stems" in m:
        return "The model returned an unexpected response. Please try again."
    if "safety stop" in m or "max_api_calls" in m:
        return "The API call limit for this session has been reached."
    return "The model service is temporarily unavailable. Please try again."
