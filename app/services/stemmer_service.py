"""
app/services/stemmer_service.py

Sentence-level stemming pipeline built on top of the existing OpenRouterStemmerClient.

Pipeline
--------
1. Tokenise the raw input into a list of tokens (Urdu words + non-Urdu spans).
2. Extract unique Urdu words (dedup before any API call).
3. Enforce the 20-word per-request cap.
4. Forward unique uncached words through OpenRouterStemmerClient.stem_words().
5. Reconstruct the full output string with stems substituted.
6. Build word-by-word diff for the UI.
7. Save a versioned demo-run JSON (no credentials in log).

The OpenRouterStemmerClient handles:
  - Persistent JSON cache (skip already-known words)
  - Batch requests (BATCH_SIZE=20)
  - Exponential-backoff retries for 429 / 5xx / connection errors
  - Hard no-retry for 400/402/403/404 and malformed output
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Urdu Unicode range helpers
# ---------------------------------------------------------------------------
# Basic Arabic block + extended Arabic / Urdu-specific code-points (excluding punctuation \u060C, \u061B, \u061F, \u06D4)
_URDU_PATTERN = re.compile(
    r"[\u0600-\u060B\u060D-\u061A\u061C-\u06D3\u06D5-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+"
)

# A "token" is either an Urdu word span or a non-Urdu/punct span (punct, space, digits, etc.)
_TOKEN_PATTERN = re.compile(
    r"([\u0600-\u060B\u060D-\u061A\u061C-\u06D3\u06D5-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+|[^\u0600-\u060B\u060D-\u061A\u061C-\u06D3\u06D5-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+)"
)


def _is_urdu_token(token: str) -> bool:
    """Return True if token consists entirely of Urdu letters (excluding punctuation)."""
    return bool(_URDU_PATTERN.fullmatch(token))


def _tokenise(text: str) -> list[str]:
    """Split text into alternating Urdu-word / non-Urdu spans."""
    return [m.group() for m in _TOKEN_PATTERN.finditer(text) if m.group()]


# ---------------------------------------------------------------------------
# Result models (plain dicts — FastAPI will serialise them)
# ---------------------------------------------------------------------------

def _make_result(
    input_text: str,
    output_text: str,
    input_words: list[str],
    stemmed_words: list[str],
    word_pairs: list[dict],
    words_processed: int,
    changed_words: int,
    cache_hits: int,
    api_calls: int,
    latency_ms: int,
    model: str,
    version: str,
    success: bool,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "input": input_text,
        "output": output_text,
        "input_words": input_words,
        "stemmed_words": stemmed_words,
        "word_pairs": word_pairs,
        "words_processed": words_processed,
        "changed_words": changed_words,
        "api_calls": api_calls,
        "cache_hits": cache_hits,
        "model": model,
        "version": version,
        "success": success,
        "error": error,
        "latency_ms": latency_ms,
    }


# ---------------------------------------------------------------------------
# Run logging
# ---------------------------------------------------------------------------

def _save_run(result: dict[str, Any], runs_dir: Path | None, latest_path: Path | None) -> None:
    """Persist a demo run JSON. Never writes OPENROUTER_API_KEY or auth headers."""
    if not runs_dir or not latest_path:
        return
    now = datetime.now(timezone.utc)
    date_dir = runs_dir / now.strftime("%Y-%m-%d")
    date_dir.mkdir(parents=True, exist_ok=True)

    filename = f"run_{now.strftime('%Y%m%d_%H%M%S')}.json"

    # We store a clean subset — no credentials.
    payload = {
        "app_version": result["version"],
        "prompt_version": _get_prompt_version(),
        "model": result["model"],
        "timestamp": now.isoformat(),
        "input": result["input"],
        "output": result["output"],
        "input_words": result["input_words"],
        "stemmed_words": result["stemmed_words"],
        "words_processed": result["words_processed"],
        "changed_words": result["changed_words"],
        "cache_hits": result["cache_hits"],
        "api_calls": result["api_calls"],
        "latency_ms": result["latency_ms"],
        "success": result["success"],
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    (date_dir / filename).write_text(text, encoding="utf-8")
    latest_path.write_text(text, encoding="utf-8")


def _get_prompt_version() -> str:
    try:
        from src.prompt import PROMPT_VERSION
        return PROMPT_VERSION
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def stem_text(
    raw_input: str,
    *,
    max_words: int,
    runs_dir: Path,
    latest_path: Path,
    app_version: str,
) -> dict[str, Any]:
    """
    Full pipeline: tokenise → dedup → stem → reconstruct → log.

    Returns a result dict suitable for direct JSON serialisation.
    Raises ValueError for user-facing validation errors (40x).
    Raises RuntimeError for downstream API failures.
    """
    # ── Import lazily so cold-start can fail cleanly ─────────────────────────
    # The src package is in the project root, so we add it once.
    _ensure_src_on_path()
    from src.openrouter_api import OpenRouterStemmerClient
    from app.config import OPENROUTER_MODEL

    text = (raw_input or "").strip()
    if not text:
        raise ValueError("Please enter an Urdu word or sentence.")

    # ── Tokenise ──────────────────────────────────────────────────────────────
    tokens = _tokenise(text)
    urdu_words_in_order: list[str] = [t for t in tokens if _is_urdu_token(t)]

    if not urdu_words_in_order:
        raise ValueError(
            "No Urdu text detected. Please enter Urdu words or a sentence."
        )

    if len(urdu_words_in_order) > max_words:
        raise ValueError(
            f"This demo supports up to {max_words} Urdu words per request "
            f"to keep processing fast and controlled. "
            f"You entered {len(urdu_words_in_order)} Urdu words."
        )

    # ── Dedup before API call ─────────────────────────────────────────────────
    unique_words = list(dict.fromkeys(urdu_words_in_order))  # preserve order, dedup

    # ── Call stemmer ──────────────────────────────────────────────────────────
    t0 = time.perf_counter()

    client = OpenRouterStemmerClient()
    stem_map = client.stem_words(unique_words)   # {word: stem}

    latency_ms = int((time.perf_counter() - t0) * 1000)

    # ── Reconstruct output ────────────────────────────────────────────────────
    output_tokens = []
    for tok in tokens:
        if _is_urdu_token(tok):
            output_tokens.append(stem_map.get(tok, tok))
        else:
            output_tokens.append(tok)
    output_text = "".join(output_tokens)

    # ── Build word-by-word pairs for UI ──────────────────────────────────────
    stemmed_in_order = [stem_map.get(w, w) for w in urdu_words_in_order]
    word_pairs = [
        {"original": orig, "stemmed": stem, "changed": orig != stem}
        for orig, stem in zip(urdu_words_in_order, stemmed_in_order)
    ]

    changed_count = sum(1 for p in word_pairs if p["changed"])

    result = _make_result(
        input_text=text,
        output_text=output_text,
        input_words=urdu_words_in_order,
        stemmed_words=stemmed_in_order,
        word_pairs=word_pairs,
        words_processed=len(urdu_words_in_order),
        changed_words=changed_count,
        cache_hits=client.cache_hits,
        api_calls=client.api_calls,
        latency_ms=latency_ms,
        model=OPENROUTER_MODEL,
        version=app_version,
        success=True,
    )

    # ── Persist run log (non-blocking — errors are swallowed) ─────────────────
    try:
        _save_run(result, runs_dir, latest_path)
    except Exception as exc:
        # Log to server stderr but never surface to client
        print(f"[WARNING] Failed to save run log: {exc}", file=sys.stderr)

    return result


def _ensure_src_on_path() -> None:
    """Add the project root to sys.path so `from src.xxx import` works."""
    root = Path(__file__).resolve().parent.parent.parent
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
