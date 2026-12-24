import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APIConnectionError, RateLimitError

from .prompt import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt

# Dynamic project root resolution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")
load_dotenv()


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


class OpenRouterStemmerClient:
    """
    OpenRouter client for structured Urdu stemming with GPT-4.1 mini.

    API protection:
    - persistent cache
    - batched requests
    - hard request cap
    - no retry for malformed model output
    - retries only rate limits / temporary server failures
    """

    def __init__(self):
        token = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not token or token == "your_openrouter_key":
            raise RuntimeError(
                "OPENROUTER_API_KEY is missing. Copy .env.example to .env and add your "
                "OpenRouter API key."
            )

        self.model = os.getenv(
            "OPENROUTER_MODEL",
            "openai/gpt-4.1-mini"
        ).strip()

        self.batch_size = _env_int("BATCH_SIZE", 20)
        self.delay = _env_float("REQUEST_DELAY_SECONDS", 2.0)
        self.max_api_calls = _env_int("MAX_API_CALLS_PER_RUN", 20)
        self.max_retries = _env_int("MAX_RETRIES", 5)

        if not (1 <= self.batch_size <= 50):
            raise ValueError("BATCH_SIZE must be between 1 and 50.")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=token,
            timeout=60.0,
            max_retries=0,
        )

        self.temperature = 0.0
        self.enable_thinking = False
        self.returned_model = None
        self.provider = None

        cache_key = (
            f"{self.model}|{PROMPT_VERSION}|temp={self.temperature}|"
            f"thinking={self.enable_thinking}|schema=urdu_stems_v1|{SYSTEM_PROMPT}"
        )
        cache_id = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:12]

        cache_dir_env = os.getenv("CACHE_DIR", "").strip()
        cache_dir = Path(cache_dir_env) if cache_dir_env else (_PROJECT_ROOT / "cache")
        self.cache_path = cache_dir / f"predictions_{cache_id}.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

        self.cache: Dict[str, str] = self._load_cache()
        self.api_calls = 0
        self.cache_hits = 0

    def _load_cache(self) -> Dict[str, str]:
        if not self.cache_path.exists():
            return {}
        try:
            obj = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        temp = self.cache_path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(self.cache_path)

    def _log_completion(self, words: List[str], completion, content: str) -> None:
        pass

    @staticmethod
    def _extract_json(text: str) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("Model returned empty message.content")

        if text.startswith("```"):
            if text.startswith("```json"):
                text = text[len("```json"):].strip()
            else:
                text = text[len("```"):].strip()
            if text.endswith("```"):
                text = text[:-3].strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start:end + 1])
            raise

    @staticmethod
    def _response_schema(expected_count: int) -> dict:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "urdu_stems",
                "description": "One Urdu stem per input word, preserving input order.",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "stems": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": expected_count,
                            "maxItems": expected_count,
                        }
                    },
                    "required": ["stems"],
                    "additionalProperties": False,
                },
            },
        }

    def _single_batch_request(self, words: List[str]) -> List[str]:
        if self.api_calls >= self.max_api_calls:
            raise RuntimeError(
                f"Safety stop: MAX_API_CALLS_PER_RUN={self.max_api_calls} reached."
            )

        last_error = None
        max_tokens = max(160, min(500, len(words) * 14 + 80))

        for attempt in range(self.max_retries + 1):
            if self.api_calls >= self.max_api_calls:
                raise RuntimeError(
                    f"Safety stop: MAX_API_CALLS_PER_RUN={self.max_api_calls} reached."
                )

            try:
                self.api_calls += 1

                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_user_prompt(words)},
                    ],

                    # Deterministic greedy decoding (no sampling)
                    temperature=0.0,
                    max_tokens=max_tokens,

                    # Require one JSON stem per input word.
                    response_format=self._response_schema(len(words)),

                )

                self.returned_model = getattr(completion, "model", None) or self.returned_model
                self.provider = getattr(completion, "system_fingerprint", None) or getattr(completion, "provider", None)

                message = completion.choices[0].message
                content = message.content or ""

                print("RAW MODEL OUTPUT:", repr(content))
                print(
                    "FINISH REASON:",
                    repr(getattr(completion.choices[0], "finish_reason", None))
                )
                print("USAGE:", repr(getattr(completion, "usage", None)))

                self._log_completion(words, completion, content)

                payload = self._extract_json(content)
                stems = payload.get("stems")

                if not isinstance(stems, list):
                    raise ValueError(
                        f"API output has no 'stems' list: {content[:300]!r}"
                    )

                stems = [str(x).strip() for x in stems]

                if len(stems) != len(words):
                    raise ValueError(
                        f"Expected {len(words)} stems but received {len(stems)}."
                    )

                if any(not stem for stem in stems):
                    raise ValueError("At least one returned stem is empty.")

                if any(any(ch.isspace() for ch in stem) for stem in stems):
                    raise ValueError(
                        "At least one returned stem contains whitespace."
                    )

                return stems

            except RateLimitError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                wait = min(90.0, 10.0 * (2 ** attempt)) + random.uniform(0, 2)
                print(f"Rate limited (429). Waiting {wait:.1f}s...")
                time.sleep(wait)

            except APIStatusError as exc:
                last_error = exc
                status = getattr(exc, "status_code", None)

                if status in (400, 402, 403, 404):
                    body = getattr(exc, "body", None)
                    raise RuntimeError(
                        f"OpenRouter returned HTTP {status}. "
                        f"No retry performed. Response: {body!r}"
                    ) from exc

                if status in (408, 409, 429, 500, 502, 503, 504):
                    if attempt >= self.max_retries:
                        break
                    wait = min(90.0, 5.0 * (2 ** attempt)) + random.uniform(0, 2)
                    print(f"Temporary HTTP {status}. Waiting {wait:.1f}s...")
                    time.sleep(wait)
                else:
                    raise

            except APIConnectionError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                wait = min(60.0, 5.0 * (2 ** attempt)) + random.uniform(0, 2)
                print(f"Connection error. Waiting {wait:.1f}s...")
                time.sleep(wait)

            except (ValueError, json.JSONDecodeError) as exc:
                # Never spend a second inference call just because formatting was bad.
                raise RuntimeError(
                    "Malformed model output. No retry performed to protect API quota. "
                    f"Error: {exc}"
                ) from exc

        raise RuntimeError(f"Batch failed after retries: {last_error}")

    def stem_words(self, words: List[str]) -> Dict[str, str]:
        output: Dict[str, str] = {}
        missing: List[str] = []

        for word in words:
            if word in self.cache:
                output[word] = self.cache[word]
                self.cache_hits += 1
            else:
                missing.append(word)

        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]

            print(
                f"API batch {start // self.batch_size + 1}: "
                f"{len(batch)} words "
                f"(calls used: {self.api_calls}/{self.max_api_calls})"
            )

            stems = self._single_batch_request(batch)

            for word, stem in zip(batch, stems):
                self.cache[word] = stem
                output[word] = stem

            self._save_cache()

            if start + self.batch_size < len(missing):
                time.sleep(self.delay)

        return output
