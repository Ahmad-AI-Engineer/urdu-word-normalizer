import argparse
import csv
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from .openrouter_api import OpenRouterStemmerClient
from .metrics import edit_distance, error_type
from .prompt import PROMPT_VERSION

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATASET = _PROJECT_ROOT / "data" / "test.csv"
_DEFAULT_RESULTS_DIR = _PROJECT_ROOT / "results"

# Regex patterns for strict Urdu word vs punctuation separation
# Excludes punctuation code points: \u060C (،), \u061B (؛), \u061F (؟), \u06D4 (۔)
_URDU_WORD_PATTERN = re.compile(
    r"[\u0600-\u060B\u060D-\u061A\u061C-\u06D3\u06D5-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+"
)
_TOKEN_PATTERN = re.compile(
    r"([\u0600-\u060B\u060D-\u061A\u061C-\u06D3\u06D5-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+|[^\u0600-\u060B\u060D-\u061A\u061C-\u06D3\u06D5-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+)"
)


def normalize_space(text: str) -> str:
    """Trim leading/trailing whitespace and collapse repeated spaces only."""
    return re.sub(r"\s+", " ", (text or "")).strip()


def tokenize(text: str) -> List[str]:
    """Split text into alternating Urdu-word tokens and non-word/punctuation tokens."""
    return [m.group() for m in _TOKEN_PATTERN.finditer(text) if m.group()]


def is_urdu_word(token: str) -> bool:
    """Return True if token consists solely of Urdu letters (excluding punctuation)."""
    return bool(_URDU_WORD_PATTERN.fullmatch(token))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "word" not in reader.fieldnames or "stem" not in reader.fieldnames:
            raise ValueError(
                f"{path} must have 'word' and 'stem' columns. Found: {reader.fieldnames}"
            )
        rows = []
        for row in reader:
            row_type = (row.get("type") or row.get("level") or "character").strip().lower()
            if row_type == "word":
                row_type = "character"
            word = (row["word"] or "").strip()
            stem = (row["stem"] or "").strip()
            if word and stem:
                rows.append({"type": row_type, "word": word, "stem": stem})
        return rows


def validate_dataset(rows: List[Dict[str, str]]) -> None:
    """Validate dataset structure before making any API requests."""
    char_rows = [r for r in rows if r["type"] == "character"]
    sent_rows = [r for r in rows if r["type"] == "sentence"]

    if len(char_rows) != 260:
        raise ValueError(f"Expected exactly 260 word rows, found {len(char_rows)}.")

    if len(sent_rows) != 5:
        raise ValueError(f"Expected exactly 5 sentence rows, found {len(sent_rows)}.")

    for i, r in enumerate(char_rows, 1):
        if not r["word"] or not r["stem"]:
            raise ValueError(f"Word row {i} has empty input or expected stem.")

    word_inputs = [r["word"] for r in char_rows]
    if len(set(word_inputs)) != len(word_inputs):
        raise ValueError("Dataset contains duplicate word-level input rows.")

    for i, r in enumerate(sent_rows, 1):
        if not r["word"] or not r["stem"]:
            raise ValueError(f"Sentence row {i} has empty input or expected output.")

    print("Dataset validation: PASS")


def save_csv(path: Path, fieldnames: List[str], records: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def evaluate(dataset: str | Path | None = None, base_results_dir: str | Path | None = None):
    if dataset is None:
        dataset_path = _DEFAULT_DATASET
    else:
        dataset_path = Path(dataset)
        if not dataset_path.is_absolute() and not dataset_path.exists():
            candidate = _PROJECT_ROOT / dataset
            if candidate.exists():
                dataset_path = candidate

    if base_results_dir is None:
        results_base = _DEFAULT_RESULTS_DIR
    else:
        results_base = Path(base_results_dir)
        if not results_base.is_absolute() and not results_base.exists():
            results_base = _PROJECT_ROOT / base_results_dir

    rows = read_csv(dataset_path)

    # 1. Automatic Dataset Validation
    validate_dataset(rows)

    char_rows = [r for r in rows if r["type"] == "character"]
    sent_rows = [r for r in rows if r["type"] == "sentence"]

    print(f"Loaded {len(rows)} samples ({len(char_rows)} character/word, {len(sent_rows)} sentence)")

    client = OpenRouterStemmerClient()

    # Collect all unique words needed for sentences so we can batch them with word benchmark
    sentence_tokens_map = {}
    sentence_words_all = []
    for r in sent_rows:
        inp = r["word"]
        tokens = tokenize(inp)
        uwords = [t for t in tokens if is_urdu_word(t)]
        sentence_tokens_map[inp] = (tokens, uwords)
        sentence_words_all.extend(uwords)

    # All unique words to stem across both word benchmark and sentence samples
    benchmark_words = [r["word"] for r in char_rows]
    all_needed_words = list(dict.fromkeys(benchmark_words + sentence_words_all))

    # Perform stemming through deterministic client (temperature=0, versioned cache)
    print(f"Resolving stems for {len(all_needed_words)} unique words...")
    stem_map = client.stem_words(all_needed_words)

    # -------------------------------------------------------------------------
    # 2. WORD-LEVEL EVALUATION
    # -------------------------------------------------------------------------
    word_records = []
    total_edit = 0
    char_denom = 0

    for r in char_rows:
        word = r["word"]
        gold = r["stem"]
        pred = stem_map.get(word, "").strip()
        dist = edit_distance(gold, pred)
        exact = int(normalize_space(pred) == normalize_space(gold))
        changed = int(word != gold)

        word_records.append({
            "type": "character",
            "word": word,
            "gold": gold,
            "prediction": pred,
            "exact": exact,
            "changed": changed,
            "edit_distance": dist,
            "error_type": error_type(gold, pred) if not exact else "correct",
        })
        total_edit += dist
        char_denom += max(len(gold), len(pred))

    n_char = len(word_records)
    exact_n = sum(r["exact"] for r in word_records)
    changed_rows = [r for r in word_records if r["changed"]]
    unchanged_rows = [r for r in word_records if not r["changed"]]

    changed_acc = (
        sum(r["exact"] for r in changed_rows) / len(changed_rows)
        if changed_rows else 0.0
    )
    unchanged_acc = (
        sum(r["exact"] for r in unchanged_rows) / len(unchanged_rows)
        if unchanged_rows else 0.0
    )
    exact_word_acc = (exact_n / n_char * 100) if n_char else 0.0

    char_correct_mass = sum(
        max(len(r["gold"]), len(r["prediction"])) - r["edit_distance"]
        for r in word_records
    )
    char_acc = char_correct_mass / char_denom if char_denom else 1.0

    err_types = {}
    for r in word_records:
        if not r["exact"]:
            err_types[r["error_type"]] = err_types.get(r["error_type"], 0) + 1

    # -------------------------------------------------------------------------
    # 3. SENTENCE-LEVEL EVALUATION
    # -------------------------------------------------------------------------
    sentence_records = []
    sent_exact_count = 0
    total_sentence_tokens = 0
    correct_sentence_tokens = 0
    changed_tokens_total = 0
    changed_tokens_correct = 0
    unchanged_tokens_total = 0
    unchanged_tokens_correct = 0

    for r in sent_rows:
        inp = r["word"]
        gold = r["stem"]
        tokens, uwords = sentence_tokens_map[inp]

        # Reconstruct sentence by replacing Urdu words with stems, preserving punctuation
        reconstructed = []
        for t in tokens:
            if is_urdu_word(t):
                reconstructed.append(stem_map.get(t, t))
            else:
                reconstructed.append(t)
        pred_sentence = "".join(reconstructed)

        gold_tokens = tokenize(gold)
        gold_uwords = [t for t in gold_tokens if is_urdu_word(t)]
        pred_uwords = [stem_map.get(w, w) for w in uwords]

        # Sentence-level exact match
        exact_sentence = int(normalize_space(pred_sentence) == normalize_space(gold))
        if exact_sentence:
            sent_exact_count += 1

        dist = edit_distance(gold, pred_sentence)

        # Token-level stats within sentences
        token_matches = 0
        if len(uwords) == len(gold_uwords):
            for orig_w, pred_w, gold_w in zip(uwords, pred_uwords, gold_uwords):
                is_tok_changed = int(orig_w != gold_w)
                is_tok_correct = int(pred_w == gold_w)

                total_sentence_tokens += 1
                if is_tok_correct:
                    correct_sentence_tokens += 1
                    token_matches += 1

                if is_tok_changed:
                    changed_tokens_total += 1
                    if is_tok_correct:
                        changed_tokens_correct += 1
                else:
                    unchanged_tokens_total += 1
                    if is_tok_correct:
                        unchanged_tokens_correct += 1

        sentence_records.append({
            "type": "sentence",
            "input_sentence": inp,
            "gold_sentence": gold,
            "predicted_sentence": pred_sentence,
            "exact_match": exact_sentence,
            "token_count": len(uwords),
            "token_matches": token_matches,
            "edit_distance": dist,
            "error_type": "correct" if exact_sentence else "mismatch",
        })

    sent_total = len(sent_rows)
    sent_exact_acc = (sent_exact_count / sent_total * 100) if sent_total else 0.0
    sent_token_acc = (correct_sentence_tokens / total_sentence_tokens * 100) if total_sentence_tokens else 0.0
    sent_changed_token_acc = (changed_tokens_correct / changed_tokens_total * 100) if changed_tokens_total else 0.0
    sent_unchanged_token_acc = (unchanged_tokens_correct / unchanged_tokens_total * 100) if unchanged_tokens_total else 0.0

    # -------------------------------------------------------------------------
    # 4. PREVIOUS RUN COMPARISON
    # -------------------------------------------------------------------------
    prev_overall = 81.5
    prev_changed = 76.0
    prev_unchanged = 100.0
    prev_sentence = 40.0

    diff_overall = exact_word_acc - prev_overall
    diff_changed = (changed_acc * 100) - prev_changed
    diff_unchanged = (unchanged_acc * 100) - prev_unchanged
    diff_sent = sent_exact_acc - prev_sentence

    report = f"""========================================================================
URDU MORPHOLOGICAL STEMMER — EVALUATION REPORT
========================================================================
Requested Model:           {client.model}
Returned Model:            {client.returned_model or client.model}
Provider:                  {client.provider or "OpenRouter"}
Prompt Version:            {PROMPT_VERSION}
Temperature:               {client.temperature} (deterministic greedy)
Thinking Enabled:          {client.enable_thinking}
Batch Size:                {client.batch_size}
Timestamp:                 {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")}

SAMPLES SUMMARY
Total Word Samples:        {n_char} (200 changed, 60 unchanged)
Total Sentence Samples:    {sent_total}
Total Evaluated Samples:   {n_char + sent_total}

WORD-LEVEL BENCHMARK METRICS (260 Words)
Exact matches:             {exact_n} / {n_char}
Exact-match accuracy:      {exact_word_acc:.1f}%
Character-level accuracy:  {char_acc * 100:.1f}%
Average edit distance:     {total_edit / n_char:.4f}

CHANGED VS UNCHANGED WORDS
Changed words:             {len(changed_rows)}
Changed-word accuracy:     {changed_acc * 100:.1f}% (Target: >= 80%)
Unchanged words:           {len(unchanged_rows)}
Unchanged-word accuracy:   {unchanged_acc * 100:.1f}%

ERROR ANALYSIS (Word-level)
Total errors:              {n_char - exact_n}
Over-stemming:             {err_types.get("over-stemming", 0)}
Under-stemming:            {err_types.get("under-stemming", 0)}
Substitution:              {err_types.get("substitution", 0)}
Unrelated:                 {err_types.get("unrelated", 0)}

SENTENCE-LEVEL METRICS (5 Sentences)
Total sentences:           {sent_total}
Exact sentence matches:    {sent_exact_count}
Sentence exact accuracy:   {sent_exact_acc:.1f}%

Sentence Urdu word tokens: {total_sentence_tokens}
Correct sentence tokens:   {correct_sentence_tokens}
Sentence token accuracy:   {sent_token_acc:.1f}%
Changed-token accuracy:    {sent_changed_token_acc:.1f}% ({changed_tokens_correct}/{changed_tokens_total})
Unchanged-token accuracy:  {sent_unchanged_token_acc:.1f}% ({unchanged_tokens_correct}/{unchanged_tokens_total})

API USAGE & CACHE
API calls used:            {client.api_calls} / {client.max_api_calls}
Cache hits:                {client.cache_hits}

PRIMARY BENCHMARK GOAL
{"PASS" if (changed_acc * 100) >= 80.0 else "FAIL"} — changed-word accuracy is {changed_acc * 100:.1f}% (target >= 80%).

========================================================================
COMPARISON TO PREVIOUS RUN
========================================================================
PREVIOUS RUN
Overall exact accuracy:    {prev_overall:.1f}%
Changed-word accuracy:     {prev_changed:.1f}%
Unchanged-word accuracy:   {prev_unchanged:.1f}%
Sentence exact accuracy:   {prev_sentence:.1f}%

NEW DETERMINISTIC RUN
Overall exact accuracy:    {exact_word_acc:.1f}%
Changed-word accuracy:     {changed_acc * 100:.1f}%
Unchanged-word accuracy:   {unchanged_acc * 100:.1f}%
Sentence exact accuracy:   {sent_exact_acc:.1f}%

DIFFERENCE
Overall:                   {diff_overall:+.1f}%
Changed words:             {diff_changed:+.1f}%
Unchanged words:           {diff_unchanged:+.1f}%
Sentence exact:            {diff_sent:+.1f}%

* Note: This run uses deterministic generation (temperature=0) and corrected
sentence gold targets that strictly reflect word-level stemming. The sentence
comparison is not fully equivalent because sentence targets were revised.
========================================================================
"""

    # -------------------------------------------------------------------------
    # 5. RESULTS VERSIONING & FILE STORAGE
    # -------------------------------------------------------------------------
    previous_dir = results_base / "previous"
    deterministic_dir = results_base / "deterministic_v1"

    results_base.mkdir(parents=True, exist_ok=True)
    previous_dir.mkdir(parents=True, exist_ok=True)
    deterministic_dir.mkdir(parents=True, exist_ok=True)

    # Move top-level previous files to results/previous/ if present
    for fname in ["metrics.txt", "predictions.csv"]:
        old_file = results_base / fname
        if old_file.exists():
            shutil.move(str(old_file), str(previous_dir / fname))

    # Save deterministic run outputs in results/deterministic_v1/
    word_fields = [
        "type", "word", "gold", "prediction", "exact",
        "changed", "edit_distance", "error_type"
    ]
    word_errors = [r for r in word_records if not r["exact"]]
    save_csv(deterministic_dir / "word_predictions.csv", word_fields, word_records)
    save_csv(deterministic_dir / "word_errors.csv", word_fields, word_errors)

    sent_fields = [
        "type", "input_sentence", "gold_sentence", "predicted_sentence",
        "exact_match", "token_count", "token_matches", "edit_distance", "error_type"
    ]
    sent_errors = [r for r in sentence_records if not r["exact_match"]]
    save_csv(deterministic_dir / "sentence_predictions.csv", sent_fields, sentence_records)
    save_csv(deterministic_dir / "sentence_errors.csv", sent_fields, sent_errors)

    (deterministic_dir / "evaluation_report.txt").write_text(report, encoding="utf-8")

    run_meta = {
        "model_requested": client.model,
        "model_returned": client.returned_model or client.model,
        "provider": client.provider or "OpenRouter",
        "prompt_version": PROMPT_VERSION,
        "temperature": client.temperature,
        "thinking_enabled": client.enable_thinking,
        "batch_size": client.batch_size,
        "word_samples": n_char,
        "sentence_samples": sent_total,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "api_calls": client.api_calls,
        "cache_hits": client.cache_hits,
    }
    (deterministic_dir / "run_metadata.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print()
    print(report)
    print(f"Archived previous results to: {previous_dir}")
    print(f"Saved evaluation results to:  {deterministic_dir}")


def main():
    p = argparse.ArgumentParser(description="Urdu Stemmer Deterministic Evaluator")
    p.add_argument(
        "--test",
        default=str(_DEFAULT_DATASET),
        help=f"Dataset path (default: {_DEFAULT_DATASET})",
    )
    p.add_argument(
        "--output-dir",
        default=str(_DEFAULT_RESULTS_DIR),
        help=f"Output results directory (default: {_DEFAULT_RESULTS_DIR})",
    )
    args = p.parse_args()
    evaluate(args.test, args.output_dir)


if __name__ == "__main__":
    main()
