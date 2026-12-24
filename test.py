"""
test.py — Urdu Morphological Stemmer Deterministic Evaluation Script

Runs deterministic evaluation (temperature=0) on data/test.csv (260 words + 5 sentences).

Outputs into results/deterministic_v1/:
- evaluation_report.txt     (Full metrics, error breakdown, and previous run comparison)
- word_predictions.csv      (Word predictions vs gold standards)
- word_errors.csv           (Word error samples)
- sentence_predictions.csv  (Sentence predictions and token match details)
- sentence_errors.csv       (Sentence error samples)
- run_metadata.json         (Execution parameters and model info)

Previous run results are archived under results/previous/.

Usage:
    python test.py
    python test.py --dataset data/test.csv --output-dir results
"""
import argparse
import sys
from pathlib import Path

# Force UTF-8 on Windows stdout/stderr to print Urdu script safely
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Urdu Stemmer Evaluation Script")
    default_dataset = _ROOT / "data" / "test.csv"
    default_output = _ROOT / "results"
    parser.add_argument(
        "--dataset",
        default=str(default_dataset),
        help=f"Dataset path (default: {default_dataset})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(default_output),
        help=f"Results directory (default: {default_output})",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute() and not dataset_path.exists():
        candidate = _ROOT / args.dataset
        if candidate.exists():
            dataset_path = candidate

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute() and not output_dir.exists():
        output_dir = _ROOT / args.output_dir

    print("\n" + "=" * 72)
    print(" URDU MORPHOLOGICAL STEMMER EVALUATION")
    print(f" Dataset:     {dataset_path}")
    print(f" Destination: {output_dir}")
    print("=" * 72)

    evaluate(dataset_path, output_dir)


if __name__ == "__main__":
    main()
