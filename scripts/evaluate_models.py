"""
scripts/evaluate_models.py
──────────────────────────
Runs both Groq models on a set of test images and prints a comparison table.

Usage:
    python scripts/evaluate_models.py \
        --qa_dataset data/qa_dataset/qa_dataset.json \
        --n_samples  20

Outputs:
    - Console table with avg ROUGE-L and BLEU-1
    - data/evaluation_results.json with per-sample scores
"""

import os
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics import evaluate_report, batch_evaluate
from src.models.groq_client import chat_text

EVAL_SYSTEM = "You are a radiologist. Answer the clinical question concisely."


def evaluate_qa_dataset(qa_path: str, n_samples: int) -> dict:
    """Evaluate Llama 3.3 70B on QA pairs from the generated dataset."""
    with open(qa_path) as f:
        dataset = json.load(f)

    samples = dataset[:n_samples]
    predictions = []
    references  = []

    print(f"Evaluating {len(samples)} QA pairs…\n")
    for i, item in enumerate(samples, 1):
        prompt = (
            f"Radiology report:\n{item['report']}\n\n"
            f"Question: {item['question']}\n\n"
            "Answer:"
        )
        try:
            pred, _ = chat_text(prompt, system=EVAL_SYSTEM, max_tokens=200)
        except Exception as exc:
            pred = ""
            print(f"  [{i}] Error: {exc}")

        predictions.append(pred)
        references.append(item["answer"])
        print(f"  [{i}/{len(samples)}] Q: {item['question'][:60]}…")
        print(f"        Pred: {pred[:80]}…")
        print(f"        Ref:  {item['answer'][:80]}…\n")

    results = batch_evaluate(predictions, references)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_dataset", default="data/qa_dataset/qa_dataset.json")
    parser.add_argument("--n_samples",  type=int, default=20)
    parser.add_argument("--output",     default="data/evaluation_results.json")
    args = parser.parse_args()

    if not Path(args.qa_dataset).exists():
        print(f"QA dataset not found at {args.qa_dataset}")
        print("Run:  python scripts/create_qa_dataset.py  first.")
        sys.exit(1)

    results = evaluate_qa_dataset(args.qa_dataset, args.n_samples)

    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"  Model:       llama-3.3-70b-versatile (Groq)")
    print(f"  Samples:     {results['n_samples']}")
    print(f"  Avg ROUGE-L: {results['avg_rouge_l']:.4f}")
    print(f"  Avg BLEU-1:  {results['avg_bleu_1']:.4f}")
    print("="*60)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to {args.output}")


if __name__ == "__main__":
    main()
