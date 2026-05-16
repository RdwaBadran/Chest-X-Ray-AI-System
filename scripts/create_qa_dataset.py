"""
scripts/create_qa_dataset.py
─────────────────────────────
Generates a synthetic QA dataset from radiology reports.

Usage:
    python scripts/create_qa_dataset.py \
        --input  data/reports.csv \
        --output data/qa_dataset/qa_dataset.json \
        --n_questions 5 \
        --max_samples 500

Input CSV columns expected:  image_id, report_text   (or any CSV with a text column)
Output: JSON array of { image_id, report, question, answer, category }
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.groq_client import chat_text

# ── Prompt ───────────────────────────────────────────────────────────────────

QA_GENERATION_SYSTEM = """You are a radiologist creating training data for a medical AI system.
Generate diverse, clinically realistic question-answer pairs from radiology reports.
Return ONLY valid JSON, no markdown, no explanation."""

QA_GENERATION_PROMPT = """Given this chest X-ray radiology report, generate exactly {n} 
question-answer pairs for an AI training dataset.

REPORT:
{report}

Generate {n} Q&A pairs covering these categories (one each if n>=5):
1. finding_detection  — "Is there [finding] present?"
2. severity           — "How severe is [finding]?"  
3. diagnosis          — "What is the most likely diagnosis?"
4. comparison         — "Are the lungs normal?"
5. recommendation     — "What follow-up is recommended?"

Return ONLY this JSON array (no other text):
[
  {{
    "question": "...",
    "answer": "...",
    "category": "finding_detection|severity|diagnosis|comparison|recommendation"
  }},
  ...
]"""

# ── Fallback synthetic dataset (used when no CSV is provided) ─────────────────
BUILTIN_REPORTS = [
    {
        "image_id": "fallback_001",
        "report": (
            "Bilateral lower lobe consolidation with air bronchograms. "
            "No pleural effusion. Normal cardiac silhouette. No pneumothorax. "
            "IMPRESSION: Bilateral pneumonia."
        ),
    },
    {
        "image_id": "fallback_002",
        "report": (
            "Cardiomegaly with CTR > 0.55. Bilateral pulmonary vascular congestion. "
            "Small bilateral pleural effusions. Kerley B lines noted. "
            "IMPRESSION: Congestive heart failure."
        ),
    },
    {
        "image_id": "fallback_003",
        "report": (
            "Clear lung fields bilaterally. Normal cardiac silhouette. "
            "No pleural effusion. No pneumothorax. Normal mediastinum. "
            "IMPRESSION: No acute cardiopulmonary abnormality."
        ),
    },
    {
        "image_id": "fallback_004",
        "report": (
            "Right upper lobe 3 cm spiculated mass. Right hilar lymphadenopathy. "
            "No mediastinal widening. No pleural effusion. "
            "IMPRESSION: Suspicious for primary lung malignancy with nodal involvement."
        ),
    },
    {
        "image_id": "fallback_005",
        "report": (
            "Large left pneumothorax. Tracheal deviation to the right. "
            "Absent lung markings on the left. Hyperinflated left hemithorax. "
            "IMPRESSION: TENSION PNEUMOTHORAX — EMERGENCY."
        ),
    },
]


def load_reports_from_csv(csv_path: str, max_samples: int) -> list[dict]:
    """Load reports from CSV file. Expects columns: image_id, text (or report)."""
    import csv
    records = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if len(records) >= max_samples:
                break
            # Support common column names
            report = row.get("text") or row.get("report") or row.get("report_text") or ""
            img_id = row.get("image_id") or row.get("id") or str(len(records))
            if report.strip():
                records.append({"image_id": img_id, "report": report.strip()})
    return records


def generate_qa_pairs(report: str, n_questions: int = 5) -> list[dict]:
    """Call Llama 3.3 70B to generate QA pairs for one report."""
    prompt = QA_GENERATION_PROMPT.format(n=n_questions, report=report)
    raw, _ = chat_text(
        prompt=prompt,
        system=QA_GENERATION_SYSTEM,
        max_tokens=800,
    )

    # Parse JSON
    try:
        pairs = json.loads(raw)
        if isinstance(pairs, list):
            return pairs
    except json.JSONDecodeError:
        # Try to extract JSON array from messy output
        import re
        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return []


def main():
    parser = argparse.ArgumentParser(description="Generate QA dataset from radiology reports")
    parser.add_argument("--input",        type=str, default=None,
                        help="Path to input CSV with reports (optional; uses built-in if omitted)")
    parser.add_argument("--output",       type=str,
                        default="data/qa_dataset/qa_dataset.json",
                        help="Output JSON path")
    parser.add_argument("--n_questions",  type=int, default=5,
                        help="Questions per report")
    parser.add_argument("--max_samples",  type=int, default=100,
                        help="Max reports to process")
    parser.add_argument("--delay",        type=float, default=1.5,
                        help="Seconds between API calls (rate limit safety)")
    args = parser.parse_args()

    # Load reports
    if args.input and Path(args.input).exists():
        print(f"Loading reports from {args.input}…")
        reports = load_reports_from_csv(args.input, args.max_samples)
    else:
        print("No input CSV provided — using built-in sample reports.")
        reports = BUILTIN_REPORTS[:args.max_samples]

    print(f"Processing {len(reports)} reports × {args.n_questions} questions each…\n")

    dataset = []
    for i, rec in enumerate(reports, 1):
        print(f"  [{i}/{len(reports)}] {rec['image_id']}…", end=" ", flush=True)
        try:
            pairs = generate_qa_pairs(rec["report"], args.n_questions)
            for p in pairs:
                dataset.append({
                    "image_id": rec["image_id"],
                    "report":   rec["report"],
                    "question": p.get("question", ""),
                    "answer":   p.get("answer", ""),
                    "category": p.get("category", "unknown"),
                })
            print(f"✓ {len(pairs)} Q&A pairs")
        except Exception as exc:
            print(f"✗ Error: {exc}")

        if i < len(reports):
            time.sleep(args.delay)

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved {len(dataset)} QA pairs → {out_path}")
    print(f"   Categories: { {p['category'] for p in dataset} }")


if __name__ == "__main__":
    main()
