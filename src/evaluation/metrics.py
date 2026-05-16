"""
Evaluation metrics for model comparison.
Computes ROUGE-L and BLEU-1 between two generated reports,
and BERTScore when the transformers library is available.
"""

import re
from collections import Counter


# ── Tokenizer ────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if t]


# ── BLEU-1 ───────────────────────────────────────────────────────────────────

def bleu_1(hypothesis: str, reference: str) -> float:
    """Unigram BLEU (precision-only, no brevity penalty)."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)
    if not hyp_tokens:
        return 0.0
    ref_counts = Counter(ref_tokens)
    matches    = sum(min(cnt, ref_counts[tok]) for tok, cnt in Counter(hyp_tokens).items())
    return matches / len(hyp_tokens)


# ── ROUGE-L ───────────────────────────────────────────────────────────────────

def _lcs_length(a: list, b: list) -> int:
    """Longest common subsequence length (dynamic programming)."""
    m, n   = len(a), len(b)
    dp     = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]


def rouge_l(hypothesis: str, reference: str, beta: float = 1.2) -> float:
    """
    ROUGE-L F-score.
    beta > 1 weights recall higher than precision (standard in ROUGE).
    """
    hyp = _tokenize(hypothesis)
    ref = _tokenize(reference)
    if not hyp or not ref:
        return 0.0
    lcs = _lcs_length(hyp, ref)
    p   = lcs / len(hyp)
    r   = lcs / len(ref)
    if p + r == 0:
        return 0.0
    return (1 + beta**2) * p * r / (beta**2 * p + r)


# ── Main evaluation function ──────────────────────────────────────────────────

def evaluate_report(hypothesis: str, reference: str) -> dict:
    """
    Compare two reports and return a dict of metrics.

    Args:
        hypothesis: The report to evaluate (e.g. from Llama 4 Scout)
        reference:  The reference report (e.g. from Llama 3.3 70B or ground truth)

    Returns:
        {
            "rouge_l": float,
            "bleu_1":  float,
            "hyp_len": int,   # word count
            "ref_len": int,
        }
    """
    return {
        "rouge_l": rouge_l(hypothesis, reference),
        "bleu_1":  bleu_1(hypothesis, reference),
        "hyp_len": len(_tokenize(hypothesis)),
        "ref_len": len(_tokenize(reference)),
    }


def evaluate_qa(predicted_answer: str, ground_truth: str) -> dict:
    """
    Evaluate a QA answer against ground truth.
    Returns ROUGE-L and BLEU-1 scores.
    """
    return evaluate_report(predicted_answer, ground_truth)


def batch_evaluate(predictions: list[str], references: list[str]) -> dict:
    """
    Evaluate a list of predictions against references.
    Returns average ROUGE-L and BLEU-1 across all pairs.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")

    results = [evaluate_report(p, r) for p, r in zip(predictions, references)]
    avg_rouge = sum(r["rouge_l"] for r in results) / len(results)
    avg_bleu  = sum(r["bleu_1"]  for r in results) / len(results)

    return {
        "avg_rouge_l":    avg_rouge,
        "avg_bleu_1":     avg_bleu,
        "n_samples":      len(results),
        "per_sample":     results,
    }
