"""Metric computation comparing predictions against the labeled sample set."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running from anywhere by putting the code/ dir on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import utils  # noqa: E402

# Fields scored by exact match.
EXACT_FIELDS = [
    "claim_status", "issue_type", "object_part", "severity",
    "evidence_standard_met", "valid_image",
]


def _flag_set(value: str) -> set[str]:
    parts = {p.strip() for p in (value or "").split(";") if p.strip()}
    parts.discard("none")
    return parts


def risk_flag_scores(expected: str, predicted: str) -> tuple[float, float]:
    """Return (precision, recall) of predicted risk flags vs expected."""
    exp, pred = _flag_set(expected), _flag_set(predicted)
    if not exp and not pred:
        return 1.0, 1.0
    tp = len(exp & pred)
    precision = tp / len(pred) if pred else (1.0 if not exp else 0.0)
    recall = tp / len(exp) if exp else (1.0 if not pred else 0.0)
    return precision, recall


def evaluate(predictions: list[dict], labels_df) -> dict:
    """Compare prediction rows (dicts) to the labeled sample DataFrame."""
    n = len(predictions)
    exact = {f: 0 for f in EXACT_FIELDS}
    rf_prec = rf_rec = 0.0
    confusion: dict[tuple[str, str], int] = {}
    mismatches: list[dict] = []

    for pred, (_, lab) in zip(predictions, labels_df.iterrows()):
        row_diffs = {}
        for f in EXACT_FIELDS:
            if pred[f] == lab[f]:
                exact[f] += 1
            else:
                row_diffs[f] = (lab[f], pred[f])
        key = (lab["claim_status"], pred["claim_status"])
        confusion[key] = confusion.get(key, 0) + 1
        p, r = risk_flag_scores(lab["risk_flags"], pred["risk_flags"])
        rf_prec += p
        rf_rec += r
        if row_diffs:
            mismatches.append({
                "user_id": lab["user_id"],
                "image_paths": lab["image_paths"],
                "diffs": row_diffs,
            })

    return {
        "n": n,
        "accuracy": {f: exact[f] / n for f in EXACT_FIELDS},
        "risk_flag_precision": rf_prec / n,
        "risk_flag_recall": rf_rec / n,
        "claim_status_confusion": confusion,
        "mismatches": mismatches,
    }


def format_report(name: str, metrics: dict) -> str:
    lines = [f"### {name}", "", f"- rows: {metrics['n']}", "",
             "| field | exact-match accuracy |", "|---|---|"]
    for f, acc in metrics["accuracy"].items():
        lines.append(f"| {f} | {acc:.1%} |")
    lines += [
        "",
        f"- risk_flags precision: {metrics['risk_flag_precision']:.1%}",
        f"- risk_flags recall: {metrics['risk_flag_recall']:.1%}",
        "",
        "claim_status confusion (expected -> predicted):",
    ]
    for (exp, pred), c in sorted(metrics["claim_status_confusion"].items()):
        tag = "" if exp == pred else "  <-- mismatch"
        lines.append(f"- {exp} -> {pred}: {c}{tag}")
    return "\n".join(lines)
