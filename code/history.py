"""User history lookup. Deterministic — no model calls.

Provides per-user risk context derived from dataset/user_history.csv. The
verdict must never be overridden by history alone (see CLAUDE.md), but history
flags are surfaced into risk_flags and justifications by Stage 2.
"""
from __future__ import annotations

from functools import lru_cache

import config
import utils

_HISTORY_FLAG_VALUES = {"user_history_risk", "manual_review_required"}


@lru_cache(maxsize=1)
def _history_index() -> dict[str, dict]:
    df = utils.load_csv(config.USER_HISTORY_CSV)
    return {row["user_id"]: row.to_dict() for _, row in df.iterrows()}


def get_history(user_id: str) -> dict:
    """Return the history row for a user, or an empty-history default."""
    row = _history_index().get(user_id)
    if row is None:
        return {
            "user_id": user_id,
            "past_claim_count": "0",
            "accept_claim": "0",
            "manual_review_claim": "0",
            "rejected_claim": "0",
            "last_90_days_claim_count": "0",
            "history_flags": "none",
            "history_summary": "No history on record for this user.",
            "_found": False,
        }
    row = dict(row)
    row["_found"] = True
    return row


def history_risk_flags(user_id: str) -> list[str]:
    """Risk flags contributed by user history (from the history_flags column).

    Policy (observed consistently in the labeled sample): whenever a user carries
    user_history_risk, the claim is also escalated to manual_review_required.
    """
    row = get_history(user_id)
    raw = (row.get("history_flags") or "").strip()
    if not raw or raw == "none":
        return []
    flags = [f.strip() for f in raw.split(";") if f.strip() in _HISTORY_FLAG_VALUES]
    if "user_history_risk" in flags and "manual_review_required" not in flags:
        flags.append("manual_review_required")
    return flags


def history_context(user_id: str) -> str:
    """A compact text block summarizing history for the Stage 2 prompt."""
    h = get_history(user_id)
    return (
        f"past_claim_count={h['past_claim_count']}, "
        f"accepted={h['accept_claim']}, "
        f"manual_review={h['manual_review_claim']}, "
        f"rejected={h['rejected_claim']}, "
        f"last_90_days={h['last_90_days_claim_count']}, "
        f"history_flags={h['history_flags']}. "
        f"Summary: {h['history_summary']}"
    )
