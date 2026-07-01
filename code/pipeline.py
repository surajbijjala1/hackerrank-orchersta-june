"""Pipeline orchestration: two-stage (Strategy B) and baseline (Strategy A)."""
from __future__ import annotations

import json

import config
import evidence
import history
import models
import prompts
import stage1
import stage2
import utils

log = utils.get_logger("pipeline")


def _safe_default(reason: str) -> dict:
    """Fallback generated-columns dict when a row cannot be processed."""
    return {
        "evidence_standard_met": "false",
        "evidence_standard_met_reason": reason,
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": reason,
        "supporting_image_ids": "none",
        "valid_image": "false",
        "severity": "unknown",
    }


def _row(input_fields: dict, generated: dict) -> dict:
    out = {k: input_fields[k] for k in config.INPUT_COLUMNS}
    out.update(generated)
    return {k: out.get(k, "") for k in config.OUTPUT_COLUMNS}


def process_row(input_fields: dict) -> dict:
    """Strategy B: two-stage pipeline for a single claim row."""
    user_id = input_fields["user_id"]
    claim_object = input_fields["claim_object"]
    user_claim = input_fields["user_claim"]
    image_paths = utils.parse_image_paths(input_fields["image_paths"])
    image_ids = [utils.image_id(p) for p in image_paths]

    try:
        analysis = stage1.analyze(claim_object, user_claim, image_paths)
        generated = stage2.synthesize(user_id, claim_object, analysis, image_ids)
    except Exception as e:  # keep the run going; flag for manual review
        log.exception("row failed (user=%s): %s", user_id, e)
        generated = _safe_default(f"Processing error: {e}")

    return _row(input_fields, generated)


def process_row_baseline(input_fields: dict) -> dict:
    """Strategy A: single mega-prompt for a single claim row."""
    user_id = input_fields["user_id"]
    claim_object = input_fields["claim_object"]
    user_claim = input_fields["user_claim"]
    image_paths = utils.parse_image_paths(input_fields["image_paths"])
    image_ids = [utils.image_id(p) for p in image_paths]

    try:
        # Baseline filters requirements using only the user-stated claim object;
        # issue/part are unknown up front, so pass unknowns.
        requirements_block = evidence.requirements_text(
            claim_object, "unknown", "unknown", len(image_ids))
        history_block = history.history_context(user_id)
        hist_flags = history.history_risk_flags(user_id)

        user_msg = prompts.baseline_user(
            claim_object, user_claim, image_ids,
            requirements_block, history_block, hist_flags)

        verdict = models.call_model(
            messages=[user_msg],
            system_prompt=prompts.BASELINE_SYSTEM,
            images=image_paths,
            json_schema={"type": "object"},
            stage="baseline",
        )
        generated = stage2._validate(
            verdict, claim_object, {"embedded_text_or_instructions": "none"},
            image_ids, hist_flags)
    except Exception as e:
        log.exception("baseline row failed (user=%s): %s", user_id, e)
        generated = _safe_default(f"Processing error: {e}")

    return _row(input_fields, generated)
