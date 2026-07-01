"""Stage 2: verdict synthesis + validation -> the 10 generated output columns."""
from __future__ import annotations

import json

import config
import evidence
import history
import models
import prompts
import utils

log = utils.get_logger("stage2")


def _to_bool_str(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return "true" if str(value).strip().lower() in {"true", "yes", "1"} else "false"


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [v.strip() for v in value.replace(",", ";").split(";")]
        return [p for p in parts if p and p.lower() != "none"]
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def synthesize(
    user_id: str,
    claim_object: str,
    analysis: dict,
    valid_image_ids: list[str],
) -> dict:
    """Run Stage 2 and return a validated dict of the 10 generated columns."""
    claimed_issue = analysis.get("claimed_issue", "unknown")
    claimed_part = analysis.get("claimed_part", "unknown")
    num_images = len(valid_image_ids)

    requirements_block = evidence.requirements_text(
        claim_object, claimed_issue, claimed_part, num_images)
    history_block = history.history_context(user_id)
    hist_flags = history.history_risk_flags(user_id)

    user_msg = prompts.stage2_user(
        claim_object=claim_object,
        analysis_json=json.dumps(analysis, ensure_ascii=False),
        requirements_block=requirements_block,
        history_block=history_block,
        history_flags=hist_flags,
    )

    verdict = models.call_model(
        messages=[user_msg],
        system_prompt=prompts.STAGE2_SYSTEM,
        images=None,
        json_schema={"type": "object"},
        stage="stage2",
    )

    return _validate(verdict, claim_object, analysis, valid_image_ids, hist_flags,
                     claimed_part=claimed_part)


def _validate(
    verdict: dict,
    claim_object: str,
    analysis: dict,
    valid_image_ids: list[str],
    hist_flags: list[str],
    claimed_part: str = "",
) -> dict:
    """Clamp every field to allowed values and enforce cross-field invariants."""
    claim_status = utils.clamp(
        verdict.get("claim_status"), config.CLAIM_STATUS, "not_enough_information")

    issue_type = utils.clamp(
        verdict.get("issue_type"), config.ISSUE_TYPES, "unknown")

    parts_allowed = config.OBJECT_PARTS.get(claim_object, config.ALL_OBJECT_PARTS)
    object_part = utils.clamp(verdict.get("object_part"), parts_allowed, "unknown")

    severity = utils.clamp(verdict.get("severity"), config.SEVERITY, "unknown")

    # Risk flags: model flags + history flags, plus a deterministic
    # text_instruction_present if Stage 1 detected embedded instructions.
    flags = _as_list(verdict.get("risk_flags")) + list(hist_flags)
    embedded = (analysis.get("embedded_text_or_instructions") or "").strip().lower()
    if embedded and embedded != "none":
        flags.append("text_instruction_present")
    risk_flags = utils.normalize_risk_flags(flags)

    # When we cannot determine the claim, the issue and severity are unknown and
    # no image supports a decision (consistent across all labeled NEI cases). The
    # object_part stays as the part the user claimed (labels keep the claimed
    # part even when it is not visible, e.g. headlight / contents).
    if claim_status == "not_enough_information":
        issue_type = "unknown"
        severity = "unknown"
        if object_part == "unknown" and claimed_part:
            object_part = utils.clamp(claimed_part, parts_allowed, "unknown")

    # Supporting image ids: keep only real ids; none for not_enough_information.
    supporting = [i for i in _as_list(verdict.get("supporting_image_ids"))
                  if i in set(valid_image_ids)]
    if claim_status == "not_enough_information" or not supporting:
        supporting_str = "none"
    else:
        supporting_str = ";".join(supporting)

    evidence_met = _to_bool_str(verdict.get("evidence_standard_met"))
    valid_image = _to_bool_str(verdict.get("valid_image"))

    return {
        "evidence_standard_met": evidence_met,
        "evidence_standard_met_reason": str(
            verdict.get("evidence_standard_met_reason", "")).strip(),
        "risk_flags": risk_flags,
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": claim_status,
        "claim_status_justification": str(
            verdict.get("claim_status_justification", "")).strip(),
        "supporting_image_ids": supporting_str,
        "valid_image": valid_image,
        "severity": severity,
    }
