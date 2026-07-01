"""Stage 1: vision analysis + claim extraction -> ClaimAnalysis dict."""
from __future__ import annotations

import models
import prompts
import utils

log = utils.get_logger("stage1")


def analyze(claim_object: str, user_claim: str, image_paths: list[str]) -> dict:
    image_ids = [utils.image_id(p) for p in image_paths]
    user_msg = prompts.stage1_user(claim_object, user_claim, image_ids)

    analysis = models.call_model(
        messages=[user_msg],
        system_prompt=prompts.STAGE1_SYSTEM,
        images=image_paths,
        json_schema={"type": "object"},  # force JSON output
        stage="stage1",
    )

    # Make sure every image appears in the analysis (defensive: model may drop).
    seen = {img.get("image_id") for img in analysis.get("images", [])}
    for iid in image_ids:
        if iid not in seen:
            analysis.setdefault("images", []).append({
                "image_id": iid,
                "object_seen": "unknown",
                "parts_seen": [],
                "damage_seen": "not described",
                "issue_type_guess": "unknown",
                "severity_seen": "unknown",
                "quality": "good",
                "angle_appropriate": False,
                "appears_original_photo": True,
                "looks_like_screenshot_or_edited": False,
                "shows_claimed_part": False,
                "relevant_to_claim": False,
            })
    return analysis
