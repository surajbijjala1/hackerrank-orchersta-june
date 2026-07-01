"""Deterministic evidence-requirement filtering. No model calls.

Given a (claim_object, issue_type, object_part, num_images), select the subset
of rules from dataset/evidence_requirements.csv that apply, following the
mapping documented in CLAUDE.md. The filtered requirement texts are passed into
the Stage 2 prompt as the "evidence standard" the images must meet.
"""
from __future__ import annotations

from functools import lru_cache

import config
import utils

# Issue families used for matching.
_CAR_BODY_ISSUES = {"dent", "scratch"}
_CAR_GLASS_ISSUES = {"crack", "broken_part", "missing_part", "glass_shatter"}
_CAR_SIDE_PARTS = {"side_mirror", "door", "fender", "quarter_panel"}

_LAPTOP_SKT_PARTS = {"screen", "keyboard", "trackpad"}
_LAPTOP_BODY_PARTS = {"hinge", "lid", "corner", "body", "port", "base"}

_PKG_EXTERIOR_ISSUES = {"crushed_packaging", "torn_packaging", "broken_part"}
_PKG_SURFACE_ISSUES = {"water_damage", "stain"}
_PKG_SURFACE_PARTS = {"label", "package_side", "seal"}
_PKG_CONTENTS_PARTS = {"contents", "item"}


@lru_cache(maxsize=1)
def _requirements_index() -> dict[str, str]:
    df = utils.load_csv(config.EVIDENCE_REQUIREMENTS_CSV)
    return {row["requirement_id"]: row["minimum_image_evidence"]
            for _, row in df.iterrows()}


def select_requirement_ids(
    claim_object: str,
    issue_type: str,
    object_part: str,
    num_images: int,
) -> list[str]:
    """Return the ordered list of applicable requirement IDs."""
    ids: list[str] = ["REQ_GENERAL_OBJECT_PART"]

    if num_images > 1:
        ids.append("REQ_GENERAL_MULTI_IMAGE")

    obj = (claim_object or "").lower()
    issue = (issue_type or "").lower()
    part = (object_part or "").lower()

    if obj == "car":
        if issue in _CAR_BODY_ISSUES:
            ids.append("REQ_CAR_BODY_PANEL")
        if issue in _CAR_GLASS_ISSUES:
            ids.append("REQ_CAR_GLASS_LIGHT_MIRROR")
        if part in _CAR_SIDE_PARTS:
            ids.append("REQ_CAR_IDENTITY_OR_SIDE")
    elif obj == "laptop":
        if part in _LAPTOP_SKT_PARTS:
            ids.append("REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD")
        if part in _LAPTOP_BODY_PARTS:
            ids.append("REQ_LAPTOP_BODY_HINGE_PORT")
    elif obj == "package":
        if issue in _PKG_EXTERIOR_ISSUES:
            ids.append("REQ_PACKAGE_EXTERIOR")
        if issue in _PKG_SURFACE_ISSUES or part in _PKG_SURFACE_PARTS:
            ids.append("REQ_PACKAGE_LABEL_OR_STAIN")
        if issue == "missing_part" or part in _PKG_CONTENTS_PARTS:
            ids.append("REQ_PACKAGE_CONTENTS")

    ids.append("REQ_REVIEW_TRUST")

    # De-dupe while preserving order.
    seen: set[str] = set()
    return [i for i in ids if not (i in seen or seen.add(i))]


def filter_requirements(
    claim_object: str,
    issue_type: str,
    object_part: str,
    num_images: int,
) -> list[tuple[str, str]]:
    """Return [(requirement_id, requirement_text), ...] for the claim."""
    index = _requirements_index()
    return [(rid, index[rid])
            for rid in select_requirement_ids(
                claim_object, issue_type, object_part, num_images)
            if rid in index]


def requirements_text(
    claim_object: str,
    issue_type: str,
    object_part: str,
    num_images: int,
) -> str:
    """A bulleted block of applicable requirements for prompt injection."""
    reqs = filter_requirements(claim_object, issue_type, object_part, num_images)
    return "\n".join(f"- {rid}: {text}" for rid, text in reqs)
