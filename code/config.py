"""Central configuration: paths, model settings, and all allowed enum values.

All allowed-value sets are frozen so downstream code can validate/clamp model
output against the exact vocabulary defined in problem_statement.md.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

# Load .env before reading any configuration from the environment.
load_dotenv(REPO_ROOT / ".env")

SAMPLE_CLAIMS_CSV = DATASET_DIR / "sample_claims.csv"
CLAIMS_CSV = DATASET_DIR / "claims.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS_CSV = DATASET_DIR / "evidence_requirements.csv"

OUTPUT_CSV = REPO_ROOT / "output.csv"

# Image paths in the CSVs are relative to the dataset directory, e.g.
# "images/test/case_001/img_1.jpg" -> DATASET_DIR / that.
def image_full_path(rel_path: str) -> Path:
    return DATASET_DIR / rel_path.strip()


# --------------------------------------------------------------------------- #
# Model provider configuration
# --------------------------------------------------------------------------- #
MODEL_PROVIDER = os.environ.get("MODEL_PROVIDER", "gemini").strip().lower()

# Vision-capable model (Stage 1) and text model (Stage 2). For Gemini we use the
# same Flash model for both; for Anthropic, the same Sonnet model.
# gemini-2.5-flash-lite has a generous free-tier quota (15 RPM / 1000 RPD) and is
# fast + cheap; gemini-2.5-flash (5 RPM free) is the higher-quality alternative.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")

TEMPERATURE = 0.0  # deterministic where possible
MAX_RETRIES = 4  # retries on top of the initial attempt (covers 429 backoff)

# Client-side rate limiting to stay under the provider's requests-per-minute
# quota. Set conservatively below the free-tier limit to leave headroom.
REQUESTS_PER_MINUTE = int(os.environ.get("MODEL_RPM", "14"))

# --------------------------------------------------------------------------- #
# Output schema (exact column order from problem_statement.md)
# --------------------------------------------------------------------------- #
INPUT_COLUMNS = ["user_id", "image_paths", "user_claim", "claim_object"]

GENERATED_COLUMNS = [
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

OUTPUT_COLUMNS = INPUT_COLUMNS + GENERATED_COLUMNS

# --------------------------------------------------------------------------- #
# Allowed values
# --------------------------------------------------------------------------- #
CLAIM_OBJECTS = frozenset({"car", "laptop", "package"})

CLAIM_STATUS = frozenset({"supported", "contradicted", "not_enough_information"})

ISSUE_TYPES = frozenset({
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain",
    "none", "unknown",
})

OBJECT_PARTS = {
    "car": frozenset({
        "front_bumper", "rear_bumper", "door", "hood", "windshield",
        "side_mirror", "headlight", "taillight", "fender", "quarter_panel",
        "body", "unknown",
    }),
    "laptop": frozenset({
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port",
        "base", "body", "unknown",
    }),
    "package": frozenset({
        "box", "package_corner", "package_side", "seal", "label", "contents",
        "item", "unknown",
    }),
}

# Union of all parts (for permissive validation when object is unexpected).
ALL_OBJECT_PARTS = frozenset().union(*OBJECT_PARTS.values())

RISK_FLAGS = frozenset({
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
})

# Canonical risk-flag ordering for stable, comparable output. Image-quality
# flags first, then mismatch flags, then trust/history flags.
RISK_FLAG_ORDER = [
    "blurry_image", "cropped_or_obstructed", "low_light_or_glare", "wrong_angle",
    "wrong_object", "wrong_object_part", "damage_not_visible", "claim_mismatch",
    "possible_manipulation", "non_original_image", "text_instruction_present",
    "user_history_risk", "manual_review_required",
]

SEVERITY = frozenset({"none", "low", "medium", "high", "unknown"})
