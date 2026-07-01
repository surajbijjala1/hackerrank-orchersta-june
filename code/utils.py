"""I/O helpers: CSV loading/writing, image handling, logging, value validation."""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# --------------------------------------------------------------------------- #
# CSV I/O
# --------------------------------------------------------------------------- #
def load_csv(path: Path) -> pd.DataFrame:
    # Keep every field a string; empty cells become "" rather than NaN.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_output(rows: list[dict], path: Path = config.OUTPUT_CSV) -> None:
    df = pd.DataFrame(rows, columns=config.OUTPUT_COLUMNS)
    df.to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def parse_image_paths(field: str) -> list[str]:
    """Split a semicolon-separated image_paths field into clean relative paths."""
    if not field:
        return []
    return [p.strip() for p in field.split(";") if p.strip()]


def image_id(rel_path: str) -> str:
    """Image ID = filename without extension, e.g. img_1.jpg -> img_1."""
    return Path(rel_path).stem


def read_image_bytes(rel_path: str) -> bytes:
    return config.image_full_path(rel_path).read_bytes()


# Formats accepted directly by the model APIs (Anthropic + Gemini). The dataset
# stores files with a .jpg extension that are actually a mix of JPEG/PNG/WEBP/
# AVIF, so we must detect the true format from the bytes rather than trust the
# extension (Anthropic validates the declared media_type strictly).
_API_SUPPORTED = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


# Long-edge cap (Anthropic downsamples above ~1568px anyway) and a byte ceiling
# well under the API's 10 MB/image hard limit.
_MAX_DIM = 1568
_MAX_BYTES = 5_000_000


def load_image_for_api(rel_path: str) -> tuple[bytes, str]:
    """Return (bytes, media_type) ready for an LLM API.

    - Detects the real format (files are .jpg but may be PNG/WEBP/AVIF).
    - Supported, reasonably-sized images are sent as-is.
    - Anything unsupported (AVIF), oversized in dimensions, or over the byte
      ceiling is downscaled to <=1568px on the long edge and re-encoded as JPEG.
      This avoids the API's 10 MB/image limit (a large AVIF transcoded to PNG can
      exceed it) and trims token cost.
    """
    raw = read_image_bytes(rel_path)
    with Image.open(io.BytesIO(raw)) as im:
        fmt = im.format
        oversized = max(im.size) > _MAX_DIM or len(raw) > _MAX_BYTES
        if fmt in _API_SUPPORTED and not oversized:
            return raw, _API_SUPPORTED[fmt]
        img = im.convert("RGB")
        if max(img.size) > _MAX_DIM:
            img.thumbnail((_MAX_DIM, _MAX_DIM))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), "image/jpeg"


# --------------------------------------------------------------------------- #
# Value validation / clamping
# --------------------------------------------------------------------------- #
def clamp(value: str, allowed: Iterable[str], default: str) -> str:
    value = (value or "").strip()
    return value if value in set(allowed) else default


def normalize_risk_flags(flags: Iterable[str]) -> str:
    """Validate, de-dupe, and order risk flags into a semicolon string.

    Returns "none" if no valid non-"none" flags remain.
    """
    seen = {f.strip() for f in flags if f and f.strip() in config.RISK_FLAGS}
    seen.discard("none")
    ordered = [f for f in config.RISK_FLAG_ORDER if f in seen]
    return ";".join(ordered) if ordered else "none"
