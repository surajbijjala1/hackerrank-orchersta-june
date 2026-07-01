"""Model provider abstraction (Gemini / Anthropic) behind a single function.

The provider is selected via the MODEL_PROVIDER env var (default: gemini). All
pipeline code calls `call_model(...)` and never touches a provider SDK directly,
so swapping providers is a config change, not a code change.

Token usage is accumulated module-side (USAGE) so the operational analysis can
report totals without threading usage through every call.
"""
from __future__ import annotations

import collections
import json
import os
import threading
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

import config
import utils

load_dotenv(config.REPO_ROOT / ".env")
log = utils.get_logger("models")


# --------------------------------------------------------------------------- #
# Usage tracking
# --------------------------------------------------------------------------- #
@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    images: int = 0
    by_stage: dict = field(default_factory=dict)

    def add(self, stage: str, in_tok: int, out_tok: int, n_images: int) -> None:
        self.calls += 1
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.images += n_images
        s = self.by_stage.setdefault(
            stage, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "images": 0})
        s["calls"] += 1
        s["input_tokens"] += in_tok
        s["output_tokens"] += out_tok
        s["images"] += n_images


USAGE = Usage()
_lock = threading.Lock()


def reset_usage() -> None:
    global USAGE
    USAGE = Usage()


# --------------------------------------------------------------------------- #
# Client-side rate limiter (sliding 60s window)
# --------------------------------------------------------------------------- #
class _RateLimiter:
    def __init__(self, max_per_minute: int):
        self.max = max(1, max_per_minute)
        self.calls: collections.deque[float] = collections.deque()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            while self.calls and now - self.calls[0] >= 60.0:
                self.calls.popleft()
            if len(self.calls) >= self.max:
                sleep_for = 60.0 - (now - self.calls[0]) + 0.05
                if sleep_for > 0:
                    time.sleep(sleep_for)
                now = time.monotonic()
                while self.calls and now - self.calls[0] >= 60.0:
                    self.calls.popleft()
            self.calls.append(time.monotonic())


_limiter = _RateLimiter(config.REQUESTS_PER_MINUTE)


# --------------------------------------------------------------------------- #
# JSON parsing helper
# --------------------------------------------------------------------------- #
def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        # strip ```json ... ``` fences
        text = text.split("```", 2)[1]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
        text = text.strip().rstrip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # last resort: grab the outermost {...}
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


# --------------------------------------------------------------------------- #
# Gemini backend
# --------------------------------------------------------------------------- #
_gemini_client = None


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _call_gemini(user_text, system_prompt, image_paths, want_json):
    from google.genai import types

    client = _get_gemini_client()
    parts = [types.Part.from_text(text=user_text)]
    for rel in image_paths:
        data, mime = utils.load_image_for_api(rel)
        parts.append(types.Part.from_bytes(data=data, mime_type=mime))

    cfg = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=config.TEMPERATURE,
        response_mime_type="application/json" if want_json else "text/plain",
    )
    resp = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=parts,
        config=cfg,
    )
    um = resp.usage_metadata
    in_tok = getattr(um, "prompt_token_count", 0) or 0
    out_tok = getattr(um, "candidates_token_count", 0) or 0
    return resp.text, in_tok, out_tok


# --------------------------------------------------------------------------- #
# Anthropic backend
# --------------------------------------------------------------------------- #
_anthropic_client = None


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


def _call_anthropic(user_text, system_prompt, image_paths, want_json):
    import base64

    client = _get_anthropic_client()
    content = []
    for rel in image_paths:
        data, mime = utils.load_image_for_api(rel)
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": mime,
                "data": base64.b64encode(data).decode(),
            },
        })
    prompt = user_text
    if want_json:
        prompt += "\n\nRespond with a single valid JSON object and nothing else."
    content.append({"type": "text", "text": prompt})

    resp = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=2048,
        temperature=config.TEMPERATURE,
        system=system_prompt,
        messages=[{"role": "user", "content": content}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    in_tok = resp.usage.input_tokens
    out_tok = resp.usage.output_tokens
    return text, in_tok, out_tok


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
@retry(stop=stop_after_attempt(config.MAX_RETRIES + 1),
       wait=wait_exponential(multiplier=2, min=5, max=60),
       reraise=True)
def _dispatch(user_text, system_prompt, image_paths, want_json):
    _limiter.acquire()
    if config.MODEL_PROVIDER == "anthropic":
        return _call_anthropic(user_text, system_prompt, image_paths, want_json)
    return _call_gemini(user_text, system_prompt, image_paths, want_json)


def call_model(
    messages: list,
    system_prompt: str,
    images: list[str] | None = None,
    json_schema: dict | None = None,
    stage: str = "unknown",
) -> dict:
    """Single entry point for all model calls.

    messages: list of user text fragments (joined into one user turn).
    system_prompt: system instruction.
    images: list of image paths (relative to dataset/) for vision calls.
    json_schema: if provided, request JSON output and return the parsed dict.
    stage: label for usage accounting ("stage1", "stage2", "baseline").

    Returns the parsed JSON dict when json_schema is set, else {"text": ...}.
    """
    images = images or []
    user_text = "\n\n".join(str(m) for m in messages)
    want_json = json_schema is not None

    text, in_tok, out_tok = _dispatch(user_text, system_prompt, images, want_json)

    with _lock:
        USAGE.add(stage, in_tok, out_tok, len(images))

    if want_json:
        return _parse_json(text)
    return {"text": text}
