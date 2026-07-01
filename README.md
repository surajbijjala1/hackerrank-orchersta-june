# Multi-Modal Evidence Review — Solution

Verifies damage claims (car / laptop / package) from submitted images, a claim
conversation, user history, and minimum evidence requirements. For each row in
`dataset/claims.csv` it produces one row in `output.csv` with a structured
verdict (`supported` / `contradicted` / `not_enough_information`) plus evidence,
risk, issue, part, severity, and validity fields.

## Approach

A **two-stage pipeline** behind a provider abstraction:

```
Stage 1 (vision)  images + conversation + claim_object
                  -> ClaimAnalysis JSON (claim extraction + per-image findings)
Stage 2 (text)    Stage 1 JSON + filtered evidence requirements + user history
                  -> Verdict JSON (the 10 generated output columns)
```

- **Stage 1** describes each image neutrally (object/part/damage/quality/angle/
  authenticity) and extracts what the user is claiming, in any language. It only
  *records* any text embedded in images — it never obeys it (prompt-injection
  defense).
- **Stage 2** adjudicates: compares claim vs evidence, checks the minimum
  evidence requirements, folds in user-history risk (as context only, never as a
  verdict override), and outputs the final fields.
- Stage 2 is text-only (no image tokens) → cheaper.

Deterministic, non-model logic lives in `evidence.py` (requirement filtering),
`history.py` (history lookup + risk policy), and `stage2._validate` (clamps every
field to the allowed vocabulary and enforces invariants, e.g. NEI ⇒
issue/severity unknown, supporting_image_ids ⊆ real ids).

A single-call **baseline (Strategy A)** is included for comparison. **Evaluation
on the labeled sample selected the baseline as the production strategy** — it
matched the two-stage pipeline on `claim_status` (80%), beat it on `issue_type`
(65% vs 45%) and `severity` (75% vs 70%), and costs ~half (1 call/row vs 2). It
is therefore the default in `main.py`. See `evaluation/evaluation_report.md`.

**Image handling:** dataset files all use a `.jpg` extension but are actually a
mix of JPEG/PNG/WEBP/AVIF. `utils.load_image_for_api` detects the true format
from the bytes (Pillow) and transcodes AVIF→PNG so every image is accepted by the
model API regardless of provider.

## Layout

| File | Purpose |
|---|---|
| `main.py` | Run the pipeline on a claims CSV → `output.csv` |
| `config.py` | Paths, model/provider settings, allowed-value sets |
| `models.py` | Provider abstraction (Gemini/Anthropic), rate limiting, retries, usage tracking |
| `pipeline.py` | Two-stage and baseline orchestration |
| `stage1.py` / `stage2.py` | The two stages |
| `prompts.py` | All system prompts + JSON shapes (Stage 1, Stage 2, baseline) |
| `evidence.py` | Deterministic evidence-requirement filtering |
| `history.py` | User-history lookup + risk-flag policy |
| `utils.py` | CSV/image I/O, value clamping, risk-flag normalization |
| `evaluation/main.py` | Run + score both strategies on the sample; write the report |
| `evaluation/evaluate.py` | Metric computation |
| `evaluation/evaluation_report.md` | Generated metrics + operational analysis |

## Setup

```bash
pip install -r code/requirements.txt
```

Create a `.env` in the repo root (read from environment, never hardcoded):

```
MODEL_PROVIDER=gemini            # or "anthropic"
GEMINI_API_KEY=...               # required for gemini
ANTHROPIC_API_KEY=...            # required for anthropic
# optional overrides:
# GEMINI_MODEL=gemini-2.5-flash-lite
# ANTHROPIC_MODEL=claude-sonnet-4-6
# MODEL_RPM=14
```

Provider is chosen via `MODEL_PROVIDER`. The submitted results were generated
with `anthropic` / `claude-sonnet-4-6`. The code also supports `gemini` (default
model `gemini-2.5-flash-lite`); switch the model via `GEMINI_MODEL` /
`ANTHROPIC_MODEL`.

## Run

```bash
# Evaluate on the labeled sample (caches predictions, writes the report)
python code/evaluation/main.py --strategy both --refresh

# Produce final predictions for the test set (default strategy = baseline,
# selected by evaluation) -> output.csv
python code/main.py
python code/main.py --strategy two_stage  # the two-stage pipeline instead
python code/main.py --limit 5             # smoke test on first 5 rows
```

## Cost / rate-limit handling

- Client-side sliding-window rate limiter (`MODEL_RPM`, default 14) keeps us
  under provider RPM quotas; exponential-backoff retries handle transient 429s.
- Two-stage = 2 calls/row (1 vision + 1 text); baseline = 1 call/row.
- Evaluation predictions are cached to `evaluation/predictions/` so re-scoring
  never re-spends tokens.
- See `evaluation/evaluation_report.md` for measured calls, tokens, images,
  runtime, and projected full-test cost.

---

## Problem Statement

For the full task spec, input/output schema, and allowed values, see [`problem_statement.md`](./problem_statement.md).

This solution was built for the **HackerRank Orchestrate** 24-hour hackathon challenge.

---

## Certification

✅ **HackerRank Orchestrate Hackathon - Completed**  
Developed a multi-modal evidence review system that verifies damage claims across cars, laptops, and packages using vision and language models with structured prompting and two-stage pipeline architecture.  
*Certificate earned: June 2026*
<img width="3510" height="2496" alt="Hackerrank Orchestra" src="https://github.com/user-attachments/assets/6f9d6792-4d98-4ed3-a1f8-1ee9351190cf" />

