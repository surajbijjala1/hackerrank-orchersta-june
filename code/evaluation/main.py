"""Evaluation entry point.

Runs one or both strategies on dataset/sample_claims.csv, scores predictions
against the labels, and writes evaluation_report.md (metrics + operational
analysis). Predictions are cached to CSV so re-scoring does not re-spend tokens.

Usage:
    python evaluation/main.py                      # both strategies (uses cache)
    python evaluation/main.py --strategy two_stage # one strategy only
    python evaluation/main.py --refresh            # ignore cache, re-run models
    python evaluation/main.py --limit 6            # quick subset
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent))

import config  # noqa: E402
import models  # noqa: E402
import pipeline  # noqa: E402
import utils  # noqa: E402
import evaluate  # noqa: E402

PRED_DIR = EVAL_DIR / "predictions"
REPORT_PATH = EVAL_DIR / "evaluation_report.md"

STRATEGIES = {
    "two_stage": pipeline.process_row,
    "baseline": pipeline.process_row_baseline,
}


def _run_strategy(name, df, refresh) -> tuple[list[dict], dict]:
    PRED_DIR.mkdir(exist_ok=True)
    cache = PRED_DIR / f"sample_pred_{name}.csv"
    stats_cache = PRED_DIR / f"sample_stats_{name}.json"

    if cache.exists() and not refresh:
        utils.get_logger("eval").info("using cached predictions: %s", cache)
        preds = utils.load_csv(cache).to_dict("records")
        stats = json.loads(stats_cache.read_text()) if stats_cache.exists() else {}
        return preds, stats

    models.reset_usage()
    process = STRATEGIES[name]
    preds = []
    t0 = time.time()
    for i, (_, r) in enumerate(df.iterrows(), 1):
        inp = {k: r[k] for k in config.INPUT_COLUMNS}
        preds.append(process(inp))
        utils.get_logger("eval").info(
            "[%s %d/%d] user=%s -> %s", name, i, len(df),
            inp["user_id"], preds[-1]["claim_status"])
    runtime = time.time() - t0

    utils.write_output(preds, cache)
    u = models.USAGE
    stats = {
        "runtime_s": runtime,
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "images": u.images,
        "by_stage": u.by_stage,
    }
    stats_cache.write_text(json.dumps(stats, indent=2))
    return preds, stats


# Pricing assumptions (USD per 1M tokens) for the operational analysis.
PRICING = {
    "gemini-2.5-flash-lite": {"in": 0.10, "out": 0.40},
    "gemini-2.0-flash": {"in": 0.10, "out": 0.40},
    "gemini-2.5-flash": {"in": 0.30, "out": 2.50},
    "claude-sonnet-4-6": {"in": 3.00, "out": 15.00},
}


def _cost(stats: dict, model: str) -> float:
    p = PRICING.get(model, {"in": 0.10, "out": 0.40})
    return (stats.get("input_tokens", 0) / 1e6 * p["in"]
            + stats.get("output_tokens", 0) / 1e6 * p["out"])


def _operational_section(results: dict, model: str, n_sample: int) -> str:
    n_test = len(utils.load_csv(config.CLAIMS_CSV))
    lines = ["## Operational analysis", ""]
    for name, (_, stats) in results.items():
        if not stats:
            continue
        scale = n_test / n_sample if n_sample else 0
        est_test_cost = _cost(stats, model) * scale
        lines += [
            f"### {name}", "",
            f"- model: `{model}`",
            f"- model calls (sample, {n_sample} rows): {stats.get('calls', 0)}",
            f"- images processed (sample): {stats.get('images', 0)}",
            f"- input tokens (sample): {stats.get('input_tokens', 0):,}",
            f"- output tokens (sample): {stats.get('output_tokens', 0):,}",
            f"- sample runtime: {stats.get('runtime_s', 0):.1f}s",
            f"- sample cost (assumed pricing): ${_cost(stats, model):.4f}",
            f"- **projected full test cost** ({n_test} rows, linear scale): "
            f"${est_test_cost:.4f}",
            f"- projected test calls: ~{int(stats.get('calls', 0) * scale)}",
            "",
        ]
    lines += [
        "### Pricing assumptions",
        f"- `{model}`: ${PRICING.get(model, {}).get('in', 0.10)}/1M input tokens, "
        f"${PRICING.get(model, {}).get('out', 0.40)}/1M output tokens.",
        "",
        "### Rate limit / throttling strategy",
        f"- Client-side sliding-window limiter at {config.REQUESTS_PER_MINUTE} "
        "requests/min (models.py) to stay under provider RPM quotas.",
        f"- Exponential backoff with {config.MAX_RETRIES} retries on transient "
        "errors / 429s (tenacity).",
        "- Two-stage Stage 2 is text-only (no image tokens), reducing cost.",
        "- Predictions are cached to CSV so re-scoring never re-spends tokens.",
        "- Per row: two_stage = 2 calls (1 vision + 1 text); baseline = 1 call.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=list(STRATEGIES) + ["both"],
                    default="both")
    ap.add_argument("--refresh", action="store_true",
                    help="ignore cached predictions and re-run the models")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = utils.load_csv(config.SAMPLE_CLAIMS_CSV)
    if args.limit:
        df = df.head(args.limit)

    names = list(STRATEGIES) if args.strategy == "both" else [args.strategy]
    results = {}  # name -> (metrics, stats)
    pred_store = {}
    for name in names:
        preds, stats = _run_strategy(name, df, args.refresh)
        metrics = evaluate.evaluate(preds, df)
        results[name] = (metrics, stats)
        pred_store[name] = preds

    model = config.GEMINI_MODEL if config.MODEL_PROVIDER == "gemini" else config.ANTHROPIC_MODEL

    out = ["# Evaluation Report — Multi-Modal Evidence Review", "",
           f"Provider: `{config.MODEL_PROVIDER}`  |  Model: `{model}`  |  "
           f"Sample rows: {len(df)}", "",
           "## Strategy comparison", ""]
    for name, (metrics, _) in results.items():
        out.append(evaluate.format_report(
            f"Strategy: {name}"
            + (" (Strategy B, two-stage pipeline)" if name == "two_stage"
               else " (Strategy A, single mega-prompt)"),
            metrics))
        out.append("")

    # Pick the better strategy by a composite score: claim_status is the primary
    # signal (weighted heavily), then overall mean accuracy across all fields as
    # the tie-breaker. This is reproducible and avoids dict-order bias.
    def _score(name: str) -> float:
        acc = results[name][0]["accuracy"]
        mean = sum(acc.values()) / len(acc)
        return acc["claim_status"] * 10 + mean

    if len(results) > 1:
        best = max(results, key=_score)
        out += [f"**Final strategy chosen for output.csv: `{best}`** "
                f"(best composite score = 10*claim_status_accuracy + "
                f"mean_field_accuracy). Tie on claim_status is broken by overall "
                f"accuracy; the single-call baseline also costs ~half as much.",
                ""]

    out.append(_operational_section(results, model, len(df)))

    # Mismatch appendix for the best/only strategy.
    primary = (best if len(results) > 1 else names[0])
    out += ["## Remaining mismatches (primary strategy)", ""]
    for m in results[primary][0]["mismatches"]:
        diffs = "; ".join(f"{k}: exp={v[0]!r} got={v[1]!r}"
                          for k, v in m["diffs"].items())
        out.append(f"- {m['user_id']} ({m['image_paths']}): {diffs}")

    REPORT_PATH.write_text("\n".join(out) + "\n")
    utils.get_logger("eval").info("wrote %s", REPORT_PATH)
    print("\n".join(out[:60]))


if __name__ == "__main__":
    main()
