"""Entry point: run the verification pipeline on a claims CSV -> output.csv.

Usage:
    python main.py                         # two-stage on dataset/claims.csv
    python main.py --strategy baseline     # single mega-prompt strategy
    python main.py --limit 5               # process only the first 5 rows
    python main.py --input <csv> --output <csv>
"""
from __future__ import annotations

import argparse
import time

import config
import models
import pipeline
import utils

log = utils.get_logger("main")


def run(input_csv, output_csv, strategy: str, limit: int | None) -> None:
    df = utils.load_csv(input_csv)
    if limit:
        df = df.head(limit)

    process = (pipeline.process_row_baseline if strategy == "baseline"
               else pipeline.process_row)

    rows = []
    t0 = time.time()
    for i, (_, r) in enumerate(df.iterrows(), 1):
        inp = {k: r[k] for k in config.INPUT_COLUMNS}
        rows.append(process(inp))
        log.info("[%d/%d] user=%s status=%s", i, len(df),
                 inp["user_id"], rows[-1]["claim_status"])

    utils.write_output(rows, output_csv)
    dt = time.time() - t0
    log.info("Wrote %d rows to %s in %.1fs", len(rows), output_csv, dt)
    log.info("Model usage: %s", models.USAGE)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-modal damage claim verifier")
    ap.add_argument("--input", default=str(config.CLAIMS_CSV))
    ap.add_argument("--output", default=str(config.OUTPUT_CSV))
    # Default is the strategy selected by evaluation (see evaluation_report.md).
    ap.add_argument("--strategy", choices=["two_stage", "baseline"],
                    default="baseline")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    active_model = (config.ANTHROPIC_MODEL if config.MODEL_PROVIDER == "anthropic"
                    else config.GEMINI_MODEL)
    log.info("Provider=%s model=%s strategy=%s",
             config.MODEL_PROVIDER, active_model, args.strategy)
    run(args.input, args.output, args.strategy, args.limit)


if __name__ == "__main__":
    main()
