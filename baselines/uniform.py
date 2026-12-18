"""Oracle-count uniform baseline.

Places ``K*`` equally spaced interior boundaries over the annotated window
``[0, T]``, where ``K*`` is the record's ground-truth boundary count and ``T`` is
``annotated_extent(gt.segments)``. Emits standard Ego-CES prediction JSONL via
``egoces.schema.save_pred_jsonl``.

Usage:
    python -m baselines.uniform --gt data/gt.jsonl --out workdirs/pred_uniform.jsonl
"""
from __future__ import annotations

import argparse
from pathlib import Path

from egoces.schema import (
    PredictionRecord,
    annotated_extent,
    load_gt_jsonl,
    save_pred_jsonl,
)


def generate_uniform_oracle_count_predictions(
    gt_path: str | Path,
) -> list[PredictionRecord]:
    """Generate oracle-count uniform boundary predictions (clip-relative seconds).

    Places ``K*`` equally spaced interior boundaries over ``[0, annotated_extent]``,
    so ``|N_hat - N*| = 0`` by construction. Splitting the window into ``K* + 1``
    equal parts yields ``K*`` interior boundaries; clip endpoints are excluded.
    """
    gt_records = load_gt_jsonl(gt_path)
    preds: list[PredictionRecord] = []
    for rec_id, gt in gt_records.items():
        duration = annotated_extent(gt.segments) or 0.0
        n_bounds = gt.boundaries().n_items()
        step = duration / (n_bounds + 1)
        seconds = [(i + 1) * step for i in range(n_bounds)]
        preds.append(PredictionRecord(id=rec_id, boundary_seconds=seconds))
    return preds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the Uniform (oracle-count) baseline prediction JSONL.",
    )
    parser.add_argument("--gt", required=True, help="Path to GT JSONL.")
    parser.add_argument("--out", required=True, help="Path to write prediction JSONL.")
    args = parser.parse_args(argv)

    preds = generate_uniform_oracle_count_predictions(args.gt)
    save_pred_jsonl(preds, args.out)
    print(f"Wrote {len(preds)} prediction records -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
