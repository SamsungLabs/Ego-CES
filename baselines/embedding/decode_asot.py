#!/usr/bin/env python3
"""Decode cached frame embeddings with ASOT into Ego-CES prediction JSONL.

Implements the paper's training-free ASOT decoder (``eps=0.02``, ``alpha=0.5``,
``radius=0.02``, ``seed=0``, ``k=auto``) without dataset-level pseudo-label
refinement, emitting standard Ego-CES predictions via
``egoces.schema.save_pred_jsonl``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from baselines.embedding.asot_solver import segment_asot
from baselines.embedding.cache import (
    infer_fps,
    l2_normalize,
    load_records,
    mrl_truncate,
    safe_id,
)
from egoces.schema import PredictionRecord, Segment, save_pred_jsonl, seconds_to_frames

DEFAULT_ASOT_EPS = 0.02
DEFAULT_ASOT_ALPHA = 0.5
DEFAULT_ASOT_RADIUS = 0.02
DEFAULT_SEED = 0


def auto_k(n_frames: int) -> int:
    """Default cluster count heuristic: ``max(2, min(15, n_frames // 8))``."""
    return max(2, min(15, n_frames // 8))


def segments_from_asot(
    embeddings: list[list[float]] | np.ndarray,
    timestamps: list[float] | np.ndarray,
    clip_len_sec: float,
    fps_input: float,
    k: int | None = None,
    eps: float = DEFAULT_ASOT_EPS,
    alpha: float = DEFAULT_ASOT_ALPHA,
    radius: float = DEFAULT_ASOT_RADIUS,
    seed: int = DEFAULT_SEED,
    mrl_dim: int | None = None,
) -> list[Segment]:
    """Decode frame embeddings into contiguous ``Segment`` objects via ASOT."""
    import torch
    from sklearn.cluster import KMeans

    ts = [float(t) for t in timestamps]
    n = len(embeddings)
    if n == 0 or not ts:
        return []
    if n == 1:
        st = round(ts[0], 2)
        en = round(float(clip_len_sec), 2)
        return [
            Segment(
                label="Segment 1",
                start_frame=seconds_to_frames(st, fps_input),
                end_frame=seconds_to_frames(en, fps_input),
                start_second=st,
                end_second=en,
            )
        ]

    if k is None:
        k = auto_k(n)
    k = max(2, min(int(k), n))

    feats = mrl_truncate(np.asarray(embeddings, dtype=np.float32), mrl_dim)
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(feats)
    centroids = l2_normalize(km.cluster_centers_).astype(np.float32)

    cost_np = 1.0 - feats @ centroids.T
    cost = torch.from_numpy(cost_np).unsqueeze(0).float()

    soft, _ = segment_asot(cost, eps=eps, alpha=alpha, radius=radius)
    labels_int = soft.argmax(dim=2).squeeze(0).tolist()

    segments: list[Segment] = []
    run_start = 0
    for i in range(1, n + 1):
        if i == n or labels_int[i] != labels_int[run_start]:
            start_t = round(ts[run_start], 2)
            end_t = round(ts[i] if i < n else float(clip_len_sec), 2)
            segments.append(
                Segment(
                    label=f"Segment {len(segments) + 1}",
                    start_frame=seconds_to_frames(start_t, fps_input),
                    end_frame=seconds_to_frames(end_t, fps_input),
                    start_second=start_t,
                    end_second=end_t,
                )
            )
            run_start = i
    return segments


def _parse_k(token: str | None) -> int | None:
    if token is None or str(token).lower() in ("auto", "none", "heuristic"):
        return None
    return int(token)


def decode_cached_asot(
    records: list[dict[str, Any]],
    embed_dir: Path,
    *,
    k: int | None = None,
    eps: float = DEFAULT_ASOT_EPS,
    alpha: float = DEFAULT_ASOT_ALPHA,
    radius: float = DEFAULT_ASOT_RADIUS,
    seed: int = DEFAULT_SEED,
    mrl_dim: int | None = None,
) -> tuple[list[PredictionRecord], int]:
    """Decode all cached ``.npz`` records under ``embed_dir`` with ASOT."""
    preds: list[PredictionRecord] = []
    missing = 0
    for rec in records:
        rec_id = str(rec.get("id") or f"{rec.get('video_path', '')}|{rec.get('query', '')}")
        npz = embed_dir / f"{safe_id(rec)}.npz"
        if not npz.exists():
            missing += 1
            continue
        with np.load(npz, allow_pickle=False) as d:
            emb = d["embeddings"].astype(np.float32)
            ts = d["timestamps"].astype(float).tolist()
        if len(ts) < 2:
            missing += 1
            continue
        clip_len = ts[-1] + (ts[-1] - ts[-2])
        fps_input = float(rec.get("fps") or infer_fps(ts))
        segs = segments_from_asot(
            emb,
            ts,
            clip_len_sec=clip_len,
            fps_input=fps_input,
            k=k,
            eps=eps,
            alpha=alpha,
            radius=radius,
            seed=seed,
            mrl_dim=mrl_dim,
        )
        preds.append(PredictionRecord(id=rec_id, segments=segs))
    return preds, missing


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", required=True, help="Input GT JSONL (selects records to decode).")
    p.add_argument("--embed-dir", required=True, help="Directory of per-record .npz embeddings.")
    p.add_argument("--out", required=True, help="Output Ego-CES prediction JSONL.")
    p.add_argument("--k", default="auto", help="Cluster count or 'auto' (default: auto).")
    p.add_argument("--eps", type=float, default=DEFAULT_ASOT_EPS, help=f"OT entropic reg (default: {DEFAULT_ASOT_EPS}).")
    p.add_argument("--alpha", type=float, default=DEFAULT_ASOT_ALPHA, help=f"FGW temporal weight (default: {DEFAULT_ASOT_ALPHA}).")
    p.add_argument("--radius", type=float, default=DEFAULT_ASOT_RADIUS, help=f"Temporal filter radius (default: {DEFAULT_ASOT_RADIUS}).")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"K-means random seed (default: {DEFAULT_SEED}).")
    p.add_argument("--mrl-dim", type=int, default=None, help="Optional Matryoshka prefix truncation dim.")
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip", type=int, default=0)
    args = p.parse_args(argv)

    records = load_records(args.gt, args.datasets, args.limit, args.skip)
    preds, missing = decode_cached_asot(
        records,
        Path(args.embed_dir),
        k=_parse_k(args.k),
        eps=args.eps,
        alpha=args.alpha,
        radius=args.radius,
        seed=args.seed,
        mrl_dim=args.mrl_dim,
    )
    if not preds:
        sys.exit(f"ERROR: no matching .npz found under {args.embed_dir}")
    save_pred_jsonl(preds, args.out)
    print(f"[decode_asot] decoded {len(preds)} records ({missing} missing) -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
