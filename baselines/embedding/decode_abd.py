#!/usr/bin/env python3
"""Decode cached frame embeddings with K-free ABD into Ego-CES prediction JSONL.

Implements the paper's ABD boundary detector (Du et al., CVPR 2022, boundary
stage only without the K-dependent clustering stage):
  1. Optional Matryoshka prefix truncation (``--mrl-dim``) and L2-normalization.
  2. Temporal moving-average smoothing (7 frames), windowed cosine change-point
     score ``1 - cos(mean(left), mean(right))`` (10 frames per side), and greedy
     non-maximum suppression (5 frames) above the per-record 95th-percentile score.

The paper uses these settings for every encoder (LCO-Omni-7B, Qwen3-VL-Embedding
2B and 8B).

Emits standard Ego-CES predictions via ``egoces.schema.save_pred_jsonl``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from baselines.embedding.cache import (
    infer_fps,
    l2_normalize,
    load_records,
    mrl_truncate,
    safe_id,
)
from egoces.schema import PredictionRecord, Segment, save_pred_jsonl, seconds_to_frames

DEFAULT_SMOOTH = 7
DEFAULT_WIN = 10
DEFAULT_NMS = 5
DEFAULT_THR_PCT = 95.0


def smooth_feats(v: np.ndarray, w: int) -> np.ndarray:
    """Centered moving-average smoothing over the time axis."""
    if w <= 1:
        return v
    pad = w // 2
    vp = np.pad(v, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(w, dtype=np.float64) / w
    return np.stack(
        [np.convolve(vp[:, d], ker, mode="valid")[: v.shape[0]] for d in range(v.shape[1])],
        axis=1,
    )


def abd_boundaries(
    feats: np.ndarray,
    smooth_w: int = DEFAULT_SMOOTH,
    win: int = DEFAULT_WIN,
    nms_w: int = DEFAULT_NMS,
    thr_pct: float = DEFAULT_THR_PCT,
) -> list[int]:
    """Return sorted internal boundary frame indices ``(0 < t < N)``."""
    v = np.asarray(feats, dtype=np.float64)
    if v.shape[0] < 2:
        return []
    v = l2_normalize(v)
    v = l2_normalize(smooth_feats(v, smooth_w))
    n = v.shape[0]
    score = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        left = v[max(0, t - win) : t].mean(axis=0)
        right = v[t : min(n, t + win)].mean(axis=0)
        left /= np.linalg.norm(left) + 1e-12
        right /= np.linalg.norm(right) + 1e-12
        score[t] = 1.0 - float(left @ right)

    thr = float(np.percentile(score[1:], thr_pct))
    picked: list[int] = []
    for t in np.argsort(score)[::-1]:
        idx = int(t)
        if not (0 < idx < n):
            continue
        if score[idx] < thr:
            break
        if all(abs(idx - p) >= nms_w for p in picked):
            picked.append(idx)
    return sorted(picked)


def segments_from_boundaries(
    bounds: list[int],
    timestamps: list[float] | np.ndarray,
    clip_len: float,
    fps_input: float = 1.0,
) -> list[Segment]:
    """Convert internal boundary indices into contiguous ``Segment`` objects."""
    ts = [float(t) for t in timestamps]
    n = len(ts)
    if n == 0:
        return []
    edges = [0] + [b for b in bounds if 0 < b < n] + [n]
    segs: list[Segment] = []
    for j in range(len(edges) - 1):
        a, b = edges[j], edges[j + 1]
        st = round(ts[a], 2)
        en = round(ts[b] if b < n else float(clip_len), 2)
        segs.append(
            Segment(
                label=f"Segment {j + 1}",
                start_frame=seconds_to_frames(st, fps_input),
                end_frame=seconds_to_frames(en, fps_input),
                start_second=st,
                end_second=en,
            )
        )
    return segs


def decode_cached_abd(
    records: list[dict[str, Any]],
    embed_dir: Path,
    *,
    smooth_w: int = DEFAULT_SMOOTH,
    win: int = DEFAULT_WIN,
    nms_w: int = DEFAULT_NMS,
    thr_pct: float = DEFAULT_THR_PCT,
    mrl_dim: int | None = None,
) -> tuple[list[PredictionRecord], int]:
    """Decode all cached ``.npz`` records under ``embed_dir`` with ABD."""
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
        feats = mrl_truncate(emb, mrl_dim) if mrl_dim is not None else emb
        bounds = abd_boundaries(feats, smooth_w=smooth_w, win=win, nms_w=nms_w, thr_pct=thr_pct)
        clip_len = ts[-1] + (ts[-1] - ts[-2])
        fps_input = float(rec.get("fps") or infer_fps(ts))
        segs = segments_from_boundaries(bounds, ts, clip_len, fps_input=fps_input)
        preds.append(PredictionRecord(id=rec_id, segments=segs))
    return preds, missing


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", required=True, help="Input GT JSONL (selects records to decode).")
    p.add_argument("--embed-dir", required=True, help="Directory of per-record .npz embeddings.")
    p.add_argument("--out", required=True, help="Output Ego-CES prediction JSONL.")
    p.add_argument("--smooth", type=int, default=DEFAULT_SMOOTH, help=f"Smoothing window frames (default: {DEFAULT_SMOOTH}).")
    p.add_argument("--win", type=int, default=DEFAULT_WIN, help=f"Half-window per side (default: {DEFAULT_WIN}).")
    p.add_argument("--nms", type=int, default=DEFAULT_NMS, help=f"NMS window frames (default: {DEFAULT_NMS}).")
    p.add_argument("--thr-pct", type=float, default=DEFAULT_THR_PCT, help=f"Percentile threshold (default: {DEFAULT_THR_PCT}).")
    p.add_argument("--mrl-dim", type=int, default=None, help="Optional Matryoshka prefix truncation dim.")
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip", type=int, default=0)
    args = p.parse_args(argv)

    smooth_w, win, nms_w, thr_pct, mrl_dim = args.smooth, args.win, args.nms, args.thr_pct, args.mrl_dim

    records = load_records(args.gt, args.datasets, args.limit, args.skip)
    preds, missing = decode_cached_abd(
        records,
        Path(args.embed_dir),
        smooth_w=smooth_w,
        win=win,
        nms_w=nms_w,
        thr_pct=thr_pct,
        mrl_dim=mrl_dim,
    )
    if not preds:
        sys.exit(f"ERROR: no matching .npz found under {args.embed_dir}")
    save_pred_jsonl(preds, args.out)
    print(
        f"[decode_abd] decoded {len(preds)} records ({missing} missing) "
        f"(smooth={smooth_w} win={win} nms={nms_w} thr_pct={thr_pct} mrl_dim={mrl_dim}) -> {args.out}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
