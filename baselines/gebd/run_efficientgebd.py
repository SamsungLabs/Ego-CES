#!/usr/bin/env python3
"""Run EfficientGEBD inference and emit standard Ego-CES prediction JSONL.

EfficientGEBD is a criterion-agnostic Generic Event Boundary Detection model: it
detects visible changes without receiving the natural-language criterion. Since
all queries on the same video clip share the same boundaries, inference runs once
per unique ``(video_path, clip_start_second, clip_end_second)`` and is emitted
for every record mapping to that clip via ``egoces.schema.save_pred_jsonl``.

Supports optional ``--score-cache`` caching of per-window raw score curves so
threshold sweeps can run offline without a GPU (``--require-cached-scores``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from egoces.schema import PredictionRecord, Segment, save_pred_jsonl

DEFAULT_SAMPLE_RATE = 3         # sample every Nth frame (EfficientGEBD default)
DEFAULT_THRESHOLD = 0.5         # paper boundary score threshold
DEFAULT_MIN_SEG_SECONDS = 10.0  # paper minimum segment duration (seconds)
DEFAULT_CHUNK_FRAMES = 100      # sampled frames per window (SEQUENCE_LENGTH=100)
DEFAULT_CHUNK_OVERLAP = 10      # sampled-frame overlap between windows

CACHE_VERSION = 1
_CACHE_ARRAY_KEYS = (
    "times", "window_starts", "window_scores", "window_valid",
    "native_fps", "sample_rate", "chunk_frames", "chunk_overlap",
)


def _merge_short_segments(segs: list[dict[str, Any]], min_seconds: float) -> list[dict[str, Any]]:
    """Iteratively merge segments shorter than ``min_seconds`` into a neighbor."""
    if min_seconds <= 0 or len(segs) <= 1:
        return segs
    out = [dict(s) for s in segs]
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i, s in enumerate(out):
            if s["end_second"] - s["start_second"] >= min_seconds:
                continue
            if i == 0:
                tgt = out[1]
                tgt["start_second"] = s["start_second"]
                tgt["start_frame"] = s["start_frame"]
                out.pop(0)
            elif i == len(out) - 1:
                tgt = out[-2]
                tgt["end_second"] = s["end_second"]
                tgt["end_frame"] = s["end_frame"]
                out.pop()
            else:
                prev_len = out[i - 1]["end_second"] - out[i - 1]["start_second"]
                nxt_len = out[i + 1]["end_second"] - out[i + 1]["start_second"]
                if prev_len >= nxt_len:
                    out[i - 1]["end_second"] = s["end_second"]
                    out[i - 1]["end_frame"] = s["end_frame"]
                else:
                    out[i + 1]["start_second"] = s["start_second"]
                    out[i + 1]["start_frame"] = s["start_frame"]
                out.pop(i)
            changed = True
            break
    return out


def _boundaries_to_segments(
    boundary_seconds: list[float],
    clip_len: float,
    fps_input: float,
) -> list[dict[str, Any]]:
    """Convert interior boundary times to contiguous positional segment dicts."""
    pts = [0.0] + sorted(boundary_seconds) + [clip_len]
    segments: list[dict[str, Any]] = []
    for i, (s, e) in enumerate(zip(pts[:-1], pts[1:])):
        if e <= s:
            continue
        segments.append({
            "label": f"Segment {i + 1}",
            "start_second": round(s, 2),
            "end_second": round(e, 2),
            "start_frame": int(round(s * fps_input)),
            "end_frame": int(round(e * fps_input)),
        })
    return segments


def _dicts_to_schema_segments(segs: list[dict[str, Any]]) -> list[Segment]:
    return [
        Segment(
            label=str(s["label"]),
            start_frame=int(s["start_frame"]),
            end_frame=int(s["end_frame"]),
            start_second=float(s["start_second"]),
            end_second=float(s["end_second"]),
        )
        for s in segs
    ]


def _default_src_dir() -> Path:
    env = os.environ.get("EFFICIENTGEBD_SRC")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "src"


def _default_config_file() -> Path:
    return Path(__file__).resolve().parent / "configs" / "csn_r50_l4.yaml"


@contextmanager
def _efficientgebd_src_cwd(src_dir: Path) -> Iterator[Path]:
    """Import/run EfficientGEBD code with ``src_dir`` on ``sys.path`` and as cwd."""
    src_dir = src_dir.resolve()
    if not (src_dir / "train.py").exists():
        raise RuntimeError(
            f"EfficientGEBD source directory not found: {src_dir}\n"
            "Clone the EfficientGEBD repo and pass --efficientgebd-src / $EFFICIENTGEBD_SRC."
        )
    prev_cwd = os.getcwd()
    inserted = False
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
        inserted = True
    os.chdir(src_dir)
    try:
        yield src_dir
    finally:
        os.chdir(prev_cwd)
        if inserted:
            sys.path.remove(str(src_dir))


def _extract_state_dict(checkpoint_obj: object) -> dict[str, Any]:
    """Extract a ``state_dict`` from an EfficientGEBD checkpoint object."""
    if not isinstance(checkpoint_obj, dict):
        raise RuntimeError("Checkpoint must be a dict saved by EfficientGEBD train.py")

    if "model" in checkpoint_obj:
        state = checkpoint_obj["model"]
    elif "state_dict" in checkpoint_obj:
        state = checkpoint_obj["state_dict"]
    else:
        state = checkpoint_obj

    if not isinstance(state, dict):
        raise RuntimeError("Checkpoint does not contain a model state_dict")

    if any(key.startswith("module.") for key in state):
        state = {key.replace("module.", "", 1): val for key, val in state.items()}
    return state


def _load_model(checkpoint: str, device: str, config_file: str, src_dir: Path):
    """Build EfficientGEBD via ``modeling.build_model`` and load checkpoint."""
    import torch

    config_path = Path(config_file).resolve()
    if not config_path.exists():
        raise RuntimeError(f"Config file not found: {config_path}")

    with _efficientgebd_src_cwd(src_dir):
        from modeling import build_model
        from modeling.config import _C as default_cfg

        cfg = default_cfg.clone()
        cfg.merge_from_file(str(config_path))
        cfg.freeze()

        model = build_model(cfg)
        checkpoint_obj = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(_extract_state_dict(checkpoint_obj))
        model = model.to(device)
        model.eval()
        return model, cfg


def _sample_clip_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    sample_rate: int,
):
    """Decode ``[start_sec, end_sec]``, subsample every Nth frame.

    Returns ``(images, times, native_fps)`` where ``times`` holds clip-relative
    seconds (0.0 = clip start).
    """
    import cv2
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(start_sec * native_fps)
    end_frame = int(end_sec * native_fps) if end_sec > 0 else total_frames
    end_frame = min(end_frame, total_frames)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    images = []
    times: list[float] = []
    subclip_frame = 0
    count = start_frame

    while count < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        if subclip_frame % sample_rate == 0:
            frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(transform(frame))
            times.append(subclip_frame / native_fps)
        subclip_frame += 1
        count += 1

    cap.release()
    return images, times, native_fps


def _scores_to_boundary_times(scores, times, threshold: float) -> list[float]:
    """Threshold per-frame scores -> boundary groups -> group-center clip times."""
    import numpy as np

    bdy_frame_groups: list[list[int]] = []
    internals: list[int] = []
    n = min(len(scores), len(times))
    for i in range(n):
        if scores[i] >= threshold:
            internals.append(i)
        elif internals:
            bdy_frame_groups.append(internals)
            internals = []
    if internals:
        bdy_frame_groups.append(internals)

    boundary_times: list[float] = []
    for group in bdy_frame_groups:
        center_idx = int(np.mean(group))
        boundary_times.append(round(float(times[center_idx]), 3))
    return boundary_times


def _dedupe_boundaries(boundary_times: list[float], tol: float) -> list[float]:
    """Collapse boundaries within ``tol`` seconds into their mean."""
    if not boundary_times:
        return []
    ordered = sorted(boundary_times)
    merged: list[float] = []
    cluster = [ordered[0]]
    for t in ordered[1:]:
        if t - cluster[-1] <= tol:
            cluster.append(t)
        else:
            merged.append(round(sum(cluster) / len(cluster), 3))
            cluster = [t]
    merged.append(round(sum(cluster) / len(cluster), 3))
    return merged


def _compute_window_scores(
    model,
    video_path: str,
    start_sec: float,
    end_sec: float,
    sample_rate: int,
    device: str,
    chunk_frames: int,
    chunk_overlap: int,
) -> dict[str, Any] | None:
    """Run windowed model inference and return raw per-window score curves."""
    import numpy as np
    import torch

    images, times, native_fps = _sample_clip_frames(
        video_path, start_sec, end_sec, sample_rate
    )
    if not images:
        return None

    stride = max(1, chunk_frames - chunk_overlap)
    n = len(images)

    if n <= chunk_frames:
        starts = [0]
    else:
        starts = list(range(0, n - chunk_frames + 1, stride))
        if starts[-1] != n - chunk_frames:
            starts.append(n - chunk_frames)

    window_scores: list[Any] = []
    window_valid: list[int] = []

    for s in starts:
        win_imgs = images[s:s + chunk_frames]
        valid = len(win_imgs)
        if valid < chunk_frames:
            win_imgs = win_imgs + [win_imgs[-1]] * (chunk_frames - valid)
        imgs = torch.stack(win_imgs, dim=0).to(device)
        samples = {"imgs": imgs.unsqueeze(0)}
        with torch.no_grad():
            outputs = model(samples)
            scores = outputs[0, -1].cpu().numpy()
        window_scores.append(np.asarray(scores, dtype=np.float32))
        window_valid.append(valid)

    return {
        "times": np.asarray(times, dtype=np.float32),
        "window_starts": np.asarray(starts, dtype=np.int32),
        "window_scores": np.stack(window_scores).astype(np.float32),
        "window_valid": np.asarray(window_valid, dtype=np.int32),
        "native_fps": np.float32(native_fps),
        "sample_rate": np.int32(sample_rate),
        "chunk_frames": np.int32(chunk_frames),
        "chunk_overlap": np.int32(chunk_overlap),
    }


def _empty_cache(sample_rate: int, chunk_frames: int, chunk_overlap: int) -> dict[str, Any]:
    """Return a valid zero-frame score cache."""
    import numpy as np

    return {
        "times": np.zeros(0, dtype=np.float32),
        "window_starts": np.zeros(0, dtype=np.int32),
        "window_scores": np.zeros((0, chunk_frames), dtype=np.float32),
        "window_valid": np.zeros(0, dtype=np.int32),
        "native_fps": np.float32(30.0),
        "sample_rate": np.int32(sample_rate),
        "chunk_frames": np.int32(chunk_frames),
        "chunk_overlap": np.int32(chunk_overlap),
    }


def frame_scores(cache: dict[str, Any]):
    """Collapse overlapping window score curves via per-frame maximum."""
    import numpy as np

    n = len(cache["times"])
    out = np.zeros(n, dtype=np.float32)
    for s, sc, valid in zip(
        cache["window_starts"], cache["window_scores"], cache["window_valid"]
    ):
        s_i, valid_i = int(s), int(valid)
        out[s_i:s_i + valid_i] = np.maximum(out[s_i:s_i + valid_i], sc[:valid_i])
    return out


def boundaries_from_cache(cache: dict[str, Any], threshold: float) -> list[float]:
    """Map cached per-window scores back to deduped clip-relative boundary times."""
    times = cache["times"]
    all_boundaries: list[float] = []

    for s, sc, valid in zip(
        cache["window_starts"], cache["window_scores"], cache["window_valid"]
    ):
        s_i, valid_i = int(s), int(valid)
        all_boundaries.extend(
            _scores_to_boundary_times(sc[:valid_i], times[s_i:s_i + valid_i], threshold)
        )

    dedupe_tol = (
        max(int(cache["chunk_overlap"]), 1)
        * int(cache["sample_rate"])
        / float(cache["native_fps"])
    )
    return _dedupe_boundaries(all_boundaries, dedupe_tol)


def _cache_path(cache_dir: Path, clip_key: tuple, params: dict[str, Any]) -> Path:
    """Compute cache ``.npz`` path for ``(clip_key, params)`` (threshold excluded)."""
    vpath = str(clip_key[0])
    stem = re.sub(r"[^A-Za-z0-9]+", "_", vpath).strip("_")[-60:] or "clip"
    payload = repr((CACHE_VERSION, clip_key, sorted(params.items())))
    digest = hashlib.sha1(payload.encode()).hexdigest()[:12]
    return cache_dir / f"{stem}__{digest}.npz"


def _load_cached_scores(path: Path) -> dict[str, Any] | None:
    import numpy as np

    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if int(z["cache_version"]) != CACHE_VERSION:
                return None
            return {k: z[k] for k in _CACHE_ARRAY_KEYS}
    except Exception as exc:
        print(f"  WARN: ignoring unreadable score cache {path.name}: {exc}", file=sys.stderr)
        return None


def _save_cached_scores(path: Path, cache: dict[str, Any], meta: dict[str, Any]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(cache)
    payload["cache_version"] = np.int32(CACHE_VERSION)
    for k, v in meta.items():
        payload[f"meta_{k}"] = np.asarray(str(v))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **payload)
    os.replace(tmp, path)


def _record_id(rec: dict[str, Any]) -> str:
    return str(rec.get("id") or f"{rec.get('video_path', '')}|{rec.get('query', '')}")


def _clip_key(rec: dict[str, Any]) -> tuple[str, float, Any]:
    return (
        rec["video_path"],
        float(rec.get("clip_start_second") or 0.0),
        rec.get("clip_end_second"),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Input JSONL (GT / VideoQueryRecord schema).")
    p.add_argument("--output", required=True, help="Output Ego-CES prediction JSONL.")
    p.add_argument("--video-root", required=True, help="Root directory for relative video_path entries.")
    p.add_argument("--checkpoint", required=True, help="Path to EfficientGEBD model_best.pth checkpoint.")
    p.add_argument(
        "--score-cache",
        default=None,
        help="Directory of cached per-clip boundary score curves (.npz). "
             "Threshold is excluded from the key so sweeps run off-GPU.",
    )
    p.add_argument("--refresh-score-cache", action="store_true", help="Recompute and overwrite cached scores.")
    p.add_argument("--require-cached-scores", action="store_true", help="Fail if a clip is missing from --score-cache.")
    p.add_argument(
        "--efficientgebd-src",
        default=str(_default_src_dir()),
        help="Path to cloned EfficientGEBD repo (default: baselines/gebd/src or $EFFICIENTGEBD_SRC).",
    )
    p.add_argument(
        "--config-file",
        default=str(_default_config_file()),
        help=f"YAML config matching checkpoint architecture (default: {_default_config_file()}).",
    )
    p.add_argument("--device", default="cuda", help="Torch device: cuda or cpu (default: cuda).")
    p.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help=f"Sample every Nth frame from video (default: {DEFAULT_SAMPLE_RATE}).",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Boundary score threshold (default: {DEFAULT_THRESHOLD}).",
    )
    p.add_argument(
        "--min-segment-seconds",
        type=float,
        default=DEFAULT_MIN_SEG_SECONDS,
        help=f"Merge segments shorter than this (default: {DEFAULT_MIN_SEG_SECONDS}).",
    )
    p.add_argument(
        "--chunk-frames",
        type=int,
        default=DEFAULT_CHUNK_FRAMES,
        help=f"Sampled frames per inference window (default: {DEFAULT_CHUNK_FRAMES}).",
    )
    p.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Sampled-frame overlap between windows (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    p.add_argument("--limit", type=int, default=None, help="Process at most N records (after --skip).")
    p.add_argument("--skip", type=int, default=0, help="Skip the first N records.")
    args = p.parse_args(argv)

    video_root = Path(args.video_root).resolve()
    if not video_root.exists():
        print(f"ERROR: --video-root does not exist: {video_root}", file=sys.stderr)
        return 1

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists() and not args.require_cached_scores:
        print(f"ERROR: --checkpoint not found: {checkpoint}", file=sys.stderr)
        return 1

    cache_dir = Path(args.score_cache).resolve() if args.score_cache else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    if args.require_cached_scores and cache_dir is None:
        print("ERROR: --require-cached-scores requires --score-cache", file=sys.stderr)
        return 1

    records: list[dict[str, Any]] = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if args.skip:
        records = records[args.skip:]
    if args.limit is not None:
        records = records[:args.limit]

    cache_params = {
        "sample_rate": args.sample_rate,
        "chunk_frames": args.chunk_frames,
        "chunk_overlap": args.chunk_overlap,
        "checkpoint": checkpoint.name,
        "config_file": Path(args.config_file).name,
    }

    model_holder: list[Any] = []

    def _get_model():
        if not model_holder:
            model, _cfg = _load_model(
                str(checkpoint), args.device, args.config_file, Path(args.efficientgebd_src)
            )
            model_holder.append(model)
        return model_holder[0]

    clip_segments: dict[tuple[str, float, Any], list[Segment]] = {}
    unique_clips: list[tuple[str, float, Any]] = []
    seen: set[tuple[str, float, Any]] = set()
    for rec in records:
        key = _clip_key(rec)
        if key not in seen:
            seen.add(key)
            unique_clips.append(key)

    errors: dict[tuple[str, float, Any], str] = {}
    for clip_key in unique_clips:
        vpath, start_sec, end_sec_raw = clip_key
        video_path = (video_root / vpath).resolve()

        matching = [r for r in records if _clip_key(r) == clip_key]
        ref_rec = matching[0]
        fps_input = float(ref_rec.get("fps") or 30.0)
        num_frames = int(ref_rec.get("num_frames") or 0)
        duration = num_frames / fps_input if fps_input > 0 and num_frames > 0 else 0.0
        end_sec = float(end_sec_raw) if end_sec_raw is not None else start_sec + duration
        clip_len = end_sec - start_sec

        t0 = time.monotonic()
        try:
            cache = None
            cpath = None
            if cache_dir is not None:
                cpath = _cache_path(cache_dir, clip_key, cache_params)
                if not args.refresh_score_cache:
                    cache = _load_cached_scores(cpath)

            if cache is not None:
                source = "cached"
            elif args.require_cached_scores:
                assert cpath is not None
                raise RuntimeError(f"no cached scores for clip (--require-cached-scores): {cpath.name}")
            else:
                source = "scored"
                cache = _compute_window_scores(
                    model=_get_model(),
                    video_path=str(video_path),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    sample_rate=args.sample_rate,
                    device=args.device,
                    chunk_frames=args.chunk_frames,
                    chunk_overlap=args.chunk_overlap,
                )
                if cache is None:
                    cache = _empty_cache(args.sample_rate, args.chunk_frames, args.chunk_overlap)
                if cpath is not None:
                    _save_cached_scores(cpath, cache, {
                        "video_path": vpath,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        **cache_params,
                    })

            boundary_times = boundaries_from_cache(cache, args.threshold)
            seg_dicts = _boundaries_to_segments(boundary_times, clip_len, fps_input)
            seg_dicts = _merge_short_segments(seg_dicts, args.min_segment_seconds)
            clip_segments[clip_key] = _dicts_to_schema_segments(seg_dicts)
            elapsed = time.monotonic() - t0
            print(
                f"  clip {vpath} [{start_sec:.1f}s-{end_sec:.1f}s] ({source}) -> "
                f"{len(boundary_times)} boundaries, {len(seg_dicts)} segs ({elapsed:.1f}s)",
                file=sys.stderr,
            )
        except Exception as exc:
            errors[clip_key] = str(exc)
            print(f"  FAILED clip {vpath}: {exc}", file=sys.stderr)

    preds: list[PredictionRecord] = []
    n_fail = 0
    for rec in records:
        key = _clip_key(rec)
        if key in errors or key not in clip_segments:
            n_fail += 1
            continue
        preds.append(PredictionRecord(id=_record_id(rec), segments=clip_segments[key]))

    save_pred_jsonl(preds, args.output)
    print(f"Done. ok={len(preds)} fail={n_fail} -> {args.output}", file=sys.stderr)
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
