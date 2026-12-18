#!/usr/bin/env python3
"""Verify prepared Ego-CES videos against dataset manifests, annotations, and perceptual hashes.

Checks that all 106 unique continuous videos across HD-EPIC (33), EgoLife (32),
and Nymeria (41) exist under ``--video-root`` and verifies:

1. Manifest consistency against ``data/egoces_v1.jsonl``.
2. ``ffprobe`` stream properties (frame rate, duration, positive frame count).
3. **Cross-platform perceptual timing alignment (64-bit dHash)**: extracts
   frames at reference timestamps in ``verification_hashes`` via ``ffmpeg`` and
   checks Hamming distance against reference fingerprints computed from the
   original annotated MP4s. Unlike SHA-256, perceptual dHash is invariant to
   ffmpeg/libx264 version differences while immediately catching any >=1s
   timing shift or mismatched clip (with automatic lag diagnosis on failure).

Examples
--------
Verify manifest internal consistency without local video files::

    python data/prepare/verify_videos.py --manifest-check-only

Verify all prepared videos (metadata + 8-point perceptual dHash)::

    python data/prepare/verify_videos.py --video-root ./videos

Fast 3-point perceptual verification on a single video::

    python data/prepare/verify_videos.py --video-root ./videos --datasets egolife --video-id A1_JAKE_DAY2_003 --fast
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"
DEFAULT_JSONL = Path(__file__).resolve().parents[1] / "egoces_v1.jsonl"
DATASET_FILES = {
    "hd_epic": "hd_epic.json",
    "egolife": "egolife.json",
    "nymeria": "nymeria.json",
}
LAG_PROBE_OFFSETS = (-5.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 5.0)


def load_manifests(manifest_dir: Path, datasets: list[str]) -> dict[str, dict[str, Any]]:
    """Load selected dataset manifests from ``manifest_dir``."""
    out: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        path = manifest_dir / DATASET_FILES[ds]
        with path.open("r", encoding="utf-8") as fh:
            out[ds] = json.load(fh)
    return out


def ffprobe_video(path: Path) -> tuple[float, int, float]:
    """Return ``(fps, nb_frames, duration_seconds)`` via ``ffprobe``."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe executable not found on PATH.")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    payload = json.loads(res.stdout)
    stream = payload["streams"][0]
    rate_str = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1"
    num_s, den_s = rate_str.split("/")
    fps = float(num_s) / float(den_s) if float(den_s) != 0.0 else 0.0
    duration = float(stream.get("duration") or payload["format"]["duration"])
    nb_frames_raw = stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else round(duration * fps)
    return fps, nb_frames, duration


def compute_frame_dhash(video_path: Path, timestamp: float) -> str:
    """Compute a 64-bit difference hash (16-char hex) at ``timestamp`` seconds using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found on PATH.")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(timestamp)):.3f}",
        "-i",
        str(video_path),
        "-vframes",
        "1",
        "-vf",
        "scale=9:8:flags=area,format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    if len(raw) != 72:
        raise RuntimeError(f"Expected 72 gray bytes from {video_path} at t={timestamp:.3f}s, got {len(raw)}.")
    bits = 0
    for r in range(8):
        base = r * 9
        for c in range(8):
            bits = (bits << 1) | (1 if raw[base + c] > raw[base + c + 1] else 0)
    return f"{bits:016x}"


def hamming_distance(hex_a: str, hex_b: str) -> int:
    """Return Hamming distance between two 64-bit hex dHashes."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def select_hash_points(verification_hashes: list[dict[str, Any]], fast: bool = False) -> list[dict[str, Any]]:
    """Return all hash entries or a 3-point (start, middle, end) subset when ``fast`` is True."""
    if not fast or len(verification_hashes) <= 3:
        return verification_hashes
    return [verification_hashes[0], verification_hashes[len(verification_hashes) // 2], verification_hashes[-1]]


def diagnose_timing_shift(
    video_path: Path,
    ref_t: float,
    ref_hash: str,
    max_diag_hamming: int = 8,
) -> tuple[float, int] | None:
    """Probe nearby timestamps around ``ref_t`` to detect an approximate timing shift."""
    best: tuple[float, int] | None = None
    for delta in LAG_PROBE_OFFSETS:
        probe_t = ref_t + delta
        if probe_t < 0.0:
            continue
        try:
            h = compute_frame_dhash(video_path, probe_t)
        except Exception:
            continue
        dist = hamming_distance(h, ref_hash)
        if dist <= max_diag_hamming and (best is None or dist < best[1]):
            best = (delta, dist)
    return best


def check_manifest_against_jsonl(manifests: dict[str, dict[str, Any]], jsonl_path: Path) -> list[str]:
    """Verify manifest video entries cover every record in ``jsonl_path``."""
    errors: list[str] = []
    manifest_videos: dict[tuple[str, str], dict[str, Any]] = {}
    for ds, manifest in manifests.items():
        if manifest.get("dataset") != ds:
            errors.append(f"Manifest dataset mismatch: expected {ds}, got {manifest.get('dataset')}")
        for entry in manifest["videos"]:
            manifest_videos[(ds, entry["video_path"])] = entry

    jsonl_counts: dict[tuple[str, str], int] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["dataset"], rec["video_path"])
            if key[0] not in manifests:
                continue
            jsonl_counts[key] = jsonl_counts.get(key, 0) + 1
            if key not in manifest_videos:
                errors.append(f"Line {line_no}: video {key} missing from manifest.")

    for key, entry in manifest_videos.items():
        count = jsonl_counts.get(key, 0)
        if count != entry["num_records"]:
            errors.append(
                f"Record count mismatch for {key}: manifest={entry['num_records']}, jsonl={count}"
            )
    return errors


def verify_single_video(
    ds: str,
    entry: dict[str, Any],
    video_root: Path,
    existence_only: bool = False,
    metadata_only: bool = False,
    fast_hashes: bool = False,
    fps_tol: float = 0.5,
    duration_tol: float = 2.0,
    max_mean_hamming: float = 6.0,
    max_frame_hamming: int = 12,
) -> tuple[str, list[str], dict[str, Any]]:
    """Verify one prepared video file; return ``(video_id, errors, metrics)``."""
    vid = entry["video_id"]
    vp = video_root / entry["video_path"]
    errors: list[str] = []
    stats: dict[str, Any] = {"dataset": ds, "video_id": vid}

    if not vp.exists():
        return vid, [f"[{ds}] Missing video: {vp}"], stats
    if vp.stat().st_size == 0:
        return vid, [f"[{ds}] Empty video file: {vp}"], stats
    if existence_only:
        return vid, errors, stats

    try:
        actual_fps, actual_frames, actual_dur = ffprobe_video(vp)
    except Exception as exc:
        return vid, [f"[{ds}] ffprobe failed for {vp}: {exc}"], stats

    exp_fps = float(entry["fps"])
    exp_dur = float(entry["duration_seconds"])
    stats.update({"fps": actual_fps, "duration": actual_dur, "frames": actual_frames})

    if abs(actual_fps - exp_fps) > fps_tol:
        errors.append(
            f"[{ds}] {vid} fps mismatch: expected {exp_fps}, got {actual_fps:.3f}"
        )
    if abs(actual_dur - exp_dur) > duration_tol:
        errors.append(
            f"[{ds}] {vid} duration mismatch: expected {exp_dur:.2f}s, got {actual_dur:.2f}s"
        )
    if actual_frames <= 0:
        errors.append(f"[{ds}] {vid} reported non-positive frames ({actual_frames})")

    if metadata_only:
        return vid, errors, stats

    ref_hashes = select_hash_points(entry.get("verification_hashes", []), fast=fast_hashes)
    if not ref_hashes:
        errors.append(f"[{ds}] {vid} is missing reference 'verification_hashes' in manifest.")
        return vid, errors, stats

    dists: list[tuple[float, int]] = []
    for item in ref_hashes:
        t = float(item["t"])
        ref_h = str(item["dhash"])
        try:
            actual_h = compute_frame_dhash(vp, t)
        except Exception as exc:
            errors.append(f"[{ds}] {vid} failed dHash extraction at t={t}s: {exc}")
            continue
        dists.append((t, hamming_distance(actual_h, ref_h)))

    if dists:
        mean_d = sum(d for _, d in dists) / len(dists)
        max_t, max_d = max(dists, key=lambda x: x[1])
        stats["mean_hamming"] = round(mean_d, 2)
        stats["max_hamming"] = max_d
        if mean_d > max_mean_hamming or max_d > max_frame_hamming:
            mid_idx = len(ref_hashes) // 2
            mid_ref = ref_hashes[mid_idx]
            diag = diagnose_timing_shift(vp, float(mid_ref["t"]), str(mid_ref["dhash"]))
            hint = (
                f"; possible timing shift of {diag[0]:+.1f}s detected (lag Hamming={diag[1]}/64)"
                if diag is not None
                else "; frame content does not match reference timeline"
            )
            errors.append(
                f"[{ds}] {vid} perceptual alignment failed: "
                f"mean_hamming={mean_d:.2f} (limit {max_mean_hamming}), "
                f"max_hamming={max_d} at t={max_t}s (limit {max_frame_hamming}){hint}"
            )

    return vid, errors, stats


def verify_video_files(
    manifests: dict[str, dict[str, Any]],
    video_root: Path,
    existence_only: bool = False,
    metadata_only: bool = False,
    fast_hashes: bool = False,
    fps_tol: float = 0.5,
    duration_tol: float = 2.0,
    max_mean_hamming: float = 6.0,
    max_frame_hamming: int = 12,
    video_ids: set[str] | None = None,
    workers: int = 4,
) -> tuple[int, list[str], list[dict[str, Any]]]:
    """Verify prepared video files under ``video_root`` against manifest specs."""
    tasks: list[tuple[str, dict[str, Any]]] = []
    for ds, manifest in manifests.items():
        for entry in manifest["videos"]:
            if video_ids is not None and entry["video_id"] not in video_ids:
                continue
            tasks.append((ds, entry))

    errors: list[str] = []
    all_stats: list[dict[str, Any]] = []
    if max(1, workers) == 1 or len(tasks) <= 1:
        for ds, entry in tasks:
            _, errs, st = verify_single_video(
                ds,
                entry,
                video_root,
                existence_only=existence_only,
                metadata_only=metadata_only,
                fast_hashes=fast_hashes,
                fps_tol=fps_tol,
                duration_tol=duration_tol,
                max_mean_hamming=max_mean_hamming,
                max_frame_hamming=max_frame_hamming,
            )
            errors.extend(errs)
            all_stats.append(st)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    verify_single_video,
                    ds,
                    entry,
                    video_root,
                    existence_only,
                    metadata_only,
                    fast_hashes,
                    fps_tol,
                    duration_tol,
                    max_mean_hamming,
                    max_frame_hamming,
                )
                for ds, entry in tasks
            ]
            for fut in as_completed(futs):
                _, errs, st = fut.result()
                errors.extend(errs)
                all_stats.append(st)

    return len(tasks), errors, all_stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Verify prepared Ego-CES videos against manifests, annotations, and perceptual hashes."
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=DEFAULT_MANIFEST_DIR,
        help="Directory containing hd_epic.json, egolife.json, nymeria.json (default: %(default)s).",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL,
        help="Path to egoces_v1.jsonl for cross-checking (default: %(default)s).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASET_FILES.keys()),
        default=list(DATASET_FILES.keys()),
        help="Datasets to verify (default: all).",
    )
    parser.add_argument(
        "--video-id",
        nargs="+",
        default=None,
        help="Optional video_id(s) to verify instead of all manifest videos.",
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=None,
        help="Root directory containing prepared video files.",
    )
    parser.add_argument(
        "--existence-only",
        action="store_true",
        help="Only verify files exist and are non-empty (skip ffprobe and dHash checks).",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Verify existence and ffprobe fps/duration without running perceptual dHash checks.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Check 3 perceptual anchor frames (start, middle, end) per video instead of all 8.",
    )
    parser.add_argument(
        "--manifest-check-only",
        action="store_true",
        help="Only verify manifest <-> egoces_v1.jsonl consistency without checking video files.",
    )
    parser.add_argument(
        "--fps-tol",
        type=float,
        default=0.5,
        help="Allowed fps difference when running ffprobe (default: %(default)s).",
    )
    parser.add_argument(
        "--duration-tol",
        type=float,
        default=2.0,
        help="Allowed duration mismatch in seconds (default: %(default)s).",
    )
    parser.add_argument(
        "--max-mean-hamming",
        type=float,
        default=6.0,
        help="Maximum allowed mean 64-bit dHash Hamming distance per video (default: %(default)s).",
    )
    parser.add_argument(
        "--max-frame-hamming",
        type=int,
        default=12,
        help="Maximum allowed single-frame 64-bit dHash Hamming distance (default: %(default)s).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker threads for video probing and hashing (default: %(default)s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    manifests = load_manifests(args.manifest_dir, args.datasets)
    errors = check_manifest_against_jsonl(manifests, args.jsonl)

    selected_ids = set(args.video_id) if args.video_id else None
    if selected_ids is not None:
        known = {v["video_id"] for m in manifests.values() for v in m["videos"]}
        unknown = sorted(selected_ids - known)
        if unknown:
            print(f"[FAIL] Unknown video_id(s): {unknown}", file=sys.stderr)
            return 2

    checked = 0
    if not args.manifest_check_only:
        if args.video_root is None:
            print("Error: --video-root is required unless --manifest-check-only is set.", file=sys.stderr)
            return 2
        checked, vid_errors, stats = verify_video_files(
            manifests,
            args.video_root,
            existence_only=args.existence_only,
            metadata_only=args.metadata_only,
            fast_hashes=args.fast,
            fps_tol=args.fps_tol,
            duration_tol=args.duration_tol,
            max_mean_hamming=args.max_mean_hamming,
            max_frame_hamming=args.max_frame_hamming,
            video_ids=selected_ids,
            workers=args.workers,
        )
        errors.extend(vid_errors)
        hashed = [s for s in stats if "mean_hamming" in s]
        if hashed:
            overall_mean = sum(s["mean_hamming"] for s in hashed) / len(hashed)
            worst = max(hashed, key=lambda s: s["max_hamming"])
            print(
                f"Perceptual dHash summary: hashed_videos={len(hashed)}, "
                f"overall_mean_hamming={overall_mean:.2f}/64, "
                f"worst_max={worst['max_hamming']}/64 ({worst['video_id']})"
            )

    for err in errors:
        print(f"[FAIL] {err}", file=sys.stderr)

    total_manifest_videos = sum(len(m["videos"]) for m in manifests.values())
    print(
        f"Verification complete: manifest_videos={total_manifest_videos}, "
        f"checked_files={checked}, errors={len(errors)}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
