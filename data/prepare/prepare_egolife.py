#!/usr/bin/env python3
"""Reconstruct exact continuous EgoLife videos from official 30-second HF clips.

Reads ``data/manifests/egolife.json`` (32 continuous EgoLife videos; Day 1 is
excluded). Every video entry in the manifest embeds its exact ordered list of
Hugging Face clip paths (``reconstruction.clips``). No greedy or approximate
clip matching is performed; the script fails loudly if required metadata or any
source clip is missing.

1. **V1 evaluated-window extractions** (``format == "v1_hour_bucket"``):
   Downloads the exact ordered ``clips`` overlapping
   ``[eval_start_second_in_hour, eval_end_second_in_hour]``, concatenates them,
   and trims with ``first_clip_start_offset_seconds`` and exact evaluated
   duration, with no black lead-in or tail. A clip that is shorter than the
   gap to the next clip's start is followed by a black/silent placeholder of
   the missing length, as in the original hour videos, so footage stays at its
   recorded wall-clock time (A5_KATRINA_DAY3: 0.48 s, A2_ALICE_DAY6: 0.08 s).
2. **V2 continuous session chunks** (``format == "v2_session_chunk"``):
   Downloads the exact ordered ``clips`` and applies the embedded
   ``reconstruction.ffmpeg`` parameters (``scale=720:-2``, ``libx264``,
   ``veryfast``, ``crf 23``, ``aac 128k``) with no forced duration trim.

Examples
--------
Dry-run::

    python data/prepare/prepare_egolife.py --out-dir ./videos --cache-dir ./cache/egolife_clips --dry-run

Build a single video::

    python data/prepare/prepare_egolife.py --out-dir ./videos --cache-dir ./cache/egolife_clips --video-id A1_JAKE_DAY2_003
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "egolife.json"
DEFAULT_HF_REPO = "lmms-lab/EgoLife"


def load_manifest(path: Path) -> dict[str, Any]:
    """Load the EgoLife manifest JSON."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def require_tool(name: str) -> str:
    """Return path to ``name`` on PATH or fail loudly."""
    tool = shutil.which(name)
    if tool is None:
        raise RuntimeError(f"Required executable '{name}' not found on PATH.")
    return tool


def download_hf_clips(
    repo_id: str,
    rel_paths: list[str],
    cache_dir: Path,
    workers: int = 4,
) -> list[Path]:
    """Download ordered HF dataset clips into ``cache_dir`` and verify each file."""
    if not rel_paths:
        raise ValueError("Clip list is empty; cannot download zero clips.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_paths: list[Path | None] = [None] * len(rel_paths)
    missing_indices: list[int] = []

    for idx, rel in enumerate(rel_paths):
        cached = cache_dir / rel
        if cached.is_file() and cached.stat().st_size > 0:
            local_paths[idx] = cached
        else:
            missing_indices.append(idx)

    if missing_indices:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to fetch clips from lmms-lab/EgoLife "
                "(pip install huggingface_hub)."
            ) from exc

        def _fetch(idx: int) -> tuple[int, Path]:
            rel = rel_paths[idx]
            path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=rel,
                    local_dir=str(cache_dir),
                )
            )
            return idx, path

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(_fetch, i): i for i in missing_indices}
            for fut in as_completed(futures):
                idx, path = fut.result()
                local_paths[idx] = path

    resolved: list[Path] = []
    for idx, path in enumerate(local_paths):
        if path is None or not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Downloaded clip #{idx} ({rel_paths[idx]}) is missing or empty under {cache_dir}."
            )
        resolved.append(path)
    return resolved


def _concat_clips(
    clip_paths: list[Path],
    out_path: Path,
    ffmpeg_params: dict[str, Any],
    start_offset: float = 0.0,
    max_duration: float | None = None,
) -> None:
    """Concatenate ordered clips into ``out_path`` using exact ffmpeg settings."""
    ffmpeg = require_tool("ffmpeg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".part.mp4")

    with tempfile.TemporaryDirectory(prefix="egolife_concat_") as tmpdir:
        list_file = Path(tmpdir) / "concat.txt"
        lines = [f"file '{p.resolve().as_posix()}'" for p in clip_paths]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
        ]
        if start_offset > 0.01:
            cmd.extend(["-ss", f"{start_offset:.3f}"])
        if max_duration is not None:
            cmd.extend(["-t", f"{max_duration:.3f}"])

        vf = ffmpeg_params.get("vf")
        if vf:
            cmd.extend(["-vf", str(vf)])

        cmd.extend([
            "-c:v", str(ffmpeg_params.get("c:v", "libx264")),
            "-preset", str(ffmpeg_params.get("preset", "veryfast")),
            "-crf", str(ffmpeg_params.get("crf", 23)),
            "-pix_fmt", "yuv420p",
            "-c:a", str(ffmpeg_params.get("c:a", "aac")),
            "-b:a", str(ffmpeg_params.get("b:a", "128k")),
            "-movflags", "+faststart",
            str(tmp_out),
        ])
        subprocess.run(cmd, check=True)
    tmp_out.replace(out_path)


GAP_MIN_SECONDS = 0.05  # ignore sub-frame timestamp rounding between clips


def clip_wallclock_seconds(clip_path: str) -> float:
    """Wall-clock start (seconds of day) encoded as ``HHMMSScc`` at the end of a clip name."""
    m = re.search(r"_(\d{8})\.mp4$", clip_path)
    if m is None:
        raise ValueError(f"Cannot parse HHMMSScc timestamp from clip name: {clip_path}")
    ts = int(m.group(1))
    return (ts // 1_000_000) * 3600 + (ts // 10_000 % 100) * 60 + (ts // 100 % 100) + (ts % 100) / 100.0


def probe_media(path: Path) -> dict[str, float]:
    """Duration, frame size, frame rate and audio sample rate of one clip."""
    out = subprocess.run(
        [
            require_tool("ffprobe"), "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate,sample_rate",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    info = json.loads(out.stdout)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    num, den = map(int, (video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1").split("/"))
    return {
        "duration": float(info.get("format", {}).get("duration", 0.0)),
        "width": int(video.get("width", 0)),
        "height": int(video.get("height", 0)),
        "fps": num / den if den else 30.0,
        "sample_rate": int(audio.get("sample_rate", 48000)),
    }


def make_gap_clip(duration: float, ref: Path, dest: Path) -> Path:
    """Black video + silent audio placeholder matching ``ref`` for a missing interval."""
    info = probe_media(ref)
    subprocess.run(
        [
            require_tool("ffmpeg"), "-y",
            "-f", "lavfi", "-t", f"{duration:.3f}",
            "-i", f"color=c=black:s={info['width']}x{info['height']}:r={info['fps']}",
            "-f", "lavfi", "-t", f"{duration:.3f}",
            "-i", f"anullsrc=r={info['sample_rate']}:cl=stereo",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
            str(dest),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return dest


def build_gap_timeline(segments: list[tuple[float, Path, float]], make_gap) -> list[Path]:
    """Order clips on their wall-clock timeline, filling holes between them.

    ``segments`` holds ``(wall-clock start, clip path, clip duration)``. When a
    clip starts more than ``GAP_MIN_SECONDS`` after the previous clip ended, a
    placeholder of the missing length (``make_gap(duration, index)``) is put in
    between, so later footage keeps its recorded time. Only holes between clips
    are filled; nothing is added before the first clip or after the last.
    """
    segments = sorted(segments, key=lambda s: s[0])
    timeline: list[Path] = []
    cursor = segments[0][0] if segments else 0.0
    n_gaps = 0
    for start, path, duration in segments:
        if start > cursor + GAP_MIN_SECONDS:
            timeline.append(make_gap(start - cursor, n_gaps))
            n_gaps += 1
            cursor = start
        timeline.append(path)
        cursor = max(cursor, start) + duration
    return timeline


def validate_entry_metadata(entry: dict[str, Any]) -> tuple[str, list[str]]:
    """Validate required exact-reconstruction metadata; raise ValueError if incomplete."""
    vid = entry.get("video_id", "<unknown>")
    recon = entry.get("reconstruction")
    if not isinstance(recon, dict):
        raise ValueError(f"Video '{vid}' is missing 'reconstruction' metadata.")

    fmt = recon.get("format")
    if fmt not in {"v1_hour_bucket", "v2_session_chunk"}:
        raise ValueError(f"Video '{vid}' has unsupported EgoLife format {fmt!r}.")

    clips = recon.get("clips")
    if not isinstance(clips, list) or not clips or not all(isinstance(c, str) and c for c in clips):
        raise ValueError(
            f"Video '{vid}' ({fmt}) is missing non-empty exact 'reconstruction.clips' list; "
            "greedy fallback is disabled to guarantee exact timestamp alignment."
        )

    if fmt == "v1_hour_bucket":
        required_v1 = (
            "eval_start_second_in_hour",
            "eval_end_second_in_hour",
            "first_clip_start_offset_seconds",
        )
        for key in required_v1:
            if recon.get(key) is None:
                raise ValueError(f"V1 video '{vid}' is missing required key '{key}'.")
        if float(recon["eval_end_second_in_hour"]) <= float(recon["eval_start_second_in_hour"]):
            raise ValueError(f"V1 video '{vid}' has invalid eval window.")
    else:
        if not isinstance(recon.get("ffmpeg"), dict):
            raise ValueError(f"V2 video '{vid}' is missing required 'reconstruction.ffmpeg' config.")

    return fmt, clips


def build_v1_hour_bucket(
    entry: dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    workers: int = 4,
) -> None:
    """Extract only the evaluated clip window for a V1 EgoLife video (no padding)."""
    fmt, clips = validate_entry_metadata(entry)
    assert fmt == "v1_hour_bucket"
    recon = entry["reconstruction"]
    repo_id = recon.get("hf_repo", DEFAULT_HF_REPO)

    eval_start = float(recon["eval_start_second_in_hour"])
    eval_end = float(recon["eval_end_second_in_hour"])
    start_offset = float(recon["first_clip_start_offset_seconds"])
    target_dur = eval_end - eval_start

    local_clips = download_hf_clips(repo_id, clips, cache_dir, workers=workers)
    dest = out_dir / entry["video_path"]
    starts = [clip_wallclock_seconds(c) for c in clips]
    durations = [probe_media(p)["duration"] for p in local_clips]
    with tempfile.TemporaryDirectory(prefix="egolife_gaps_") as gap_dir:
        timeline = build_gap_timeline(
            list(zip(starts, local_clips, durations)),
            make_gap=lambda dur, idx: make_gap_clip(dur, local_clips[0], Path(gap_dir) / f"gap_{idx:04d}.mp4"),
        )
        _concat_clips(
            timeline,
            dest,
            ffmpeg_params={"c:v": "libx264", "preset": "veryfast", "crf": 23, "c:a": "aac", "b:a": "128k"},
            start_offset=start_offset,
            max_duration=target_dur,
        )


def build_v2_session_chunk(
    entry: dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    workers: int = 4,
) -> None:
    """Reconstruct an exact V2 continuous EgoLife session chunk from embedded clips."""
    fmt, clips = validate_entry_metadata(entry)
    assert fmt == "v2_session_chunk"
    recon = entry["reconstruction"]
    repo_id = recon.get("hf_repo", DEFAULT_HF_REPO)

    local_clips = download_hf_clips(repo_id, clips, cache_dir, workers=workers)
    dest = out_dir / entry["video_path"]
    _concat_clips(
        local_clips,
        dest,
        ffmpeg_params=recon["ffmpeg"],
        start_offset=0.0,
        max_duration=None,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Reconstruct exact continuous EgoLife videos from lmms-lab/EgoLife 30s clips."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to egolife.json manifest (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Root output directory where EgoLifeCap/... files will be written.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("./cache/egolife_clips"),
        help="Local cache directory for raw 30-second HF clips (default: %(default)s).",
    )
    parser.add_argument(
        "--format",
        choices=("all", "v1", "v2"),
        default="all",
        help="Subset of EgoLife reconstruction formats to build (default: %(default)s).",
    )
    parser.add_argument(
        "--video-id",
        nargs="+",
        default=None,
        help="Optional video_id(s) to build instead of all manifest videos.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel HF clip download threads per video (default: %(default)s).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild even if destination video already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate metadata and print planned reconstructions without downloading or running ffmpeg.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    selected_ids = set(args.video_id) if args.video_id else None

    entries: list[dict[str, Any]] = []
    for entry in manifest["videos"]:
        if selected_ids is not None and entry["video_id"] not in selected_ids:
            continue
        fmt, _ = validate_entry_metadata(entry)
        if args.format == "v1" and fmt != "v1_hour_bucket":
            continue
        if args.format == "v2" and fmt != "v2_session_chunk":
            continue
        dest = args.out_dir / entry["video_path"]
        if dest.exists() and dest.stat().st_size > 0 and not args.overwrite:
            print(f"[SKIP] {entry['video_id']} already exists at {dest}")
            continue
        entries.append(entry)

    if selected_ids is not None:
        known_ids = {v["video_id"] for v in manifest["videos"]}
        unknown = sorted(selected_ids - known_ids)
        if unknown:
            print(f"[ERROR] Unknown video_id(s): {unknown}", file=sys.stderr)
            return 2

    if args.dry_run:
        for e in entries:
            r = e["reconstruction"]
            fmt = r["format"]
            if fmt == "v1_hour_bucket":
                print(
                    f"[DRY-RUN V1] {e['video_id']}: {len(r['clips'])} clips, "
                    f"offset={r['first_clip_start_offset_seconds']}s, "
                    f"[{r['eval_start_second_in_hour']}s..{r['eval_end_second_in_hour']}s -> {e['duration_seconds']}s] "
                    f"-> {args.out_dir / e['video_path']}"
                )
            else:
                print(
                    f"[DRY-RUN V2] {e['video_id']}: {len(r['clips'])} clips "
                    f"({r.get('wall_start', '?')}..{r.get('wall_end', '?')}, {e['duration_seconds']}s) "
                    f"-> {args.out_dir / e['video_path']}"
                )
        return 0

    failures = 0
    for e in entries:
        fmt = e["reconstruction"]["format"]
        try:
            if fmt == "v1_hour_bucket":
                build_v1_hour_bucket(e, args.out_dir, args.cache_dir, workers=args.workers)
                print(f"[OK V1] {e['video_id']}")
            else:
                build_v2_session_chunk(e, args.out_dir, args.cache_dir, workers=args.workers)
                print(f"[OK V2] {e['video_id']}")
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {e['video_id']}: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
