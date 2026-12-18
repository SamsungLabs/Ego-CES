#!/usr/bin/env python3
"""Download and trim Nymeria RGB sequences for Ego-CES.

Reads ``data/manifests/nymeria.json`` (41 Nymeria sequences). Downloads each
sequence's ``video_main_rgb`` file from a user-supplied Project Aria / Nymeria
download-URLs JSON (``nymeria_download_urls.json``) with optional SHA-1 checks,
and trims each video using ffmpeg stream copy (``-ss cut_start_second -to
cut_end_second -c copy -avoid_negative_ts make_zero``) so keyframes and
timestamps match the ``*_trimmed_rgb.mp4`` videos expected by
``data/egoces_v1.jsonl``. Both ``cut_start_second`` and ``cut_end_second`` are
embedded in ``data/manifests/nymeria.json`` (or overridden via
``--trim-offsets-json``); the script fails loudly if either is missing.

Examples
--------
Dry-run (uses built-in exact offsets from ``data/manifests/nymeria.json``)::

    python data/prepare/prepare_nymeria.py --urls-json nymeria_download_urls.json --raw-dir ./raw --out-dir ./videos --dry-run

Override per-sequence trim start offsets with a custom JSON::

    python data/prepare/prepare_nymeria.py --urls-json nymeria_download_urls.json --raw-dir ./raw --out-dir ./videos --trim-offsets-json offsets.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "nymeria.json"


def load_manifest(path: Path) -> dict[str, Any]:
    """Load the Nymeria manifest JSON."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_urls_json(path: Path) -> dict[str, Any]:
    """Load Project Aria ``nymeria_download_urls.json``."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("sequences", data)


def load_trim_offsets(path: Path | None) -> dict[str, tuple[float, float | None]]:
    """Load optional override mapping ``sequence_key -> (cut_start, cut_end)``."""
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    out: dict[str, tuple[float, float | None]] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            s_val = v.get("start_second", v.get("cut_start_second", v.get("cut_start_s")))
            if s_val is None:
                raise KeyError(f"Trim offset entry for '{k}' missing 'start_second' / 'cut_start_second'.")
            e_val = v.get("end_second", v.get("cut_end_second", v.get("cut_end_s")))
            out[str(k)] = (float(s_val), float(e_val) if e_val is not None else None)
        else:
            out[str(k)] = (float(v), None)
    return out


def sha1_file(path: Path) -> str:
    """Compute hex SHA-1 digest of ``path``."""
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw_rgb(
    seq_key: str,
    seq_urls: dict[str, Any],
    raw_dir: Path,
    verify_sha1: bool = False,
    overwrite: bool = False,
) -> Path:
    """Download ``video_main_rgb`` for ``seq_key`` into ``raw_dir``."""
    entry = seq_urls.get("video_main_rgb")
    if not isinstance(entry, dict) or "download_url" not in entry:
        raise KeyError(f"Sequence '{seq_key}' has no video_main_rgb.download_url in urls JSON.")

    filename = entry.get("filename") or f"{seq_key}_main_rgb.mp4"
    dest = raw_dir / seq_key / filename
    expected_sha1 = entry.get("sha1sum")

    if verify_sha1 and not expected_sha1:
        print(f"[nymeria] {seq_key}: no sha1sum in urls JSON; checksum not verified", flush=True)

    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        if not verify_sha1 or not expected_sha1:
            return dest
        if sha1_file(dest) == expected_sha1:
            print(f"[nymeria] {seq_key}: sha1 OK (cached)", flush=True)
            return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        entry["download_url"],
        headers={"User-Agent": "Ego-CES-Preparer/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        if verify_sha1 and expected_sha1:
            actual = sha1_file(tmp_path)
            if actual != expected_sha1:
                raise ValueError(f"SHA-1 mismatch for {seq_key}: expected {expected_sha1}, got {actual}")
            print(f"[nymeria] {seq_key}: sha1 OK", flush=True)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dest


def trim_video(
    src: Path,
    dest: Path,
    start_offset_seconds: float,
    end_offset_seconds: float,
) -> None:
    """Trim ``src`` using exact ffmpeg stream copy matching ``02_apply_trim.py --copy``."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found on PATH.")
    if start_offset_seconds is None or start_offset_seconds < 0.0:
        raise ValueError(
            f"Valid non-negative start_offset_seconds is required (got {start_offset_seconds!r})."
        )
    if end_offset_seconds is None or end_offset_seconds <= start_offset_seconds:
        raise ValueError(
            f"end_offset_seconds ({end_offset_seconds}) must exceed start_offset_seconds ({start_offset_seconds})."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dest.with_suffix(".part.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_offset_seconds:.3f}",
        "-to",
        f"{end_offset_seconds:.3f}",
        "-i",
        str(src),
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        str(tmp_out),
    ]
    subprocess.run(cmd, check=True)
    tmp_out.replace(dest)


def prepare_one(
    entry: dict[str, Any],
    raw_dir: Path,
    out_dir: Path,
    urls_map: dict[str, Any] | None,
    trim_offsets: dict[str, tuple[float, float | None]],
    skip_download: bool,
    verify_sha1: bool,
    overwrite: bool,
    dry_run: bool,
) -> tuple[str, str]:
    """Download (unless skipped) and stream-copy trim one Nymeria sequence."""
    seq_key = entry["video_id"]
    dest = out_dir / entry["video_path"]
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return seq_key, "skipped_exists"

    recon = entry["reconstruction"]
    override = trim_offsets.get(seq_key)
    cut_start = override[0] if override is not None else recon.get("cut_start_second")
    cut_end = (override[1] if override is not None and override[1] is not None else recon.get("cut_end_second"))
    if cut_start is None or cut_end is None:
        raise ValueError(
            f"Missing required cut_start_second/cut_end_second for '{seq_key}' in manifest and --trim-offsets-json; "
            "exact trim offsets are required to align videos with annotations."
        )
    cut_start_f = float(cut_start)
    cut_end_f = float(cut_end)

    if dry_run:
        return (
            seq_key,
            f"dry_run:stream_copy cut=[{cut_start_f:.3f}s..{cut_end_f:.3f}s] -> {dest}",
        )

    if skip_download:
        seq_raw_dir = raw_dir / seq_key
        candidates = sorted(seq_raw_dir.glob("*.mp4"))
        if not candidates:
            raise FileNotFoundError(f"No raw MP4 found under {seq_raw_dir} with --skip-download.")
        raw_path = candidates[0]
    else:
        if urls_map is None or seq_key not in urls_map:
            raise KeyError(f"Sequence '{seq_key}' missing from --urls-json.")
        raw_path = download_raw_rgb(seq_key, urls_map[seq_key], raw_dir, verify_sha1, overwrite)

    trim_video(
        src=raw_path,
        dest=dest,
        start_offset_seconds=cut_start_f,
        end_offset_seconds=cut_end_f,
    )
    return seq_key, "trimmed"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download and trim continuous Nymeria RGB sequences for Ego-CES."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to nymeria.json manifest (default: %(default)s).",
    )
    parser.add_argument(
        "--urls-json",
        type=Path,
        default=None,
        help="Path to Project Aria nymeria_download_urls.json (required unless --skip-download or --dry-run).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("./cache/nymeria_raw"),
        help="Directory for untrimmed source video_main_rgb MP4s (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Root output directory where <sequence_key>/<sequence_key>_trimmed_rgb.mp4 will be written.",
    )
    parser.add_argument(
        "--trim-offsets-json",
        type=Path,
        default=None,
        help=(
            "Optional override JSON mapping sequence_key -> start_second "
            "(exact cut_start_second offsets are already embedded in data/manifests/nymeria.json; "
            "required if using a custom manifest without cut_start_second, with no center-crop fallback)."
        ),
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use already-downloaded MP4 files inside --raw-dir/<sequence_key>/.",
    )
    parser.add_argument(
        "--verify-sha1",
        action="store_true",
        help="Verify SHA-1 checksums from --urls-json after downloading.",
    )
    parser.add_argument(
        "--video-id",
        nargs="+",
        default=None,
        help="Optional sequence_key(s) to prepare instead of all manifest videos.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker threads (default: %(default)s).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download/re-trim even if output file already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned operations without downloading or running ffmpeg.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    videos = manifest["videos"]
    if args.video_id:
        selected = set(args.video_id)
        known = {v["video_id"] for v in videos}
        unknown = sorted(selected - known)
        if unknown:
            print(f"[ERROR] Unknown video_id(s): {unknown}", file=sys.stderr)
            return 2
        videos = [v for v in videos if v["video_id"] in selected]
    urls_map = load_urls_json(args.urls_json) if args.urls_json else None
    trim_offsets = load_trim_offsets(args.trim_offsets_json)

    counts: dict[str, int] = {}
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                prepare_one,
                entry,
                args.raw_dir,
                args.out_dir,
                urls_map,
                trim_offsets,
                args.skip_download,
                args.verify_sha1,
                args.overwrite,
                args.dry_run,
            ): entry["video_id"]
            for entry in videos
        }
        for fut in as_completed(futures):
            vid = futures[fut]
            try:
                _, status = fut.result()
                key = status.split(":", 1)[0]
                counts[key] = counts.get(key, 0) + 1
                if args.dry_run:
                    print(f"[{vid}] {status}")
            except (urllib.error.URLError, subprocess.CalledProcessError, OSError, KeyError, ValueError, RuntimeError) as exc:
                failures.append((vid, str(exc)))
                print(f"[ERROR] {vid}: {exc}", file=sys.stderr)

    print(f"Nymeria summary ({len(videos)} manifest videos): {counts}, failures={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
