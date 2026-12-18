#!/usr/bin/env python3
"""Download and stage HD-EPIC continuous source videos for Ego-CES v1.

Reads ``data/manifests/hd_epic.json`` (or a custom manifest path) and downloads
all 33 HD-EPIC continuous recordings from the official University of Bristol
HD-EPIC dataset mirror (or via an optional user-supplied YouTube URL CSV).

Examples
--------
Dry-run against the default manifest::

    python data/prepare/prepare_hdepic.py --out-dir ./videos --dry-run

Download all 33 videos with 4 workers::

    python data/prepare/prepare_hdepic.py --out-dir ./videos --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "hd_epic.json"
DEFAULT_BASE_URL = "https://data.bris.ac.uk/datasets/3cqb5b81wk2dc2379fx1mrxh47/"


def load_manifest(path: Path) -> dict[str, Any]:
    """Load an Ego-CES dataset manifest JSON file."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_youtube_urls(csv_path: Path) -> dict[str, str]:
    """Load recording_id -> YouTube URL mapping from a CSV file."""
    mapping: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            vid = (row.get("video_id") or row.get("recording_id") or "").strip()
            url = (row.get("youtube_url") or row.get("url") or "").strip()
            if vid and url:
                mapping[vid] = url
    return mapping


def _download_http(url: str, dest: Path, timeout: int = 120) -> None:
    """Download ``url`` to ``dest`` atomically via a ``.part`` temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Ego-CES-Preparer/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _download_youtube(url: str, dest: Path) -> None:
    """Download a recording via ``yt-dlp`` to ``dest``."""
    yt_dlp = shutil.which("yt-dlp")
    if yt_dlp is None:
        raise RuntimeError("yt-dlp executable not found on PATH; required for --youtube-csv.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        yt_dlp,
        "-f",
        "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        str(dest),
        url,
    ]
    subprocess.run(cmd, check=True)


def prepare_one(
    entry: dict[str, Any],
    out_dir: Path,
    base_url: str,
    youtube_urls: dict[str, str],
    overwrite: bool = False,
    dry_run: bool = False,
) -> tuple[str, str]:
    """Download or stage a single HD-EPIC continuous video.

    Returns a ``(video_id, status)`` tuple.
    """
    vid = entry["video_id"]
    dest = out_dir / entry["video_path"]
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return vid, "skipped_exists"

    recon = entry["reconstruction"]
    if vid in youtube_urls:
        target = youtube_urls[vid]
        mode = "youtube"
    else:
        subpath = recon["source_subpath"].lstrip("/")
        target = base_url.rstrip("/") + "/" + subpath
        mode = "http"

    if dry_run:
        return vid, f"dry_run:{mode}:{target} -> {dest}"

    if mode == "youtube":
        _download_youtube(target, dest)
    else:
        _download_http(target, dest)
    return vid, f"downloaded:{mode}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download and prepare continuous HD-EPIC videos from the Ego-CES v1 manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to hd_epic.json manifest (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Root output directory where video_path files (videos/PXX/...) will be written.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help="Official HD-EPIC dataset base URL (default: %(default)s).",
    )
    parser.add_argument(
        "--youtube-csv",
        type=Path,
        default=None,
        help="Optional CSV (columns: video_id/recording_id, youtube_url/url) to use yt-dlp.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel download workers (default: %(default)s).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download even if destination file already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without fetching files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    videos = manifest["videos"]
    yt_urls = load_youtube_urls(args.youtube_csv) if args.youtube_csv else {}

    counts: dict[str, int] = {}
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                prepare_one,
                entry,
                args.out_dir,
                args.base_url,
                yt_urls,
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
            except (urllib.error.URLError, subprocess.CalledProcessError, OSError, RuntimeError) as exc:
                failures.append((vid, str(exc)))
                print(f"[ERROR] {vid}: {exc}", file=sys.stderr)

    print(f"HD-EPIC summary ({len(videos)} manifest videos): {counts}, failures={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
