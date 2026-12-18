"""Optional low-resolution proxy generation for served videos."""
from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class LowresConfig:
    """Settings for low-res proxy generation."""

    enabled: bool = False
    min_side: int = 480
    root: Path | None = None
    threads: int = 4

    @classmethod
    def from_dict(cls, d: dict | None) -> "LowresConfig":
        d = d or {}
        root = d.get("root")
        return cls(
            enabled=bool(d.get("enabled", False)),
            min_side=int(d.get("min_side", 480)),
            root=Path(root).resolve() if root else None,
            threads=max(1, int(d.get("threads", 4))),
        )

    @property
    def active(self) -> bool:
        return self.enabled and self.root is not None


def lowres_path_for(root: Path, dataset: str, video_path: str) -> Path:
    """Mirror ``<root>/<dataset>/<video_path>`` (forced to .mp4)."""
    rel = Path(os.path.normpath(video_path))
    if dataset:
        rel = Path(dataset) / rel
    return (root / rel).with_suffix(".mp4").resolve()


def _scale_filter(min_side: int) -> str:
    return (
        f"scale=w='if(gt(iw,ih),-2,min({min_side},iw))'"
        f":h='if(gt(iw,ih),min({min_side},ih),-2)'"
    )


def resize_video(src: Path, dst: Path, min_side: int) -> bool:
    """Resize ``src`` so its shorter side is ``min_side`` and write ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vf",
        _scale_filter(min_side),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False
    try:
        tmp.replace(dst)
    except OSError:
        return False
    return dst.exists() and dst.stat().st_size > 0


def generate_proxies(
    jobs: list[tuple[str, Path, Path]],
    min_side: int,
    threads: int,
    on_done: Callable[[str, Path, bool], None] | None = None,
) -> dict[str, Path]:
    """Resize a batch of videos in parallel."""
    produced: dict[str, Path] = {}
    if not jobs:
        return produced

    def work(job: tuple[str, Path, Path]):
        key, src, dst = job
        ok = resize_video(src, dst, min_side)
        return key, dst, ok

    with ThreadPoolExecutor(max_workers=threads) as ex:
        futures = [ex.submit(work, job) for job in jobs]
        for fut in as_completed(futures):
            key, dst, ok = fut.result()
            if ok:
                produced[key] = dst
            if on_done:
                on_done(key, dst, ok)
    return produced
