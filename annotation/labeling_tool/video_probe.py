"""Read fps / frame count from a local video file via ffprobe."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def _parse_fps(raw: str) -> float:
    if "/" in raw:
        num, den = raw.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(raw)


def probe_local_video(path: Path) -> dict[str, float | int] | None:
    """Return ``fps``, ``num_frames``, ``duration_sec`` or ``None`` if probing fails."""
    if not path.is_file():
        return None
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,r_frame_rate,avg_frame_rate,duration",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    try:
        data = json.loads(out)
        stream = data["streams"][0]
    except (KeyError, IndexError, json.JSONDecodeError):
        return None

    fps = _parse_fps(stream.get("r_frame_rate") or stream.get("avg_frame_rate") or "0")
    if fps <= 0:
        return None
    nb_frames = int(stream.get("nb_frames") or 0)
    duration = float(stream.get("duration") or data.get("format", {}).get("duration") or 0)
    if not nb_frames and duration:
        nb_frames = int(round(duration * fps))
    if not nb_frames:
        return None
    return {"fps": fps, "num_frames": nb_frames, "duration_sec": duration}
