"""Refactored narration loaders for HD-EPIC, EgoLife SRT, and Nymeria 3-tier CSVs."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HD_EPIC_FPS = 59.94
EGOLIFE_FPS = 30.0
NYMERIA_FPS = 15.0

_HD_EPIC_DEFAULT_PKL = "narrations-and-action-segments/HD_EPIC_Narrations.pkl"

_NYMERIA_TIER_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("activity", ("*_narration_activity_summarization.csv", "*_activity_summarization.csv")),
    ("atomic", ("*_narration_atomic_action.csv", "*_atomic_action.csv")),
    ("motion", ("*_narration_motion_narration.csv", "*_motion_narration.csv")),
)
_NYMERIA_TIER_ORDER = {"motion": 0, "atomic": 1, "activity": 2}

_SRT_TS_LINE = re.compile(
    r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})"
)
_SRT_FIELD_PREFIXES: tuple[tuple[str, str], ...] = (
    ("Action:", "action"),
    ("Interactive instance:", "interactive_instance"),
    ("Merged caption:", "merged_caption"),
    ("Visual-audio caption:", "visual_audio_caption"),
)


class NarrationNotFoundError(FileNotFoundError):
    """Raised when expected narration source files are missing."""


class NarrationEmptyError(ValueError):
    """Raised when no usable narrations are found for a clip."""


@dataclass
class NarrationSegment:
    """Dataset-agnostic narration interval in clip-relative seconds."""

    video_path: str
    start_second: float
    end_second: float
    label: str
    fps: float
    duration_second: float
    clip_start_second: float = 0.0
    clip_end_second: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def format_source_segments(segments: list[NarrationSegment]) -> str:
    """Format narrations into the indexed prompt lines expected by user_prompt.txt."""
    lines = [
        f"[{i}] {seg.label} | {seg.start_second:.2f}s \u2013 {seg.end_second:.2f}s"
        for i, seg in enumerate(segments)
    ]
    return "\n".join(lines)


def clip_segments(
    segments: list[NarrationSegment],
    clip_start: float,
    clip_end: float | None,
) -> list[NarrationSegment]:
    """Restrict narration intervals to [clip_start, clip_end] in clip-relative time."""
    if not segments:
        return []
    end_bound = clip_end if clip_end is not None else max(s.end_second for s in segments)
    if end_bound <= clip_start:
        raise NarrationEmptyError("clip_end_second must be greater than clip_start_second")

    clipped: list[NarrationSegment] = []
    for seg in segments:
        if seg.end_second <= clip_start or seg.start_second >= end_bound:
            continue
        start = max(seg.start_second, clip_start) - clip_start
        end = min(seg.end_second, end_bound) - clip_start
        if end <= start:
            continue
        clipped.append(
            NarrationSegment(
                video_path=seg.video_path,
                start_second=start,
                end_second=end,
                label=seg.label,
                fps=seg.fps,
                duration_second=end_bound - clip_start,
                clip_start_second=clip_start,
                clip_end_second=end_bound,
                metadata=dict(seg.metadata),
            )
        )
    return clipped


# ---------------------------------------------------------------------------
# HD-EPIC loader
# ---------------------------------------------------------------------------


def load_hd_epic_narrations(
    source: Path,
    *,
    video_id: str | None = None,
    video_path: str | None = None,
    fps: float = HD_EPIC_FPS,
) -> dict[str, list[NarrationSegment]]:
    """Load HD-EPIC narrations from a pickle file or dataset root directory."""
    import pandas as pd

    pkl_path = source if source.is_file() else (source / _HD_EPIC_DEFAULT_PKL)
    if not pkl_path.is_file():
        raise NarrationNotFoundError(f"HD-EPIC narrations pickle not found: {pkl_path}")

    df = pd.read_pickle(pkl_path)
    if video_id is not None:
        df = df[df["video_id"] == video_id]
    elif video_path is not None:
        stem = Path(video_path).stem
        df = df[df["video_id"] == stem]

    if df.empty:
        raise NarrationEmptyError(f"No HD-EPIC narrations found in {pkl_path}")

    by_video: dict[str, list[NarrationSegment]] = {}
    for vid_id, rows in df.groupby("video_id", sort=False):
        rows = rows.sort_values(["start_timestamp", "end_timestamp"])
        participant = str(rows.iloc[0].get("participant_id", "") or "").strip()
        rel_vpath = video_path or (
            f"videos/{participant}/{vid_id}.mp4" if participant else f"videos/{vid_id}.mp4"
        )
        max_end = float(rows["end_timestamp"].max())
        segs: list[NarrationSegment] = []
        for _, row in rows.iterrows():
            narration = str(row.get("narration", "") or "").strip()
            verbs = row.get("verbs", []) or []
            label = narration if narration else (str(verbs[0]).strip() if verbs else "unknown")
            start_s = float(row["start_timestamp"])
            end_s = float(row["end_timestamp"])
            segs.append(
                NarrationSegment(
                    video_path=rel_vpath,
                    start_second=start_s,
                    end_second=end_s,
                    label=label,
                    fps=fps or HD_EPIC_FPS,
                    duration_second=max_end,
                    clip_start_second=0.0,
                    clip_end_second=max_end,
                    metadata={
                        "video_id": str(vid_id),
                        "unique_narration_id": str(row.get("unique_narration_id", "") or ""),
                    },
                )
            )
        if segs:
            by_video[rel_vpath] = segs
    return by_video


# ---------------------------------------------------------------------------
# EgoLife SRT loader
# ---------------------------------------------------------------------------


def _parse_srt_timestamp(ts: str) -> float:
    h, rest = ts.strip().split(":", 1)
    m, rest = rest.split(":", 1)
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _parse_srt_cue_body(lines: list[str]) -> dict[str, str]:
    """Parse EgoLife SRT cue text (structured English or plain-text subtitles)."""
    fields: dict[str, str] = {}
    current_key: str | None = None
    parts: list[str] = []
    plain_parts: list[str] = []

    def flush() -> None:
        nonlocal current_key, parts
        if current_key is not None:
            fields[current_key] = " ".join(parts).strip()
        current_key = None
        parts = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(",!"):
            cont = line[2:].strip()
            if current_key is not None:
                parts.append(cont)
            elif plain_parts:
                plain_parts[-1] = f"{plain_parts[-1]} {cont}".strip()
            continue
        matched = False
        for prefix, key in _SRT_FIELD_PREFIXES:
            if line.startswith(prefix):
                flush()
                current_key = key
                parts = [line[len(prefix) :].strip()]
                matched = True
                break
        if matched:
            continue
        if current_key is not None:
            parts.append(line)
        else:
            plain_parts.append(line)
    flush()
    if not fields.get("merged_caption") and plain_parts:
        fields["merged_caption"] = " ".join(plain_parts).strip()
    return fields


def parse_srt_file(path: Path) -> list[dict[str, Any]]:
    """Parse an SRT file into cue dicts with ``start``, ``end``, and caption fields."""
    text = path.read_text(encoding="utf-8")
    cues: list[dict[str, Any]] = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = next(
            (i for i, ln in enumerate(lines) if _SRT_TS_LINE.match(ln.strip())),
            None,
        )
        if ts_idx is None:
            continue
        m = _SRT_TS_LINE.match(lines[ts_idx].strip())
        if not m:
            continue
        body = _parse_srt_cue_body(lines[ts_idx + 1 :])
        cues.append(
            {
                "start": _parse_srt_timestamp(m.group(1)),
                "end": _parse_srt_timestamp(m.group(2)),
                **body,
            }
        )
    return cues


def _resolve_egolife_srt_files(source: Path) -> tuple[Path, list[Path]]:
    if source.is_file():
        return source.parent, [source]
    if not source.is_dir():
        raise NarrationNotFoundError(f"EgoLife path not found: {source}")
    for candidate in (source / "EgoLifeCap" / "DenseCaption", source / "DenseCaption", source):
        if candidate.is_dir():
            srts = sorted(candidate.rglob("*.srt"))
            if srts:
                return source, srts
    raise NarrationNotFoundError(f"No .srt files found under {source}")


def load_egolife_narrations(
    source: Path,
    *,
    video_path: str | None = None,
    fps: float = EGOLIFE_FPS,
) -> dict[str, list[NarrationSegment]]:
    """Load EgoLife dense-caption SRT cues (supports structured & plain-text SRTs)."""
    root, srt_files = _resolve_egolife_srt_files(source)
    by_video: dict[str, list[NarrationSegment]] = {}

    for srt_path in srt_files:
        cues = parse_srt_file(srt_path)
        if not cues:
            continue
        rel = srt_path.relative_to(root).as_posix() if srt_path != source else srt_path.name
        derived_vpath = rel.replace(".srt", ".mp4").replace("DenseCaption/", "Videos/")
        if video_path is not None and len(srt_files) == 1:
            derived_vpath = video_path
        elif video_path is not None and Path(video_path).stem != srt_path.stem:
            continue

        duration = max(float(c["end"]) for c in cues)
        segs: list[NarrationSegment] = []
        for cue in cues:
            label = str(cue.get("merged_caption", "")).strip()
            if not label:
                continue
            segs.append(
                NarrationSegment(
                    video_path=derived_vpath,
                    start_second=float(cue["start"]),
                    end_second=float(cue["end"]),
                    label=label,
                    fps=fps or EGOLIFE_FPS,
                    duration_second=duration,
                    clip_start_second=0.0,
                    clip_end_second=duration,
                    metadata={
                        "srt_file": rel,
                        "action": str(cue.get("action", "") or ""),
                        "interactive_instance": str(cue.get("interactive_instance", "") or ""),
                    },
                )
            )
        if segs:
            by_video[derived_vpath] = segs

    if not by_video:
        raise NarrationEmptyError(f"No labeled SRT cues found in {source}")
    return by_video


# ---------------------------------------------------------------------------
# Nymeria 3-tier CSV loader (activity, atomic, motion)
# ---------------------------------------------------------------------------


def _read_nymeria_csv(path: Path, tier: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return rows
        text_col = reader.fieldnames[-1]
        for row in reader:
            text = (row.get(text_col) or "").strip()
            if not text:
                continue
            start_raw = row.get("start_time") if "start_time" in row else row.get("start")
            end_raw = row.get("end_time") if "end_time" in row else row.get("end")
            if start_raw is None or end_raw is None:
                continue
            rows.append(
                {
                    "tier": tier,
                    "start": float(start_raw),
                    "end": float(end_raw),
                    "text": text,
                }
            )
    return rows


def _discover_nymeria_seq_dirs(source: Path) -> list[Path]:
    if not source.is_dir():
        raise NarrationNotFoundError(f"Nymeria directory not found: {source}")
    # Check whether source itself is a single sequence directory
    for _, patterns in _NYMERIA_TIER_PATTERNS:
        for pat in patterns:
            if next(source.glob(pat), None) is not None:
                return [source]
    seq_dirs = sorted(d for d in source.iterdir() if d.is_dir())
    if not seq_dirs:
        raise NarrationNotFoundError(f"No Nymeria sequence directories under {source}")
    return seq_dirs


def load_nymeria_narrations(
    source: Path,
    *,
    include_tiers: tuple[str, ...] = ("activity", "atomic", "motion"),
    video_suffix: str = "_preview_rgb.mp4",
    video_path: str | None = None,
    fps: float = NYMERIA_FPS,
) -> dict[str, list[NarrationSegment]]:
    """Load and time-merge Nymeria 3-tier narration CSVs per sequence."""
    seq_dirs = _discover_nymeria_seq_dirs(source)
    by_video: dict[str, list[NarrationSegment]] = {}

    for seq_dir in seq_dirs:
        rows: list[dict[str, Any]] = []
        for tier, patterns in _NYMERIA_TIER_PATTERNS:
            if tier not in include_tiers:
                continue
            csv_path = None
            for pat in patterns:
                csv_path = next(seq_dir.glob(pat), None)
                if csv_path is not None:
                    break
            if csv_path is not None:
                rows.extend(_read_nymeria_csv(csv_path, tier))
        if not rows:
            continue

        t0 = min(r["start"] for r in rows)
        duration = max(r["end"] for r in rows) - t0
        mp4 = next(seq_dir.glob(f"*{video_suffix}"), None)
        video_name = mp4.name if mp4 else f"Nymeria_v0.0_{seq_dir.name}{video_suffix}"
        rel_vpath = video_path if (video_path and len(seq_dirs) == 1) else f"{seq_dir.name}/{video_name}"
        if video_path is not None and len(seq_dirs) > 1 and seq_dir.name not in video_path:
            continue

        rows.sort(key=lambda r: (r["start"], r["end"], _NYMERIA_TIER_ORDER.get(r["tier"], 99)))
        segs: list[NarrationSegment] = []
        for r in rows:
            segs.append(
                NarrationSegment(
                    video_path=rel_vpath,
                    start_second=r["start"] - t0,
                    end_second=r["end"] - t0,
                    label=f"[{r['tier']}] {r['text']}",
                    fps=fps or NYMERIA_FPS,
                    duration_second=duration,
                    clip_start_second=0.0,
                    clip_end_second=duration,
                    metadata={
                        "tier": r["tier"],
                        "narration_t0_device_s": t0,
                        "sequence_key": seq_dir.name,
                    },
                )
            )
        if segs:
            by_video[rel_vpath] = segs

    if not by_video:
        raise NarrationEmptyError(f"No Nymeria narration CSV rows parsed from {source}")
    return by_video


# ---------------------------------------------------------------------------
# Unified dispatch
# ---------------------------------------------------------------------------


def load_narrations(
    dataset: str,
    source: Path,
    *,
    video_id: str | None = None,
    video_path: str | None = None,
    fps: float | None = None,
) -> dict[str, list[NarrationSegment]]:
    """Dispatch narration loading by dataset name (``hd_epic``, ``egolife``, ``nymeria``)."""
    ds = (dataset or "").strip().lower().replace("-", "_")
    if ds == "hd_epic":
        return load_hd_epic_narrations(
            source, video_id=video_id, video_path=video_path, fps=fps or HD_EPIC_FPS
        )
    if ds == "egolife":
        return load_egolife_narrations(
            source, video_path=video_path, fps=fps or EGOLIFE_FPS
        )
    if ds == "nymeria":
        return load_nymeria_narrations(
            source, video_path=video_path, fps=fps or NYMERIA_FPS
        )
    raise ValueError(
        f"Unsupported dataset {dataset!r}; expected one of: hd_epic, egolife, nymeria"
    )
