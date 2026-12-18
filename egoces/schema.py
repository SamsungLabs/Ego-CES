"""Data contracts for the standalone evaluation pipeline.

This module is self-contained and defines all JSONL schemas for ground-truth
and prediction records.

GT JSONL — one record per (video clip, query) with labeled temporal segments.
Segment times are **clip-relative** (frame 0 = clip start).

Pred JSONL — explicit boundary points/chunks in **seconds**, or a ``segments``
list (boundary derivation uses segment seconds only).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Segment:
    """One contiguous labeled interval.

    ``start_frame`` / ``end_frame`` and ``start_second`` / ``end_second`` are
    **clip-relative** (0 = first frame of the clip, not the source video).
    """

    label: str
    start_frame: int
    end_frame: int
    start_second: float = 0.0
    end_second: float = 0.0


@dataclass
class Boundaries:
    """Derived or explicit boundary set in **clip-relative seconds**.

    Points are boundary times; chunks are inclusive ``[start, end]`` intervals
    for unknown gaps between labeled segments.
    """

    points: list[float] = field(default_factory=list)
    chunks: list[tuple[float, float]] = field(default_factory=list)

    def all_items(self) -> list[tuple[str, float | tuple[float, float]]]:
        """Ordered list of (``'point'``|``'chunk'``, value) for matching."""
        items: list[tuple[str, float | tuple[float, float]]] = [
            ("point", p) for p in sorted(set(self.points))
        ]
        items.extend(("chunk", c) for c in sorted(self.chunks, key=lambda x: x[0]))
        return items

    def n_items(self) -> int:
        return len(set(self.points)) + len(self.chunks)


def boundaries_to_timestamps(b: Boundaries) -> Boundaries:
    """Collapse every chunk to its midpoint, leaving a point-only boundary set.

    A *predicted* boundary is a timestamp: a method that reports an interval
    (an unlabeled gap between two of its segments, or an explicit
    ``boundary_chunk_seconds`` entry) is committing to the transition happening
    inside it, and the protocol reads that commitment at the interval's
    midpoint.  Ground-truth boundaries keep their extent — the annotators
    marked those intervals as genuinely uncertain, and the matching window
    expands around the whole interval.
    """
    mids = [0.5 * (float(a) + float(c)) for a, c in b.chunks]
    return Boundaries(points=list(b.points) + mids, chunks=[])


def segments_contiguous(prev: Segment, curr: Segment, fps: float) -> bool:
    """True when there is no temporal gap between *prev* and *curr* (in seconds)."""
    gap = (1.0 / fps) if fps > 0 else 1e-6
    return curr.start_second <= prev.end_second + gap


def boundaries_from_segments(segments: list[Segment], fps: float) -> Boundaries:
    """Derive boundary points and chunks from labeled segments (seconds only)."""
    sorted_segs = sorted(segments, key=lambda s: s.start_second)
    if not sorted_segs:
        return Boundaries()

    points: list[float] = []
    chunks: list[tuple[float, float]] = []

    for i in range(1, len(sorted_segs)):
        prev, curr = sorted_segs[i - 1], sorted_segs[i]
        if curr.label == prev.label:
            continue
        if segments_contiguous(prev, curr, fps):
            points.append(curr.start_second)
        else:
            chunks.append((prev.end_second, curr.start_second))

    return Boundaries(points=points, chunks=chunks)


def episodes_from_segments(
    segments: list[Segment],
) -> list[tuple[float, float, str]]:
    """Merge maximal same-label runs into ``(start, end, label)`` episodes."""
    sorted_segs = sorted(segments, key=lambda s: s.start_second)
    if not sorted_segs:
        return []

    episodes: list[tuple[float, float, str]] = []
    cur_label = sorted_segs[0].label
    cur_start = sorted_segs[0].start_second
    cur_end = sorted_segs[0].end_second
    for s in sorted_segs[1:]:
        if s.label == cur_label:
            cur_end = max(cur_end, s.end_second)
        else:
            episodes.append((cur_start, cur_end, cur_label))
            cur_label, cur_start, cur_end = s.label, s.start_second, s.end_second
    episodes.append((cur_start, cur_end, cur_label))
    return episodes


#: Which neighbouring episode(s) a boundary's local tolerance scales to.
EPISODE_REF_CHOICES = ("side", "following", "preceding", "min")


def boundaries_with_local_duration(
    segments: list[Segment], fps: float, ref: str = "side"
) -> tuple[Boundaries, dict[tuple[str, object], tuple[float, float]]]:
    """Derive boundaries plus each boundary's *neighbouring-episode* duration."""
    if ref not in EPISODE_REF_CHOICES:
        raise ValueError(f"ref must be one of {EPISODE_REF_CHOICES}, got {ref!r}")

    episodes = episodes_from_segments(segments)
    points: list[float] = []
    chunks: list[tuple[float, float]] = []
    local: dict[tuple[str, object], tuple[float, float]] = {}
    gap = (1.0 / fps) if fps > 0 else 1e-6

    for i in range(1, len(episodes)):
        p_start, p_end, _ = episodes[i - 1]
        c_start, c_end, _ = episodes[i]
        prev_dur = p_end - p_start
        next_dur = c_end - c_start
        if ref == "preceding":
            dur = (prev_dur, prev_dur)
        elif ref == "min":
            m = min(prev_dur, next_dur)
            dur = (m, m)
        elif ref == "following":
            dur = (next_dur, next_dur)
        else:  # "side"
            dur = (prev_dur, next_dur)

        if c_start <= p_end + gap:
            points.append(c_start)
            local[("point", c_start)] = dur
        else:
            ch = (p_end, c_start)
            chunks.append(ch)
            local[("chunk", ch)] = dur

    return Boundaries(points=points, chunks=chunks), local


# ── Partition completion (input normalization) ──

#: Label for spans a method left uncovered.
BACKGROUND_LABEL = "__uncovered__"

#: Head/tail coverage gaps at or below this are quantization noise.
DEFAULT_COMPLETION_EPS = 5.0


def annotated_span(segments: list[Segment]) -> tuple[float, float] | None:
    """Annotated span ``[T0, T1]`` of a record, in clip-relative seconds."""
    if not segments:
        return None
    return min(s.start_second for s in segments), max(s.end_second for s in segments)


def annotated_extent(segments: list[Segment]) -> float | None:
    """End ``T1`` of the annotated span; see :func:`annotated_span`."""
    span = annotated_span(segments)
    return None if span is None else span[1]


def clip_window(gt: "GTRecord") -> tuple[float, float]:
    """The clip the annotator worked on, in clip-relative seconds."""
    if gt.annotation_window_start is None or gt.annotation_window_end is None:
        return 0.0, gt.num_frames / gt.fps if gt.fps > 0 else 0.0
    return (
        max(0.0, float(gt.annotation_window_start) - gt.clip_start_second),
        float(gt.annotation_window_end) - gt.clip_start_second,
    )


def evaluation_window(gt: "GTRecord") -> tuple[float, float] | None:
    """``[T0, T1]`` the record is scored over, in clip-relative seconds."""
    extent = annotated_extent(gt.segments)
    if extent is None:
        return None
    return clip_window(gt)[0], extent


def complete_partition(
    segments: list[Segment],
    fps: float,
    window: tuple[float, float] | float | None,
    eps: float = DEFAULT_COMPLETION_EPS,
) -> list[Segment]:
    """Fill an uncovered head/tail of ``window`` with background segments.

    ``window`` may be ``(lo, hi)`` in clip-relative seconds, or a scalar ``hi``
    (interpreted as ``(0.0, hi)`` for backward compatibility).
    """
    if not segments or window is None:
        return segments
    if isinstance(window, (int, float)):
        lo, hi = 0.0, float(window)
    else:
        lo, hi = float(window[0]), float(window[1])
    if hi <= lo:
        return segments
    segs = sorted(segments, key=lambda s: s.start_second)
    out = list(segs)

    head = segs[0].start_second
    if head - lo > eps:
        out.insert(
            0,
            Segment(
                label=BACKGROUND_LABEL,
                start_frame=seconds_to_frames(lo, fps),
                end_frame=seconds_to_frames(head, fps),
                start_second=lo,
                end_second=head,
            ),
        )

    tail = segs[-1].end_second
    if hi - tail > eps:
        out.append(
            Segment(
                label=BACKGROUND_LABEL,
                start_frame=seconds_to_frames(tail, fps),
                end_frame=seconds_to_frames(hi, fps),
                start_second=tail,
                end_second=hi,
            )
        )
    return out


def seconds_to_frames(sec: float, fps: float) -> int:
    return round(sec * fps)


def frames_to_seconds(frame: int, fps: float) -> float:
    return frame / fps if fps > 0 else 0.0


# ── GT record ──


@dataclass
class GTRecord:
    """Ground-truth (video clip, query) with labeled segments."""

    id: str
    fps: float
    num_frames: int
    segments: list[Segment] = field(default_factory=list)
    video_path: str = ""
    query: str = ""
    criterion_type: str = "other"
    dataset: str = ""
    clip_start_second: float = 0.0
    clip_end_second: float | None = None
    annotation_window_start: float | None = None
    annotation_window_end: float | None = None
    granularity_reference: str | None = None

    def boundaries(self) -> Boundaries:
        return boundaries_from_segments(self.segments, self.fps)


# ── Prediction record ──


@dataclass
class PredictionRecord:
    """Predicted boundaries for one GT record, matched by ``id``."""

    id: str
    boundary_frames: list[int] | None = None
    boundary_seconds: list[float] | None = None
    boundary_chunks: list[tuple[int, int]] | None = None
    boundary_chunk_seconds: list[tuple[float, float]] | None = None
    segments: list[Segment] | None = None

    def boundaries(self, fps: float, as_timestamps: bool = True) -> Boundaries:
        """Resolve explicit boundaries or derive from ``segments`` (seconds only).

        With ``as_timestamps`` (the default, and what every metric uses), any
        predicted interval is reduced to its midpoint, so a prediction is always
        a set of timestamps.  Pass ``False`` to inspect raw emitted extents.
        """
        b = self._raw_boundaries(fps)
        return boundaries_to_timestamps(b) if as_timestamps else b

    def _raw_boundaries(self, fps: float) -> Boundaries:
        if self.boundary_seconds is not None:
            return Boundaries(points=list(self.boundary_seconds))
        if self.boundary_chunk_seconds is not None:
            return Boundaries(chunks=list(self.boundary_chunk_seconds))
        if self.segments is not None:
            return boundaries_from_segments(self.segments, fps)
        if self.boundary_frames is not None:
            raise ValueError("Frame index based evaluation is unreliable")
        if self.boundary_chunks is not None:
            raise ValueError("Frame index based evaluation is unreliable")
        return Boundaries()


# ── JSONL loaders ──


def _parse_segment(obj: dict, fps: float) -> Segment:
    if "start_second" in obj or "end_second" in obj:
        start_second = float(obj.get("start_second", 0.0))
        end_second = float(obj.get("end_second", start_second))
    else:
        start_second = frames_to_seconds(int(obj.get("start_frame", 0)), fps)
        end_second = frames_to_seconds(int(obj.get("end_frame", 0)), fps)
    return Segment(
        label=obj["label"],
        start_frame=int(obj.get("start_frame", seconds_to_frames(start_second, fps))),
        end_frame=int(obj.get("end_frame", seconds_to_frames(end_second, fps))),
        start_second=start_second,
        end_second=end_second,
    )


def _record_id(obj: dict) -> str:
    return obj.get("id") or f"{obj.get('video_path', '')}|{obj.get('query', '')}"


def load_gt_jsonl(path: str | Path) -> dict[str, GTRecord]:
    """Load GT JSONL into a dict keyed by record id.

    GT is never completed: it defines the evaluation window ``[T0, T1]`` (see
    :func:`evaluation_window`) and covers it by construction.  Any non-public
    metadata fields present in legacy JSONL files are ignored.
    """
    records: dict[str, GTRecord] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            fps = float(obj.get("fps", 1.0))
            rec_id = _record_id(obj)
            segs = [_parse_segment(s, fps) for s in obj.get("segments", [])]
            records[rec_id] = GTRecord(
                id=rec_id,
                fps=fps,
                num_frames=int(obj.get("num_frames", 0)),
                segments=segs,
                video_path=obj.get("video_path", ""),
                query=obj.get("query", ""),
                criterion_type=obj.get("criterion_type", "other"),
                dataset=obj.get("dataset", ""),
                clip_start_second=float(obj.get("clip_start_second", 0.0)),
                clip_end_second=obj.get("clip_end_second"),
                annotation_window_start=obj.get("annotation_window_start"),
                annotation_window_end=obj.get("annotation_window_end"),
                granularity_reference=obj.get("granularity_reference"),
            )
    return records


def load_pred_jsonl(
    path: str | Path,
    gt_records: dict[str, GTRecord] | None = None,
    completion_eps: float = DEFAULT_COMPLETION_EPS,
) -> dict[str, PredictionRecord]:
    """Load prediction JSONL into a dict keyed by record id.

    When *gt_records* is given, segment-based predictions are normalized with
    :func:`complete_partition` against each record's :func:`evaluation_window`.
    Pass ``gt_records=None`` to load raw, uncompleted predictions.
    """
    records: dict[str, PredictionRecord] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec_id = obj["id"]
            fps = float(obj.get("fps", 1.0))

            chunks = obj.get("boundary_chunks")
            chunk_seconds = obj.get("boundary_chunk_seconds")
            segs = obj.get("segments")
            assert rec_id not in records, records[rec_id]
            records[rec_id] = PredictionRecord(
                id=rec_id,
                boundary_frames=obj.get("boundary_frames"),
                boundary_seconds=obj.get("boundary_seconds"),
                boundary_chunks=[
                    (int(c[0]), int(c[1])) for c in chunks
                ]
                if chunks is not None
                else None,
                boundary_chunk_seconds=[
                    (float(c[0]), float(c[1])) for c in chunk_seconds
                ]
                if chunk_seconds is not None
                else None,
                segments=[_parse_segment(s, fps) for s in segs]
                if segs is not None
                else None,
            )

    if gt_records is not None:
        for rec_id, pr in records.items():
            gt = gt_records.get(rec_id)
            if gt is None or pr.segments is None:
                continue
            pr.segments = complete_partition(
                pr.segments,
                gt.fps,
                evaluation_window(gt),
                eps=completion_eps,
            )
    return records


def save_pred_jsonl(records: list[PredictionRecord], path: str | Path) -> None:
    """Write prediction records to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            obj: dict = {"id": r.id}
            if r.boundary_frames is not None:
                obj["boundary_frames"] = r.boundary_frames
            if r.boundary_seconds is not None:
                obj["boundary_seconds"] = r.boundary_seconds
            if r.boundary_chunks is not None:
                obj["boundary_chunks"] = [list(c) for c in r.boundary_chunks]
            if r.boundary_chunk_seconds is not None:
                obj["boundary_chunk_seconds"] = [
                    list(c) for c in r.boundary_chunk_seconds
                ]
            if r.segments is not None:
                obj["segments"] = [
                    {
                        "label": s.label,
                        "start_frame": s.start_frame,
                        "end_frame": s.end_frame,
                        "start_second": s.start_second,
                        "end_second": s.end_second,
                    }
                    for s in r.segments
                ]
            f.write(json.dumps(obj) + "\n")
