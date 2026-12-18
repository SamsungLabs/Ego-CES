"""Shared VLM chunking, JSON retry parsing, timestamp offsetting, and merging.

Implements the exact post-processing shared across chunked and whole-clip VLM
baselines:
  1. Split ``[start_sec, end_sec]`` into windows (when ``chunk_seconds > 0``).
  2. Retry model response parsing/schema validation up to ``max_retries`` (5) times.
  3. Offset chunk-relative timestamps to clip-relative seconds, clamp, and convert.
  4. Merge short segments (< ``min_seg_seconds``) into neighbors, then merge
     adjacent episodes sharing the same state label across chunk boundaries.
  5. Convert to ``egoces.schema.Segment`` objects (or emit a single full-clip
     fallback segment with zero internal boundaries when retries are exhausted).
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from egoces.schema import Segment, seconds_to_frames

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

DEFAULT_MAX_JSON_RETRIES = 5


def chunk_windows(
    start_sec: float,
    end_sec: float,
    chunk_seconds: float,
    overlap_seconds: float = 0.0,
) -> list[tuple[float, float]]:
    """Split ``[start_sec, end_sec]`` into ``chunk_seconds``-long windows.

    Windows advance by ``chunk_seconds - overlap_seconds`` and the final window
    is clamped to ``end_sec``. Returns a single full-clip window when
    ``chunk_seconds <= 0`` or the clip already fits in one chunk.
    """
    total = end_sec - start_sec
    if chunk_seconds is None or chunk_seconds <= 0 or total <= chunk_seconds:
        return [(start_sec, end_sec)]
    step = max(chunk_seconds - max(overlap_seconds, 0.0), 1e-3)
    windows: list[tuple[float, float]] = []
    t = start_sec
    while t < end_sec - 1e-6:
        w_end = min(t + chunk_seconds, end_sec)
        windows.append((t, w_end))
        if w_end >= end_sec:
            break
        t += step
    return windows


def parse_json_segments(text: str) -> list[dict[str, Any]]:
    """Parse and schema-validate a VLM JSON segment array.

    Tolerates markdown code fences and extracts the top-level ``[...]`` slice if
    surrounding commentary is present. Requires a non-empty list of dicts where
    every item has numeric ``start`` / ``end`` and a ``label`` field.
    """
    if not text or not text.strip():
        raise ValueError("Empty response from VLM")
    candidate = text.strip()
    fence_match = _JSON_FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("[")
        end = candidate.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"Could not find JSON array in response: {text[:200]!r}")
        data = json.loads(candidate[start:end + 1])

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Expected non-empty JSON array, got: {text[:200]!r}")

    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"Segment item must be an object, got {type(item).__name__}")
        if "start" not in item or "end" not in item or "label" not in item:
            raise ValueError(f"Segment missing required keys (start/end/label): {item!r}")
        try:
            float(item["start"])
            float(item["end"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric segment bounds: {item!r}") from exc
    return data


def call_with_json_retries(
    generate_fn: Callable[[], str],
    max_retries: int = DEFAULT_MAX_JSON_RETRIES,
) -> list[dict[str, Any]]:
    """Invoke ``generate_fn`` and parse JSON segments, retrying up to ``max_retries`` times.

    Runs ``1 + max_retries`` total attempts (1 initial attempt + up to 5 retries
    by default). Re-raises the final error if every attempt fails parsing/schema
    validation.
    """
    last_exc: Exception | None = None
    for _attempt in range(max_retries + 1):
        try:
            raw_text = generate_fn()
            return parse_json_segments(raw_text)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def segments_from_raw(
    raw: list[dict[str, Any]],
    window_start: float,
    window_end: float,
    clip_start: float,
    fps_input: float,
    prompt_start: float = 0.0,
    accept_clip_relative: bool = False,
) -> list[dict[str, Any]]:
    """Convert one chunk's raw ``{start, end, label}`` into clip-relative segment dicts."""
    window_len = window_end - window_start
    offset = window_start - clip_start
    parsed: list[tuple[float, float, str]] = []
    for s in raw:
        try:
            st = float(s["start"])
            en = float(s["end"])
            label = str(s.get("label", "Unknown")).strip().strip('"').strip("'")[:80] or "Unknown"
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed segment: {s!r}") from exc
        parsed.append((st, en, label))

    if not parsed:
        return []

    # Decide once per response whether timestamps are file-absolute (starting near
    # prompt_start) vs clip-relative (starting near 0) to avoid folding later
    # clip-relative segments backward onto earlier ones.
    subtract_prompt = (
        accept_clip_relative
        and prompt_start > 0.0
        and min(st for st, _, _ in parsed) + 0.5 >= prompt_start
    )

    out: list[dict[str, Any]] = []
    for st, en, label in parsed:
        if subtract_prompt:
            st_rel = st - prompt_start
            en_rel = en - prompt_start
        else:
            st_rel, en_rel = st, en

        st_rel = max(0.0, st_rel)
        en_rel = min(en_rel, window_len)
        if en_rel <= st_rel:
            continue
        cs = offset + st_rel
        ce = offset + en_rel
        out.append({
            "label": label,
            "start_second": round(cs, 2),
            "end_second": round(ce, 2),
            "start_frame": int(round(cs * fps_input)),
            "end_frame": int(round(ce * fps_input)),
        })
    return out


def merge_short_segments(segs: list[dict[str, Any]], min_seconds: float) -> list[dict[str, Any]]:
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
                prev = out[i - 1]
                nxt = out[i + 1]
                if prev["label"] == s["label"]:
                    prev["end_second"] = s["end_second"]
                    prev["end_frame"] = s["end_frame"]
                elif nxt["label"] == s["label"]:
                    nxt["start_second"] = s["start_second"]
                    nxt["start_frame"] = s["start_frame"]
                else:
                    prev_len = prev["end_second"] - prev["start_second"]
                    nxt_len = nxt["end_second"] - nxt["start_second"]
                    if prev_len >= nxt_len:
                        prev["end_second"] = s["end_second"]
                        prev["end_frame"] = s["end_frame"]
                    else:
                        nxt["start_second"] = s["start_second"]
                        nxt["start_frame"] = s["start_frame"]
                out.pop(i)
            changed = True
            break
    return out


def merge_same_label_neighbors(segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive segments that share the exact same label."""
    merged: list[dict[str, Any]] = []
    for s in segs:
        if merged and merged[-1]["label"] == s["label"]:
            merged[-1]["end_second"] = s["end_second"]
            merged[-1]["end_frame"] = s["end_frame"]
        else:
            merged.append(dict(s))
    return merged


def dicts_to_schema_segments(segs: list[dict[str, Any]], fps_input: float) -> list[Segment]:
    """Convert segment dicts to ``egoces.schema.Segment`` objects."""
    out: list[Segment] = []
    for s in segs:
        st = float(s["start_second"])
        en = float(s["end_second"])
        out.append(
            Segment(
                label=str(s["label"]),
                start_frame=int(s.get("start_frame", seconds_to_frames(st, fps_input))),
                end_frame=int(s.get("end_frame", seconds_to_frames(en, fps_input))),
                start_second=st,
                end_second=en,
            )
        )
    return out


def fallback_empty_boundary_segments(clip_len: float, fps_input: float) -> list[Segment]:
    """Single full-clip segment producing zero internal boundaries (F1=0)."""
    end_s = round(max(clip_len, 0.0), 2)
    return [
        Segment(
            label="Unknown",
            start_frame=0,
            end_frame=seconds_to_frames(end_s, fps_input),
            start_second=0.0,
            end_second=end_s,
        )
    ]


def stitch_chunk_segments(
    chunk_results: list[tuple[tuple[float, float], list[dict[str, Any]]]],
    clip_start: float,
    fps_input: float,
    min_seg_seconds: float = 0.0,
) -> list[Segment]:
    """Offset, sort, short-merge, and same-label-merge per-chunk raw predictions."""
    all_segs: list[dict[str, Any]] = []
    for (w_start, w_end), raw in chunk_results:
        all_segs.extend(segments_from_raw(raw, w_start, w_end, clip_start, fps_input))
    all_segs.sort(key=lambda s: s["start_second"])
    all_segs = merge_short_segments(all_segs, min_seg_seconds)
    all_segs = merge_same_label_neighbors(all_segs)
    return dicts_to_schema_segments(all_segs, fps_input)
