#!/usr/bin/env python3
"""Gemini-2.5-Flash direct-VLM baseline emitting standard Ego-CES prediction JSONL.

Uses the shared prompt from ``baselines/prompts/vlm_shared.txt`` with
query-only inputs (``query`` field only, never ``granularity_reference``),
Gemini Files API upload + explicit context caching (shared across criteria on
the same video), optional part splitting for very long clips, up to 5
JSON-parse/schema retries, and standard ``egoces.schema.save_pred_jsonl`` output.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from baselines.prompts import load_vlm_prompts
from baselines.vlm.chunking import (
    DEFAULT_MAX_JSON_RETRIES,
    call_with_json_retries,
    chunk_windows,
    dicts_to_schema_segments,
    fallback_empty_boundary_segments,
    merge_same_label_neighbors,
    merge_short_segments,
    segments_from_raw,
)
from egoces.schema import PredictionRecord, Segment, save_pred_jsonl

VISION_MODEL_DEFAULT = "gemini-2.5-flash"
DEFAULT_RPM = 55
VIDEO_UPLOAD_POLL_SEC = 2.0
VIDEO_UPLOAD_TIMEOUT_SEC = 600.0
DEFAULT_CACHE_TTL = "3600s"


def _build_gemini_system_instruction() -> str:
    sys_base, _ = load_vlm_prompts()
    return (
        sys_base
        + '\nFormat each JSON object with keys "start", "end" (seconds), and "label", e.g.\n'
        + '[{"start": 0.0, "end": 12.5, "label": "Coffee Brewing"}, ...]'
    )


def _build_gemini_query_prompt(
    query: str,
    start_sec: float,
    end_sec: float,
    granularity_reference: str = "",
) -> str:
    _, user_tpl = load_vlm_prompts()
    clip_len = end_sec - start_sec
    granularity_block = ""
    if granularity_reference.strip():
        granularity_block = (
            f"\nGranularity reference:\n{granularity_reference.strip()}\n"
            "Use this reference to decide which changes count as episode boundaries "
            "and which changes remain within the same episode.\n"
        )
    return (
        user_tpl.format(criterion=query)
        + granularity_block
        + f"\nConsider only the time range [{start_sec:.2f}s, {end_sec:.2f}s] "
        f"of the source video ({clip_len:.2f}s long)."
    )


def _usage_from_metadata(um: Any) -> dict[str, int | None] | None:
    if um is None:
        return None
    prompt = getattr(um, "prompt_token_count", None)
    completion = getattr(um, "candidates_token_count", None)
    total = getattr(um, "total_token_count", None)
    cached = getattr(um, "cached_content_token_count", None)
    if prompt is None and completion is None and total is not None:
        return {
            "prompt_tokens": total,
            "completion_tokens": 0,
            "total_tokens": total,
            "cached_content_tokens": 0,
        }
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cached_content_tokens": cached,
    }


@dataclass
class UsageLogger:
    """Thread-safe per-API-call token usage logger."""

    path: Path | None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _record_totals: dict[int, dict[str, int]] = field(default_factory=dict, repr=False)

    def begin_record(self, record_index: int) -> None:
        self._record_totals[record_index] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_content_tokens": 0,
        }

    def log_call(
        self,
        *,
        operation: str,
        model: str,
        record_ctx: dict[str, Any] | None,
        usage: dict[str, int | None] | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "operation": operation,
            "model": model,
            "record": record_ctx,
            "usage": usage,
        }
        if extra:
            entry["extra"] = extra
        if self.path is not None:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
        if record_ctx is not None and usage:
            idx = record_ctx.get("record_index")
            if idx is not None and idx in self._record_totals:
                totals = self._record_totals[idx]
                for key in totals:
                    val = usage.get(key)
                    if isinstance(val, int):
                        totals[key] += val

    def record_summary(self, record_index: int) -> str:
        totals = self._record_totals.get(record_index)
        if not totals or (totals["total_tokens"] == 0 and totals["prompt_tokens"] == 0):
            return ""
        parts = [f"prompt={totals['prompt_tokens']}"]
        if totals["cached_content_tokens"]:
            parts.append(f"cached={totals['cached_content_tokens']}")
        if totals["completion_tokens"]:
            parts.append(f"out={totals['completion_tokens']}")
        return "tokens: " + " ".join(parts)


@dataclass
class _VideoContext:
    file_obj: Any
    cache_name: str | None = None


def _ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not on PATH and imageio-ffmpeg not installed; "
            "install ffmpeg or `pip install imageio-ffmpeg`."
        ) from exc


def extract_subclip(
    video_path: str,
    start_sec: float,
    duration: float,
    out_path: str,
) -> None:
    """Cut ``[start_sec, start_sec + duration]`` into ``out_path`` via stream-copy."""
    ffmpeg = _ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-ss", f"{start_sec:.3f}",
            "-i", video_path,
            "-t", f"{duration:.3f}",
            "-c", "copy",
            out_path,
        ],
        check=True,
    )


class _RateLimiter:
    """Thread-safe sliding-window RPM limiter."""

    def __init__(self, rpm: int):
        self._max = rpm
        self._ts: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._ts and now - self._ts[0] >= 60:
                    self._ts.popleft()
                if len(self._ts) < self._max:
                    self._ts.append(now)
                    return
                sleep_for = 60.0 - (now - self._ts[0])
            if sleep_for > 0:
                time.sleep(sleep_for)


def _retry_api(fn, max_retries: int = 5, initial_delay: float = 2.0, max_delay: float = 60.0):
    delay = initial_delay
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            retryable = (
                "429" in msg
                or "503" in msg
                or "resource exhausted" in msg
                or "rate limit" in msg
                or "deadline" in msg
                or "internal" in msg
            )
            if not retryable or attempt == max_retries:
                raise
            wait = min(delay, max_delay)
            print(f"  API retry {attempt + 1}/{max_retries} in {wait:.0f}s: {exc}", file=sys.stderr)
            time.sleep(wait)
            delay *= 2


def _is_context_too_large(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "too large" in msg.lower()
        or "max_total_token_count" in msg
        or ("400" in msg and "token" in msg.lower())
        or "context window" in msg.lower()
    )


class GeminiClient:
    """Thin wrapper around the ``google-genai`` SDK for video segmentation."""

    def __init__(
        self,
        api_key: str,
        rpm: int = DEFAULT_RPM,
        vision_model: str = VISION_MODEL_DEFAULT,
        usage_logger: UsageLogger | None = None,
        cache_ttl: str = DEFAULT_CACHE_TTL,
        max_json_retries: int = DEFAULT_MAX_JSON_RETRIES,
    ):
        from google import genai  # noqa: F401

        self._client = genai.Client(api_key=api_key)
        self._limiter = _RateLimiter(rpm)
        self.vision_model = vision_model
        self._usage_logger = usage_logger
        self.cache_ttl = cache_ttl
        self.max_json_retries = max_json_retries
        self.created_cache_names: list[str] = []

    def _log_api_call(
        self,
        resp: Any,
        *,
        operation: str,
        model: str,
        record_ctx: dict[str, Any] | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self._usage_logger is None:
            return
        self._usage_logger.log_call(
            operation=operation,
            model=model,
            record_ctx=record_ctx,
            usage=_usage_from_metadata(getattr(resp, "usage_metadata", None)),
            extra=extra,
        )

    def delete_created_caches(self) -> None:
        for name in self.created_cache_names:
            try:
                self._client.caches.delete(name=name)
            except Exception as exc:
                print(f"  cache delete failed {name}: {exc}", file=sys.stderr)
        self.created_cache_names.clear()

    def evict_video_caches(
        self,
        video_context_cache: dict[str, _VideoContext],
        abs_video_path: str,
    ) -> None:
        prefix = f"{abs_video_path}["
        keys = [
            k for k in list(video_context_cache.keys())
            if k == abs_video_path or k.startswith(prefix)
        ]
        for k in keys:
            ctx = video_context_cache.pop(k)
            if ctx.cache_name:
                try:
                    self._client.caches.delete(name=ctx.cache_name)
                    if ctx.cache_name in self.created_cache_names:
                        self.created_cache_names.remove(ctx.cache_name)
                except Exception as exc:
                    print(f"  cache evict failed {ctx.cache_name}: {exc}", file=sys.stderr)

    def upload_video(self, video_path: str) -> Any:
        def _call_upload():
            self._limiter.wait()
            return self._client.files.upload(file=video_path)

        file_obj = _retry_api(_call_upload)
        deadline = time.monotonic() + VIDEO_UPLOAD_TIMEOUT_SEC
        while True:
            state = getattr(file_obj, "state", None)
            state_name = getattr(state, "name", str(state)).upper() if state is not None else ""
            if state_name in ("ACTIVE", ""):
                return file_obj
            if state_name == "FAILED":
                raise RuntimeError(f"Video upload FAILED: {video_path}")
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Video upload timed out after {VIDEO_UPLOAD_TIMEOUT_SEC:.0f}s: {video_path}"
                )
            time.sleep(VIDEO_UPLOAD_POLL_SEC)
            self._limiter.wait()
            file_obj = self._client.files.get(name=file_obj.name)

    def create_video_context_cache(
        self,
        file_obj: Any,
        video_path: str,
        record_ctx: dict[str, Any] | None = None,
    ) -> str | None:
        from google.genai import types

        display_name = Path(video_path).name[:40]
        sys_inst = _build_gemini_system_instruction()

        def _call():
            self._limiter.wait()
            return self._client.caches.create(
                model=self.vision_model,
                config=types.CreateCachedContentConfig(
                    display_name=display_name,
                    system_instruction=sys_inst,
                    contents=[file_obj],
                    ttl=self.cache_ttl,
                ),
            )

        try:
            cache = _retry_api(_call)
        except Exception as exc:
            print(f"  context cache create failed for {video_path}: {exc}", file=sys.stderr)
            return None
        self._log_api_call(
            cache, operation="cache_create", model=self.vision_model, record_ctx=record_ctx
        )
        self.created_cache_names.append(cache.name)
        return cache.name

    def segment_video(
        self,
        file_obj: Any,
        query: str,
        start_sec: float,
        end_sec: float,
        record_ctx: dict[str, Any] | None = None,
        cache_name: str | None = None,
        granularity_reference: str = "",
    ) -> list[dict[str, Any]]:
        """Segment video via Gemini Vision with 5-retry JSON/schema parsing."""
        from google.genai import types

        sys_inst = _build_gemini_system_instruction()
        query_prompt = _build_gemini_query_prompt(
            query, start_sec, end_sec, granularity_reference=granularity_reference
        )

        def _generate_once() -> str:
            if cache_name:
                def _call_cached():
                    self._limiter.wait()
                    return self._client.models.generate_content(
                        model=self.vision_model,
                        contents=query_prompt,
                        config=types.GenerateContentConfig(cached_content=cache_name),
                    )
                resp = _retry_api(_call_cached)
            else:
                full_prompt = sys_inst + "\n\n" + query_prompt

                def _call_uncached():
                    self._limiter.wait()
                    return self._client.models.generate_content(
                        model=self.vision_model,
                        contents=[file_obj, full_prompt],
                    )
                resp = _retry_api(_call_uncached)

            self._log_api_call(
                resp,
                operation="segment_video",
                model=self.vision_model,
                record_ctx=record_ctx,
                extra={"cached": cache_name is not None},
            )
            return (getattr(resp, "text", None) or "").strip()

        return call_with_json_retries(_generate_once, max_retries=self.max_json_retries)


def _segment_clip(
    client: Any,
    video_path: str,
    query: str,
    start_sec: float,
    end_sec: float,
    fps_input: float,
    min_seg_seconds: float,
    video_context_cache: dict[str, _VideoContext] | None,
    context_cache_enabled: bool,
    use_extract_subclip: bool = False,
    max_part_seconds: float = 0.0,
    record_ctx: dict[str, Any] | None = None,
    granularity_reference: str = "",
) -> list[dict[str, Any]]:
    clip_len = end_sec - start_sec

    if max_part_seconds > 0 and clip_len > max_part_seconds:
        windows = chunk_windows(start_sec, end_sec, max_part_seconds, overlap_seconds=0.0)
        all_segs: list[dict[str, Any]] = []
        for ps, pe in windows:
            part_segs = _segment_clip(
                client=client,
                video_path=video_path,
                query=query,
                start_sec=ps,
                end_sec=pe,
                fps_input=fps_input,
                min_seg_seconds=min_seg_seconds,
                video_context_cache=video_context_cache,
                context_cache_enabled=context_cache_enabled,
                use_extract_subclip=True,
                max_part_seconds=0.0,
                record_ctx=record_ctx,
                granularity_reference=granularity_reference,
            )
            offset = ps - start_sec
            for s in part_segs:
                s["start_second"] = round(s["start_second"] + offset, 2)
                s["end_second"] = round(s["end_second"] + offset, 2)
                s["start_frame"] = int(round(s["start_second"] * fps_input))
                s["end_frame"] = int(round(s["end_second"] * fps_input))
            all_segs.extend(part_segs)
        return merge_same_label_neighbors(all_segs)

    if use_extract_subclip:
        cache_key = f"{video_path}[{start_sec:.3f},{end_sec:.3f}]"
        prompt_start, prompt_end = 0.0, clip_len
    else:
        cache_key = video_path
        prompt_start, prompt_end = start_sec, end_sec

    ctx: _VideoContext | None = None
    if video_context_cache is not None and cache_key in video_context_cache:
        ctx = video_context_cache[cache_key]
    else:
        if use_extract_subclip:
            with tempfile.TemporaryDirectory(prefix="gemini_clip_") as tmp:
                subclip_path = os.path.join(tmp, "subclip.mp4")
                extract_subclip(video_path, start_sec, clip_len, subclip_path)
                file_obj = client.upload_video(subclip_path)
        else:
            file_obj = client.upload_video(video_path)
        cache_name: str | None = None
        if context_cache_enabled:
            cache_name = client.create_video_context_cache(
                file_obj, video_path, record_ctx=record_ctx
            )
        ctx = _VideoContext(file_obj=file_obj, cache_name=cache_name)
        if video_context_cache is not None:
            video_context_cache[cache_key] = ctx

    assert ctx is not None
    try:
        kwargs: dict[str, Any] = {
            "record_ctx": record_ctx,
            "cache_name": ctx.cache_name,
        }
        if granularity_reference:
            kwargs["granularity_reference"] = granularity_reference
        raw = client.segment_video(
            ctx.file_obj,
            query,
            prompt_start,
            prompt_end,
            **kwargs,
        )
    except Exception as exc:
        if _is_context_too_large(exc) and clip_len > 60:
            if video_context_cache is not None:
                video_context_cache.pop(cache_key, None)
            return _segment_clip(
                client=client,
                video_path=video_path,
                query=query,
                start_sec=start_sec,
                end_sec=end_sec,
                fps_input=fps_input,
                min_seg_seconds=min_seg_seconds,
                video_context_cache=video_context_cache,
                context_cache_enabled=context_cache_enabled,
                use_extract_subclip=True,
                max_part_seconds=clip_len / 2.0,
                record_ctx=record_ctx,
                granularity_reference=granularity_reference,
            )
        raise

    segments = segments_from_raw(
        raw,
        window_start=start_sec,
        window_end=end_sec,
        clip_start=start_sec,
        fps_input=fps_input,
        prompt_start=prompt_start,
        accept_clip_relative=True,
    )
    segments.sort(key=lambda s: s["start_second"])
    segments = merge_short_segments(segments, min_seg_seconds)
    segments = merge_same_label_neighbors(segments)
    return segments


def process_record(
    record: dict[str, Any],
    video_root: Path,
    client: Any,
    min_seg_seconds: float,
    video_context_cache: dict[str, _VideoContext] | None = None,
    context_cache_enabled: bool = True,
    extract_subclip_flag: bool = False,
    max_part_seconds: float = 0.0,
    record_index: int = 0,
    include_granularity_reference: bool = False,
) -> tuple[PredictionRecord, bool]:
    """Process one record; on parse/schema exhaustion emit zero-boundary fallback."""
    rec_id = str(record.get("id") or f"{record.get('video_path', '')}|{record.get('query', '')}")
    rel_video = record["video_path"]
    video_path = (video_root / rel_video).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    fps_input = float(record.get("fps") or 30.0)
    num_frames = int(record.get("num_frames") or 0)
    duration = num_frames / fps_input if fps_input > 0 and num_frames > 0 else 0.0
    start_sec = float(record.get("clip_start_second") or 0.0)
    end_sec_raw = record.get("clip_end_second")
    end_sec = float(end_sec_raw) if end_sec_raw is not None else start_sec + duration
    clip_len = end_sec - start_sec
    # Query-only input by default (granularity_reference only when explicitly enabled for ablation).
    query = str(record["query"])
    gran_ref = str(record.get("granularity_reference") or "") if include_granularity_reference else ""

    record_ctx = {
        "record_id": rec_id,
        "video_path": rel_video,
        "query": query,
        "record_index": record_index,
    }
    try:
        seg_dicts = _segment_clip(
            client=client,
            video_path=str(video_path),
            query=query,
            start_sec=start_sec,
            end_sec=end_sec,
            fps_input=fps_input,
            min_seg_seconds=min_seg_seconds,
            video_context_cache=video_context_cache,
            context_cache_enabled=context_cache_enabled,
            use_extract_subclip=extract_subclip_flag,
            max_part_seconds=max_part_seconds,
            record_ctx=record_ctx,
            granularity_reference=gran_ref,
        )
        if not seg_dicts:
            return PredictionRecord(id=rec_id, segments=fallback_empty_boundary_segments(clip_len, fps_input)), False
        return PredictionRecord(id=rec_id, segments=dicts_to_schema_segments(seg_dicts, fps_input)), True
    except ValueError as exc:
        print(f"  invalid JSON/schema after retries for id={rec_id}: {exc}", file=sys.stderr)
        return PredictionRecord(id=rec_id, segments=fallback_empty_boundary_segments(clip_len, fps_input)), False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Input JSONL (GT / VideoQueryRecord schema).")
    p.add_argument("--output", required=True, help="Output Ego-CES prediction JSONL.")
    p.add_argument("--video-root", required=True, help="Root directory for relative video_path entries.")
    p.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY"), help="Gemini API key (default: $GEMINI_API_KEY).")
    p.add_argument("--vision-model", default=VISION_MODEL_DEFAULT)
    p.add_argument("--min-segment-seconds", type=float, default=2.0)
    p.add_argument("--extract-subclip", action="store_true")
    p.add_argument("--max-part-seconds", type=float, default=0.0)
    p.add_argument("--max-json-retries", type=int, default=DEFAULT_MAX_JSON_RETRIES)
    p.add_argument("--rpm", type=int, default=DEFAULT_RPM)
    p.add_argument("--usage-log", default=None)
    p.add_argument("--no-context-cache", action="store_true")
    p.add_argument("--cache-ttl", default=DEFAULT_CACHE_TTL)
    p.add_argument("--no-cache-cleanup", action="store_true")
    p.add_argument(
        "--include-granularity-reference",
        action="store_true",
        help="Ablation only: include granularity_reference in the prompt (default: off, query-only).",
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip", type=int, default=0)
    args = p.parse_args(argv)

    if not args.api_key:
        print("ERROR: --api-key or $GEMINI_API_KEY required", file=sys.stderr)
        return 1

    video_root = Path(args.video_root).resolve()
    if not video_root.exists():
        print(f"ERROR: --video-root does not exist: {video_root}", file=sys.stderr)
        return 1

    output_path = Path(args.output)
    usage_log_path = (
        Path(args.usage_log)
        if args.usage_log
        else output_path.with_name(output_path.stem + ".usage.jsonl")
    )
    usage_logger = UsageLogger(path=usage_log_path)

    client = GeminiClient(
        api_key=args.api_key,
        rpm=args.rpm,
        vision_model=args.vision_model,
        usage_logger=usage_logger,
        cache_ttl=args.cache_ttl,
        max_json_retries=args.max_json_retries,
    )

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

    context_cache_enabled = not args.no_context_cache
    cache_cleanup = not args.no_cache_cleanup
    video_context_cache: dict[str, _VideoContext] = {}
    video_last_record: dict[str, int] = {}
    if cache_cleanup:
        for j, r in enumerate(records):
            video_last_record[str((video_root / r["video_path"]).resolve())] = j

    preds: list[PredictionRecord] = []
    n_invalid = 0
    n_fail = 0
    try:
        for i, rec in enumerate(records):
            t0 = time.monotonic()
            usage_logger.begin_record(i)
            try:
                pred, valid = process_record(
                    rec,
                    video_root=video_root,
                    client=client,
                    min_seg_seconds=args.min_segment_seconds,
                    video_context_cache=video_context_cache,
                    context_cache_enabled=context_cache_enabled,
                    extract_subclip_flag=args.extract_subclip,
                    max_part_seconds=args.max_part_seconds,
                    record_index=i,
                    include_granularity_reference=args.include_granularity_reference,
                )
                preds.append(pred)
                if not valid:
                    n_invalid += 1
                elapsed = time.monotonic() - t0
                summary = usage_logger.record_summary(i)
                print(
                    f"[{i + 1}/{len(records)}] {pred.id[:12]} -> "
                    f"{len(pred.segments or [])} segs ({elapsed:.1f}s{', ' + summary if summary else ''})",
                    file=sys.stderr,
                )
            except Exception as exc:
                n_fail += 1
                print(f"[{i + 1}/{len(records)}] FAILED id={rec.get('id')}: {exc}", file=sys.stderr)
            finally:
                if video_last_record:
                    abs_video = str((video_root / rec["video_path"]).resolve())
                    if video_last_record.get(abs_video) == i:
                        client.evict_video_caches(video_context_cache, abs_video)
    finally:
        if cache_cleanup:
            client.delete_created_caches()

    save_pred_jsonl(preds, output_path)
    print(f"Done. ok={len(preds)} invalid={n_invalid} fail={n_fail} -> {output_path}", file=sys.stderr)
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
