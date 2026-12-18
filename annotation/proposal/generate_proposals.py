"""Gemini schema-constrained JSON proposal generator for Ego-CES.

Reads dataset narrations (HD-EPIC pickle, EgoLife SRT, or Nymeria 3-tier CSVs),
formats the shared system and user prompt templates, and calls Gemini with
schema-constrained JSON output at temperature 1.5.

The Gemini API key is read strictly from the ``GEMINI_API_KEY`` environment
variable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

try:
    from .narrations import (
        NarrationSegment,
        clip_segments,
        format_source_segments,
        load_narrations,
    )
except ImportError:  # pragma: no cover - direct script execution fallback
    from narrations import (  # type: ignore[no-redef]
        NarrationSegment,
        clip_segments,
        format_source_segments,
        load_narrations,
    )

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_SYSTEM_PROMPT_PATH = PROMPTS_DIR / "system_prompt.txt"
DEFAULT_USER_PROMPT_PATH = PROMPTS_DIR / "user_prompt.txt"

DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_TEMPERATURE = 1.5
_ID_NAMESPACE = uuid.UUID("a3f1c2d4-5b6e-7890-abcd-ef1234567890")


class ProposalChunk(BaseModel):
    """Schema-constrained temporal chunk returned by Gemini."""

    start_second: float
    end_second: float
    value: str


class ProposalCriterion(BaseModel):
    """Schema-constrained criterion + draft partition returned by Gemini."""

    query: str
    granularity_reference: str | None = None
    segments: list[ProposalChunk]


def make_record_id(dataset: str, video_path: str, query: str, clip_start: float) -> str:
    """Deterministic UUID5 matching the Ego-CES record ID convention."""
    key = f"{dataset}|{video_path}|{query}|{clip_start:.6f}"
    return str(uuid.uuid5(_ID_NAMESPACE, key))


def load_prompt_templates(
    system_path: Path = DEFAULT_SYSTEM_PROMPT_PATH,
    user_path: Path = DEFAULT_USER_PROMPT_PATH,
) -> tuple[str, str]:
    """Load the system prompt and user prompt template from disk."""
    return (
        system_path.read_text(encoding="utf-8").strip(),
        user_path.read_text(encoding="utf-8").strip(),
    )


def render_user_prompt(
    template: str,
    *,
    segments: list[NarrationSegment],
    clip_start_second: float,
    clip_end_second: float,
    num_frames: int,
    already_seen_queries: list[str] | None = None,
) -> str:
    """Fill all placeholders in ``prompts/user_prompt.txt``."""
    duration = clip_end_second - clip_start_second
    seen = [q.strip() for q in (already_seen_queries or []) if q and q.strip()]
    seen_text = "\n".join(f"- {q}" for q in seen) if seen else "(none yet)"
    replacements = {
        "{{CLIP_START}}": f"{clip_start_second:.2f}",
        "{{CLIP_END}}": f"{clip_end_second:.2f}",
        "{{DURATION}}": f"{duration:.2f}",
        "{{NUM_FRAMES}}": str(num_frames),
        "{{SOURCE_SEGMENTS}}": format_source_segments(segments),
        "{{ALREADY_SEEN_QUERIES}}": seen_text,
    }
    rendered = template
    for placeholder, val in replacements.items():
        rendered = rendered.replace(placeholder, val)
    return rendered


def get_gemini_api_key() -> str:
    """Read the Gemini API key strictly from ``GEMINI_API_KEY``."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY before running proposal generation."
        )
    return key


def call_gemini_proposals(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    api_key: str | None = None,
) -> list[ProposalCriterion]:
    """Call Gemini with schema-constrained JSON output for proposal generation."""
    from google import genai
    from google.genai import types as genai_types

    resolved_key = api_key if api_key is not None else get_gemini_api_key()
    client = genai.Client(api_key=resolved_key)
    config = genai_types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=list[ProposalCriterion],
    )
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=config,
    )
    raw = (response.text or "").strip()
    if not raw:
        raise RuntimeError("Gemini returned an empty response")
    data = json.loads(raw)
    if isinstance(data, dict):
        for k in ("criteria", "queries", "results"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array of criteria, got {type(data).__name__}")
    return [ProposalCriterion.model_validate(item) for item in data]


def proposals_to_records(
    proposals: list[ProposalCriterion],
    *,
    dataset: str,
    video_path: str,
    fps: float,
    num_frames: int,
    clip_start_second: float,
    clip_end_second: float | None,
    split: str = "test",
) -> list[dict[str, Any]]:
    """Convert Gemini proposal objects into Ego-CES JSONL record dicts."""
    records: list[dict[str, Any]] = []
    for item in proposals:
        query = item.query.strip()
        if not query or not item.segments:
            continue
        gref = (item.granularity_reference or "").strip() or None
        segs_out = [
            {
                "label": chunk.value.strip(),
                "start_second": round(float(chunk.start_second), 2),
                "end_second": round(float(chunk.end_second), 2),
                "start_frame": round(float(chunk.start_second) * fps),
                "end_frame": round(float(chunk.end_second) * fps),
            }
            for chunk in item.segments
        ]
        records.append(
            {
                "id": make_record_id(dataset, video_path, query, clip_start_second),
                "dataset": dataset,
                "video_path": video_path,
                "query": query,
                "granularity_reference": gref,
                "criterion_type": "other",
                "fps": fps,
                "num_frames": num_frames,
                "clip_start_second": clip_start_second,
                "clip_end_second": clip_end_second,
                "segments": segs_out,
                "split": split,
            }
        )
    return records


def generate_proposals_for_clip(
    *,
    dataset: str,
    video_path: str,
    segments: list[NarrationSegment],
    clip_start_second: float = 0.0,
    clip_end_second: float | None = None,
    already_seen_queries: list[str] | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    split: str = "test",
    system_prompt_path: Path = DEFAULT_SYSTEM_PROMPT_PATH,
    user_prompt_path: Path = DEFAULT_USER_PROMPT_PATH,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Render prompts and (unless ``dry_run``) generate JSONL proposal records."""
    if not segments:
        return []
    fps = segments[0].fps
    resolved_end = (
        clip_end_second if clip_end_second is not None else max(s.end_second for s in segments)
    )
    clipped = clip_segments(segments, clip_start_second, resolved_end)
    if not clipped:
        return []

    duration = resolved_end - clip_start_second
    num_frames = round(duration * fps)
    system_prompt, user_template = load_prompt_templates(system_prompt_path, user_prompt_path)
    user_prompt = render_user_prompt(
        user_template,
        segments=clipped,
        clip_start_second=clip_start_second,
        clip_end_second=resolved_end,
        num_frames=num_frames,
        already_seen_queries=already_seen_queries,
    )
    if dry_run:
        return [{"video_path": video_path, "system_prompt": system_prompt, "user_prompt": user_prompt}]

    proposals = call_gemini_proposals(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model,
        temperature=temperature,
    )
    return proposals_to_records(
        proposals,
        dataset=dataset,
        video_path=video_path,
        fps=fps,
        num_frames=num_frames,
        clip_start_second=clip_start_second,
        clip_end_second=clip_end_second,
        split=split,
    )


def _load_seen_queries(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    seen: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            q = str(json.loads(line).get("query", "")).strip()
            if q and q not in seen:
                seen.append(q)
        except json.JSONDecodeError:
            continue
    return seen


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate Ego-CES machine proposals from source narrations via Gemini."
    )
    p.add_argument(
        "--dataset",
        required=True,
        choices=["hd_epic", "egolife", "nymeria"],
        help="Source dataset format.",
    )
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to narration file or dataset root directory.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (required unless --dry-run).",
    )
    p.add_argument("--video-id", default=None, help="Optional HD-EPIC video_id filter.")
    p.add_argument("--video-path", default=None, help="Optional relative video_path override.")
    p.add_argument("--clip-start", type=float, default=0.0, help="Clip start time in seconds.")
    p.add_argument("--clip-end", type=float, default=None, help="Clip end time in seconds.")
    p.add_argument("--fps", type=float, default=None, help="Override dataset default FPS.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name.")
    p.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling temperature (default: 1.5).",
    )
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument(
        "--already-seen",
        type=Path,
        default=None,
        help="Optional existing JSONL file used to seed already-seen queries.",
    )
    p.add_argument(
        "--diversity-window",
        type=int,
        default=30,
        help="Maximum number of recent queries included in the diversity prompt.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Render prompts and print them without calling Gemini.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dry_run and args.output is None:
        raise SystemExit("--output is required unless --dry-run is set")

    by_video = load_narrations(
        args.dataset,
        args.input,
        video_id=args.video_id,
        video_path=args.video_path,
        fps=args.fps,
    )
    seen_queries = _load_seen_queries(args.already_seen)
    all_records: list[dict[str, Any]] = []

    for vpath, segs in by_video.items():
        recs = generate_proposals_for_clip(
            dataset=args.dataset,
            video_path=vpath,
            segments=segs,
            clip_start_second=args.clip_start,
            clip_end_second=args.clip_end,
            already_seen_queries=seen_queries[-args.diversity_window :] if seen_queries else [],
            model=args.model,
            temperature=args.temperature,
            split=args.split,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            for item in recs:
                print(f"=== {item['video_path']} ===")
                print(item["user_prompt"])
        else:
            for r in recs:
                if r["query"] not in seen_queries:
                    seen_queries.append(r["query"])
            all_records.extend(recs)

    if not args.dry_run and args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(all_records)} proposal record(s) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
