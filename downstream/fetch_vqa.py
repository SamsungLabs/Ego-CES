"""Build the 3-video, 210-question SuperMemory-VQA subset from Hugging Face.

Downloads ``data/json/all_qa.json`` (and optionally the 3 selected MP4 recordings)
from ``OSU-AIoT-MLSys-Lab/SuperMemory-VQA`` without hardcoded local paths.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

SUPERMEMORY_HF_REPO = "OSU-AIoT-MLSys-Lab/SuperMemory-VQA"
HF_QA_FILE = "data/json/all_qa.json"


def _hf_video_file(video_id: str) -> str:
    person = "_".join(video_id.split("_", 2)[:2])
    return f"data/video/{person}/{video_id}.mp4"


def _fetch(repo_id: str, remote: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "`pip install huggingface_hub` to download SuperMemory-VQA automatically."
        ) from exc

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / ".hf_staging"
    print(f"[supermemory] downloading {remote} -> {dest}", flush=True)
    try:
        src = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=remote,
            local_dir=str(staging),
        )
    except Exception as exc:
        raise SystemExit(
            f"[supermemory] failed to download {remote} from {repo_id}: {exc}\n"
            "Accept the dataset terms on Hugging Face and run `hf auth login`."
        ) from exc
    os.replace(src, dest)
    shutil.rmtree(staging, ignore_errors=True)
    return dest


def build_records(items: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter to single-video, non-audio, non-conversational answerable questions."""
    records: list[dict[str, Any]] = []
    n_unans = n_conv = n_noev = n_multivideo = n_audio = n_skip = 0

    for e in items:
        skill = (e.get("metadata") or {}).get("skill")
        if not e.get("is_answerable"):
            n_unans += 1
            continue
        if skill == "conversational_memory":
            n_conv += 1
            continue
        ev = (e.get("answer_evidence") or {}).get("evidence_list") or []
        if not ev:
            n_noev += 1
            continue
        if len({s.get("video_id") for s in ev}) != 1:
            n_multivideo += 1
            continue
        mods: set[str] = set()
        for s in ev:
            mods |= set(s.get("modalities", []))
        if "Audio" in mods:
            n_audio += 1
            continue
        try:
            spans = [
                {
                    "start": float(s["time_span"]["start_time"]),
                    "end": float(s["time_span"]["end_time"]),
                }
                for s in ev
            ]
            rec = {
                "question_id": str(e["question_id"]),
                "category": skill,
                "video_id": ev[0]["video_id"],
                "question": e["question"],
                "choices": e["choices"],
                "correct_idx": int(e["correct_option_index"]),
                "choice_types": e["choice_types"],
                "evidence_spans": spans,
                "evidence_modalities": sorted(mods),
                "subject": e.get("subject"),
            }
        except (KeyError, ValueError, TypeError):
            n_skip += 1
            continue
        records.append(rec)

    stats = {
        "n_total": len(items),
        "n_excluded_unanswerable": n_unans,
        "n_excluded_conversational": n_conv,
        "n_excluded_no_answer_evidence": n_noev,
        "n_excluded_multi_video": n_multivideo,
        "n_excluded_requires_audio": n_audio,
        "n_skipped_malformed": n_skip,
        "n_kept": len(records),
    }
    return records, stats


def select_top_videos(
    records: Sequence[dict[str, Any]],
    top_k_videos: int = 3,
) -> list[dict[str, Any]]:
    """Keep questions belonging to the ``top_k_videos`` recordings by question count."""
    by_video: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for r in records:
        by_video.setdefault(str(r["video_id"]), []).append(r)
    top = sorted(by_video.items(), key=lambda kv: len(kv[1]), reverse=True)[:top_k_videos]
    return [r for _, qs in top for r in qs]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-repo", default=SUPERMEMORY_HF_REPO)
    ap.add_argument("--all-qa", default="workdirs/supermemory/all_qa.json", help="Local path to all_qa.json (downloaded if absent).")
    ap.add_argument("--out", default="workdirs/supermemory/supermemory_subset.jsonl")
    ap.add_argument("--video-dir", default="workdirs/supermemory/videos")
    ap.add_argument("--top-k-videos", type=int, default=3)
    ap.add_argument("--skip-videos", action="store_true")
    args = ap.parse_args(argv)

    qa_path = _fetch(args.hf_repo, HF_QA_FILE, Path(args.all_qa).resolve())
    raw = json.loads(qa_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else list(raw.values())

    records, stats = build_records(items)
    subset = select_top_videos(records, top_k_videos=args.top_k_videos)
    if not subset:
        raise SystemExit("[supermemory] no usable questions after filtering.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in subset:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[supermemory] wrote {len(subset)} questions ({stats['n_kept']} eligible total) -> {out_path}")

    if not args.skip_videos:
        vdir = Path(args.video_dir).resolve()
        for vid in sorted({str(r["video_id"]) for r in subset}):
            _fetch(args.hf_repo, _hf_video_file(vid), vdir / f"{vid}.mp4")
        print(f"[supermemory] videos ready under {vdir}")


if __name__ == "__main__":
    main()
