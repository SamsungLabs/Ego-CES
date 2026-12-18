"""Offline episodic-memory builders for the SuperMemory-VQA downstream benchmark.

Implements all memory construction policies compared in Section 7 / Appendix E
with exact algorithmic parity to the reference pipeline:
  - M_uni: uniform chunk-center sampling
  - M_vis: unconditional 2B k-means medoids (seed=0)
  - M_dense: every frame of the 0.5 fps retrieval cache
  - Algorithm 1: greedy episode-to-budget allocator supporting both human episode
    JSONL files and predicted Ego-CES JSONL files (via egoces.schema.load_pred_jsonl)
  - M_evid: need-first dataset-evidence oracle (oracle_evid)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from egoces.schema import (
    BACKGROUND_LABEL,
    GTRecord,
    PredictionRecord,
    episodes_from_segments,
    load_gt_jsonl,
    load_pred_jsonl,
)

DEFAULT_BUDGET = 80
DEFAULT_SEED = 0
DEFAULT_SUBSET_PATH = Path(__file__).resolve().parent / "supermemory_subset.jsonl"
DEFAULT_HUMAN_EPISODES_PATH = Path(__file__).resolve().parent / "human_episodes.jsonl"


# ── Uniform & dense baselines ─────────────────────────────────────────────────


def uniform_centers(start: float, end: float, n: int) -> list[float]:
    """Return ``n`` chunk-centers of ``[start, end]`` (never the endpoints)."""
    if n <= 0 or end <= start:
        return []
    step = (end - start) / n
    return [start + (i + 0.5) * step for i in range(n)]


def build_uniform_memory(
    duration: float,
    budget: int = DEFAULT_BUDGET,
    start: float = 0.0,
) -> list[float]:
    """Build ``M_uni``: ``budget`` uniform chunk centers rounded to 1 ms."""
    return [round(t, 3) for t in uniform_centers(start, duration, budget)]


def dense_memory(
    duration: float,
    fps: float = 1.0,
    start: float = 0.0,
) -> list[float]:
    """Build ``M_dense``: frames sampled uniformly at ``fps`` (default 1.0 fps)."""
    if fps <= 0 or duration <= start:
        return []
    n = int(math.floor((duration - start) * fps))
    if n <= 0:
        return [round(float(start), 3)]
    return [round(start + i / fps, 3) for i in range(n)]


# ── Visual clustering (M_vis) ─────────────────────────────────────────────────


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    return arr / norms


def kmeans_medoids_from_embeddings(
    emb: np.ndarray,
    t_center: Sequence[float] | np.ndarray,
    budget: int = DEFAULT_BUDGET,
    seed: int = DEFAULT_SEED,
) -> list[float]:
    """Select ``budget`` k-means medoids from precomputed unconditional embeddings.

    ``emb`` is L2-normalized here exactly once (in float32), like the original
    pipeline; :func:`load_frame_embedding_cache` returns the raw cache values.

    Matches ``kmean_memory.kmeans_medoids``: runs ``KMeans(n_clusters=budget,
    random_state=seed, n_init=10)``, selects the real frame closest to each
    centroid, and tops up any shortfall (due to empty clusters or shared medoids)
    with frames having minimum max-cosine similarity to already kept frames.
    """
    if budget <= 0:
        return []
    t_arr = np.asarray(t_center, dtype=np.float64)
    if t_arr.size == 0:
        return []
    if len(t_arr) <= budget:
        return [round(float(t), 3) for t in sorted(t_arr)]

    from sklearn.cluster import KMeans

    norm_emb = _l2_normalize_rows(emb)
    km = KMeans(n_clusters=budget, random_state=seed, n_init=10).fit(norm_emb)
    picked: set[int] = set()
    for c in range(budget):
        members = np.where(km.labels_ == c)[0]
        if members.size == 0:
            continue
        d = np.linalg.norm(norm_emb[members] - km.cluster_centers_[c], axis=1)
        picked.add(int(members[int(np.argmin(d))]))

    while len(picked) < budget:
        kept = np.array(sorted(picked), dtype=np.int64)
        sim = norm_emb @ norm_emb[kept].T
        sim[kept] = 1.0
        picked.add(int(np.argmin(sim.max(axis=1))))

    return [round(float(t), 3) for t in sorted(t_arr[sorted(picked)])]


def load_frame_embedding_cache(
    video_id: str,
    frame_emb_dir: str | Path,
    template: str = "{video_id}__frames_retrieval.npz",
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(raw float32 embeddings, center timestamps)`` from an ``.npz`` cache."""
    path = Path(frame_emb_dir) / template.format(video_id=video_id)
    if not path.exists():
        raise FileNotFoundError(f"Frame embedding cache not found for {video_id}: {path}")
    d = np.load(path, allow_pickle=True)
    emb = np.asarray(d["emb"], dtype=np.float32)
    t_center = d["t_center"].astype(np.float32)
    return emb, t_center


def kmeans_medoids(
    video_id: str,
    frame_emb_dir: str | Path,
    budget: int = DEFAULT_BUDGET,
    seed: int = DEFAULT_SEED,
    template: str = "{video_id}__frames_retrieval.npz",
) -> list[float]:
    """Build ``M_vis`` for ``video_id`` from a cached unconditional embedding file."""
    emb, t_center = load_frame_embedding_cache(video_id, frame_emb_dir, template=template)
    return kmeans_medoids_from_embeddings(emb, t_center, budget=budget, seed=seed)


# ── Algorithm 1: Greedy episode-to-budget allocator ───────────────────────────


def greedy_cover(pool: Sequence[Sequence[float] | tuple[float, float]]) -> list[float]:
    """Stage 1 of Algorithm 1: cover every episode with a midpoint, longest first.

    Iterates episodes in decreasing order of duration ``e - s`` (matching
    ``domain_based_memory.greedy_small_cover`` and Algorithm 1 in Appendix E).
    If no selected keyframe ``k`` already satisfies ``s <= k <= e``, adds
    ``round(0.5 * (s + e), 3)``.
    """
    valid = [(float(ep[0]), float(ep[1])) for ep in pool if float(ep[1]) >= float(ep[0])]
    order = sorted(valid, key=lambda e: e[1] - e[0], reverse=True)
    kf: list[float] = []
    for s, e in order:
        if any(s <= k <= e for k in kf):
            continue
        kf.append(round(0.5 * (s + e), 3))
    return sorted(kf)


def drop_redundant_to_budget(kf: Sequence[float], budget: int) -> list[float]:
    """Stage 2a of Algorithm 1: prune densest keyframes until ``len(kf) <= budget``."""
    if budget <= 0:
        return []
    out = sorted(float(x) for x in kf)
    while len(out) > budget:
        i = min(range(len(out) - 1), key=lambda k: out[k + 1] - out[k])
        left = out[i] - out[i - 1] if i > 0 else float("inf")
        right = out[i + 2] - out[i + 1] if i + 2 < len(out) else float("inf")
        out.pop(i if left <= right else i + 1)
    return out


def fill_largest_gaps_to_budget(
    kf: Sequence[float],
    duration: float,
    budget: int,
) -> list[float]:
    """Stage 2b of Algorithm 1: repeatedly bisect the largest gap in ``[0, duration]``."""
    if budget <= 0:
        return []
    out = sorted(float(x) for x in kf)
    dur = float(duration)
    while len(out) < budget:
        pts = [0.0] + out + [dur]
        i = max(range(len(pts) - 1), key=lambda k: pts[k + 1] - pts[k])
        out.append(round(0.5 * (pts[i] + pts[i + 1]), 3))
        out.sort()
    return out


def create_memory_from_pool(
    pool: Sequence[Sequence[float] | tuple[float, float]],
    budget: int,
    duration: float,
) -> list[float]:
    """Algorithm 1: convert episode intervals ``pool`` into ``budget`` timestamps."""
    if budget <= 0:
        return []
    kf = greedy_cover(pool)
    if len(kf) > budget:
        kf = drop_redundant_to_budget(kf, budget)
    elif len(kf) < budget:
        kf = fill_largest_gaps_to_budget(kf, duration, budget)
    return kf


# ── Episode loaders (human JSONL & Ego-CES PredictionRecord JSONL) ────────────


def _extract_video_id(
    video_path: str = "",
    record_id: str = "",
    explicit_video_id: str | None = None,
) -> str:
    if explicit_video_id:
        return str(explicit_video_id)
    if video_path:
        norm = str(video_path).replace("\\", "/")
        return Path(norm).stem
    if "|" in record_id:
        return record_id.split("|", 1)[0]
    return record_id


def _infer_criterion_type(criterion_type: str, query: str) -> str:
    """Normalize criterion_type, falling back to query text when blank or 'other'."""
    ct = (criterion_type or "").strip().lower()
    q = (query or "").strip().lower()
    if ct in {"object", "location", "activity_step"}:
        return ct
    if ct == "activity":
        return "activity_step" if "task step" in q or "step of" in q else "activity"
    if "location" in q or "environment" in q:
        return "location"
    if "object" in q:
        return "object"
    if "task step" in q or "step of" in q:
        return "activity_step"
    if "activity" in q or "task" in q:
        return "activity"
    return ct


def load_episodes_from_human_jsonl(
    path: str | Path,
    criteria: Sequence[str] | None = None,
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """Load human episode annotations keyed as ``{video_id: {criterion: [(s, e), ...]}}``.

    Supports both Ego-CES public GT JSONL records (``fps``, ``segments``) and
    legacy annotation JSONL records, while strictly ignoring any private metadata
    fields (``annotator``, ``reviewer``, ``review_state``, ``edited``, ``split``).
    """
    wanted = set(criteria) if criteria is not None else None
    out: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            c_type = _infer_criterion_type(
                str(obj.get("criterion_type", "")), str(obj.get("query", ""))
            )
            if wanted is not None and c_type not in wanted:
                continue
            vid_id = _extract_video_id(
                video_path=obj.get("video_path", ""),
                record_id=obj.get("id", ""),
                explicit_video_id=obj.get("video_id"),
            )
            fps = float(obj.get("fps", 1.0))
            for seg in obj.get("segments", []):
                if "start_second" in seg or "end_second" in seg:
                    s = float(seg.get("start_second", 0.0))
                    e = float(seg.get("end_second", s))
                else:
                    s = float(seg.get("start_frame", 0)) / (fps if fps > 0 else 1.0)
                    e = float(seg.get("end_frame", 0)) / (fps if fps > 0 else 1.0)
                if e > s:
                    out[vid_id][c_type].append((s, e))
    return {vid: dict(crits) for vid, crits in out.items()}


def pool_episodes_by_criteria(
    episodes_by_criterion: dict[str, list[tuple[float, float]]],
    criteria: Sequence[str],
) -> list[tuple[float, float]]:
    """Pool episode intervals across one or more criteria (e.g., ``['object', 'location']``)."""
    pool: list[tuple[float, float]] = []
    for crit in criteria:
        pool.extend(episodes_by_criterion.get(crit, []))
    return pool


def episodes_from_prediction_record(
    pred: PredictionRecord,
    duration: float | None = None,
) -> list[tuple[float, float]]:
    """Convert an Ego-CES ``PredictionRecord`` into ``(start, end)`` episodes.

    Supports:
      - ``pred.segments``: merges consecutive same-label segments via
        ``egoces.schema.episodes_from_segments`` and excludes ``BACKGROUND_LABEL``.
      - ``pred.boundary_seconds``: partitions ``[0, duration]`` at sorted boundary points.
      - ``pred.boundary_chunk_seconds``: uses chunk midpoints to partition ``[0, duration]``.
    """
    if pred.segments is not None:
        eps = episodes_from_segments(pred.segments)
        return [
            (float(s), float(e))
            for s, e, lbl in eps
            if lbl != BACKGROUND_LABEL and float(e) > float(s)
        ]

    if pred.boundary_seconds is not None:
        if duration is None or duration <= 0:
            raise ValueError(
                f"Prediction {pred.id!r} uses boundary_seconds and requires video duration"
            )
        pts = sorted({float(b) for b in pred.boundary_seconds if 0.0 < float(b) < float(duration)})
        edges = [0.0] + pts + [float(duration)]
        return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]

    if pred.boundary_chunk_seconds is not None:
        if duration is None or duration <= 0:
            raise ValueError(
                f"Prediction {pred.id!r} uses boundary_chunk_seconds and requires video duration"
            )
        pts = sorted(
            {
                0.5 * (float(a) + float(b))
                for a, b in pred.boundary_chunk_seconds
                if 0.0 < 0.5 * (float(a) + float(b)) < float(duration)
            }
        )
        edges = [0.0] + pts + [float(duration)]
        return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]

    return []


def load_episodes_from_pred_jsonl(
    pred_path: str | Path,
    gt_path: str | Path | None = None,
    durations: dict[str, float] | None = None,
    criteria: Sequence[str] | None = None,
    id_to_meta: dict[str, tuple[str, str]] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Load Ego-CES predictions via ``egoces.schema.load_pred_jsonl`` and pool per video.

    ``gt_path`` (optional) maps ``PredictionRecord.id`` to ``(video_id, criterion_type)``
    via ``egoces.schema.load_gt_jsonl``. When ``gt_path`` is omitted, metadata is taken
    from ``id_to_meta`` or parsed from ``"<video_id>|<criterion>"`` record IDs.
    """
    gt_records: dict[str, GTRecord] | None = (
        load_gt_jsonl(gt_path) if gt_path is not None else None
    )
    # Load raw uncompleted predictions so background padding is not required, or use
    # gt_records for metadata lookup while ignoring BACKGROUND_LABEL in episodes.
    pred_records = load_pred_jsonl(pred_path, gt_records=None)
    wanted = set(criteria) if criteria is not None else None

    pooled: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for rec_id, pred in pred_records.items():
        if gt_records is not None and rec_id in gt_records:
            gt = gt_records[rec_id]
            vid_id = _extract_video_id(video_path=gt.video_path, record_id=gt.id)
            c_type = _infer_criterion_type(gt.criterion_type, gt.query)
            dur = (
                durations.get(vid_id)
                if durations and vid_id in durations
                else (gt.num_frames / gt.fps if gt.fps > 0 and gt.num_frames > 0 else None)
            )
        elif id_to_meta is not None and rec_id in id_to_meta:
            vid_id, c_type = id_to_meta[rec_id]
            dur = durations.get(vid_id) if durations else None
        elif "|" in rec_id:
            vid_part, crit_part = rec_id.split("|", 1)
            vid_id = _extract_video_id(record_id=vid_part)
            c_type = crit_part
            dur = durations.get(vid_id) if durations else None
        else:
            vid_id = _extract_video_id(record_id=rec_id)
            c_type = ""
            dur = durations.get(vid_id) if durations else None

        if wanted is not None and (c_type or gt_records is not None) and c_type not in wanted:
            continue
        pooled[vid_id].extend(episodes_from_prediction_record(pred, duration=dur))

    return dict(pooled)


# ── Evidence-oracle (M_evid) ──────────────────────────────────────────────────


def spans_of(question: dict[str, Any]) -> list[tuple[float, float]]:
    """Extract ``[(start, end), ...]`` evidence spans from a question record."""
    sp = question.get("evidence_spans") or []
    return [(float(x["start"]), float(x["end"])) for x in sp]


def merge_spans(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent ``(start, end)`` spans."""
    out: list[list[float]] = []
    for s, e in sorted((float(a), float(b)) for a, b in spans if float(b) > float(a)):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def gold_frames(question: dict[str, Any], k: int = 8) -> list[float]:
    """Sample ``k`` timestamps evenly across a question's merged gold spans."""
    if k <= 0:
        return []
    spans = merge_spans(spans_of(question))
    total = sum(e - s for s, e in spans)
    if total <= 0:
        return []
    out: list[float] = []
    for j in range(k):
        d = (j + 0.5) / k * total
        for s, e in spans:
            if d <= e - s:
                out.append(round(s + d, 3))
                break
            d -= e - s
    return sorted(out)


def compute_question_needs(sweep_answers: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Find smallest ``k`` in ``gold_k{k}`` sweep answers that got each question right.

    Questions never answered correctly receive ``need=1`` so they retain basic
    coverage without crowding out answerable questions.
    """
    correct: dict[str, dict[int, bool]] = defaultdict(dict)
    for r in sweep_answers:
        if r.get("error") is not None:
            continue
        m = re.fullmatch(r"gold_k(\d+)", str(r.get("arm", "")))
        if m:
            correct[str(r["question_id"])][int(m.group(1))] = bool(r.get("correct"))
    if not correct:
        raise ValueError("No gold_k* sweep answers found")
    kmax = max(k for ks in correct.values() for k in ks)
    need: dict[str, int] = {}
    for qid, ks in correct.items():
        hits = [k for k in range(1, kmax + 1) if ks.get(k)]
        need[qid] = min(hits) if hits else 1
    return need


def build_evidence_oracle_memory(
    questions_for_video: Sequence[dict[str, Any]],
    need: dict[str, int],
    budget: int = DEFAULT_BUDGET,
    fill_remaining: bool = False,
) -> list[float]:
    """Build ``M_evid`` via round-robin allocation of per-question needed gold frames.

    Deduplicates timestamps within 0.1 s (``round(t, 1)``), matching
    ``oracle_budget_memory.build_memory``. The paper's Table 3 memory uses this
    single round-robin pass, which can stay under budget (Person_7 keeps 45 frames).
    When ``fill_remaining=True``, leftover budget is filled by incrementally
    increasing per-question gold samples up to ``budget`` or 0.1-s span saturation.
    """
    if budget <= 0 or not questions_for_video:
        return []

    q_needs = [need.get(str(q["question_id"]), 1) for q in questions_for_video]
    contribs = [gold_frames(q, k) for q, k in zip(questions_for_video, q_needs)]
    mem: list[float] = []
    seen: set[float] = set()

    def _add(t: float) -> bool:
        key = round(t, 1)
        if key not in seen:
            seen.add(key)
            mem.append(round(t, 3))
            return True
        return False

    for r in range(max((len(c) for c in contribs), default=0)):
        for c in contribs:
            if len(mem) >= budget:
                return sorted(mem)
            if r < len(c):
                _add(c[r])

    if fill_remaining and len(mem) < budget:
        extra_k = [k + 1 for k in q_needs]
        while len(mem) < budget:
            added_any = False
            for idx, q in enumerate(questions_for_video):
                if len(mem) >= budget:
                    break
                for t in gold_frames(q, extra_k[idx]):
                    if _add(t):
                        added_any = True
                        if len(mem) >= budget:
                            break
                extra_k[idx] += 1
            if not added_any:
                break

    return sorted(mem)


# ── Duration probing & CLI ────────────────────────────────────────────────────


def load_questions_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_durations_file(path: str | Path) -> dict[str, float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in data.items()}


def probe_video_durations(
    video_ids: Sequence[str],
    video_dir: str | Path,
) -> dict[str, float]:
    """Probe MP4 durations in a spawned torch-free subprocess via decord/OpenCV."""
    root = Path(video_dir)
    durations: dict[str, float] = {}
    for vid in sorted(set(video_ids)):
        matches = []
        for ext in (".mp4", ".avi", ".mkv", ".mov"):
            matches.extend(root.rglob(f"{vid}{ext}"))
        if not matches:
            raise FileNotFoundError(f"Video {vid} not found under {root}")
        vpath = matches[0]
        try:
            import decord

            vr = decord.VideoReader(str(vpath), ctx=decord.cpu(0), num_threads=1)
            fps = float(vr.get_avg_fps()) or 30.0
            durations[vid] = len(vr) / fps
            del vr
        except Exception:
            import cv2

            cap = cv2.VideoCapture(str(vpath))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            durations[vid] = float(n) / float(fps)
    return durations


def _durations_from_jsonl(path: str | Path) -> dict[str, float]:
    durs: dict[str, float] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            vid = _extract_video_id(
                video_path=obj.get("video_path", ""),
                record_id=obj.get("id", ""),
                explicit_video_id=obj.get("video_id"),
            )
            fps = float(obj.get("fps", 0.0))
            nf = int(obj.get("num_frames", 0))
            if fps > 0 and nf > 0:
                durs[vid] = nf / fps
    return durs


def _resolve_durations(
    video_ids: Sequence[str],
    durations_json: str | Path | None = None,
    video_dir: str | Path | None = None,
    gt_records: dict[str, GTRecord] | None = None,
    episodes_path: str | Path | None = None,
) -> dict[str, float]:
    if durations_json is not None:
        return load_durations_file(durations_json)
    if video_dir is not None:
        return probe_video_durations(video_ids, video_dir)
    if gt_records is not None:
        durs: dict[str, float] = {}
        for gt in gt_records.values():
            vid = _extract_video_id(video_path=gt.video_path, record_id=gt.id)
            if gt.fps > 0 and gt.num_frames > 0:
                durs[vid] = gt.num_frames / gt.fps
        if all(v in durs for v in video_ids):
            return durs
    for candidate in (episodes_path, DEFAULT_HUMAN_EPISODES_PATH):
        if candidate is not None and Path(candidate).exists():
            durs = _durations_from_jsonl(candidate)
            if all(v in durs for v in video_ids):
                return durs
    raise ValueError(
        "Provide --durations, --video-dir, --episodes, or --gt (with fps/num_frames) to resolve video durations"
    )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--method",
        required=True,
        choices=[
            "uniform",
            "kmeans",
            "dense",
            "human",
            "pred",
            "oracle_evid",
        ],
        help="Offline memory construction policy.",
    )
    ap.add_argument(
        "--questions",
        default=str(DEFAULT_SUBSET_PATH),
        help="SuperMemory-VQA subset JSONL (defaults to bundled downstream/supermemory_subset.jsonl).",
    )
    ap.add_argument("--out", required=True, help="Output per-video memory JSON path.")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument(
        "--dense-fps",
        type=float,
        default=0.5,
        help="Sampling fps for --method dense (used without --frame-emb-dir; the paper M_dense uses every cached frame via --frame-emb-dir).",
    )
    ap.add_argument("--criteria", default="object", help="Criterion or '+'-joined criteria.")
    ap.add_argument(
        "--episodes",
        default=None,
        help="Human episode JSONL path (defaults to bundled downstream/human_episodes.jsonl).",
    )
    ap.add_argument("--pred-jsonl", help="Ego-CES prediction JSONL path (for --method pred).")
    ap.add_argument("--gt-jsonl", help="Optional Ego-CES GT JSONL to map prediction IDs.")
    ap.add_argument("--durations", help="Optional JSON mapping video_id -> duration_sec.")
    ap.add_argument("--video-dir", help="Video directory (used if --durations not given).")
    ap.add_argument("--frame-emb-dir", help="Directory of {video_id}__frames_retrieval.npz caches.")
    ap.add_argument("--sweep-answers", help="Sweep answers JSONL (for --method oracle_evid).")
    ap.add_argument(
        "--fill-remaining",
        action="store_true",
        help="Top oracle_evid up to --budget with extra gold frames (the paper's Table 3 memory does not).",
    )
    args = ap.parse_args(argv)

    qs = load_questions_jsonl(args.questions)
    qs_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in qs:
        qs_by_video[str(q["video_id"])].append(q)
    videos = sorted(qs_by_video)
    criteria = [c.strip() for c in args.criteria.split("+") if c.strip()]

    episodes_path = args.episodes or (
        str(DEFAULT_HUMAN_EPISODES_PATH) if DEFAULT_HUMAN_EPISODES_PATH.exists() else None
    )

    memories: dict[str, list[float]] = {}

    if args.method in {"uniform", "dense", "human", "pred"}:
        if args.method == "dense" and args.frame_emb_dir:
            for vid in videos:
                _, t_center = load_frame_embedding_cache(vid, args.frame_emb_dir)
                memories[vid] = [round(float(t), 3) for t in sorted(t_center)]
        else:
            gt_map = load_gt_jsonl(args.gt_jsonl) if args.gt_jsonl else None
            durs = _resolve_durations(videos, args.durations, args.video_dir, gt_map, episodes_path)

            human_eps = (
                load_episodes_from_human_jsonl(episodes_path, criteria=criteria)
                if episodes_path and args.method == "human"
                else {}
            )
            pred_eps = (
                load_episodes_from_pred_jsonl(
                    args.pred_jsonl,
                    gt_path=args.gt_jsonl,
                    durations=durs,
                    criteria=criteria,
                )
                if args.pred_jsonl
                else {}
            )

            for vid in videos:
                dur = durs[vid]
                if args.method == "uniform":
                    memories[vid] = build_uniform_memory(dur, budget=args.budget)
                elif args.method == "dense":
                    memories[vid] = dense_memory(dur, fps=args.dense_fps)
                else:
                    if args.method == "human":
                        if episodes_path is None:
                            raise SystemExit("--episodes is required for --method human")
                        pool = pool_episodes_by_criteria(human_eps.get(vid, {}), criteria)
                    else:
                        if not args.pred_jsonl:
                            raise SystemExit("--pred-jsonl is required for --method pred")
                        pool = pred_eps.get(vid, [])

                    memories[vid] = create_memory_from_pool(pool, budget=args.budget, duration=dur)

    elif args.method == "kmeans":
        if not args.frame_emb_dir:
            raise SystemExit("--frame-emb-dir is required for --method kmeans")
        for vid in videos:
            memories[vid] = kmeans_medoids(
                vid, args.frame_emb_dir, budget=args.budget, seed=args.seed
            )

    elif args.method == "oracle_evid":
        if not args.sweep_answers:
            raise SystemExit("--sweep-answers is required for --method oracle_evid")
        sweep = load_questions_jsonl(args.sweep_answers)
        need = compute_question_needs(sweep)
        for vid in videos:
            memories[vid] = build_evidence_oracle_memory(
                qs_by_video[vid],
                need,
                budget=args.budget,
                fill_remaining=args.fill_remaining,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(memories, indent=2), encoding="utf-8")
    print(f"[memory] wrote {len(memories)} video memories -> {out_path}")


if __name__ == "__main__":
    main()
