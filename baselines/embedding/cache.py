"""Shared frame decoding, .npz embedding cache I/O, and MRL helpers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

EmbedFn = Callable[[list, str, str], list[list[float]]]

_FPS_CACHE: dict[str, float | None] = {}
_FFPROBE_MISSING = False


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def mrl_truncate(emb: np.ndarray, dim: int | None) -> np.ndarray:
    """Matryoshka prefix truncation + L2 renormalization (no-op if ``dim`` is None)."""
    arr = np.asarray(emb, dtype=np.float32)
    if dim is None or dim >= arr.shape[1]:
        return l2_normalize(arr).astype(np.float32)
    return l2_normalize(arr[:, :dim]).astype(np.float32)


def _ffmpeg_exe() -> str:
    exe = os.environ.get("FFMPEG_BINARY")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def probe_fps(video_path: str) -> float | None:
    """Return container fps via ffprobe, or None if unavailable."""
    global _FFPROBE_MISSING
    if video_path in _FPS_CACHE:
        return _FPS_CACHE[video_path]
    if _FFPROBE_MISSING:
        return None

    exe = _ffmpeg_exe()
    ffprobe = exe.replace("ffmpeg", "ffprobe") if "ffmpeg" in exe else "ffprobe"
    binary_found = False
    for probe in (ffprobe, "ffprobe"):
        try:
            out = subprocess.run(
                [
                    probe, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=r_frame_rate",
                    "-of", "default=noprint_wrappers=1:nokey=1", video_path,
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            binary_found = True
            if "/" in out:
                num, den = out.split("/")
                den_f = float(den)
                if den_f:
                    _FPS_CACHE[video_path] = float(num) / den_f
                    return _FPS_CACHE[video_path]
            elif out:
                _FPS_CACHE[video_path] = float(out)
                return _FPS_CACHE[video_path]
        except FileNotFoundError:
            continue
        except Exception:
            binary_found = True
            continue
    if not binary_found:
        _FFPROBE_MISSING = True
    _FPS_CACHE[video_path] = None
    return None


def extract_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    fps: float,
    out_dir: str,
) -> list[tuple[float, str]]:
    """Extract one frame every ``1/fps`` seconds from ``[start_sec, end_sec)``."""
    ffmpeg = _ffmpeg_exe()
    pattern = os.path.join(out_dir, "frame_%06d.jpg")
    duration = max(0.0, end_sec - start_sec)
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-ss", f"{start_sec:.3f}",
            "-i", video_path,
            "-t", f"{duration:.3f}",
            "-vf", f"fps={fps}",
            "-q:v", "3",
            pattern,
        ],
        check=True,
    )
    frames = sorted(Path(out_dir).glob("frame_*.jpg"))
    timestamps = [i / fps for i in range(len(frames))]
    return list(zip(timestamps, [str(f) for f in frames]))


def _decode_via_decord(
    video_path: str,
    start_sec: float,
    end_sec: float,
    fps: float,
) -> list[tuple[float, np.ndarray]]:
    from decord import VideoReader, cpu

    threads = int(os.environ.get("DECORD_THREADS", "0"))
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=threads)
    n_total = len(vr)
    if n_total == 0:
        return []
    vr_fps = float(vr.get_avg_fps()) or fps
    duration = max(0.0, end_sec - start_sec)
    n = max(1, int(round(duration * fps)))
    dec_idx = [
        min(n_total - 1, max(0, int(round((start_sec + i / fps) * vr_fps))))
        for i in range(n)
    ]
    batch = vr.get_batch(dec_idx).asnumpy()
    return [(i / fps, np.ascontiguousarray(batch[i])) for i in range(batch.shape[0])]


def _decode_via_ffmpeg(
    video_path: str,
    start_sec: float,
    end_sec: float,
    fps: float,
) -> list[tuple[float, np.ndarray]]:
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="egoces_emb_") as tmp:
        pairs = extract_frames(video_path, start_sec, end_sec, fps, tmp)
        return [(t, np.asarray(Image.open(p).convert("RGB"))) for t, p in pairs]


def decode_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    fps: float,
) -> list[tuple[float, np.ndarray]]:
    """Sample one frame every ``1/fps`` s from ``[start_sec, end_sec)`` in RAM."""
    try:
        return _decode_via_decord(video_path, start_sec, end_sec, fps)
    except Exception as exc:  # noqa: BLE001
        print(f"  [decode] decord failed ({type(exc).__name__}: {exc}); ffmpeg fallback", file=sys.stderr)
        return _decode_via_ffmpeg(video_path, start_sec, end_sec, fps)


def safe_id(rec: dict[str, Any] | str) -> str:
    """Record or record-id -> ``.npz`` filename stem."""
    if isinstance(rec, str):
        raw = rec
    else:
        raw = str(rec.get("id") or f"{rec.get('video_path', '')}|{rec.get('query', '')}")
    return raw.replace("/", "_").replace("|", "_")


def resolve_video_path(rec: dict[str, Any], root: Path | None, video_root: Path | None) -> Path:
    if root is not None:
        return (root / rec.get("dataset", "") / rec["video_path"]).resolve()
    assert video_root is not None
    return (video_root / rec["video_path"]).resolve()


def resolve_clip_window(
    rec: dict[str, Any],
    video_path: str,
    clip_end_fallback: str = "segment",
) -> tuple[float, float]:
    """Return clip-absolute ``(start_sec, end_sec)`` for a record."""
    start = float(rec.get("clip_start_second") or 0.0)
    ce = rec.get("clip_end_second")
    if ce is not None:
        return start, float(ce)

    duration = None
    real_fps = probe_fps(video_path)
    num_frames = rec.get("num_frames")
    if real_fps and num_frames:
        duration = float(num_frames) / real_fps

    if clip_end_fallback == "segment":
        segs = rec.get("segments") or []
        seg_end = max((float(s.get("end_second", 0.0)) for s in segs), default=0.0)
        end = (start + seg_end) if seg_end > 0 else duration
    else:
        end = duration

    if end is None or end <= start:
        ann_fps = float(rec.get("fps") or 30.0) or 30.0
        end = start + (float(num_frames) / ann_fps if num_frames else 60.0)
    return start, float(end)


def save_embeddings(
    embed_dir: Path,
    rec: dict[str, Any],
    embeddings: list[list[float]] | np.ndarray,
    timestamps: list[float] | np.ndarray,
    template: str,
) -> Path:
    """Write per-frame embeddings + metadata for one record to a ``.npz`` file."""
    embed_dir = Path(embed_dir)
    embed_dir.mkdir(parents=True, exist_ok=True)
    path = embed_dir / f"{safe_id(rec)}.npz"
    np.savez_compressed(
        path,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        timestamps=np.asarray(timestamps, dtype=np.float32),
        record_id=str(rec.get("id", "")),
        dataset=str(rec.get("dataset", "")),
        video_path=str(rec.get("video_path", "")),
        query=str(rec.get("query", "")),
        template=str(template),
    )
    return path


def load_cached_embeddings(
    embed_dir: Path,
    rec: dict[str, Any],
    template: str,
) -> tuple[list[list[float]], list[float]] | None:
    """Load a record's cached ``.npz`` if it exists and matches ``template``."""
    path = Path(embed_dir) / f"{safe_id(rec)}.npz"
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["template"]) != str(template):
                return None
            embeddings = data["embeddings"].astype(np.float32).tolist()
            timestamps = data["timestamps"].astype(np.float32).tolist()
    except Exception:
        return None
    if len(embeddings) != len(timestamps):
        return None
    return embeddings, timestamps


def build_index(embed_dir: Path | str | None) -> dict[str, Path]:
    """Build ``{safe_id: .npz path}`` index supporting per-record and manifest layouts."""
    if embed_dir is None:
        return {}
    d = Path(embed_dir)
    index = {p.stem: p for p in d.glob("*.npz")}
    manifest = d / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            for rid in entry.get("record_ids", []):
                index[safe_id(str(rid))] = d / entry["npz"]
    return index


def load_record_embeddings(index: dict[str, Path], rec_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Load ``(embeddings [n, D], timestamps [n])`` as float64 arrays, or None."""
    p = index.get(safe_id(rec_id))
    if p is None or not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        emb = z["embeddings"].astype(np.float64)
        ts = z["timestamps"].astype(np.float64)
    if emb.shape[0] < 2 or emb.shape[0] != ts.shape[0]:
        return None
    return emb, ts


def infer_fps(ts: list[float] | np.ndarray) -> float:
    """Infer sampling fps from frame timestamp spacing."""
    if len(ts) < 2:
        return 1.0
    d = np.diff(np.asarray(ts, dtype=np.float64))
    d = d[d > 1e-6]
    return float(1.0 / np.median(d)) if d.size else 1.0


def load_records(
    input_path: str | Path,
    datasets: list[str] | None = None,
    limit: int | None = None,
    skip: int = 0,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if datasets and rec.get("dataset") not in datasets:
                continue
            records.append(rec)
    if skip:
        records = records[skip:]
    if limit is not None:
        records = records[:limit]
    return records


def embed_records(
    records: list[dict[str, Any]],
    embed_fn: EmbedFn,
    *,
    root: Path | None,
    video_root: Path | None,
    fps_sample: float,
    template: str,
    clip_end_fallback: str,
    embed_dir: Path | None,
    num_shards: int = 1,
    shard_index: int = 0,
) -> dict[int, dict[str, Any]]:
    """Extract 1-fps frames + embed each record once, caching ``.npz`` files."""
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"invalid shard spec: shard_index={shard_index}, num_shards={num_shards}")
    cache: dict[int, dict[str, Any]] = {}

    meta: dict[int, tuple] = {}
    for i, rec in enumerate(records):
        video_path = resolve_video_path(rec, root, video_root)
        if not video_path.exists():
            print(f"  [skip {i}] video not found: {video_path}", file=sys.stderr)
            continue
        start_sec, end_sec = resolve_clip_window(rec, str(video_path), clip_end_fallback)
        real_fps = probe_fps(str(video_path)) or float(rec.get("fps") or 30.0)
        meta[i] = (rec, video_path, start_sec, end_sec, real_fps)

    todo: list[int] = []
    for i, (rec, _vp, start_sec, end_sec, real_fps) in meta.items():
        cached = load_cached_embeddings(embed_dir, rec, template) if embed_dir is not None else None
        if cached is not None:
            embeddings, timestamps = cached
            cache[i] = {
                "embeddings": embeddings,
                "timestamps": timestamps,
                "clip_len": end_sec - start_sec,
                "fps_input": real_fps,
            }
        else:
            todo.append(i)

    groups: dict[tuple[str, float], list[int]] = {}
    for i in todo:
        _, video_path, start_sec, _, _ = meta[i]
        groups.setdefault((str(video_path), round(start_sec, 3)), []).append(i)

    group_items = list(groups.items())
    if num_shards > 1:
        def _group_cost(item) -> float:
            _, idxs = item
            return max(1.0, sum(meta[i][3] - meta[i][2] for i in idxs))

        ranked = sorted(group_items, key=_group_cost, reverse=True)
        loads = [0.0] * num_shards
        buckets: list[list] = [[] for _ in range(num_shards)]
        for item in ranked:
            j = min(range(num_shards), key=lambda s: loads[s])
            buckets[j].append(item)
            loads[j] += _group_cost(item)
        group_items = buckets[shard_index]

    for (vpath, start_r), idxs in group_items:
        max_end = max(meta[i][3] for i in idxs)
        try:
            frames = decode_frames(vpath, start_r, max_end, fps_sample)
            if not frames:
                continue
            all_ts = [t for t, _ in frames]
            all_imgs = [f for _, f in frames]
            for i in idxs:
                rec, _video_path, start_sec, end_sec, real_fps = meta[i]
                clip_len = end_sec - start_sec
                n_keep = min(len(all_ts), max(1, int(clip_len * fps_sample + 0.5)))
                sub_imgs = all_imgs[:n_keep]
                sub_ts = all_ts[:n_keep]
                t0 = time.monotonic()
                embeddings = embed_fn(sub_imgs, str(rec["query"]), template)
                if len(embeddings) != len(sub_ts):
                    continue
                cache[i] = {
                    "embeddings": embeddings,
                    "timestamps": sub_ts,
                    "clip_len": clip_len,
                    "fps_input": real_fps,
                }
                if embed_dir is not None:
                    save_embeddings(embed_dir, rec, embeddings, sub_ts, template)
                print(
                    f"  [embed {i + 1}/{len(records)}] {safe_id(rec)[:16]} "
                    f"{len(embeddings)} frames ({time.monotonic() - t0:.1f}s)",
                    file=sys.stderr,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip group {vpath}] failed: {exc}", file=sys.stderr)
            continue
    return cache
