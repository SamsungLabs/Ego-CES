"""Top-8 frame retrieval (Qwen3-VL-Embedding-2B) and VQA (Qwen3-VL-8B-Instruct).

Preserves exact parity with ``per_question_filtering.py`` and ``ans_vqa.py``:
  - Retrieval: cosine similarity between L2-normalized Qwen3-VL-Embedding-2B
    question and frame embeddings; returns the top-k (default 8) timestamps
    sorted chronologically.
  - QA: interleaved ``<T.1f seconds>`` text labels and RGB frames closing with
    the exact MCQ prompt from Figure A7 / ``ans_vqa.py``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import re
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_EMBED_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_QA_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_TOP_K = 8
DEFAULT_EMBED_FRAME_SIZE = 224
DEFAULT_QA_FRAME_SIZE = 768
DEFAULT_SUBSET_PATH = Path(__file__).resolve().parent / "supermemory_subset.jsonl"
UNCOND_INSTRUCTION = "Represent this video segment."
QUESTION_INSTRUCTION = "Represent this question for retrieval from an egocentric video."

OPTION_LETTERS = ["A", "B", "C", "D", "E"]

MCQ_PROMPT = """\
You are watching frames sampled from a first-person (egocentric) video. Each frame
is labeled with its timestamp in the video (shown as "<T seconds>" immediately
before the frame); use these timestamps to reason about when things happened.
Answer the following multiple-choice question based on what you observe.

Question: {question}

{choices}

Reply with a single letter only (A, B, C, D, or E)."""


# ── Prompt formatting & answer parsing ────────────────────────────────────────


def format_choices(choices: Sequence[str]) -> str:
    """Format MCQ choices as ``A) ...`` lines."""
    return "\n".join(f"{OPTION_LETTERS[i]}) {c}" for i, c in enumerate(choices))


def format_mcq_prompt(question: str, choices: Sequence[str]) -> str:
    """Render the exact Figure A7 / ``ans_vqa.py`` closing prompt."""
    return MCQ_PROMPT.format(question=question, choices=format_choices(choices))


def build_interleaved_content(
    timestamps: Sequence[float],
    images: Sequence[Any],
    question: str,
    choices: Sequence[str],
) -> list[dict[str, Any]]:
    """Build interleaved ``<T seconds>`` + image message parts closing with MCQ prompt."""
    content: list[dict[str, Any]] = []
    for t, img in zip(timestamps, images):
        content.append({"type": "text", "text": f"<{float(t):.1f} seconds>"})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": format_mcq_prompt(question, choices)})
    return content


def parse_answer(text: str) -> int | None:
    """Extract 0-indexed option letter from model output (handles ``</think>`` blocks)."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.strip()
    m = re.match(r"^([A-Ea-e])[\s\)\.\:]", text) or re.match(r"^([A-Ea-e])$", text)
    if m:
        return ord(m.group(1).upper()) - ord("A")
    m2 = re.search(r"\bthe answer is ([A-Ea-e])\b", text, re.IGNORECASE)
    if m2:
        return ord(m2.group(1).upper()) - ord("A")
    for ch in reversed(text):
        if ch.upper() in OPTION_LETTERS:
            return ord(ch.upper()) - ord("A")
    return None


# ── Pure-NumPy top-k retrieval ────────────────────────────────────────────────


def _l2_normalize_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    return arr / max(float(np.linalg.norm(arr)), 1e-8)


def _l2_normalize_mat(m: np.ndarray) -> np.ndarray:
    arr = np.asarray(m, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)


def select_topk_from_cache(
    memory: Sequence[float],
    frame_emb: np.ndarray,
    frame_t: Sequence[float] | np.ndarray,
    q_emb: np.ndarray,
    k: int = DEFAULT_TOP_K,
) -> list[float]:
    """Select top-``k`` memory timestamps scored via nearest cached frame embeddings.

    Exact parity with ``per_question_filtering.per_question_retrival_based_filtering``:
    each memory timestamp maps to its nearest cached timestamp, scores via cosine
    similarity to ``q_emb``, and the top ``k`` timestamps are returned sorted
    chronologically.
    """
    if not memory or k <= 0:
        return []
    ts = np.asarray(sorted(set(float(t) for t in memory)), dtype=np.float32)
    if len(ts) <= k:
        return [round(float(t), 3) for t in ts]

    # frame_emb is L2-normalized once at load time; scoring uses it as given.
    norm_f = np.asarray(frame_emb, dtype=np.float32)
    ft = np.asarray(frame_t, dtype=np.float32)
    qv = _l2_normalize_vec(q_emb)

    nearest = np.abs(ft[None, :] - ts[:, None]).argmin(axis=1)
    scores = norm_f[nearest] @ qv
    top = np.argsort(-scores)[:k]
    return sorted(round(float(ts[i]), 3) for i in top)


def select_topk_exact(
    memory: Sequence[float],
    exact_frame_emb: np.ndarray,
    q_emb: np.ndarray,
    k: int = DEFAULT_TOP_K,
) -> list[float]:
    """Select top-``k`` memory timestamps from embeddings aligned 1:1 with ``sorted(memory)``."""
    if not memory or k <= 0:
        return []
    ts = sorted({round(float(t), 3) for t in memory})
    if len(ts) <= k:
        return ts
    # exact_frame_emb is already L2-normalized by the encoder; scoring uses it as given.
    norm_f = np.asarray(exact_frame_emb, dtype=np.float32)
    if norm_f.shape[0] != len(ts):
        raise ValueError(
            f"Expected {len(ts)} exact frame embeddings, got {norm_f.shape[0]}"
        )
    qv = _l2_normalize_vec(q_emb)
    scores = norm_f @ qv
    top = np.argsort(-scores)[:k]
    return sorted(float(ts[i]) for i in top)


# ── Embedding caches & Qwen3-VL-Embedding-2B wrapper ──────────────────────────


def load_question_cache(path: str | Path) -> dict[str, np.ndarray]:
    """Load precomputed question embeddings ``.npz`` (keys: ``ids``, ``emb``)."""
    d = np.load(Path(path), allow_pickle=True)
    return {str(i): d["emb"][k].astype(np.float32) for k, i in enumerate(d["ids"])}


def _load_qwen_embedder_cls(qwen_repo: str | Path):
    path = Path(qwen_repo).expanduser() / "src" / "models" / "qwen3_vl_embedding.py"
    if not path.exists():
        raise FileNotFoundError(
            f"Qwen3VLEmbedder not found at {path}. Clone "
            "https://github.com/QwenLM/Qwen3-VL-Embedding and pass --qwen-repo."
        )
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module.Qwen3VLEmbedder


class QwenEmbeddingClient:
    """Lazy wrapper around ``Qwen3-VL-Embedding-2B`` for frames and questions."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        qwen_repo: str | Path | None = None,
        dtype: str = "float16",
        attn_implementation: str = "flash_attention_2",
    ):
        import torch

        repo = qwen_repo or os.environ.get("QWEN_REPO", "~/Qwen3-VL-Embedding")
        cls = _load_qwen_embedder_cls(repo)
        torch_dtype = getattr(torch, dtype)
        candidates = [attn_implementation] + (
            ["sdpa"] if attn_implementation != "sdpa" else []
        )
        self.model = None
        last_err: Exception | None = None
        for attn in candidates:
            try:
                self.model = cls(
                    model_name_or_path=model_name,
                    max_frames=1,
                    dtype=torch_dtype,
                    attn_implementation=attn,
                )
                break
            except (ImportError, ValueError, RuntimeError) as exc:
                last_err = exc
        if self.model is None and last_err is not None:
            raise last_err

    def encode_frames(
        self,
        frames_rgb: Sequence[np.ndarray],
        instruction: str = UNCOND_INSTRUCTION,
        batch_size: int = 8,
    ) -> np.ndarray:
        import torch
        from PIL import Image

        chunks = []
        for i in range(0, len(frames_rgb), batch_size):
            batch = frames_rgb[i : i + batch_size]
            inputs = [
                {"video": [Image.fromarray(fr)], "instruction": instruction}
                for fr in batch
            ]
            out = self.model.process(inputs, normalize=True)
            chunks.append(out.detach().to(torch.float32))
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return _l2_normalize_mat(torch.cat(chunks, dim=0).cpu().numpy())

    def encode_texts(
        self,
        texts: Sequence[str],
        instruction: str = QUESTION_INSTRUCTION,
        batch_size: int = 32,
    ) -> np.ndarray:
        import torch

        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = [{"text": t, "instruction": instruction} for t in batch]
            out = self.model.process(inputs, normalize=True)
            chunks.append(out.detach().to(torch.float32))
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return _l2_normalize_mat(torch.cat(chunks, dim=0).cpu().numpy())


# ── Video decoding ────────────────────────────────────────────────────────────


def find_video_file(video_dir: Path, video_id: str) -> Path | None:
    """Locate ``<video_id>.{mp4,avi,mkv,mov}`` recursively under ``video_dir``."""
    for ext in (".mp4", ".avi", ".mkv", ".mov"):
        matches = list(video_dir.rglob(f"{video_id}{ext}"))
        if matches:
            return matches[0]
    return None


def _decode_worker(args: tuple[str, list[float], int]) -> np.ndarray:
    """Decode RGB frames at exact timestamps in a torch-free spawned worker."""
    from decord import VideoReader, cpu

    video_path, ts, size = args
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1, width=size, height=size)
    fps = float(vr.get_avg_fps()) or 30.0
    n = len(vr)
    idx = [min(max(int(round(t * fps)), 0), n - 1) for t in ts]
    out = [vr.get_batch(idx[i : i + 32]).asnumpy() for i in range(0, len(idx), 32)]
    del vr
    return np.concatenate(out, axis=0) if out else np.empty((0, size, size, 3), np.uint8)


def decode_exact_frames_spawn(
    video_path: Path,
    ts: Sequence[float],
    frame_size: int = DEFAULT_EMBED_FRAME_SIZE,
) -> list[np.ndarray]:
    """Decode RGB frames using a spawned subprocess so decord never shares CUDA init."""
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        batch = ex.submit(_decode_worker, (str(video_path), list(ts), frame_size)).result()
    return [np.ascontiguousarray(batch[i]) for i in range(batch.shape[0])]


def _decode_grid_worker(args: tuple[str, float, int]) -> tuple[np.ndarray, np.ndarray]:
    """Decode grid-sampled RGB frames in a torch-free spawned worker."""
    from decord import VideoReader, cpu

    video_path, sample_fps, size = args
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1, width=size, height=size)
    vr_fps = float(vr.get_avg_fps()) or 30.0
    dec_idx, t_center = cached_frame_grid_indices_and_times(len(vr), vr_fps, sample_fps)
    out = [vr.get_batch(dec_idx[i : i + 32]).asnumpy() for i in range(0, len(dec_idx), 32)]
    del vr
    frames = np.concatenate(out, axis=0) if out else np.empty((0, size, size, 3), np.uint8)
    return frames, t_center


def cached_frame_grid_indices_and_times(
    n_total: int,
    video_fps: float,
    sample_fps: float = 0.5,
) -> tuple[list[int], np.ndarray]:
    """Compute decord frame indices and timestamps for the 0.5 fps retrieval cache.

    Uses ``np.linspace(0.0, max(duration - 1e-6, 0.0), max(2, round(duration * sample_fps)))``
    snapped to integer frames at ``video_fps``.
    """
    if n_total <= 0 or video_fps <= 0 or sample_fps <= 0:
        return [], np.zeros(0, dtype=np.float32)
    duration = n_total / video_fps
    n = max(2, int(round(duration * sample_fps)))
    target_times = np.linspace(0.0, max(duration - 1e-6, 0.0), n)
    dec_idx = [min(n_total - 1, max(0, int(round(float(t) * video_fps)))) for t in target_times]
    t_center = np.asarray([idx / video_fps for idx in dec_idx], dtype=np.float32)
    return dec_idx, t_center


def decode_grid_frames_spawn(
    video_path: Path,
    sample_fps: float = 0.5,
    frame_size: int = DEFAULT_EMBED_FRAME_SIZE,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Decode linspace-sampled RGB frames using a spawned subprocess."""
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        batch, t_center = ex.submit(_decode_grid_worker, (str(video_path), sample_fps, frame_size)).result()
    return [np.ascontiguousarray(batch[i]) for i in range(batch.shape[0])], t_center


def build_frame_embedding_cache(
    video_id: str,
    video_path: Path,
    frame_emb_dir: Path,
    encoder: QwenEmbeddingClient,
    sample_fps: float = 0.5,
    frame_size: int = DEFAULT_EMBED_FRAME_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load or build ``{video_id}__frames_retrieval.npz`` (L2-normalized emb, t_center)."""
    cache_path = frame_emb_dir / f"{video_id}__frames_retrieval.npz"
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        return _l2_normalize_mat(d["emb"]), d["t_center"].astype(np.float32)

    frames, t_center = decode_grid_frames_spawn(
        video_path, sample_fps=sample_fps, frame_size=frame_size
    )
    emb = encoder.encode_frames(frames, instruction=UNCOND_INSTRUCTION)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        emb=emb.astype(np.float16),
        t_center=t_center.astype(np.float32),
    )
    return emb, t_center


def embed_exact_frames(
    video_id: str,
    video_path: Path,
    ts: Sequence[float],
    encoder: QwenEmbeddingClient,
    exact_emb_dir: Path | None = None,
    frame_size: int = DEFAULT_EMBED_FRAME_SIZE,
) -> np.ndarray:
    """Return L2-normalized 2B embeddings for ``ts`` with optional ``.npz`` disk memoization."""
    keys = [f"{round(float(t), 3):.3f}" for t in ts]
    cache: dict[str, np.ndarray] = {}
    cache_path = (exact_emb_dir / f"{video_id}__exact.npz") if exact_emb_dir else None
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        cache = {str(k): d["emb"][i].astype(np.float32) for i, k in enumerate(d["keys"])}

    todo = sorted({k for k in keys if k not in cache})
    if todo:
        frames = decode_exact_frames_spawn(video_path, [float(k) for k in todo], frame_size)
        emb = encoder.encode_frames(frames, instruction=UNCOND_INSTRUCTION)
        cache.update({k: emb[i].astype(np.float32) for i, k in enumerate(todo)})
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            ks = sorted(cache)
            np.savez(
                cache_path,
                keys=np.array(ks),
                emb=np.stack([cache[k] for k in ks]).astype(np.float16),
            )

    return np.stack([cache[k] for k in keys])


def extract_frames_pil(
    video_path: Path,
    frames_sec: Sequence[float],
    frame_size: int = DEFAULT_QA_FRAME_SIZE,
) -> list[Any]:
    """Extract PIL Images at ``frames_sec`` from ``video_path``."""
    from PIL import Image

    try:
        import decord

        vr = decord.VideoReader(str(video_path), width=frame_size, height=frame_size)
        fps = float(vr.get_avg_fps()) or 30.0
        frame_indices = [min(max(int(round(t * fps)), 0), len(vr) - 1) for t in frames_sec]
        frames_np = vr.get_batch(frame_indices).asnumpy()
        return [Image.fromarray(frames_np[i]) for i in range(len(frames_np))]
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        images = []
        for t in frames_sec:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ret, frame = cap.read()
            if ret:
                rgb = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (frame_size, frame_size)
                )
                images.append(Image.fromarray(rgb))
        cap.release()
        return images


def decode_video_group(
    video_path: Path,
    recs: Sequence[dict[str, Any]],
    frame_size: int = DEFAULT_QA_FRAME_SIZE,
) -> list[tuple[dict[str, Any], dict[str, Any] | None, str | None]]:
    """Decode union of timestamps for all records sharing one video in one pass."""
    try:
        import decord

        vr = decord.VideoReader(str(video_path), width=frame_size, height=frame_size)
        fps = float(vr.get_avg_fps()) or 30.0
        n = len(vr)
        per_rec: list[tuple[list[float], list[int]] | None] = []
        union: set[int] = set()
        for rec in recs:
            fs = sorted(float(t) for t in rec.get("frames_sec", []))
            if not fs:
                per_rec.append(None)
                continue
            idx = [min(max(int(round(t * fps)), 0), n - 1) for t in fs]
            per_rec.append((fs, idx))
            union.update(idx)
        if not union:
            return [(rec, None, "no_frames") for rec in recs]
        uniq = sorted(union)
        frames_np = vr.get_batch(uniq).asnumpy()
        pos = {u: i for i, u in enumerate(uniq)}
        out = []
        for rec, pr in zip(recs, per_rec):
            if pr is None:
                out.append((rec, None, "no_frames"))
                continue
            fs, idx = pr
            arr = np.stack([frames_np[pos[i]] for i in idx]).astype(np.uint8)
            out.append((rec, {"frames_np": arr, "sec": fs}, None))
        return out
    except Exception:
        out = []
        for rec in recs:
            fs = sorted(float(t) for t in rec.get("frames_sec", []))
            if not fs:
                out.append((rec, None, "no_frames"))
                continue
            try:
                pil = extract_frames_pil(video_path, fs, frame_size)
                arr = np.stack([np.asarray(p.convert("RGB")) for p in pil]).astype(np.uint8)
                out.append((rec, {"frames_np": arr, "sec": fs}, None))
            except Exception as exc:
                out.append((rec, None, f"extract:{exc}"))
        return out


# ── Qwen3-VL-8B-Instruct QA inference ─────────────────────────────────────────


def load_qa_model(model_name: str = DEFAULT_QA_MODEL):
    """Load ``Qwen3-VL-8B-Instruct`` (or compatible VLM) with left-padding."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import is_accelerate_available

    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"

    base_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if is_accelerate_available():
        base_kwargs["device_map"] = "auto"

    model = None
    last_err: Exception | None = None
    for attn in ("flash_attention_2", "sdpa"):
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name, attn_implementation=attn, **base_kwargs
            )
            break
        except (ImportError, ValueError, RuntimeError) as exc:
            last_err = exc
    if model is None and last_err is not None:
        raise last_err

    if "device_map" not in base_kwargs:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model, processor


def answer_batch(
    batch_payload: Sequence[dict[str, Any]],
    batch_question: Sequence[str],
    batch_choices: Sequence[Sequence[str]],
    model,
    processor,
    max_new_tokens: int = 1024,
) -> list[tuple[int | None, str]]:
    """Answer a batch of MCQs in one ``generate()`` call using interleaved frames."""
    import torch
    from PIL import Image

    texts: list[str] = []
    images_flat: list[Any] = []
    for payload, q, c in zip(batch_payload, batch_question, batch_choices):
        imgs = [Image.fromarray(fr) for fr in payload["frames_np"]]
        images_flat.extend(imgs)
        content = build_interleaved_content(payload["sec"], imgs, q, c)
        msg = [{"role": "user", "content": content}]
        texts.append(
            processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
        )

    inputs = processor(
        text=texts, images=images_flat, padding=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    gen = out[:, inputs["input_ids"].shape[1] :]
    raws = processor.batch_decode(gen, skip_special_tokens=True)
    return [(parse_answer(r), r) for r in raws]


# ── Retrieval + QA orchestration & CLI ────────────────────────────────────────


def retrieve_frames_for_questions(
    questions: Sequence[dict[str, Any]],
    video_memories: dict[str, Sequence[float]],
    arm: str,
    top_k: int = DEFAULT_TOP_K,
    retrieval_mode: str = "exact",
    video_dir: Path | None = None,
    frame_emb_dir: Path | None = None,
    exact_emb_dir: Path | None = None,
    question_emb_path: Path | None = None,
    embed_model: str = DEFAULT_EMBED_MODEL,
    qwen_repo: str | None = None,
    embed_frame_size: int = DEFAULT_EMBED_FRAME_SIZE,
    cache_fps: float = 0.5,
) -> list[dict[str, Any]]:
    """Select ``top_k`` frames per question from per-video offline memories."""
    q_cache: dict[str, np.ndarray] = (
        load_question_cache(question_emb_path) if question_emb_path else {}
    )
    encoder: QwenEmbeddingClient | None = None

    def _get_encoder() -> QwenEmbeddingClient:
        nonlocal encoder
        if encoder is None:
            encoder = QwenEmbeddingClient(model_name=embed_model, qwen_repo=qwen_repo)
        return encoder

    missing_q = [q for q in questions if str(q["question_id"]) not in q_cache]
    if missing_q:
        vecs = _get_encoder().encode_texts([q["question"] for q in missing_q])
        for q, v in zip(missing_q, vecs):
            q_cache[str(q["question_id"])] = v

    frame_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    exact_cache: dict[str, tuple[list[float], np.ndarray]] = {}

    records: list[dict[str, Any]] = []
    for q in questions:
        qid = str(q["question_id"])
        vid = str(q["video_id"])
        mem = list(video_memories.get(vid, []))
        ts_sorted = sorted({round(float(t), 3) for t in mem})

        if len(ts_sorted) <= top_k:
            selected = ts_sorted
        elif retrieval_mode == "cached":
            if vid not in frame_cache:
                if frame_emb_dir is None:
                    raise ValueError("--frame-emb-dir is required for --retrieval cached")
                p = frame_emb_dir / f"{vid}__frames_retrieval.npz"
                if p.exists():
                    d = np.load(p, allow_pickle=True)
                    frame_cache[vid] = (
                        _l2_normalize_mat(d["emb"]),
                        d["t_center"].astype(np.float32),
                    )
                elif video_dir is not None:
                    vpath = find_video_file(video_dir, vid)
                    if vpath is None:
                        raise FileNotFoundError(f"Video {vid} not found under {video_dir}")
                    frame_cache[vid] = build_frame_embedding_cache(
                        vid,
                        vpath,
                        frame_emb_dir,
                        encoder=_get_encoder(),
                        sample_fps=cache_fps,
                        frame_size=embed_frame_size,
                    )
                else:
                    raise FileNotFoundError(f"Frame embedding cache not found: {p}")
            f_emb, f_t = frame_cache[vid]
            selected = select_topk_from_cache(
                ts_sorted, f_emb, f_t, q_cache[qid], k=top_k
            )
        else:
            if vid not in exact_cache:
                if video_dir is None:
                    raise ValueError("--video-dir is required for --retrieval exact")
                vpath = find_video_file(video_dir, vid)
                if vpath is None:
                    raise FileNotFoundError(f"Video {vid} not found under {video_dir}")
                f_emb = embed_exact_frames(
                    vid,
                    vpath,
                    ts_sorted,
                    encoder=_get_encoder(),
                    exact_emb_dir=exact_emb_dir,
                    frame_size=embed_frame_size,
                )
                exact_cache[vid] = (ts_sorted, f_emb)
            ts_v, f_emb = exact_cache[vid]
            selected = select_topk_exact(ts_v, f_emb, q_cache[qid], k=top_k)

        records.append(
            {
                "question_id": q["question_id"],
                "video_id": vid,
                "arm": arm,
                "frames_sec": selected,
            }
        )
    return records


def run_qa(
    frame_records: Sequence[dict[str, Any]],
    q_by_id: dict[str, dict[str, Any]],
    video_dir: Path,
    out_path: Path,
    qa_model: str = DEFAULT_QA_MODEL,
    frame_size: int = DEFAULT_QA_FRAME_SIZE,
    max_new_tokens: int = 1024,
    batch_size: int = 8,
    decode_workers: int = 4,
) -> None:
    """Decode selected frames and run batched VQA inference, writing JSONL answers."""
    model, processor = load_qa_model(qa_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_path_cache: dict[str, Path | None] = {}

    def _err_result(rec: dict[str, Any], q_meta: dict[str, Any] | None, err: str) -> dict[str, Any]:
        return {
            "question_id": rec["question_id"],
            "arm": rec["arm"],
            "video_id": rec["video_id"],
            "category": rec.get("category", q_meta.get("category", "") if q_meta else ""),
            "predicted_idx": None,
            "predicted_letter": None,
            "correct_idx": q_meta["correct_idx"] if q_meta else None,
            "correct": False,
            "error": err,
        }

    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for rec in frame_records:
        groups.setdefault(str(rec["video_id"]), []).append(rec)
    group_items = list(groups.items())

    def decode_group(vid: str, recs: list[dict[str, Any]]):
        if vid not in video_path_cache:
            video_path_cache[vid] = find_video_file(video_dir, vid)
        vpath = video_path_cache[vid]
        if vpath is None:
            return [(rec, None, "video_not_found") for rec in recs]
        return decode_video_group(vpath, recs, frame_size=frame_size)

    bs = max(1, batch_size)
    lookahead = max(1, decode_workers)
    n_done = 0
    t_start = time.perf_counter()

    with open(out_path, "w", encoding="utf-8") as fout, ThreadPoolExecutor(
        max_workers=lookahead
    ) as ex:
        futures: dict[int, Any] = {}
        for gi in range(min(lookahead, len(group_items))):
            vid, recs = group_items[gi]
            futures[gi] = ex.submit(decode_group, vid, recs)

        for gi, (vid, recs) in enumerate(group_items):
            decoded = futures.pop(gi).result()
            nxt = gi + lookahead
            if nxt < len(group_items):
                vid_n, recs_n = group_items[nxt]
                futures[nxt] = ex.submit(decode_group, vid_n, recs_n)

            answerable = []
            for rec, payload, err in decoded:
                q_meta = q_by_id.get(str(rec["question_id"]))
                if q_meta is None:
                    fout.write(
                        json.dumps(_err_result(rec, None, "question_not_found")) + "\n"
                    )
                elif err is not None or payload is None:
                    fout.write(
                        json.dumps(_err_result(rec, q_meta, err or "decode_error")) + "\n"
                    )
                else:
                    answerable.append((rec, q_meta, payload))

            for s in range(0, len(answerable), bs):
                chunk = answerable[s : s + bs]
                t0 = time.perf_counter()
                try:
                    preds = answer_batch(
                        [c[2] for c in chunk],
                        [c[1]["question"] for c in chunk],
                        [c[1]["choices"] for c in chunk],
                        model,
                        processor,
                        max_new_tokens=max_new_tokens,
                    )
                except Exception as exc:
                    for rec, q_meta, _ in chunk:
                        fout.write(
                            json.dumps(_err_result(rec, q_meta, f"generate:{exc}")) + "\n"
                        )
                    continue
                dt = round((time.perf_counter() - t0) / len(chunk), 2)
                for (rec, q_meta, payload), (pred_idx, raw) in zip(chunk, preds):
                    correct = pred_idx == q_meta["correct_idx"]
                    fout.write(
                        json.dumps(
                            {
                                "question_id": rec["question_id"],
                                "arm": rec["arm"],
                                "video_id": rec["video_id"],
                                "category": q_meta.get("category", ""),
                                "predicted_idx": pred_idx,
                                "predicted_letter": OPTION_LETTERS[pred_idx]
                                if pred_idx is not None
                                else None,
                                "correct_idx": q_meta["correct_idx"],
                                "correct": correct,
                                "raw_output": raw,
                                "n_frames": len(payload["sec"]),
                                "elapsed_sec": dt,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            fout.flush()
            n_done += len(recs)
            rate = n_done / max(1e-6, time.perf_counter() - t_start)
            print(
                f"[answer] video {gi + 1}/{len(group_items)} ({vid})  "
                f"{n_done}/{len(frame_records)} records ({rate:.2f} rec/s)",
                flush=True,
            )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--questions",
        default=str(DEFAULT_SUBSET_PATH),
        help="SuperMemory-VQA subset JSONL (defaults to bundled downstream/supermemory_subset.jsonl).",
    )
    ap.add_argument("--memory", help="Per-video memory JSON from memory_builders.py.")
    ap.add_argument("--frames", help="Pre-selected per-question frames JSONL (skips retrieval).")
    ap.add_argument("--arm", default="memory", help="Arm name tag for output records.")
    ap.add_argument("--video-dir", required=True, help="Directory holding <video_id>.mp4 files.")
    ap.add_argument("--out", required=False, default=None, help="Output answers JSONL (or frames JSONL if --select-only).")
    ap.add_argument("--frames-out", help="Optional path to also write retrieved frames JSONL.")
    ap.add_argument("--select-only", action="store_true", help="Run retrieval only; skip QA.")
    ap.add_argument("--build-frame-cache", action="store_true", help="Build {video_id}__frames_retrieval.npz caches in --frame-emb-dir and exit.")
    ap.add_argument("--cache-fps", type=float, default=0.5, help="Sampling rate for --build-frame-cache / auto-built cached retrieval (default 0.5).")
    ap.add_argument("--retrieval", choices=["exact", "cached"], default="exact")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--qwen-repo", default=None)
    ap.add_argument("--frame-emb-dir", default=None)
    ap.add_argument("--exact-emb-dir", default=None)
    ap.add_argument("--question-emb", default=None)
    ap.add_argument("--embed-frame-size", type=int, default=DEFAULT_EMBED_FRAME_SIZE)
    ap.add_argument("--qa-model", default=DEFAULT_QA_MODEL)
    ap.add_argument("--frame-size", type=int, default=DEFAULT_QA_FRAME_SIZE)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--decode-workers", type=int, default=4)
    args = ap.parse_args(argv)

    with open(args.questions, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    if args.build_frame_cache:
        if not args.frame_emb_dir:
            ap.error("--frame-emb-dir is required with --build-frame-cache")
        frame_emb_dir = Path(args.frame_emb_dir)
        video_dir = Path(args.video_dir)
        encoder = QwenEmbeddingClient(model_name=args.embed_model, qwen_repo=args.qwen_repo)
        for vid in sorted({str(q["video_id"]) for q in questions}):
            vpath = find_video_file(video_dir, vid)
            if vpath is None:
                raise FileNotFoundError(f"Video {vid} not found under {video_dir}")
            emb, t_center = build_frame_embedding_cache(
                vid,
                vpath,
                frame_emb_dir,
                encoder=encoder,
                sample_fps=args.cache_fps,
                frame_size=args.embed_frame_size,
            )
            print(f"[cache] {vid}: {len(t_center)} frames (dim={emb.shape[1] if emb.ndim == 2 else 0})")
        return

    if not args.out:
        ap.error("--out is required unless --build-frame-cache is set")

    q_by_id = {str(q["question_id"]): q for q in questions}

    if args.frames:
        with open(args.frames, encoding="utf-8") as f:
            frame_records = [json.loads(line) for line in f if line.strip()]
    elif args.memory:
        memories = json.loads(Path(args.memory).read_text(encoding="utf-8"))
        frame_records = retrieve_frames_for_questions(
            questions=questions,
            video_memories=memories,
            arm=args.arm,
            top_k=args.top_k,
            retrieval_mode=args.retrieval,
            video_dir=Path(args.video_dir),
            frame_emb_dir=Path(args.frame_emb_dir) if args.frame_emb_dir else None,
            exact_emb_dir=Path(args.exact_emb_dir) if args.exact_emb_dir else None,
            question_emb_path=Path(args.question_emb) if args.question_emb else None,
            embed_model=args.embed_model,
            qwen_repo=args.qwen_repo,
            embed_frame_size=args.embed_frame_size,
            cache_fps=args.cache_fps,
        )
    else:
        raise SystemExit("Provide either --memory or --frames")

    frames_dest = Path(args.out) if args.select_only else (
        Path(args.frames_out) if args.frames_out else None
    )
    if frames_dest is not None:
        frames_dest.parent.mkdir(parents=True, exist_ok=True)
        with open(frames_dest, "w", encoding="utf-8") as f:
            for rec in frame_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[retrieve] wrote {len(frame_records)} records -> {frames_dest}")

    if args.select_only:
        return

    run_qa(
        frame_records=frame_records,
        q_by_id=q_by_id,
        video_dir=Path(args.video_dir),
        out_path=Path(args.out),
        qa_model=args.qa_model,
        frame_size=args.frame_size,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        decode_workers=args.decode_workers,
    )


if __name__ == "__main__":
    main()
