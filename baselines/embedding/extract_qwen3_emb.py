#!/usr/bin/env python3
"""Extract per-frame embeddings with Qwen3-VL-Embedding (2B / 8B) and cache to .npz.

Uses the shared prompt templates in ``baselines/prompts/embedding_shared.txt``:
  - ``--mode cond``   : ``Represent this video frame to answer the question: what is {criterion}?``
                        (populated with ``query`` only, never ``granularity_reference``)
  - ``--mode uncond`` : ``Describe the overall semantic content of this egocentric video.``
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

from baselines.embedding.cache import embed_records, load_records
from baselines.prompts import load_embedding_prompts

MODEL_ALIASES = {
    "2b": "Qwen/Qwen3-VL-Embedding-2B",
    "2B": "Qwen/Qwen3-VL-Embedding-2B",
    "8b": "Qwen/Qwen3-VL-Embedding-8B",
    "8B": "Qwen/Qwen3-VL-Embedding-8B",
}


def _default_qwen_repo() -> str:
    return os.environ.get("QWEN_REPO", os.path.expanduser("~/Qwen3-VL-Embedding"))


def _to_pil(frame):
    from PIL import Image

    if isinstance(frame, str):
        return Image.open(frame).convert("RGB")
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    return Image.fromarray(frame)


def _load_embedder_cls(qwen_repo: str):
    path = Path(qwen_repo) / "src" / "models" / "qwen3_vl_embedding.py"
    if not path.exists():
        raise FileNotFoundError(
            f"Qwen3VLEmbedder not found at {path}. Clone "
            "https://github.com/QwenLM/Qwen3-VL-Embedding and pass --qwen-repo / $QWEN_REPO."
        )
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module.Qwen3VLEmbedder


class QwenFrameEmbedder:
    """Pretrained Qwen3-VL-Embedding: one L2-normalized vector per frame."""

    def __init__(
        self,
        model_name: str = MODEL_ALIASES["2B"],
        qwen_repo: str | None = None,
        dtype: str = "float16",
        attn_implementation: str = "flash_attention_2",
        batch_size: int = 16,
    ):
        import torch

        n_cpu = int(os.environ.get("TORCH_NUM_THREADS", "0")) or (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
        )
        torch.set_num_threads(n_cpu)

        embedder_cls = _load_embedder_cls(qwen_repo or _default_qwen_repo())
        torch_dtype = getattr(torch, dtype)
        self.batch_size = batch_size

        attn_candidates = [attn_implementation]
        if attn_implementation != "sdpa":
            attn_candidates.append("sdpa")
        self.model = None
        last_err: Exception | None = None
        for attn in attn_candidates:
            try:
                self.model = embedder_cls(
                    model_name_or_path=model_name,
                    max_frames=1,
                    dtype=torch_dtype,
                    attn_implementation=attn,
                )
                self.attn_used = attn
                break
            except (ImportError, ValueError, RuntimeError) as exc:
                last_err = exc
        if self.model is None:
            raise last_err  # type: ignore[misc]

    def embed_frames(self, frames, query: str, template: str) -> list[list[float]]:
        import torch

        cond_tpl, uncond_prompt = load_embedding_prompts()
        if template and "{criterion}" in template:
            instruction = template.format(criterion=query)
        elif template and "{query}" in template:
            instruction = template.format(query=query)
        elif template:
            instruction = template
        else:
            instruction = uncond_prompt or cond_tpl.format(criterion=query)

        chunks: list = []
        for i in range(0, len(frames), self.batch_size):
            batch = frames[i:i + self.batch_size]
            inputs = [
                {"video": [_to_pil(f)], "instruction": instruction}
                for f in batch
            ]
            out = self.model.process(inputs, normalize=True)
            chunks.append(out.detach().to(torch.float32))
        if not chunks:
            return []
        return torch.cat(chunks, dim=0).cpu().numpy().tolist()


def main(argv: list[str] | None = None) -> int:
    cond_tpl, uncond_prompt = load_embedding_prompts()

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Input GT JSONL.")
    p.add_argument("--root", default=None, help="Combined root; video = ROOT/{dataset}/{video_path}.")
    p.add_argument("--video-root", default=None, help="Single root; video = video_root/{video_path}.")
    p.add_argument("--embed-dir", required=True, help="Directory to write per-record .npz embeddings.")
    p.add_argument("--mode", choices=("cond", "uncond"), default="cond")
    p.add_argument("--model", default="2B", help="2B / 8B alias or HuggingFace model ID.")
    p.add_argument("--qwen-repo", default=_default_qwen_repo(), help="Clone of QwenLM/Qwen3-VL-Embedding (or $QWEN_REPO).")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--attn", default="flash_attention_2")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--prompt-template", default=None, help="Optional cond prompt template override (e.g. 'Represent the video for {query}').")
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--clip-end-fallback", choices=("segment", "video"), default="segment")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    args = p.parse_args(argv)

    if bool(args.root) == bool(args.video_root):
        sys.exit("ERROR: pass exactly one of --root or --video-root.")
    root = Path(args.root).resolve() if args.root else None
    video_root = Path(args.video_root).resolve() if args.video_root else None
    if not (root or video_root).exists():
        sys.exit(f"ERROR: video root does not exist: {root or video_root}")

    records = load_records(args.input, args.datasets, args.limit, args.skip)
    if args.mode == "cond":
        template = args.prompt_template if args.prompt_template is not None else cond_tpl
    else:
        template = uncond_prompt
    model_name = MODEL_ALIASES.get(args.model, args.model)
    embedder = QwenFrameEmbedder(
        model_name=model_name,
        qwen_repo=args.qwen_repo,
        dtype=args.dtype,
        attn_implementation=args.attn,
        batch_size=args.batch_size,
    )
    cache = embed_records(
        records,
        embedder.embed_frames,
        root=root,
        video_root=video_root,
        fps_sample=args.fps,
        template=template,
        clip_end_fallback=args.clip_end_fallback,
        embed_dir=Path(args.embed_dir),
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    print(f"[extract_qwen3_emb] embedded {len(cache)}/{len(records)} records -> {args.embed_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
