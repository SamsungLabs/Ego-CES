#!/usr/bin/env python3
"""Extract per-frame embeddings with LCO-Embedding-Omni-7B and cache to .npz.

Uses the shared prompt templates in ``baselines/prompts/embedding_shared.txt``:
  - ``--mode cond``   : ``Represent this video frame to answer the question: what is {criterion}?``
                        (populated with ``query`` only, never ``granularity_reference``)
  - ``--mode uncond`` : ``Describe the overall semantic content of this egocentric video.``
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from baselines.embedding.cache import embed_records, load_records
from baselines.prompts import load_embedding_prompts

DEFAULT_MODEL = "LCO-Embedding/LCO-Embedding-Omni-7B"


def _to_pil(frame):
    from PIL import Image

    if isinstance(frame, str):
        return Image.open(frame).convert("RGB")
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    return Image.fromarray(frame)


class LCOFrameEmbedder:
    """Pretrained LCO-Embedding-Omni-7B: one instruction-fused vector per frame."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        dtype: str = "bfloat16",
        attn_implementation: str = "flash_attention_2",
        batch_size: int = 8,
    ):
        import torch
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        n_cpu = int(os.environ.get("TORCH_NUM_THREADS", "0")) or (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
        )
        torch.set_num_threads(n_cpu)

        self.batch_size = batch_size
        self.torch_dtype = getattr(torch, dtype)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_name)

        attn_candidates = [attn_implementation]
        if attn_implementation != "sdpa":
            attn_candidates.append("sdpa")
        self.model = None
        last_err: Exception | None = None
        for attn in attn_candidates:
            try:
                self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=self.torch_dtype,
                    attn_implementation=attn,
                    device_map="auto",
                )
                self.attn_used = attn
                break
            except (ImportError, ValueError, RuntimeError) as exc:
                last_err = exc
        if self.model is None:
            raise last_err  # type: ignore[misc]
        self.model.eval()

    @staticmethod
    def _last_token_pool(last_hidden, attention_mask):
        import torch

        last_idx = attention_mask.cumsum(dim=1).argmax(dim=1)
        return last_hidden[torch.arange(last_hidden.size(0), device=last_hidden.device), last_idx]

    def _encode_batch(self, images, instruction: str):
        import torch
        import torch.nn.functional as F
        from qwen_omni_utils import process_mm_info

        messages = [
            [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": instruction},
            ]}]
            for img in images
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        _, image_inputs, _ = process_mm_info(messages, use_audio_in_video=False)
        inputs = self.processor(
            text=text, images=image_inputs, return_tensors="pt", padding=True
        )
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs, output_hidden_states=True)
        pooled = self._last_token_pool(out.hidden_states[-1], inputs["attention_mask"])
        return F.normalize(pooled.float(), p=2, dim=1)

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
            images = [_to_pil(f) for f in batch]
            chunks.append(self._encode_batch(images, instruction))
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
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--attn", default="flash_attention_2")
    p.add_argument("--batch-size", type=int, default=4)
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
    embedder = LCOFrameEmbedder(
        model_name=args.model,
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
    print(f"[extract_lco_omni] embedded {len(cache)}/{len(records)} records -> {args.embed_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
