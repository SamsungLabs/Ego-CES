# Criterion-Conditioned Embedding Baselines & Diagnostics

Uses the shared embedding instructions in `baselines/prompts/embedding_shared.txt`
(`query` only for conditioned extraction; pass `--prompt-template "Represent the video for {query}"`
to match the paper's ASOT runs) and caches 1-fps per-record `.npz`
embeddings for training-free decoding and diagnostic scoring.

## Feature Extractors

- `extract_lco_omni.py`: `LCO-Embedding/LCO-Embedding-Omni-7B`
- `extract_qwen3_emb.py`: `Qwen/Qwen3-VL-Embedding-2B` / `8B` (requires `--qwen-repo` / `$QWEN_REPO`)

## Decoders (Standard Ego-CES Prediction JSONL)

- `decode_asot.py`: Training-free ASOT (`eps=0.02`, `alpha=0.5`, `radius=0.02`, `seed=0`, `k=auto`).
- `decode_abd.py`: K-free ABD with the paper settings for every encoder (`smooth=7`, `win=10`, `nms=5`, `thr_pct=95.0`).

## Diagnostics

The Boundary-AP / Oracle-K representation diagnostics (Table 2) are not in this
release yet; they will be released later.

## Omitted Probes

The 5-fold video-disjoint linear boundary probe is omitted because no local
implementation exists in the reference repositories.
