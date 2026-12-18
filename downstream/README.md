# Downstream Episodic-Memory SuperMemory-VQA Pipeline

This directory implements the task-oriented episodic-memory VQA evaluation from Section 7 and Appendix E of the Ego-CES paper.

## Files & Bundled Data

- `supermemory_subset.jsonl`: Bundled 210-question, 3-recording SuperMemory-VQA evaluation subset (`Person_1_session_1_01312026_glasses_1266`: 79, `Person_6_session_1_03292026_glasses_1264`: 70, `Person_7_session_1_03292026_glasses_1274`: 61; 183 object/location-related questions).
- `human_episodes.jsonl`: Bundled human episode annotations (14 records across `location`, `object`, `activity`, and `activity_step`).
- `fetch_vqa.py`: Optional helper to re-download `all_qa.json` and the raw Project Aria MP4s from `OSU-AIoT-MLSys-Lab/SuperMemory-VQA`.
- `memory_builders.py`: Builds fixed-budget (`B=80` by default) or dense per-video offline memories:
  - `uniform` ($M_{\text{uni}}$): equal-duration chunk centers.
  - `kmeans` ($M_{\text{vis}}$): unconditional `Qwen3-VL-Embedding-2B` k-means medoids (`seed=0`).
  - `dense` ($M_{\text{dense}}$): every frame of the 0.5 fps retrieval cache (pass `--frame-emb-dir`).
  - `human` ($M_{\text{obj}}$, $M_{\text{loc}}$, $M_{\text{act}}$ via `--criteria activity_step`, $M_{\text{obj+loc}}$): Algorithm 1 greedy episode-to-budget allocator on human episode annotations (single or `+`-pooled criteria).
  - `pred`: Algorithm 1 applied to any standard Ego-CES prediction JSONL loaded via `egoces.schema.load_pred_jsonl`.
  - `oracle_evid` ($M_{\text{evid}}$): dataset-evidence oracle upper bound.
- `retrieve_and_qa.py`: Top-8 frame retrieval (`Qwen/Qwen3-VL-Embedding-2B`) followed by interleaved-timestamp MCQ inference (`Qwen/Qwen3-VL-8B-Instruct`).
- `evaluate_qa.py`: Strict and partial scoring, exact two-sided McNemar test vs. uniform, and event-clustered bootstrap 95% confidence intervals.

## Video Download (Optional, for Retrieval & QA)

Source MP4 recordings are not bundled in this repository. To download the 3 SuperMemory-VQA recordings (`OSU-AIoT-MLSys-Lab/SuperMemory-VQA`), accept the dataset terms on Hugging Face, run `hf auth login`, and execute:

```bash
python -m downstream.fetch_vqa \
  --all-qa workdirs/supermemory/all_qa.json \
  --video-dir workdirs/supermemory/videos
```

## Example Usage

0. **Precompute the 0.5 fps retrieval cache** (needed for `kmeans` / `dense` and cached-retrieval parity with the paper's `M_vis`, `M_dense`, and Table 3 `M_evid` runs):

```bash
python -m downstream.retrieve_and_qa \
  --build-frame-cache \
  --video-dir workdirs/supermemory/videos \
  --frame-emb-dir workdirs/supermemory/frame_cache
```

1. **Build an 80-frame (or dense) memory** (runs on CPU using the bundled JSONL files or `frame_cache`):

```bash
# Uniform (M_uni)
python -m downstream.memory_builders \
  --method uniform --budget 80 \
  --out workdirs/supermemory/mem_uniform.json

# Dense grid from the 0.5 fps cache (M_dense)
python -m downstream.memory_builders \
  --method dense --frame-emb-dir workdirs/supermemory/frame_cache \
  --out workdirs/supermemory/mem_dense.json

# Human object+location episodes (M_obj+loc)
python -m downstream.memory_builders \
  --method human --criteria object+location --budget 80 \
  --out workdirs/supermemory/mem_obj_loc.json

# Predicted Ego-CES segments / boundaries
python -m downstream.memory_builders \
  --method pred --criteria object --budget 80 \
  --pred-jsonl path/to/predictions.jsonl \
  --gt-jsonl path/to/gt.jsonl \
  --out workdirs/supermemory/mem_pred_obj.json
```

2. **Retrieve top-8 frames and run QA** (requires GPU + source videos; Table 3 paper runs used `--retrieval exact` for `uniform` / `human` / `pred` and `--retrieval cached --frame-emb-dir workdirs/supermemory/frame_cache` for `kmeans` / `dense` / `B=80` `oracle_evid`):

```bash
python -m downstream.retrieve_and_qa \
  --memory workdirs/supermemory/mem_obj_loc.json \
  --arm obj+loc \
  --video-dir workdirs/supermemory/videos \
  --out workdirs/supermemory/ans_obj_loc.jsonl
```

3. **Score and run statistical tests**:

```bash
python -m downstream.evaluate_qa \
  --answers workdirs/supermemory/ans_uniform.jsonl workdirs/supermemory/ans_obj_loc.jsonl \
  --baseline uniform \
  --latex \
  --out workdirs/supermemory/summary.json
```
