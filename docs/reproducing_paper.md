# Reproducing Paper Results

This guide provides the exact verified commands to evaluate predictions, run all ported baselines, and reproduce the Section 7 SuperMemory-VQA downstream episodic-memory experiments.

> **Benchmark version:** The paper's numbers use `data/egoces_v1.jsonl` (original per-record clip windows), so every command below reads v1. For new evaluations we recommend `data/egoces_v2.jsonl`, which cuts all records of a video to one shared window; its scores are not directly comparable with the paper. See [Benchmark Versions](data_preparation.md#benchmark-versions).

> **Prerequisite:** Install the core package (`pip install -e .`) and prepare the benchmark videos following [`docs/data_preparation.md`](data_preparation.md). All baselines use **query-only** inputs (`query` field only; `granularity_reference` is never provided by default).

---

## 1. Evaluating Predictions

Evaluate any prediction JSONL against [`data/egoces_v1.jsonl`](../data/egoces_v1.jsonl) with video-level bootstrap 95% confidence intervals:

```bash
egoces-eval \
  --gt data/egoces_v1.jsonl \
  --pred workdirs/pred.jsonl \
  --name "MethodName" \
  --bootstrap 1000 \
  --json-out workdirs/eval.json
```

### Including CCSA (Label Accuracy)

CCSA requires the `openai` extra (`pip install -e ".[ccsa]"`) and an `OPENAI_API_KEY` environment variable for the locked `gpt-5-mini` rubric judge (`reasoning_effort="minimal"`):

```bash
OPENAI_API_KEY=... egoces-eval \
  --gt data/egoces_v1.jsonl \
  --pred workdirs/pred.jsonl \
  --name "MethodName" \
  --ccsa \
  --ccsa-cache workdirs/ccsa_cache.jsonl \
  --bootstrap 1000 \
  --json-out workdirs/eval_ccsa.json
```

See [`docs/prediction_format.md`](prediction_format.md) for all evaluation flags and metric definitions.

---

## 2. Running Ported Baselines

### 2.1 Uniform (Oracle-Count)

Places $K^*$ equally spaced interior boundaries over each record's annotated extent (CPU-only, no video files needed):

```bash
python -m baselines.uniform \
  --gt data/egoces_v1.jsonl \
  --out workdirs/pred_uniform.jsonl
```

---

### 2.2 Generic Event Boundary Detection (`EfficientGEBD`)

Uses [`baselines/gebd/run_efficientgebd.py`](../baselines/gebd/run_efficientgebd.py) with the `EfficientGEBD-CSN(R50)-L2L3L4` configuration ([`baselines/gebd/configs/csn_r50_l4.yaml`](../baselines/gebd/configs/csn_r50_l4.yaml)). Table 1 in the paper scored the threshold-swept operating point (`--threshold 0.46 --min-segment-seconds 10.0`; CLI default `--threshold 0.5`). Because GEBD is criterion-agnostic, inference runs once per unique video clip.

1. Clone the upstream repository and obtain the checkpoint (`model_best.pth`):
   ```bash
   git clone https://github.com/Ziwei-Zheng/EfficientGEBD baselines/gebd/src
   ```
   (Or set `--efficientgebd-src` / `EFFICIENTGEBD_SRC`.)

2. Run inference with raw score caching:
   ```bash
   python -m baselines.gebd.run_efficientgebd \
     --input data/egoces_v1.jsonl \
     --output workdirs/pred_efficientgebd.jsonl \
     --video-root ./videos \
     --checkpoint /path/to/model_best.pth \
     --score-cache workdirs/gebd_scores \
     --threshold 0.5 \
     --min-segment-seconds 10.0
   ```

3. Re-threshold cached scores off-GPU:
   ```bash
   python -m baselines.gebd.run_efficientgebd \
     --input data/egoces_v1.jsonl \
     --output workdirs/pred_efficientgebd_t05.jsonl \
     --video-root ./videos \
     --checkpoint model_best.pth \
     --score-cache workdirs/gebd_scores \
     --require-cached-scores \
     --threshold 0.5
   ```

---

### 2.3 Direct VLM Baselines

The Gemini runner uses the query-only system/user prompt template in [`baselines/prompts/vlm_shared.txt`](../baselines/prompts/vlm_shared.txt) and post-processing utilities in [`baselines/vlm/chunking.py`](../baselines/vlm/chunking.py) (up to 5 JSON-parse/schema retries, `--min-segment-seconds 2.0`, adjacent same-label merge). Install dependencies via [`baselines/vlm/requirements.txt`](../baselines/vlm/requirements.txt).

#### Gemini 2.5 Flash

Whole-clip segmentation via the Gemini Files API with per-video explicit context caching (requires `GEMINI_API_KEY`):

```bash
GEMINI_API_KEY=... python -m baselines.vlm.run_gemini \
  --input data/egoces_v1.jsonl \
  --output workdirs/pred_gemini.jsonl \
  --video-root ./videos \
  --vision-model gemini-2.5-flash \
  --min-segment-seconds 2.0
```

---

### 2.4 Criterion-Conditioned Embedding Pipelines & Diagnostics

Uses the shared instruction templates in [`baselines/prompts/embedding_shared.txt`](../baselines/prompts/embedding_shared.txt) to extract 1-fps per-record `.npz` embeddings, then runs training-free decoding (ASOT / ABD).

#### Step A: Extract Frame Embeddings

**LCO-Embedding-Omni-7B:**

```bash
# Criterion-conditioned embeddings
python -m baselines.embedding.extract_lco_omni \
  --input data/egoces_v1.jsonl \
  --video-root ./videos \
  --embed-dir workdirs/emb_lco_cond \
  --mode cond

# Conditioned embeddings with the ASOT prompt used in the paper
python -m baselines.embedding.extract_lco_omni \
  --input data/egoces_v1.jsonl \
  --video-root ./videos \
  --embed-dir workdirs/emb_lco_asot \
  --mode cond \
  --prompt-template "Represent the video for {query}"
```

**Qwen3-VL-Embedding (`2B` or `8B`, requires a clone of `QwenLM/Qwen3-VL-Embedding` via `--qwen-repo` or `$QWEN_REPO`):**

```bash
python -m baselines.embedding.extract_qwen3_emb \
  --input data/egoces_v1.jsonl \
  --video-root ./videos \
  --embed-dir workdirs/emb_qwen2b_cond \
  --model 2B \
  --mode cond \
  --qwen-repo /path/to/Qwen3-VL-Embedding

# Conditioned embeddings with the ASOT prompt used in the paper
python -m baselines.embedding.extract_qwen3_emb \
  --input data/egoces_v1.jsonl \
  --video-root ./videos \
  --embed-dir workdirs/emb_qwen2b_asot \
  --model 2B \
  --mode cond \
  --prompt-template "Represent the video for {query}" \
  --qwen-repo /path/to/Qwen3-VL-Embedding
```

#### Step B: Training-Free Boundary Decoding (ASOT & ABD)

**ASOT** (paper defaults: `--eps 0.02 --alpha 0.5 --radius 0.02 --seed 0 --k auto`; decode the `--prompt-template "Represent the video for {query}"` embeddings):

```bash
python -m baselines.embedding.decode_asot \
  --gt data/egoces_v1.jsonl \
  --embed-dir workdirs/emb_lco_asot \
  --out workdirs/pred_lco_asot.jsonl
```

**ABD** (K-free; paper defaults for every encoder: `--smooth 7 --win 10 --nms 5 --thr-pct 95.0`):

```bash
python -m baselines.embedding.decode_abd \
  --gt data/egoces_v1.jsonl \
  --embed-dir workdirs/emb_lco_cond \
  --out workdirs/pred_lco_abd.jsonl
```

---

## 3. Paper Baselines Omitted from This Repository

The following models and probes reported in the paper are **not included** in this code release because their upstream weights or inference/training scripts are not hosted in this repository:

- **`DiffGEBD`** (`baselines/gebd/`): Omitted; upstream code and checkpoints are not bundled.
- **`Qwen3.5-397B-A17B`, `Qwen3-VL-235B-A22B-Instruct`, and `Qwen3.6-35B-A3B` direct-VLM runners** (`baselines/vlm/`): Omitted; direct-VLM inference scripts for these models are not included.
- **5-fold video-disjoint linear boundary probe** (`baselines/embedding/`): Omitted; probe training script is not included.
- **Boundary-AP / Oracle-K representation diagnostics (Table 2)**: Not included yet; this code will be released later.
- **`EgoGPT-7B` direct-VLM runner** (`baselines/vlm/`): Not included yet; this code will be released later.

Any predictions generated externally by these models can still be scored using `egoces-eval` as long as they follow [`docs/prediction_format.md`](prediction_format.md).

---

## 4. Downstream SuperMemory-VQA Pipeline (Section 7)

The [`downstream/`](../downstream/) package implements the episodic-memory VQA evaluation on the 210-question, 3-recording SuperMemory-VQA subset (183 object/location questions).

Bundled data in [`downstream/`](../downstream/):
- [`downstream/supermemory_subset.jsonl`](../downstream/supermemory_subset.jsonl): 210 filtered QA records across 3 Project Aria recordings.
- [`downstream/human_episodes.jsonl`](../downstream/human_episodes.jsonl): 14 human episode annotation records (`location`, `object`, `activity`, `activity_step`).

### Step 1: Download Source Videos (Required for Retrieval & QA)

Accept the dataset terms for `OSU-AIoT-MLSys-Lab/SuperMemory-VQA` on Hugging Face, run `hf auth login`, and fetch the 3 MP4 recordings. Keep the default `--out`: the bundled `downstream/supermemory_subset.jsonl` is the frozen 210-question subset used in the paper, and the live dataset has since changed.

```bash
python -m downstream.fetch_vqa \
  --all-qa workdirs/supermemory/all_qa.json \
  --video-dir workdirs/supermemory/videos
```

### Step 2: Build Fixed-Budget Offline Memories (`B = 80`)

Runs on CPU using the bundled JSONL files (or any Ego-CES prediction JSONL via `--method pred --pred-jsonl`):

```bash
# Uniform baseline (M_uni)
python -m downstream.memory_builders \
  --method uniform \
  --budget 80 \
  --out workdirs/supermemory/mem_uniform.json

# Human object + location episodes (M_obj+loc via Algorithm 1)
python -m downstream.memory_builders \
  --method human \
  --criteria object+location \
  --budget 80 \
  --out workdirs/supermemory/mem_obj_loc.json

# Human activity step episodes (M_act via Algorithm 1)
python -m downstream.memory_builders \
  --method human \
  --criteria activity_step \
  --budget 80 \
  --out workdirs/supermemory/mem_act.json

# Dense memory (M_dense): every frame of the 0.5 fps retrieval cache
# (build it first with `python -m downstream.retrieve_and_qa --build-frame-cache`, see downstream/README.md)
python -m downstream.memory_builders \
  --method dense \
  --frame-emb-dir workdirs/supermemory/frame_cache \
  --out workdirs/supermemory/mem_dense.json

# Plug-in Ego-CES prediction JSONL (pass the SuperMemory recording GT JSONL)
python -m downstream.memory_builders \
  --method pred \
  --criteria object \
  --budget 80 \
  --pred-jsonl workdirs/pred.jsonl \
  --gt-jsonl path/to/supermemory_gt.jsonl \
  --out workdirs/supermemory/mem_pred_obj.json
```

Additional supported `--method` modes in [`downstream/memory_builders.py`](../downstream/memory_builders.py):
- `kmeans` ($M_{\text{vis}}$, requires `--frame-emb-dir`), `oracle_evid` ($M_{\text{evid}}$, requires `--sweep-answers`; the paper's Table 3 memory uses the default single round-robin pass, so Person_7 keeps 45 frames; `--fill-remaining` tops every recording up to the budget).
- $M_{\text{obj}}^{\text{auto}}$ uses `--method pred --criteria object` on LCO-Omni-7B + ABD predictions for the 3 SuperMemory recordings. Decode them with `--smooth 3 --win 5 --nms 10 --thr-pct 85`, not the Table 1 ABD defaults. The original predictions were not archived. With these settings, and LCO-Omni frames downscaled to about 384×384 for speed (the original and the release use native resolution), a reproduction gave F1@5s 0.480 and 44.3% strict / 53.8% partial, vs the paper's F1 0.458 and 39.5% / 51.7%. That is +4.8 pp strict, outside the ±2 pp of the other rows. The direction holds (higher boundary F1, higher QA accuracy), but the number is not reproduced.
- Retrieval mode: the paper ran `--retrieval exact` for `uniform`, `human` and `pred` memories, and `--retrieval cached --frame-emb-dir workdirs/supermemory/frame_cache` for `kmeans`, `dense` and `oracle_evid`.

### Step 3: Retrieve Top-8 Frames & Run VLM QA (Requires GPU + Videos)

Retrieves top-8 frames per question with `Qwen/Qwen3-VL-Embedding-2B` and runs interleaved-timestamp MCQ inference with `Qwen/Qwen3-VL-8B-Instruct`:

```bash
python -m downstream.retrieve_and_qa \
  --memory workdirs/supermemory/mem_uniform.json \
  --arm uniform \
  --video-dir workdirs/supermemory/videos \
  --out workdirs/supermemory/ans_uniform.jsonl

python -m downstream.retrieve_and_qa \
  --memory workdirs/supermemory/mem_obj_loc.json \
  --arm obj+loc \
  --video-dir workdirs/supermemory/videos \
  --out workdirs/supermemory/ans_obj_loc.jsonl
```

### Step 4: Score & Run Statistical Significance Tests

Computes strict and partial accuracy, exact two-sided McNemar $p$-values vs. `--baseline`, and event-clustered bootstrap 95% CIs (`--n-boot 10000`, `--seed 0`):

```bash
python -m downstream.evaluate_qa \
  --answers workdirs/supermemory/ans_uniform.jsonl workdirs/supermemory/ans_obj_loc.jsonl \
  --baseline uniform \
  --latex \
  --out workdirs/supermemory/summary.json
```
