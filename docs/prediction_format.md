# Prediction Format & Evaluation CLI Reference

This document specifies the standardized Ego-CES prediction JSONL format, timestamp and normalization semantics, and the full CLI reference for `egoces-eval` (`python -m egoces.cli`).

---

## Standardized Prediction JSONL Schema

Predictions are stored as UTF-8 JSON Lines (`.jsonl`), one JSON object per evaluated record, matched to ground truth by `id` (corresponding to `GTRecord.id` in [`egoces/schema.py`](../egoces/schema.py)).

Each record MUST contain `"id"` and **one** of the following three timestamp-based boundary representations:

### Option A: `segments` (Recommended for VLMs, ASOT, GEBD, and Downstream Use)

A contiguous or partial list of predicted temporal segments with state labels:

```json
{
  "id": "f47c25c2-1c7c-5c9a-88c4-ab233d7353f6",
  "segments": [
    {"label": "coffee preparation", "start_second": 0.0, "end_second": 42.0, "start_frame": 0, "end_frame": 1260},
    {"label": "orange juice preparation", "start_second": 42.0, "end_second": 120.5, "start_frame": 1260, "end_frame": 3615}
  ]
}
```

- `label` (`str`): Predicted episode state label (used by CCSA).
- `start_second` (`float`), `end_second` (`float`): Segment bounds in **clip-relative seconds**.
- `start_frame` (`int`), `end_frame` (`int`): Optional frame indices. Boundary derivation in `PredictionRecord` uses **seconds only** (`start_second`, `end_second`).

### Option B: `boundary_seconds` (Explicit Point Boundaries)

An ordered list of interior boundary timestamps in **clip-relative seconds**:

```json
{
  "id": "f47c25c2-1c7c-5c9a-88c4-ab233d7353f6",
  "boundary_seconds": [41.5, 121.01, 125.96, 173.43]
}
```

### Option C: `boundary_chunk_seconds` (Explicit Uncertain Boundary Intervals)

A list of `[start_second, end_second]` intervals in **clip-relative seconds**:

```json
{
  "id": "f47c25c2-1c7c-5c9a-88c4-ab233d7353f6",
  "boundary_chunk_seconds": [[41.0, 42.0], [172.2, 174.66]]
}
```

> **Note:** Legacy frame-index-only keys (`boundary_frames`, `boundary_chunks`) are rejected by `PredictionRecord` with `ValueError("Frame index based evaluation is unreliable")`. Always emit clip-relative seconds.

---

## Protocol Semantics

### 1. Clip-Relative Timestamps

All timestamps in prediction JSONL files (`start_second`, `end_second`, `boundary_seconds`, `boundary_chunk_seconds`) MUST be **clip-relative**:
- `0.0` is the start of the evaluated clip (`clip_start_second` of that record). In `data/egoces_v1.jsonl` (paper), records of the same video can have different `clip_start_second` values; in `data/egoces_v2.jsonl` (recommended) all records of a video share one window.
- The evaluation window `[T0, T1]` is defined by `evaluation_window(gt)` (from `clip_window(gt)[0]` to `annotated_extent(gt.segments)`).

### 2. Partition Completion (`eps = 5.0 s`)

When `load_pred_jsonl(..., gt_records=gt)` loads `segments`-based predictions (default in `egoces-eval`), `complete_partition` checks whether the predicted segments cover the record's `evaluation_window(gt)`:
- If an uncovered gap at the head (`segs[0].start_second - lo > eps`) or tail (`hi - segs[-1].end_second > eps`) exceeds `eps` (default `DEFAULT_COMPLETION_EPS = 5.0` seconds), `complete_partition` inserts a synthetic background segment with `label = "__uncovered__"`.
- This ensures incomplete predictions are scored as full partitions and penalized for missed transitions at uncovered ends.
- Pass `--raw-predictions` to disable completion, or `--completion-eps <sec>` to change the threshold.

### 3. Chunk Midpoint Collapse (`boundaries_to_timestamps`)

- **Predicted boundaries:** Any predicted interval—whether an explicit entry in `boundary_chunk_seconds` or an unlabeled temporal gap between two consecutive predicted `segments`—is collapsed to its midpoint `0.5 * (start + end)` via `boundaries_to_timestamps` (`PredictionRecord.boundaries(fps, as_timestamps=True)`). A model reporting an interval commits to a single transition inside that interval.
- **Ground-truth boundaries:** Ground-truth uncertain transition gaps retain their full `[start, end]` interval extent, and the tolerance window expands around both sides of the GT interval (`[gt_lo - tol_left, gt_hi + tol_right]`).

---

## `egoces-eval` CLI Reference

After installing the package (`pip install -e .`), `egoces-eval` (equivalent to `python -m egoces.cli`) evaluates a prediction JSONL against a ground-truth JSONL:

```bash
egoces-eval --gt data/egoces_v2.jsonl --pred workdirs/pred_uniform.jsonl --name "Uniform"
```

### All CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--gt <path>` | *(required)* | Path to ground-truth JSONL: `data/egoces_v2.jsonl` (recommended) or `data/egoces_v1.jsonl` (paper). Score predictions against the version they were produced from. |
| `--pred <path>` | *(required)* | Path to prediction JSONL. |
| `--name <str>` | `None` (uses `--pred`) | Method display name in printed report and LaTeX row. |
| `--matcher {hungarian,greedy}` | `hungarian` | One-to-one boundary matcher (`hungarian` = maximum-cardinality minimum-distance assignment via `scipy.optimize.linear_sum_assignment`). |
| `--tolerances`, `--tolerance-seconds SEC ...` | `[5]` | Fixed absolute tolerances in seconds (e.g., `1 2 3 5 10`). |
| `--tolerance-fractions FRAC ...` | `[]` | Tolerances as fractions of record duration (e.g., `0.02 0.05`). |
| `--tolerance-fractions-ep FRAC ...` | `[0.05]` | Episode-local tolerances as fractions of neighbouring episode duration (`5% ep.`). |
| `--episode-ref {side,following,preceding,min}` | `side` | Reference episode(s) for local tolerance scaling (`side` scales left tolerance by preceding episode and right tolerance by following episode). |
| `--episode-thr-floor SEC` | `3.0` | Lower floor in seconds for `@X%ep` (`max(floor, frac * d)`). Pass a negative value to disable. |
| `--iou-thresholds IOU ...` | `None` | Optional IoU thresholds for chunk-based matching. |
| `--css-delta`, `--csr-delta <float>` | `5.0` | Episode-local OSPA cutoff in seconds for CSS. |
| `--ncas-delta <float>` | `5.0` | Episode-local OSPA cutoff in seconds for NCAS. |
| `--raw-predictions` | `False` | Disable head/tail partition completion. |
| `--completion-eps <float>` | `5.0` | Head/tail gap threshold in seconds for partition completion. |
| `--bootstrap <int>` | `0` | Number of video-level cluster bootstrap resamples for 95% CIs (`0` disables). |
| `--bootstrap-seed <int>` | `0` | PRNG seed for video-level bootstrap. |
| `--ccsa` | `False` | Compute Criterion-Conditioned State Accuracy (CCSA) using the OpenAI rubric judge (`requires OPENAI_API_KEY` and `pip install -e ".[ccsa]"`). |
| `--ccsa-model <str>` | `gpt-5-mini` | Judge model for CCSA (`reasoning_effort="minimal"` for `gpt-5*`). |
| `--ccsa-prompt <str>` | `v2` | CCSA rubric prompt version. |
| `--ccsa-cache <path>` | `ccsa_cache.jsonl` | Persistent disk cache JSONL for judge scores. |
| `--ccsa-workers <int>` | `24` | Concurrent OpenAI judge worker threads. |
| `--json-out`, `--output <path>` | `None` | Write full scalar metrics and bootstrap CIs to JSON. |
| `--latex` | `False` | Print a formatted LaTeX table row. |
| `--all` | `False` | Print every raw scalar metric key. |
| `--report-tolerance-mean` | `False` | Include macro means across tolerances. |

### Reported Metrics

- **Headline Boundary P/R/F1 (`delta = 5% ep.`, `ref=side`, `floor=3s`):** Macro-averaged over records using episode-local tolerance $\max(3.0, 0.05 \cdot d_{\text{side}})$.
- **Secondary Boundary P/R/F1 (`delta = 5 s`):** Fixed 5-second tolerance (or any `--tolerances` specified).
- **Count Error (`|K_hat - K*|`) & Over-segmentation Rate (`Over-seg`):** Mean absolute boundary-count error and fraction of records with $\hat{K} > K^*$.
- **Criterion Sensitivity (`CSS` / `CSS* (GT)`):** Mean pairwise episode-local normalized OSPA distance between predictions for different criteria on the same video clip (`CSS*` reports the ground-truth sensitivity ceiling).
- **Normalized Criterion Alignment (`NCAS`):** Normalized ratio of OSPA alignment margins over ground-truth criterion separation across multi-criterion clips (Eq. 6).
- **Criterion-Conditioned State Accuracy (`CCSA`):** Overlap-weighted label accuracy scored in $\{0, 0.5, 1\}$ by the locked `gpt-5-mini` rubric judge when `--ccsa` is enabled. If overlapping predicted segments cover a ground-truth episode more than once, that episode is normalized by the covered time instead of its duration, so its score stays in $[0, 1]$. This changes one Table 1 value: Qwen3.6-35B-A3B scores 0.399 (paper: 0.403); every other row is unchanged at three decimals.
