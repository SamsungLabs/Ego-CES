# Generic Event Boundary Detection (GEBD) Baseline

Criterion-agnostic boundary detector baseline for Ego-CES.

## EfficientGEBD

Uses the public `EfficientGEBD-CSN(R50)-L2L3L4` configuration (`configs/csn_r50_l4.yaml`).
Table 1 in the paper evaluates the threshold-swept operating point (`--threshold 0.46 --min-segment-seconds 10.0`; CLI default `--threshold 0.5 --min-segment-seconds 10.0`). Because
EfficientGEBD does not take a natural-language criterion, inference runs once per
unique `(video_path, clip_start_second, clip_end_second)` and outputs standard
Ego-CES prediction JSONL (`egoces.schema.PredictionRecord`).

### Setup

1. Clone the upstream EfficientGEBD repository into `baselines/gebd/src` (or set
   `EFFICIENTGEBD_SRC` / `--efficientgebd-src`):
   ```bash
   git clone https://github.com/Ziwei-Zheng/EfficientGEBD baselines/gebd/src
   ```
2. Install EfficientGEBD's dependencies and download the CSN-pretrained backbone
   and `EfficientGEBD-CSN(R50)-L2L3L4` checkpoint (`model_best.pth`).
3. Run inference (optionally caching raw window scores for offline threshold sweeps):
   ```bash
   python -m baselines.gebd.run_efficientgebd \
       --input data/gt.jsonl \
       --output workdirs/pred_efficientgebd.jsonl \
       --video-root /path/to/videos \
       --checkpoint /path/to/model_best.pth \
       --score-cache workdirs/gebd_scores
   ```
   To re-threshold offline without a GPU:
   ```bash
   python -m baselines.gebd.run_efficientgebd \
       --input data/gt.jsonl \
       --output workdirs/pred_efficientgebd_t05.jsonl \
       --video-root /path/to/videos \
       --checkpoint model_best.pth \
       --score-cache workdirs/gebd_scores --require-cached-scores --threshold 0.5
   ```

## Note on DiffGEBD

DiffGEBD is omitted because its weights and upstream code are not present in
this repository.
