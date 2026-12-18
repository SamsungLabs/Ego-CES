# Data Preparation

This guide describes the **Ego-CES** benchmark release, the two annotation versions ([`data/egoces_v2.jsonl`](../data/egoces_v2.jsonl), recommended, and [`data/egoces_v1.jsonl`](../data/egoces_v1.jsonl), the paper's) and their schema, and step-by-step instructions to download, reconstruct, and verify all continuous egocentric videos using [`data/manifests/`](../data/manifests/) and [`data/prepare/`](../data/prepare/).

## Benchmark Overview

Ego-CES comprises **410 human-verified video–criterion records** across **106 unique continuous egocentric videos** (104 multi-criterion videos, 1–7 criteria per video), totaling **3,932 episodes** and **33.9 hours** of footage across three source datasets:

| Dataset | Unique Videos | Records | Episodes | Source |
|---|---:|---:|---:|---|
| **HD-EPIC** | 33 | 125 | 1,100 | Continuous kitchen recordings ([University of Bristol](https://data.bris.ac.uk/datasets/3cqb5b81wk2dc2379fx1mrxh47/)) |
| **EgoLife** | 32 | 143 | 1,633 | Continuous multi-hour wearable sessions ([`lmms-lab/EgoLife`](https://huggingface.co/datasets/lmms-lab/EgoLife)) |
| **Nymeria** | 41 | 142 | 1,199 | Trimmed continuous RGB sequences ([Project Aria Nymeria](https://www.projectaria.com/datasets/nymeria/)) |
| **Total** | **106** | **410** | **3,932** | **33.9 hours** |

Counts are for `egoces_v1.jsonl` (paper). `egoces_v2.jsonl` has 3,931 episodes (HD-EPIC 1,099); see [Benchmark Versions](#benchmark-versions).

## Benchmark Versions

Two versions of the annotations ship in `data/`:

- **`egoces_v1.jsonl` reproduces the paper.** All numbers in the paper were computed on it. Use it only to compare with or reproduce the paper's tables.
- **`egoces_v2.jsonl` is recommended for new evaluations.** It is easier to use correctly: every record of a video is cut to the same window, so a `video_path` always refers to the same footage and the same timeline.

Both versions use the same 410 records, criteria, labels and source videos (the same prepared videos and manifests serve both). They differ only in where each record's clip starts and ends.

| | `egoces_v1.jsonl` (paper) | `egoces_v2.jsonl` (recommended) |
|---|---|---|
| Clip window | The window each record was annotated on. Records of one video can be cut differently. | One shared window per video: the overlap `[max(start), min(end)]` of its records' v1 windows. |
| Records whose window differs from v1 | — | 49 records in 25 videos; trimmed by 0.8 s (median) and at most 43.3 s |
| Same `video_path` ⇒ same timeline? | **No**: 11 videos have records with different `clip_start_second` | Yes |
| Clips for CSS / NCAS | 117 (625 criterion pairs) | 106 (654 criterion pairs) |
| Episodes | 3,932 (HD-EPIC 1,100) | 3,931 (HD-EPIC 1,099); the last episode of record `003f49ee` falls outside the shared window |
| Segment fields | `label`, `start_second`, `end_second` | Same, plus `start_frame` / `end_frame` |
| Scores | Match the paper | Not directly comparable with the paper (different clips, criterion pairs and episodes) |

**Why v2 is easier.** In v1, two records with the same `video_path` can start at different `clip_start_second` values, so their clip-relative timestamps are not comparable. A method that segments a video once and reuses the result for every criterion of that video, or code that groups records by `video_path`, silently misaligns them. `egoces-eval` avoids this by pairing criteria for CSS and NCAS only within one `(video_path, clip_start_second)` clip, but your own tooling has to do the same. In v2 that cannot happen.

Predictions are clip-relative (`0.0` is the record's `clip_start_second`; see [prediction_format.md](prediction_format.md)), so a prediction file is valid for one version only. Score it against the GT file it was produced from.

## Annotation Schema

Each line in [`data/egoces_v2.jsonl`](../data/egoces_v2.jsonl) and [`data/egoces_v1.jsonl`](../data/egoces_v1.jsonl) is a JSON object with **11 public top-level keys**:

| Field | Type | Description |
|---|---|---|
| `id` | `string` | Unique deterministic record identifier (UUID). |
| `dataset` | `string` | Source dataset (`"hd_epic"`, `"egolife"`, or `"nymeria"`). |
| `video_path` | `string` | Relative path to the prepared video file under your `--video-root`. |
| `query` | `string` | Natural-language segmentation criterion (noun phrase). |
| `criterion_type` | `string` | Criterion family tag (e.g., `"other"`). |
| `fps` | `float` | Frame rate of the prepared continuous video (`30.0`, `20.0`, or `15.0`). |
| `num_frames` | `int` | Total frame count of the annotated clip. |
| `clip_start_second` | `float` | Clip start offset in seconds within the prepared video (`0.0` when full video). |
| `clip_end_second` | `float \| null` | Clip end offset in seconds within the prepared video (`null` denotes full video). |
| `granularity_reference` | `string \| null` | Single-sentence disambiguation rule used during human annotation (not passed to query-only baselines). |
| `segments` | `list[dict]` | Ordered list of temporal episodes partitioning the clip. |

Each item in `segments` contains **3 keys**:

| Key | Type | Description |
|---|---|---|
| `label` | `string` | Short state/episode label. |
| `start_second` | `float` | Episode start timestamp in **clip-relative seconds** (`0.0` = clip start). |
| `end_second` | `float` | Episode end timestamp in **clip-relative seconds**. |

> **Clip-relative timestamps:** Segment `start_second` and `end_second` are always measured relative to `clip_start_second` (`0.0` is the first frame of the annotated clip, not the untrimmed source video).
>
> Both versions use this schema. Segments in `egoces_v2.jsonl` also carry `start_frame` / `end_frame` (clip-relative frame indices).

---

## Step-by-Step Video Preparation

Source videos are not redistributed in this repository due to upstream dataset licenses. Follow the steps below to stage the 106 continuous videos matching [`data/manifests/`](../data/manifests/).

### Prerequisites

- Python `>=3.9`
- [`ffmpeg` and `ffprobe`](https://ffmpeg.org/) available on `PATH` (required for EgoLife stitching, Nymeria trimming, and verification)
- For EgoLife downloads: `pip install huggingface_hub` (and `hf auth login` if required by Hugging Face)
- Optional for HD-EPIC YouTube mode: `yt-dlp` on `PATH`

Verify the bundled manifests against `data/egoces_v1.jsonl` at any time without video files:

```bash
python data/prepare/verify_videos.py --manifest-check-only
```

---

### 1. HD-EPIC (33 videos)

Reads [`data/manifests/hd_epic.json`](../data/manifests/hd_epic.json) and downloads the 33 continuous recordings from the official University of Bristol HD-EPIC mirror (default `--base-url https://data.bris.ac.uk/datasets/3cqb5b81wk2dc2379fx1mrxh47/`) into `<out-dir>/videos/PXX/<recording_id>.mp4`.

Preview planned downloads:

```bash
python data/prepare/prepare_hdepic.py --out-dir ./videos --dry-run
```

Download all 33 videos (4 parallel workers by default):

```bash
python data/prepare/prepare_hdepic.py --out-dir ./videos --workers 4
```

<details>
<summary>Optional flags for prepare_hdepic.py</summary>

- `--manifest <path>`: Path to `hd_epic.json` (default: `data/manifests/hd_epic.json`).
- `--base-url <url>`: Override the Bristol mirror base URL.
- `--youtube-csv <csv>`: CSV with columns `video_id` (or `recording_id`) and `youtube_url` (or `url`) to fetch recordings via `yt-dlp`.
- `--overwrite`: Re-download existing destination files.

</details>

---

### 2. EgoLife (32 videos)

Reads [`data/manifests/egolife.json`](../data/manifests/egolife.json) (32 continuous videos across Days 2–7; Day 1 is excluded to avoid train/test overlap with EgoGPT). Every video entry embeds its **exact ordered list of Hugging Face clips** (`reconstruction.clips`)—there is no approximate or greedy fallback, and the script fails loudly if required metadata or any source clip is missing:

- **3 `v1_hour_bucket` videos:** Downloads the exact ordered 30-second clips overlapping `[eval_start_second_in_hour, eval_end_second_in_hour]` and trims using `first_clip_start_offset_seconds`, with no black lead-in or tail. Where a clip is shorter than the gap to the next clip's start, a black/silent placeholder fills the hole, as in the original hour videos, so footage stays at its annotated time (0.48 s in `A5_KATRINA_DAY3_11000000`, 0.08 s in `A2_ALICE_DAY6_19000000`).
- **29 `v2_session_chunk` videos:** Downloads the exact ordered 30-second clips in `reconstruction.clips` and stitches them with the embedded `reconstruction.ffmpeg` parameters (`scale=720:-2`, `libx264`, `veryfast`, `crf 23`, `aac 128k`).

Preview planned reconstructions:

```bash
python data/prepare/prepare_egolife.py --out-dir ./videos --cache-dir ./cache/egolife_clips --dry-run
```

Download clips and reconstruct all 32 videos:

```bash
python data/prepare/prepare_egolife.py --out-dir ./videos --cache-dir ./cache/egolife_clips
```

<details>
<summary>Optional flags for prepare_egolife.py</summary>

- `--manifest <path>`: Path to `egolife.json` (default: `data/manifests/egolife.json`).
- `--format {all,v1,v2}`: Build only V1 hour-bucket or V2 session-chunk videos (default: `all`).
- `--video-id <id> [...]`: Reconstruct specific video ID(s) only.
- `--workers <int>`: Parallel clip download threads per video (default: `4`).
- `--overwrite`: Rebuild existing output videos.

</details>

---

### 3. Nymeria (41 videos)

Reads [`data/manifests/nymeria.json`](../data/manifests/nymeria.json) (41 sequences). Downloads each sequence's `video_main_rgb` MP4 using a user-supplied Project Aria `nymeria_download_urls.json` file (obtained after accepting the [Nymeria dataset terms](https://www.projectaria.com/datasets/nymeria/)), optionally verifies SHA-1 checksums, and trims each sequence via `ffmpeg` stream copy (`-ss cut_start_second -to cut_end_second -c copy -avoid_negative_ts make_zero`) using the exact `[cut_start_second, cut_end_second]` offsets embedded in `data/manifests/nymeria.json` so keyframes and timestamps align identically with `data/egoces_v1.jsonl` (there is no center-crop fallback).

#### Getting `nymeria_download_urls.json`

Nymeria videos are distributed through personal, signed download links. You need your own links file; nobody can share theirs with you.

1. Open the [Nymeria page of Aria Dataset Explorer](https://explorer.projectaria.com/nymeria) (linked from the [Nymeria dataset page](https://www.projectaria.com/datasets/nymeria/)). Sign in and accept the Nymeria dataset license (CC BY-NC 4.0).
2. Select the sequences. Selecting all of them is simplest and fine: `prepare_nymeria.py` downloads only the 41 Ego-CES sequences, and only their `video_main_rgb`. Those 41 span 24 recording days, so they are hard to pick out by hand. Their keys are the `sequence_key` values in `data/manifests/nymeria.json`; to print them:

   ```bash
   python -c "import json; m = json.load(open('data/manifests/nymeria.json')); v = m['videos'] if 'videos' in m else m; print('\n'.join(sorted(e.get('sequence_key') or e['video_id'] for e in v)))"
   ```

3. Only the RGB video is needed. The file may list every data group (the full release is about 80 TB, mostly other sensor streams); the script ignores all but `video_main_rgb`, so the download for Ego-CES is about 39 GB.
4. Download the URLs file and save it outside the repository, e.g. `~/nymeria_download_urls.json`. Each sequence entry should hold `video_main_rgb` with `filename`, `sha1sum`, `file_size_bytes` and `download_url`.
5. Run the commands below soon after you receive the file. The links are signed and time-limited; when they expire, downloads fail with HTTP 403 and you need a fresh file from the Explorer.

Never commit or share this file: the links give access to the data without accepting the license. `.gitignore` already excludes `*download_urls*.json`.

Preview planned operations:

```bash
python data/prepare/prepare_nymeria.py \
  --urls-json nymeria_download_urls.json \
  --raw-dir ./cache/nymeria_raw \
  --out-dir ./videos \
  --dry-run
```

Download and trim all 41 sequences:

```bash
python data/prepare/prepare_nymeria.py \
  --urls-json nymeria_download_urls.json \
  --raw-dir ./cache/nymeria_raw \
  --out-dir ./videos \
  --verify-sha1 \
  --workers 4
```

<details>
<summary>Optional flags for prepare_nymeria.py</summary>

- `--manifest <path>`: Path to `nymeria.json` (default: `data/manifests/nymeria.json`).
- `--trim-offsets-json <path>`: Optional override JSON mapping `sequence_key -> start_second` (or `{"start_second": ...}`); exact offsets are already embedded in `data/manifests/nymeria.json`, and this flag is required if using a custom manifest without `cut_start_second`.
- `--skip-download`: Trim already-downloaded MP4s stored under `--raw-dir/<sequence_key>/`.
- `--overwrite`: Re-download and re-trim existing files.

</details>

---

### 4. Verify Prepared Videos

Once all three datasets are staged under a single `--video-root` (e.g., `./videos`), run [`data/prepare/verify_videos.py`](../data/prepare/verify_videos.py) to verify file existence, `ffprobe` stream properties (fps, duration, frame count), and **multi-timestamp perceptual frame alignment (64-bit dHash)** against the reference fingerprints embedded in `data/manifests/*.json`:

```bash
python data/prepare/verify_videos.py --video-root ./videos
```

> **Why perceptual dHash instead of file SHA-256?** Re-encoding concatenated clips across different `ffmpeg` / `libx264` versions produces different compressed bitstreams and file checksums even when frames and timestamps match identically. Comparing 64-bit perceptual difference hashes at 8 timestamps across each video tolerates harmless encoder differences while catching any timing shift (>=1 s) or wrong clip.

Useful options:

- `--datasets hd_epic egolife nymeria` / `--video-id <id>`: Verify a subset of datasets or videos.
- `--fast`: Check 3 anchor timestamps (start, middle, end) instead of all 8.
- `--metadata-only` / `--existence-only`: Skip perceptual dHash checks (or `ffprobe` checks).
- `--manifest-check-only`: Verify manifest consistency against `data/egoces_v1.jsonl` without local video files.
- `--fps-tol <float>` / `--duration-tol <float>`: Adjust `ffprobe` tolerance thresholds (defaults: `0.5` fps, `2.0` s).
- `--max-mean-hamming <float>` / `--max-frame-hamming <int>`: Perceptual dHash tolerances out of 64 bits (defaults: `6.0`, `12`).
