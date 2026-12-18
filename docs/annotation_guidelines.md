# Annotation Guidelines & Tooling

Ego-CES annotations were constructed with a **propose-then-correct** workflow implemented in [`annotation/`](../annotation/):

1. **Stage 1 — Narration-Grounded Proposal Generation ([`annotation/proposal/`](../annotation/proposal/)):** Source dataset narrations are formatted into timestamped evidence lists and fed to Gemini (`generate_proposals.py`) to propose diverse segmentation criteria (`query`, `granularity_reference`) and initial full-clip partitions.
2. **Stage 2 — Human Verification & Timeline Correction ([`annotation/labeling_tool/`](../annotation/labeling_tool/)):** Human annotators inspect each proposal over the source video in a local browser UI (`app.py`), refining criterion wording, adjusting boundaries, merging/splitting episodes, and verifying complete partition coverage.

---

## Core Annotation Principles

Every Ego-CES record satisfies the following guidelines enforced by [`annotation/proposal/prompts/`](../annotation/proposal/prompts/) and human verification:

1. **Complete, Non-Overlapping Partition:** Segments must cover `[clip_start_second, clip_end_second]` without overlaps. A short unlabeled gap between two differently-labeled segments encodes a gradual transition and is scored as an interval boundary $[t^-, t^+]$ (Section 5). For presence/absence criteria (e.g., interaction with an appliance), unlabelled stretches are explicitly labeled with the complementary absent state (e.g., `"no sink interaction"`).
2. **Distinct Adjacent Episodes:** Consecutive episodes must have different labels; adjacent segments sharing the same state under the criterion are merged.
3. **Single Uniform Granularity:** Each criterion uses one consistent semantic granularity across the entire clip without mixing scales (e.g., room-level vs. appliance-level).
4. **Disambiguated `granularity_reference`:** When a `query` admits multiple natural granularities, `granularity_reference` provides one imperative sentence (`"Mark a boundary when ..."`) with one generic qualifying example and one generic non-qualifying example—never citing objects, rooms, or events from the target clip's labels.
5. **Axis Diversity:** Criteria for a given clip span distinct semantic families (location, object interaction, activity/task structure, social context, body/motion, object/world state, attention) rather than paraphrasing the same split.

---

## Stage 1: Generating Proposals (`annotation/proposal/`)

### Setup

Install the proposal pipeline dependencies:

```bash
pip install -r annotation/proposal/requirements.txt
```

Set your Gemini API key in the environment (`GEMINI_API_KEY`; never pass secrets into files):

```bash
export GEMINI_API_KEY="your-api-key"
```

### Supported Narration Formats

[`annotation/proposal/narrations.py`](../annotation/proposal/narrations.py) parses and normalizes three upstream narration formats into `[i] <label> | <start>s – <end>s`:

- `hd_epic`: HD-EPIC `HD_EPIC_Narrations.pkl` (default `fps=59.94`).
- `egolife`: EgoLife dense-caption `.srt` transcripts (default `fps=30.0`).
- `nymeria`: Nymeria 3-tier narration CSVs (`[motion]`, `[atomic]`, `[activity]`, default `fps=15.0`).

### Running `generate_proposals`

Preview the rendered system/user prompts without calling Gemini (`--dry-run`):

```bash
python -m annotation.proposal.generate_proposals \
  --dataset hd_epic \
  --input /path/to/HD_EPIC_Narrations.pkl \
  --video-id P01-20240202-110250 \
  --dry-run
```

Generate schema-constrained JSONL proposals (`--temperature 1.5` by default):

```bash
python -m annotation.proposal.generate_proposals \
  --dataset egolife \
  --input /path/to/egolife_captions \
  --output workdirs/proposals.jsonl \
  --clip-start 0.0 \
  --temperature 1.5
```

<details>
<summary>All flags for annotation.proposal.generate_proposals</summary>

- `--dataset {hd_epic,egolife,nymeria}` *(required)*: Source narration format.
- `--input <path>` *(required)*: Path to narration file or dataset root directory.
- `--output <path>`: Output JSONL path (required unless `--dry-run`).
- `--video-id <str>`: Optional HD-EPIC `video_id` filter.
- `--video-path <str>`: Optional relative `video_path` override.
- `--clip-start <float>` / `--clip-end <float>`: Clip window bounds in seconds (default start: `0.0`).
- `--fps <float>`: Override dataset default FPS.
- `--model <str>`: Gemini model name.
- `--temperature <float>`: Sampling temperature (default: `1.5`).
- `--split {train,val,test}`: Split tag written to proposal records (default: `test`).
- `--already-seen <path>`: Existing JSONL file used to seed the diversity-avoidance query list.
- `--diversity-window <int>`: Maximum recent queries included in the diversity prompt (default: `30`).
- `--dry-run`: Print rendered prompts without calling the Gemini API.

</details>

---

## Stage 2: Review & Timeline Correction UI (`annotation/labeling_tool/`)

The standalone FastAPI + browser timeline tool ([`annotation/labeling_tool/app.py`](../annotation/labeling_tool/app.py)) provides video playback synced to an interactive segment timeline, editing for `query` / `granularity_reference` / segment labels and boundaries, and versioned local JSONL persistence ([`annotation/labeling_tool/jsonl_store.py`](../annotation/labeling_tool/jsonl_store.py)).

### Setup

Install the labeling tool dependencies:

```bash
pip install -r annotation/labeling_tool/requirements.txt
```

(`ffmpeg` / `ffprobe` on `PATH` are recommended for video probing and optional low-resolution proxy streaming.)

### Launching the Tool

Launch via CLI flags:

```bash
python -m annotation.labeling_tool.app \
  --jsonl workdirs/proposals.jsonl \
  --base-dir ./videos \
  --host 127.0.0.1 \
  --port 8000
```

Or pass dataset-specific video roots and/or a YAML config file (see [`annotation/labeling_tool/config.example.yaml`](../annotation/labeling_tool/config.example.yaml)):

```bash
python -m annotation.labeling_tool.app \
  --config annotation/labeling_tool/config.example.yaml
```

Then open `http://127.0.0.1:8000` in your browser.

<details>
<summary>CLI flags for annotation.labeling_tool.app</summary>

- `--config <path>`: YAML config file (CLI flags override YAML values).
- `--jsonl <path>`: Path to proposal/annotation JSONL file.
- `--base-dir <path>`: Default base directory for relative `video_path` values.
- `--dataset-root DATASET=PATH`: Per-dataset root directory, e.g. `egolife=/path/to/egolife` (repeatable).
- `--annotations-dir <path>`: Git-tracked directory for working annotations (default: `<jsonl_stem>.annotations`).
- `--host <str>`: Bind host (default: `127.0.0.1`).
- `--port <int>`: Bind port (default: `8000`).

</details>
