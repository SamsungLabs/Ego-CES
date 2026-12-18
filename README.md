# Ego-CES: A Benchmark for Criterion-Driven Episode Segmentation in Continuous Egocentric Video (AAAI 2027)

[![AAAI](https://img.shields.io/badge/AAAI-2027-1f5fa8.svg)](https://aaai.org/conference/aaai/aaai-27/)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://egoces.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-lightgrey.svg)](#)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-3776ab.svg)](pyproject.toml)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

**Hue Nguyen**<sup>1\*</sup>, **Hakki Can Karaimer**<sup>1\*</sup>, **Ke Zhao**<sup>1†</sup>, **Abhijith Punnappurath**<sup>1</sup>, **Ran Zhang**<sup>1†</sup>, **Michael S. Brown**<sup>1,2†</sup>

<sup>1</sup> AI Center-Toronto, Samsung Electronics &nbsp;&nbsp; <sup>2</sup> York University
<br><sup>\*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Work done while at AI Center-Toronto, Samsung Electronics

## 📰 News

- 🎉 **Ego-CES** has been accepted to **AAAI 2027**!
- 🚀 Released the **Ego-CES** benchmark (`data/egoces_v1.jsonl`, plus the re-cut `data/egoces_v2.jsonl`), dataset preparation scripts, standalone `egoces-eval` evaluation suite, baselines, SuperMemory-VQA downstream pipeline, and annotation tooling.

> **Ego-CES** is a benchmark for **criterion-driven episode segmentation (CES)**: given a continuous egocentric video and a free-form natural-language criterion supplied at inference time, the task is to partition the entire video into meaningful episodes according to that criterion.

## Benchmark Summary

| Subset | Unique Videos | Video–Criterion Records | Human-Verified Episodes | Duration |
|---|---:|---:|---:|---|
| **HD-EPIC** | 33 | 125 | 1,100 | — |
| **EgoLife** | 32 | 143 | 1,633 | — |
| **Nymeria** | 41 | 142 | 1,199 | — |
| **Total** | **106** *(104 multi-criterion)* | **410** | **3,932** | **33.9 h** |

Two annotation versions ship in `data/`:

- **`egoces_v2.jsonl` (recommended for new evaluations):** every record of a video is cut to one shared window, so a video path always refers to the same timeline.
- **`egoces_v1.jsonl` (paper results):** the original per-record clip windows; use it to reproduce or compare with the paper's numbers. The counts above are for v1.

See [Benchmark Versions](docs/data_preparation.md#benchmark-versions) for exactly how they differ.

## Repository Layout

```text
Ego-CES/
├── annotation/                 # Proposal generation pipeline and timeline labeling UI
│   ├── proposal/               # Narration loaders, prompts, and Gemini proposal generator
│   └── labeling_tool/          # Local FastAPI review and timeline correction web UI
├── baselines/                  # Reference baselines and embedding diagnostics
│   ├── prompts/                # Shared VLM and embedding prompt templates
│   ├── uniform.py              # Oracle-count uniform baseline
│   ├── gebd/                   # EfficientGEBD runner and config
│   ├── vlm/                    # Chunking utilities and the Gemini 2.5 Flash runner
│   └── embedding/              # LCO-Omni / Qwen3-VL encoders, ASOT / ABD decoders
├── data/                       # Benchmark annotations, manifests, and video prep scripts
│   ├── egoces_v1.jsonl         # Paper version: original per-record clip windows (3,932 episodes)
│   ├── egoces_v2.jsonl         # Recommended: one shared clip window per video (3,931 episodes)
│   ├── manifests/              # Per-dataset manifests with exact clip lists, trim offsets, and dHashes
│   └── prepare/                # HD-EPIC, EgoLife, Nymeria prep scripts and verify_videos.py
├── docs/                       # Documentation (data prep, prediction format, reproduction, annotation)
├── downstream/                 # Section 7 SuperMemory-VQA episodic-memory benchmark & evaluation
├── egoces/                     # Installable evaluation package (`egoces-eval`)
│   ├── schema.py               # Ground-truth and prediction JSONL schemas
│   ├── matching.py             # Episode-local and fixed-tolerance boundary matching
│   ├── metrics/                # Boundary P/R/F1, CSS, NCAS, and CCSA rubric judge
│   └── cli.py                  # `egoces-eval` CLI entry point
└── pyproject.toml              # Package metadata and dependencies
```

## Installation

Install the core evaluation package (`numpy`, `scipy`) in editable mode:

```bash
pip install -e .
```

Optional extras:
- **CCSA rubric judge (`openai`):** `pip install -e ".[ccsa]"`
- **Annotation proposal & UI tools:** `pip install -r annotation/proposal/requirements.txt` and `pip install -r annotation/labeling_tool/requirements.txt`
- **VLM baselines:** `pip install -r baselines/vlm/requirements.txt`

## Quickstart

Run the CPU-only oracle-count uniform baseline and evaluate it with `egoces-eval` on the recommended v2 annotations (use `data/egoces_v1.jsonl` instead to reproduce the paper's numbers):

```bash
python -m baselines.uniform \
  --gt data/egoces_v2.jsonl \
  --out workdirs/pred_uniform.jsonl

egoces-eval \
  --gt data/egoces_v2.jsonl \
  --pred workdirs/pred_uniform.jsonl \
  --name "Uniform" \
  --bootstrap 1000
```

> **Nymeria videos need your own download links.** Get a personal `nymeria_download_urls.json` from [Aria Dataset Explorer](https://explorer.projectaria.com/nymeria) after accepting the Nymeria license, keep it outside the repository, and use it before its links expire. Step-by-step instructions are in [Getting `nymeria_download_urls.json`](docs/data_preparation.md#getting-nymeria_download_urlsjson).

## TODO

- [ ] Release the Boundary-AP / Oracle-K representation-diagnostics code (Table 2).
- [ ] Release the EgoGPT-7B direct-VLM runner (Table 1).

## Documentation

- [**Data Preparation**](docs/data_preparation.md): Benchmark statistics, the two annotation versions (v2 recommended, v1 for the paper) and their schema, and instructions to download/reconstruct and verify HD-EPIC, EgoLife, and Nymeria videos.
- [**Prediction Format & Evaluation CLI**](docs/prediction_format.md): Standardized prediction JSONL schema, clip-relative timestamp & partition completion rules, midpoint collapse, and full `egoces-eval` CLI reference.
- [**Reproducing Paper Results**](docs/reproducing_paper.md): Commands for all ported baselines (`uniform`, `EfficientGEBD`, `Gemini 2.5 Flash`, LCO-Omni / Qwen3 embeddings + ASOT / ABD), omitted baseline notes, and the Section 7 SuperMemory-VQA pipeline.
- [**Annotation Guidelines & Tooling**](docs/annotation_guidelines.md): Propose-then-correct workflow, narration-grounded Gemini proposal generation, and launching the local timeline correction UI.

## Citation

A BibTeX entry will be added once the paper is publicly available.

## License

This project is released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [LICENSE](LICENSE) for details.

## Contact

For questions, please open an issue in this repository or visit the [project page](https://egoces.github.io/).
