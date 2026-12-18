# Direct VLM Baselines

Direct VLM prompting baselines using the shared prompt in
`baselines/prompts/vlm_shared.txt` (criterion populated with `query` only) and
shared chunking/retry/stitching utilities in `baselines/vlm/chunking.py`.

## Ported Runners

- `run_gemini.py` (`gemini-2.5-flash`): whole-clip segmentation via Gemini Files
  API + explicit context caching (`GEMINI_API_KEY` from environment).
  ```bash
  GEMINI_API_KEY=... python -m baselines.vlm.run_gemini \
      --input data/gt.jsonl --output workdirs/pred_gemini.jsonl --video-root /path/to/videos
  ```

## Omitted Models

The Qwen direct-VLM runners (`Qwen3.5-397B-A17B`, `Qwen3-VL-235B-A22B-Instruct`,
`Qwen3.6-35B-A3B`) are omitted because no local VLM inference implementation for
those models exists in the reference repositories.

The EgoGPT-7B runner (`EgoGPT-7b-EgoIT-EgoLife`) is not included yet; it will be
released later.
