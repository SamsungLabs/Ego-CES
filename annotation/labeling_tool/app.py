"""Standalone FastAPI web server for Ego-CES proposal review and timeline correction."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from .config import load_config
    from .jsonl_store import JsonlStore
    from .lowres import LowresConfig
except ImportError:  # pragma: no cover - direct script execution fallback
    from config import load_config  # type: ignore[no-redef]
    from jsonl_store import JsonlStore  # type: ignore[no-redef]
    from lowres import LowresConfig  # type: ignore[no-redef]

STATIC_DIR = Path(__file__).resolve().parent / "static"


class QueryItem(BaseModel):
    id: Optional[str] = None
    text: str
    criterion_type: str = ""
    original_query: Optional[str] = None
    granularity_reference: Optional[str] = None
    clip_start_second: Optional[float] = None
    clip_end_second: Optional[float] = None


class SegmentItem(BaseModel):
    id: Optional[str] = None
    query_id: str
    start_sec: float
    end_sec: float
    label: str = ""


class AnnotationSave(BaseModel):
    queries: list[QueryItem]
    segments: list[SegmentItem]
    comment: str = ""
    annotation_complete: Optional[bool] = None


class VideoCompleteIn(BaseModel):
    complete: bool


class VideoInProgressIn(BaseModel):
    in_progress: bool


class QueryRewriteIn(BaseModel):
    current_query: str
    original_query: str = ""
    labels: list[str] = []
    criterion_type: str = ""


def _parse_dataset_root_entry(entry: str, *, source: str) -> tuple[str, Path]:
    if "=" not in entry:
        raise SystemExit(f"Invalid dataset root {entry!r} from {source}; expected DATASET=PATH")
    name, path = entry.split("=", 1)
    name = name.strip().lower()
    if not name or not path.strip():
        raise SystemExit(f"Invalid dataset root {entry!r} from {source}; expected DATASET=PATH")
    return name, Path(path.strip()).resolve()


def _load_env_dataset_roots() -> dict[str, Path]:
    roots: dict[str, Path] = {}
    env = os.environ.get("EGOCES_DATASET_ROOTS", "").strip()
    if env:
        for part in env.split(","):
            part = part.strip()
            if part:
                name, path = _parse_dataset_root_entry(part, source="EGOCES_DATASET_ROOTS")
                roots[name] = path
    return roots


def _get_gemini_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    return key or None


def create_app(
    *,
    jsonl_path: Path | None = None,
    base_dir: Path | None = None,
    dataset_roots: dict[str, Path] | None = None,
    annotations_dir: Path | None = None,
    lowres: dict[str, Any] | None = None,
) -> FastAPI:
    """Create a configured FastAPI application for the Ego-CES labeling tool."""
    application = FastAPI(title="Ego-CES Labeling Tool")
    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    application.state.store = None
    application.state.jsonl_path = None
    application.state.base_dir = None
    application.state.dataset_roots = {}
    application.state.lowres_cfg = None

    if jsonl_path is not None:
        resolved_jsonl = jsonl_path.resolve()
        resolved_base = (base_dir or resolved_jsonl.parent).resolve()
        merged_roots = {k.strip().lower(): Path(v).resolve() for k, v in (dataset_roots or {}).items()}
        merged_roots.update(_load_env_dataset_roots())
        lowres_cfg = LowresConfig.from_dict(lowres)
        store = JsonlStore(
            resolved_jsonl,
            resolved_base,
            repo_dir=annotations_dir.resolve() if annotations_dir else None,
            dataset_roots=merged_roots,
            lowres=lowres_cfg,
        )
        if lowres_cfg.active:
            store.prepare_lowres()
        application.state.store = store
        application.state.jsonl_path = resolved_jsonl
        application.state.base_dir = resolved_base
        application.state.dataset_roots = merged_roots
        application.state.lowres_cfg = lowres_cfg

    def _require_store() -> JsonlStore:
        st = application.state.store
        if st is None:
            raise HTTPException(
                503,
                "No JSONL dataset configured. Launch with --jsonl <path> or --config <yaml>.",
            )
        return st

    @application.get("/", response_class=HTMLResponse)
    def root():
        index = STATIC_DIR / "index.html"
        if not index.is_file():
            raise HTTPException(404, "index.html not found in static directory")
        return HTMLResponse(content=index.read_text(encoding="utf-8"))

    @application.get("/api/mode")
    def api_mode():
        store = application.state.store
        has_key = bool(_get_gemini_api_key())
        info: dict[str, Any] = {
            "mode": "jsonl" if store is not None else "unconfigured",
            "gemini_rewrite": has_key,
        }
        if store is not None:
            info["jsonl_path"] = str(application.state.jsonl_path)
            info["base_dir"] = str(application.state.base_dir)
            info["dataset_roots"] = {
                k: str(v) for k, v in application.state.dataset_roots.items()
            }
            info["annotations_dir"] = str(store.repo_dir)
            info["revision"] = store.revision
            lowres_cfg = application.state.lowres_cfg
            if lowres_cfg and lowres_cfg.active:
                info["lowres"] = {
                    "enabled": True,
                    "min_side": lowres_cfg.min_side,
                    "root": str(lowres_cfg.root),
                }
        return info

    @application.post("/api/queries/rewrite")
    def api_rewrite_query(body: QueryRewriteIn):
        api_key = _get_gemini_api_key()
        if not api_key:
            raise HTTPException(
                503,
                "Gemini not configured — set GEMINI_API_KEY in the environment",
            )
        from google import genai

        client = genai.Client(api_key=api_key)
        labels = [lb.strip() for lb in body.labels if lb and lb.strip()]
        label_block = "\n".join(f"- {lb}" for lb in labels) or "(none)"
        original = body.original_query.strip() or "(same as current)"
        prompt = (
            "Refine this natural-language segmentation query into one concise, "
            "unambiguous noun phrase suitable for continuous egocentric video.\n\n"
            f"Original query: {original}\n"
            f"Current hint: {body.current_query.strip()}\n"
            f"Criterion type: {body.criterion_type.strip() or 'unspecified'}\n"
            f"Segment labels:\n{label_block}\n\n"
            "Return only the improved query text without quotes or explanation."
        )
        try:
            resp = client.models.generate_content(model="gemini-3.5-flash", contents=prompt)
            suggested = (resp.text or "").strip().strip('"').strip("'")
            if not suggested:
                raise RuntimeError("Empty response from Gemini")
        except Exception as exc:
            raise HTTPException(502, f"Gemini rewrite failed: {exc}") from exc
        return {"suggested_query": suggested}

    @application.get("/api/videos")
    def api_list_videos():
        store = application.state.store
        if store is None:
            return []
        return store.list_videos()

    @application.get("/media/{idx}")
    def api_media(idx: str):
        store = _require_store()
        target = store.media_map.get(idx)
        if target is None:
            raise HTTPException(404, f"No media registered for index: {idx}")
        if not target.exists():
            raise HTTPException(404, f"File not found on disk: {target}")
        return FileResponse(
            path=str(target),
            media_type="video/mp4",
            headers={"Accept-Ranges": "bytes"},
        )

    @application.get("/api/annotations/{video_id}")
    def api_get_annotations(video_id: str):
        store = _require_store()
        if not store.get_video(video_id):
            raise HTTPException(404, "Video not found")
        return store.get_annotations(video_id)

    @application.post("/api/annotations/{video_id}/save")
    def api_save_annotations(video_id: str, body: AnnotationSave):
        store = _require_store()
        if not store.get_video(video_id):
            raise HTTPException(404, "Video not found")
        kwargs: dict[str, Any] = {
            "video_id": video_id,
            "queries": [q.model_dump() for q in body.queries],
            "segments": [s.model_dump() for s in body.segments],
            "comment": body.comment,
        }
        if body.annotation_complete is not None:
            kwargs["annotation_complete"] = body.annotation_complete
        version_num = store.save_annotations(**kwargs)
        return {"version_num": version_num, "revision": store.revision, "message": "Saved"}

    @application.post("/api/videos/{video_id}/complete")
    def api_set_video_complete(video_id: str, body: VideoCompleteIn):
        store = _require_store()
        if not store.get_video(video_id):
            raise HTTPException(404, "Video not found")
        result = store.set_video_complete(video_id, body.complete)
        return {"revision": store.revision, **result}

    @application.post("/api/videos/{video_id}/in_progress")
    def api_set_video_in_progress(video_id: str, body: VideoInProgressIn):
        store = _require_store()
        if not store.get_video(video_id):
            raise HTTPException(404, "Video not found")
        result = store.set_video_in_progress(video_id, body.in_progress)
        return {"revision": store.revision, **result}

    @application.get("/api/annotations/{video_id}/history")
    def api_list_history(video_id: str):
        store = _require_store()
        if not store.get_video(video_id):
            raise HTTPException(404, "Video not found")
        return store.list_versions(video_id)

    @application.get("/api/annotations/{video_id}/history/{version_num}")
    def api_get_version(video_id: str, version_num: int):
        store = _require_store()
        version = store.get_version(video_id, version_num)
        if not version:
            raise HTTPException(404, "Version not found")
        return version

    return application


app = create_app()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ego-CES Proposal Review & Timeline Labeling Tool")
    p.add_argument("--config", type=Path, default=None, help="Optional YAML config file.")
    p.add_argument("--jsonl", type=Path, default=None, help="Path to proposal/annotation JSONL.")
    p.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Default base directory for relative video_path values.",
    )
    p.add_argument(
        "--dataset-root",
        action="append",
        metavar="DATASET=PATH",
        default=None,
        help="Root directory for a dataset name, e.g. egolife=/path/to/egolife (repeatable).",
    )
    p.add_argument(
        "--annotations-dir",
        type=Path,
        default=None,
        help="Git-tracked directory for working annotations (default: <jsonl_stem>.annotations).",
    )
    p.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=None, help="Bind port (default: 8000).")
    return p.parse_args(argv)


def resolve_config(args: argparse.Namespace) -> argparse.Namespace:
    cfg: dict[str, Any] = {}
    if getattr(args, "config", None) is not None:
        cfg = load_config(args.config.resolve())

    def pick(cli_val, key, default):
        if cli_val is not None:
            return cli_val
        if key in cfg and cfg[key] is not None:
            return cfg[key]
        return default

    jsonl = pick(args.jsonl, "jsonl", None)
    base_dir = pick(args.base_dir, "base_dir", None)
    annotations_dir = pick(args.annotations_dir, "annotations_dir", None)

    roots: dict[str, Path] = {
        k: Path(v) for k, v in (cfg.get("dataset_roots") or {}).items()
    }
    for entry in (args.dataset_root or []):
        name, path = _parse_dataset_root_entry(entry, source="--dataset-root")
        roots[name] = path

    return argparse.Namespace(
        jsonl=Path(jsonl) if jsonl else None,
        base_dir=Path(base_dir) if base_dir else None,
        dataset_roots=roots,
        annotations_dir=Path(annotations_dir) if annotations_dir else None,
        host=pick(args.host, "host", "127.0.0.1"),
        port=int(pick(args.port, "port", 8000)),
        lowres=cfg.get("lowres") or {},
    )


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    cli = resolve_config(parse_args(argv))
    configured_app = create_app(
        jsonl_path=cli.jsonl,
        base_dir=cli.base_dir,
        dataset_roots=cli.dataset_roots,
        annotations_dir=cli.annotations_dir,
        lowres=cli.lowres,
    )
    print(f"Serving Ego-CES Labeling Tool at http://{cli.host}:{cli.port}")
    uvicorn.run(configured_app, host=cli.host, port=cli.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
