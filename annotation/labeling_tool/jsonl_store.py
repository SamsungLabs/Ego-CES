"""In-memory store backed by a JSONL file with a git-tracked working directory.

Persistence layout (default: ``<jsonl_stem>.annotations/`` next to the JSONL):

- ``source.jsonl`` — frozen copy of the input dataset (never overwritten)
- ``annotations.jsonl`` — current working annotations (committed on each save)
- ``status.json`` — per-video completion/in-progress flags (committed with saves)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .video_probe import probe_local_video
except ImportError:  # pragma: no cover - direct script execution fallback
    from video_probe import probe_local_video  # type: ignore[no-redef]

SOURCE_NAME = "source.jsonl"
WORK_NAME = "annotations.jsonl"
STATUS_NAME = "status.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _video_id(video_path: str) -> str:
    return hashlib.md5(video_path.encode("utf-8")).hexdigest()[:12]


def _seg_id() -> str:
    return uuid.uuid4().hex[:10]


class JsonlStore:
    """Loads an Ego-CES JSONL dataset into memory; edits persist in a local git repo."""

    def __init__(
        self,
        jsonl_path: Path,
        base_dir: Path | None = None,
        repo_dir: Path | None = None,
        dataset_roots: dict[str, Path] | None = None,
        lowres=None,
    ) -> None:
        self.jsonl_path = jsonl_path.resolve()
        self.base_dir = (base_dir or self.jsonl_path.parent).resolve()
        self.dataset_roots = {
            k.strip().lower(): v.resolve()
            for k, v in (dataset_roots or {}).items()
        }
        self.lowres = lowres
        self.repo_dir = (
            repo_dir or (self.jsonl_path.parent / f"{self.jsonl_path.stem}.annotations")
        ).resolve()

        self._videos: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.media_map: dict[str, Path] = {}
        self.media_src: dict[str, dict[str, Any]] = {}
        self._status: dict[str, dict[str, Any]] = {}
        self._disk_revision: str = ""
        self._work_mtime: int = 0
        self._status_mtime: int = 0
        self._version_counter: int = 0

        self._init_repo()
        self._sync_from_disk()
        self._disk_revision = self._head_rev()
        self._version_counter = self._version_count()

    def resolve_root(self, dataset: str) -> Path:
        ds = (dataset or "").strip().lower()
        if ds and ds in self.dataset_roots:
            return self.dataset_roots[ds]
        return self.base_dir

    # -- low-res proxies ----------------------------------------------------

    def _lowres_active(self) -> bool:
        return bool(self.lowres and getattr(self.lowres, "active", False))

    def _serve_path(self, dataset: str, video_path: str, hires: Path) -> Path:
        if not self._lowres_active():
            return hires
        try:
            from .lowres import lowres_path_for
        except ImportError:
            from lowres import lowres_path_for  # type: ignore[no-redef]
        lp = lowres_path_for(self.lowres.root, dataset, video_path)
        if lp.exists() and lp.stat().st_size > 0:
            return lp
        return hires

    def prepare_lowres(self, on_done=None) -> None:
        """Generate any missing low-res proxies in parallel and remap media."""
        if not self._lowres_active():
            return
        try:
            from .lowres import generate_proxies, lowres_path_for
        except ImportError:
            from lowres import generate_proxies, lowres_path_for  # type: ignore[no-redef]

        jobs: list[tuple[str, Path, Path]] = []
        for idx, src in self.media_src.items():
            dst = lowres_path_for(self.lowres.root, src["dataset"], src["video_path"])
            if dst.exists() and dst.stat().st_size > 0:
                self.media_map[idx] = dst
                continue
            hires = src["hires"]
            if not hires.exists():
                continue
            jobs.append((idx, hires, dst))

        produced = generate_proxies(
            jobs, self.lowres.min_side, self.lowres.threads, on_done=on_done
        )
        for idx, dst in produced.items():
            self.media_map[idx] = dst

    # -- git / repo ---------------------------------------------------------

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "-C", str(self.repo_dir), *args],
            capture_output=True,
            text=True,
            check=check,
        )

    def _head_rev(self) -> str:
        if not (self.repo_dir / ".git").exists():
            return ""
        r = self._git("rev-parse", "HEAD", check=False)
        return r.stdout.strip() if r.returncode == 0 else ""

    @property
    def revision(self) -> str:
        return self._disk_revision

    def _init_repo(self) -> None:
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        source_path = self.repo_dir / SOURCE_NAME
        work_path = self.repo_dir / WORK_NAME
        status_path = self.repo_dir / STATUS_NAME

        if not source_path.exists():
            shutil.copy2(self.jsonl_path, source_path)
        if not work_path.exists():
            shutil.copy2(self.jsonl_path, work_path)
        if not status_path.exists():
            status_path.write_text(
                json.dumps({"videos": {}}, indent=2) + "\n", encoding="utf-8"
            )

        if not (self.repo_dir / ".git").exists():
            self._git("init", check=False)
            self._git("config", "user.email", "labeling@local", check=False)
            self._git("config", "user.name", "labeling-tool", check=False)
            self._git("add", SOURCE_NAME, WORK_NAME, STATUS_NAME, check=False)
            self._git("commit", "-m", "Initial annotation snapshot", check=False)

    def _file_mtime(self, name: str) -> int:
        try:
            return (self.repo_dir / name).stat().st_mtime_ns
        except OSError:
            return 0

    def _refresh_mtimes(self) -> None:
        self._work_mtime = self._file_mtime(WORK_NAME)
        self._status_mtime = self._file_mtime(STATUS_NAME)

    def _commit(self, message: str) -> str:
        try:
            status = self._git(
                "status", "--porcelain", "--", WORK_NAME, STATUS_NAME, check=False
            )
            if status.returncode == 0 and not status.stdout.strip():
                return self._disk_revision
            r = self._git("commit", "-m", message, "--", WORK_NAME, STATUS_NAME, check=False)
            if r.returncode != 0:
                out = r.stdout + r.stderr
                if "nothing to commit" in out:
                    return self._disk_revision
                raise RuntimeError(f"git commit failed: {r.stderr or r.stdout}")
            self._disk_revision = self._head_rev()
            self._version_counter += 1
            return self._disk_revision
        finally:
            self._refresh_mtimes()

    def _sync_from_disk(self) -> None:
        work_path = self.repo_dir / WORK_NAME
        status_path = self.repo_dir / STATUS_NAME
        work_mtime = self._file_mtime(WORK_NAME)
        status_mtime = self._file_mtime(STATUS_NAME)
        if (
            self._videos
            and work_mtime == self._work_mtime
            and status_mtime == self._status_mtime
        ):
            return

        records = _read_jsonl(work_path)
        self._videos.clear()
        self.media_map.clear()
        self.media_src.clear()
        self._ingest_records(records)

        if status_path.exists():
            try:
                data = json.loads(status_path.read_text(encoding="utf-8"))
                self._status = data.get("videos", {}) or {}
            except (OSError, json.JSONDecodeError):
                self._status = {}
        else:
            self._status = {}

        self._work_mtime = work_mtime
        self._status_mtime = status_mtime
        self._disk_revision = self._head_rev()

    # -- loading ------------------------------------------------------------

    def _sync_video_metadata_from_file(self, vdata: dict[str, Any], abs_path: Path) -> None:
        probed = probe_local_video(abs_path)
        if not probed:
            return
        vdata["_fps"] = probed["fps"]
        vdata["_num_frames"] = probed["num_frames"]
        vdata["duration_sec"] = probed["duration_sec"]

    def _ingest_records(self, records: list[dict[str, Any]]) -> None:
        media_counter = len(self.media_map)
        synced_from_file: set[str] = set()
        for rec in records:
            vpath = rec.get("video_path", "")
            vid = _video_id(vpath)
            dataset = rec.get("dataset", "")
            root = self.resolve_root(dataset)
            abs_path = (root / os.path.normpath(vpath)).resolve()

            if vid not in self._videos:
                media_idx = str(media_counter)
                media_counter += 1
                self.media_src[media_idx] = {
                    "dataset": dataset,
                    "video_path": vpath,
                    "hires": abs_path,
                }
                self.media_map[media_idx] = self._serve_path(dataset, vpath, abs_path)
                fps_val = float(rec.get("fps") or 30.0)
                num_frames = int(rec.get("num_frames") or 0)
                dur_sec = (num_frames / fps_val) if (num_frames and fps_val) else 0.0
                if not dur_sec and rec.get("segments"):
                    dur_sec = max(float(s.get("end_second", 0.0)) for s in rec["segments"])
                self._videos[vid] = {
                    "id": vid,
                    "title": Path(vpath).stem or vid,
                    "source": "local",
                    "path": str(abs_path),
                    "duration_sec": dur_sec,
                    "dataset_source": dataset,
                    "created_at": _now(),
                    "media_url": f"/media/{media_idx}",
                    "_video_path": vpath,
                    "_dataset_root": root,
                    "_fps": fps_val,
                    "_num_frames": num_frames,
                    "_queries": [],
                    "_segments": [],
                }

            vdata = self._videos[vid]
            if vid not in synced_from_file:
                self._sync_video_metadata_from_file(vdata, abs_path)
                synced_from_file.add(vid)
            query_id = rec.get("id") or str(uuid.uuid4())
            now = _now()
            qtext = rec.get("query", "")
            if not any(q["id"] == query_id for q in vdata["_queries"]):
                vdata["_queries"].append(
                    {
                        "id": query_id,
                        "video_id": vid,
                        "text": qtext,
                        "criterion_type": rec.get("criterion_type", ""),
                        "created_at": now,
                        "updated_at": now,
                        "_original_query": rec.get("original_query", qtext),
                        "_granularity_reference": rec.get("granularity_reference"),
                        "_clip_start_second": rec.get("clip_start_second"),
                        "_clip_end_second": rec.get("clip_end_second"),
                        "_dataset": dataset,
                        "_split": rec.get("split", "train"),
                    }
                )

            seen = {
                (s["query_id"], round(s["start_sec"], 2), round(s["end_sec"], 2), s.get("label", ""))
                for s in vdata["_segments"]
            }
            for seg in rec.get("segments", []):
                start = float(seg.get("start_second", 0.0))
                end = float(seg.get("end_second", 0.0))
                label = str(seg.get("label", ""))
                key = (query_id, round(start, 2), round(end, 2), label)
                if key in seen:
                    continue
                seen.add(key)
                vdata["_segments"].append(
                    {
                        "id": _seg_id(),
                        "video_id": vid,
                        "query_id": query_id,
                        "start_sec": start,
                        "end_sec": end,
                        "label": label,
                        "created_at": now,
                        "updated_at": now,
                    }
                )

    # -- public API ---------------------------------------------------------

    def list_videos(self) -> list[dict[str, Any]]:
        self._sync_from_disk()
        return [self._public_video(v) for v in self._videos.values()]

    def get_video(self, video_id: str) -> dict[str, Any] | None:
        self._sync_from_disk()
        v = self._videos.get(video_id)
        return self._public_video(v) if v else None

    def get_annotations(self, video_id: str) -> dict[str, Any]:
        self._sync_from_disk()
        v = self._videos.get(video_id)
        if not v:
            return {
                "queries": [],
                "segments": [],
                "annotation_complete": False,
                "in_progress": False,
            }
        queries = [_public_query(q) for q in v["_queries"]]
        segments = sorted(
            [_strip_private(s) for s in v["_segments"]],
            key=lambda s: (s["query_id"], s["start_sec"]),
        )
        st = self._status.get(video_id, {})
        return {
            "queries": queries,
            "segments": segments,
            "annotation_complete": bool(st.get("complete")),
            "in_progress": bool(st.get("in_progress")),
        }

    def set_video_complete(self, video_id: str, complete: bool) -> dict[str, Any]:
        self._sync_from_disk()
        if video_id not in self._videos:
            raise KeyError(f"Unknown video_id: {video_id}")
        now = _now()
        entry = self._status.get(video_id, {}).copy()
        if complete:
            entry["complete"] = True
            entry["updated_at"] = now
        else:
            entry.pop("complete", None)
        if entry:
            self._status[video_id] = entry
        else:
            self._status.pop(video_id, None)
        (self.repo_dir / STATUS_NAME).write_text(
            json.dumps({"videos": self._status}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        msg = f"mark {video_id} {'complete' if complete else 'incomplete'}"
        self._disk_revision = self._commit(msg)
        return self._status_entry(video_id)

    def set_video_in_progress(self, video_id: str, in_progress: bool) -> dict[str, Any]:
        self._sync_from_disk()
        if video_id not in self._videos:
            raise KeyError(f"Unknown video_id: {video_id}")
        now = _now()
        entry = self._status.get(video_id, {}).copy()
        if in_progress:
            entry["in_progress"] = True
            entry["updated_at"] = now
        else:
            entry.pop("in_progress", None)
        if entry:
            self._status[video_id] = entry
        else:
            self._status.pop(video_id, None)
        (self.repo_dir / STATUS_NAME).write_text(
            json.dumps({"videos": self._status}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        msg = f"mark {video_id} {'in_progress' if in_progress else 'not_in_progress'}"
        self._disk_revision = self._commit(msg)
        return self._status_entry(video_id)

    def save_annotations(
        self,
        video_id: str,
        queries: list[dict[str, Any]],
        segments: list[dict[str, Any]],
        comment: str = "",
        annotation_complete: bool | None = None,
    ) -> int:
        self._sync_from_disk()
        v = self._videos.get(video_id)
        if not v:
            raise KeyError(f"Unknown video_id: {video_id}")

        prev_ann = self._annotations_snapshot(video_id)
        now = _now()

        old_q_map = {q["id"]: q for q in v["_queries"]}
        new_queries = []
        for q in queries:
            qid = q.get("id") or str(uuid.uuid4())
            old = old_q_map.get(qid, {})
            ref = old or (v["_queries"][0] if v["_queries"] else {})
            orig_q = old.get("_original_query") or ref.get("_original_query") or old.get("text", "")
            new_queries.append(
                {
                    "id": qid,
                    "video_id": video_id,
                    "text": q.get("text", ""),
                    "criterion_type": q.get("criterion_type", ""),
                    "created_at": old.get("created_at", now),
                    "updated_at": now,
                    "_original_query": orig_q,
                    "_granularity_reference": q.get(
                        "granularity_reference",
                        old.get("_granularity_reference", ref.get("_granularity_reference")),
                    ),
                    "_clip_start_second": _coerce_clip(
                        q.get(
                            "clip_start_second",
                            old.get("_clip_start_second", ref.get("_clip_start_second")),
                        ),
                    ),
                    "_clip_end_second": _coerce_clip(
                        q.get(
                            "clip_end_second",
                            old.get("_clip_end_second", ref.get("_clip_end_second")),
                        ),
                        allow_null=True,
                    ),
                    "_dataset": old.get("_dataset", ref.get("_dataset", v.get("dataset_source", ""))),
                    "_split": old.get("_split", ref.get("_split", "train")),
                }
            )

        new_segments = []
        for s in segments:
            new_segments.append(
                {
                    "id": s.get("id") or _seg_id(),
                    "video_id": video_id,
                    "query_id": s["query_id"],
                    "start_sec": float(s["start_sec"]),
                    "end_sec": float(s["end_sec"]),
                    "label": s.get("label", ""),
                    "created_at": now,
                    "updated_at": now,
                }
            )

        v["_queries"] = new_queries
        v["_segments"] = new_segments

        if annotation_complete is not None:
            entry = self._status.get(video_id, {}).copy()
            if annotation_complete:
                entry["complete"] = True
                entry["updated_at"] = now
            else:
                entry.pop("complete", None)
            if entry:
                self._status[video_id] = entry
            else:
                self._status.pop(video_id, None)

        changes = _diff_summary(prev_ann, self._annotations_snapshot(video_id))
        if annotation_complete is None and not any(changes.values()):
            return self._version_counter

        work_path = self.repo_dir / WORK_NAME
        self._write_full_snapshot(work_path)
        (self.repo_dir / STATUS_NAME).write_text(
            json.dumps({"videos": self._status}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        parts = [f"save {video_id}"]
        if comment:
            parts.append(comment)
        parts.append(json.dumps(changes, separators=(",", ":")))
        self._disk_revision = self._commit(" — ".join(parts))

        return self._version_counter

    def list_versions(self, video_id: str) -> list[dict[str, Any]]:
        self._sync_from_disk()
        if not (self.repo_dir / ".git").exists():
            return []
        r = self._git(
            "log",
            "--format=%H%x1f%at%x1f%s",
            "--",
            WORK_NAME,
            STATUS_NAME,
            check=False,
        )
        if r.returncode != 0:
            return []
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        n = len(lines)
        entries: list[dict[str, Any]] = []
        for i, line in enumerate(lines):
            parts = line.split("\x1f", 2)
            if len(parts) < 3:
                continue
            commit_hash, ts, subject = parts[0], parts[1], parts[2]
            created_at = datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()
            version_num = n - i
            entries.append(
                {
                    "id": version_num,
                    "video_id": video_id,
                    "version_num": version_num,
                    "comment": subject,
                    "created_at": created_at,
                    "commit": commit_hash,
                }
            )
        return entries

    def get_version(self, video_id: str, version_num: int) -> dict[str, Any] | None:
        self._sync_from_disk()
        r = self._git(
            "log",
            "--reverse",
            "--format=%H%x1f%at%x1f%s",
            "--",
            WORK_NAME,
            STATUS_NAME,
            check=False,
        )
        if r.returncode != 0:
            return None
        commits = [ln for ln in r.stdout.splitlines() if ln.strip()]
        if version_num < 1 or version_num > len(commits):
            return None
        line = commits[version_num - 1]
        parts = line.split("\x1f", 2)
        if len(parts) < 3:
            return None
        commit_hash, ts, subject = parts[0], parts[1], parts[2]
        created_at = datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()

        show = self._git("show", f"{commit_hash}:{WORK_NAME}", check=False)
        if show.returncode != 0:
            return None
        records = [json.loads(ln.strip()) for ln in show.stdout.splitlines() if ln.strip()]

        queries_out: list[dict[str, Any]] = []
        segments_out: list[dict[str, Any]] = []
        for rec in records:
            vpath = rec.get("video_path", "")
            if _video_id(vpath) != video_id:
                continue
            qid = rec.get("id", "")
            queries_out.append(
                {
                    "id": qid,
                    "video_id": video_id,
                    "text": rec.get("query", ""),
                    "criterion_type": rec.get("criterion_type", ""),
                    "original_query": rec.get("original_query", rec.get("query", "")),
                    "granularity_reference": rec.get("granularity_reference"),
                    "clip_start_second": rec.get("clip_start_second"),
                    "clip_end_second": rec.get("clip_end_second"),
                }
            )
            for seg in rec.get("segments", []):
                segments_out.append(
                    {
                        "id": _seg_id(),
                        "video_id": video_id,
                        "query_id": qid,
                        "start_sec": seg.get("start_second", 0.0),
                        "end_sec": seg.get("end_second", 0.0),
                        "label": seg.get("label", ""),
                    }
                )
        return {
            "id": version_num,
            "video_id": video_id,
            "version_num": version_num,
            "comment": subject,
            "created_at": created_at,
            "snapshot": {"queries": queries_out, "segments": segments_out},
        }

    def _version_count(self) -> int:
        r = self._git("rev-list", "--count", "HEAD", check=False)
        if r.returncode != 0:
            return 0
        try:
            return int(r.stdout.strip())
        except ValueError:
            return 0

    def _annotations_snapshot(self, video_id: str) -> dict[str, Any]:
        v = self._videos.get(video_id)
        if not v:
            return {"queries": [], "segments": []}
        queries = [_public_query(q) for q in v["_queries"]]
        segments = sorted(
            [_strip_private(s) for s in v["_segments"]],
            key=lambda s: (s["query_id"], s["start_sec"]),
        )
        return {"queries": queries, "segments": segments}

    def _status_entry(self, video_id: str) -> dict[str, Any]:
        st = self._status.get(video_id, {})
        return {
            "annotation_complete": bool(st.get("complete")),
            "in_progress": bool(st.get("in_progress")),
        }

    # -- serialization helpers ----------------------------------------------

    def _write_full_snapshot(self, path: Path) -> None:
        lines: list[str] = []
        for _vid, vdata in self._videos.items():
            for q in vdata["_queries"]:
                segs_for_q = [s for s in vdata["_segments"] if s["query_id"] == q["id"]]
                segs_for_q.sort(key=lambda s: s["start_sec"])
                fps = vdata["_fps"]
                row: dict[str, Any] = {
                    "id": q["id"],
                    "dataset": q.get("_dataset", vdata.get("dataset_source", "")),
                    "video_path": vdata["_video_path"],
                    "query": q["text"],
                    "criterion_type": q["criterion_type"],
                    "fps": fps,
                    "num_frames": vdata["_num_frames"],
                    "clip_start_second": q.get("_clip_start_second"),
                    "clip_end_second": q.get("_clip_end_second"),
                    "segments": [
                        {
                            "label": s["label"],
                            "start_second": round(s["start_sec"], 2),
                            "end_second": round(s["end_sec"], 2),
                            "start_frame": round(s["start_sec"] * fps),
                            "end_frame": round(s["end_sec"] * fps),
                        }
                        for s in segs_for_q
                    ],
                    "split": q.get("_split", "train"),
                }
                gref = q.get("_granularity_reference")
                if gref:
                    row["granularity_reference"] = gref
                orig = q.get("_original_query")
                if orig and orig != q["text"]:
                    row["original_query"] = orig
                lines.append(json.dumps(row, ensure_ascii=False))
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def _public_video(self, v: dict[str, Any]) -> dict[str, Any]:
        st = self._status.get(v["id"], {})
        return {
            "id": v["id"],
            "title": v["title"],
            "source": v["source"],
            "path": v["path"],
            "duration_sec": v["duration_sec"],
            "dataset_source": v["dataset_source"],
            "created_at": v["created_at"],
            "media_url": v.get("media_url", ""),
            "annotation_complete": bool(st.get("complete")),
            "in_progress": bool(st.get("in_progress")),
            "num_queries": len(v["_queries"]),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _coerce_clip(val: Any, *, allow_null: bool = False) -> float | None:
    if allow_null and (val is None or val == ""):
        return None
    if val is None or val == "":
        return 0.0
    return float(val)


def _public_query(q: dict[str, Any]) -> dict[str, Any]:
    d = _strip_private(q)
    d["original_query"] = q.get("_original_query", q.get("text", ""))
    d["granularity_reference"] = q.get("_granularity_reference")
    d["clip_start_second"] = q.get("_clip_start_second")
    d["clip_end_second"] = q.get("_clip_end_second")
    return d


def _diff_summary(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, int]:
    prev_qids = {q["id"] for q in prev["queries"]}
    curr_qids = {q["id"] for q in curr["queries"]}
    prev_q_map = {q["id"]: q for q in prev["queries"]}
    curr_q_map = {q["id"]: q for q in curr["queries"]}

    q_modified = 0
    for qid in prev_qids & curr_qids:
        if prev_q_map[qid].get("text") != curr_q_map[qid].get("text"):
            q_modified += 1

    prev_sids = {s["id"] for s in prev["segments"]}
    curr_sids = {s["id"] for s in curr["segments"]}
    prev_s_map = {s["id"]: s for s in prev["segments"]}
    curr_s_map = {s["id"]: s for s in curr["segments"]}

    s_modified = 0
    for sid in prev_sids & curr_sids:
        ps, cs = prev_s_map[sid], curr_s_map[sid]
        if (
            ps.get("start_sec") != cs.get("start_sec")
            or ps.get("end_sec") != cs.get("end_sec")
            or ps.get("label") != cs.get("label")
        ):
            s_modified += 1

    return {
        "queries_added": len(curr_qids - prev_qids),
        "queries_removed": len(prev_qids - curr_qids),
        "queries_modified": q_modified,
        "segments_added": len(curr_sids - prev_sids),
        "segments_removed": len(prev_sids - curr_sids),
        "segments_modified": s_modified,
    }
