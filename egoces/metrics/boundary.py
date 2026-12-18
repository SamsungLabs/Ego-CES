"""Boundary evaluation, count error, video-level bootstrap CIs, and file entry point."""
from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from egoces.matching import (
    DEFAULT_EPISODE_REF,
    DEFAULT_EPISODE_THR_FLOOR,
    DEFAULT_TOLERANCE_FRACTIONS,
    DEFAULT_TOLERANCE_FRACTIONS_EP,
    DEFAULT_TOLERANCE_SECONDS,
    MatcherType,
    episode_local_tolerances,
    match_boundaries,
    match_boundaries_iou,
    match_boundaries_local,
)
from egoces.metrics.criterion import compute_css, compute_ncas
from egoces.schema import (
    DEFAULT_COMPLETION_EPS,
    GTRecord,
    PredictionRecord,
    load_gt_jsonl,
    load_pred_jsonl,
)


def _tol_key(sec: float) -> str:
    return f"{sec:g}s"


def _frac_key(frac: float) -> str:
    return f"{frac * 100:g}%"


def _frac_ep_key(frac: float) -> str:
    return f"{frac * 100:g}%ep"


def _iou_key(threshold: float) -> str:
    return f"iou{threshold:g}"


@dataclass
class _Counters:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0


@dataclass
class Accumulator:
    """Collects TP/FP/FN counts and per-record metrics across records."""

    tolerance_seconds: list[float] = field(default_factory=list)
    tolerance_fractions: list[float] = field(default_factory=list)
    tolerance_fractions_ep: list[float] = field(default_factory=list)
    episode_ref: str = DEFAULT_EPISODE_REF
    episode_thr_floor: float | None = DEFAULT_EPISODE_THR_FLOOR
    iou_thresholds: list[float] = field(default_factory=list)
    counters: dict[float, _Counters] = field(default_factory=dict)
    frac_counters: dict[float, _Counters] = field(default_factory=dict)
    frac_ep_counters: dict[float, _Counters] = field(default_factory=dict)
    iou_counters: dict[float, _Counters] = field(default_factory=dict)
    per_record_prf: dict[float, list[tuple[float, float, float]]] = field(
        default_factory=dict
    )
    frac_per_record_prf: dict[float, list[tuple[float, float, float]]] = field(
        default_factory=dict
    )
    frac_ep_per_record_prf: dict[float, list[tuple[float, float, float]]] = field(
        default_factory=dict
    )
    iou_per_record_prf: dict[float, list[tuple[float, float, float]]] = field(
        default_factory=dict
    )
    record_videos: list[str] = field(default_factory=list)
    record_abs_count_errors: list[float] = field(default_factory=list)
    record_over_seg: list[float] = field(default_factory=list)
    n_records: int = 0
    abs_count_error_sum: float = 0.0
    over_seg_count: int = 0

    def __post_init__(self) -> None:
        for tol_sec in self.tolerance_seconds:
            self.counters.setdefault(tol_sec, _Counters())
            self.per_record_prf.setdefault(tol_sec, [])
        for frac in self.tolerance_fractions:
            self.frac_counters.setdefault(frac, _Counters())
            self.frac_per_record_prf.setdefault(frac, [])
        for frac in self.tolerance_fractions_ep:
            self.frac_ep_counters.setdefault(frac, _Counters())
            self.frac_ep_per_record_prf.setdefault(frac, [])
        for iou_thr in self.iou_thresholds:
            self.iou_counters.setdefault(iou_thr, _Counters())
            self.iou_per_record_prf.setdefault(iou_thr, [])

    @staticmethod
    def _prf_from_counts(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
        if tp == 0.0 and fp == 0.0 and fn == 0.0:
            return 1.0, 1.0, 1.0
        prec = tp / max(tp + fp, 1e-8)
        rec = tp / max(tp + fn, 1e-8)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        return prec, rec, f1

    @staticmethod
    def _emit_tol(
        results: dict[str, float],
        key: str,
        c: _Counters,
        records: list[tuple[float, float, float]],
    ) -> tuple[float, float, float, float, float, float, float]:
        micro_prec, micro_rec, micro_f1 = Accumulator._prf_from_counts(
            c.tp, c.fp, c.fn
        )
        acc_set = c.tp / max(c.tp + c.fp + c.fn, 1e-8)

        results[f"precision@{key}"] = micro_prec
        results[f"recall@{key}"] = micro_rec
        results[f"f1@{key}"] = micro_f1
        results[f"acc_set@{key}"] = acc_set

        if records:
            macro_prec = sum(r[0] for r in records) / len(records)
            macro_rec = sum(r[1] for r in records) / len(records)
            macro_f1 = sum(r[2] for r in records) / len(records)
        else:
            macro_prec = macro_rec = macro_f1 = 0.0

        results[f"macro_precision@{key}"] = macro_prec
        results[f"macro_recall@{key}"] = macro_rec
        results[f"macro_f1@{key}"] = macro_f1

        return (
            micro_prec,
            micro_rec,
            micro_f1,
            acc_set,
            macro_prec,
            macro_rec,
            macro_f1,
        )

    def _per_record_metric_series(self) -> dict[str, list[float]]:
        """Return per-record scalar series aligned with ``self.record_videos``."""
        series: dict[str, list[float]] = {}
        tol_groups = [
            (_tol_key(t), self.per_record_prf.get(t, [])) for t in self.tolerance_seconds
        ] + [
            (_frac_key(f), self.frac_per_record_prf.get(f, []))
            for f in self.tolerance_fractions
        ] + [
            (_frac_ep_key(f), self.frac_ep_per_record_prf.get(f, []))
            for f in self.tolerance_fractions_ep
        ] + [
            (_iou_key(t), self.iou_per_record_prf.get(t, []))
            for t in self.iou_thresholds
        ]
        for key, recs in tol_groups:
            if not recs:
                continue
            series[f"macro_precision@{key}"] = [r[0] for r in recs]
            series[f"macro_recall@{key}"] = [r[1] for r in recs]
            series[f"macro_f1@{key}"] = [r[2] for r in recs]
        if self.record_abs_count_errors:
            series["mean_abs_count_error"] = list(self.record_abs_count_errors)
            series["over_seg_rate"] = list(self.record_over_seg)
        return series

    def compute(self) -> dict[str, float]:
        results: dict[str, float] = {}
        macro_p, macro_r, macro_f = [], [], []

        def _collect(Mp: float, Mr: float, Mf: float) -> None:
            macro_p.append(Mp)
            macro_r.append(Mr)
            macro_f.append(Mf)

        for tol_sec in self.tolerance_seconds:
            _, _, _, _, Mp, Mr, Mf = self._emit_tol(
                results,
                _tol_key(tol_sec),
                self.counters[tol_sec],
                self.per_record_prf.get(tol_sec, []),
            )
            _collect(Mp, Mr, Mf)

        for frac in self.tolerance_fractions:
            _, _, _, _, Mp, Mr, Mf = self._emit_tol(
                results,
                _frac_key(frac),
                self.frac_counters[frac],
                self.frac_per_record_prf.get(frac, []),
            )
            _collect(Mp, Mr, Mf)

        for frac in self.tolerance_fractions_ep:
            _, _, _, _, Mp, Mr, Mf = self._emit_tol(
                results,
                _frac_ep_key(frac),
                self.frac_ep_counters[frac],
                self.frac_ep_per_record_prf.get(frac, []),
            )
            _collect(Mp, Mr, Mf)

        for iou_thr in self.iou_thresholds:
            _, _, _, _, Mp, Mr, Mf = self._emit_tol(
                results,
                _iou_key(iou_thr),
                self.iou_counters[iou_thr],
                self.iou_per_record_prf.get(iou_thr, []),
            )
            _collect(Mp, Mr, Mf)

        n = max(len(macro_f), 1)
        results["macro_precision_mean"] = sum(macro_p) / n
        results["macro_recall_mean"] = sum(macro_r) / n
        results["macro_f1_mean"] = sum(macro_f) / n
        results["mean_abs_count_error"] = self.abs_count_error_sum / max(
            self.n_records, 1
        )
        results["over_seg_rate"] = self.over_seg_count / max(self.n_records, 1)
        results["n_records"] = float(self.n_records)
        return results


def compute_bootstrap_cis(
    acc: Accumulator,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Compute paired video-level bootstrap CIs across all macro boundary metrics."""
    series = acc._per_record_metric_series()
    if not series or not acc.record_videos or n_bootstrap <= 0:
        return {}

    unique_videos: list[str] = list(dict.fromkeys(acc.record_videos))
    vid_to_idx = {v: i for i, v in enumerate(unique_videos)}
    n_videos = len(unique_videos)
    rec_vid_idx = [vid_to_idx[v] for v in acc.record_videos]

    g_counts = np.zeros(n_videos, dtype=float)
    for vi in rec_vid_idx:
        g_counts[vi] += 1.0

    rng = np.random.default_rng(seed)
    boot_draw = rng.integers(0, n_videos, size=(n_bootstrap, n_videos))
    denom = g_counts[boot_draw].sum(axis=1)

    alpha = 1.0 - ci
    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)

    out: dict[str, dict[str, float]] = {}
    for metric_name, vals in series.items():
        if len(vals) != len(rec_vid_idx):
            continue
        g_sums = np.zeros(n_videos, dtype=float)
        for vi, val in zip(rec_vid_idx, vals):
            g_sums[vi] += float(val)
        boot_means = g_sums[boot_draw].sum(axis=1) / denom
        lo = float(np.percentile(boot_means, q_lo))
        hi = float(np.percentile(boot_means, q_hi))
        out[metric_name] = {
            "mean": float(np.mean(vals)),
            "ci_low": lo,
            "ci_high": hi,
            "half_width": 0.5 * (hi - lo),
        }
    return out


def evaluate_record_pair(
    gt: GTRecord,
    pred: PredictionRecord,
    acc: Accumulator,
    *,
    matcher: MatcherType = "hungarian",
) -> None:
    """Update *acc* with metrics for one (GT, prediction) pair."""
    if gt.num_frames <= 0:
        return

    gt_b = gt.boundaries()
    pred_b = pred.boundaries(gt.fps)

    acc.n_records += 1
    acc.record_videos.append(gt.video_path or gt.id)

    n_gt = gt_b.n_items()
    n_pred = pred_b.n_items()
    abs_err = float(abs(n_pred - n_gt))
    over_seg = 1.0 if n_pred > n_gt else 0.0
    acc.abs_count_error_sum += abs_err
    if n_pred > n_gt:
        acc.over_seg_count += 1
    acc.record_abs_count_errors.append(abs_err)
    acc.record_over_seg.append(over_seg)

    for tol_sec in acc.tolerance_seconds:
        tp, fp, fn = match_boundaries(gt_b, pred_b, tol_sec, method=matcher)
        c = acc.counters[tol_sec]
        c.tp += tp
        c.fp += fp
        c.fn += fn
        acc.per_record_prf[tol_sec].append(Accumulator._prf_from_counts(tp, fp, fn))

    duration_sec = gt.num_frames / gt.fps if gt.fps > 0 else 0.0
    for frac in acc.tolerance_fractions:
        tol_sec = frac * duration_sec
        tp, fp, fn = match_boundaries(gt_b, pred_b, tol_sec, method=matcher)
        c = acc.frac_counters[frac]
        c.tp += tp
        c.fp += fp
        c.fn += fn
        acc.frac_per_record_prf[frac].append(Accumulator._prf_from_counts(tp, fp, fn))

    if acc.tolerance_fractions_ep:
        for frac in acc.tolerance_fractions_ep:
            gt_b_ep, tol_by_item = episode_local_tolerances(
                gt.segments,
                gt.fps,
                frac=frac,
                floor=acc.episode_thr_floor,
                ref=acc.episode_ref,
            )
            tp, fp, fn = match_boundaries_local(
                gt_b_ep, pred_b, tol_by_item, method=matcher
            )
            c = acc.frac_ep_counters[frac]
            c.tp += tp
            c.fp += fp
            c.fn += fn
            acc.frac_ep_per_record_prf[frac].append(
                Accumulator._prf_from_counts(tp, fp, fn)
            )

    for iou_thr in acc.iou_thresholds:
        tp, fp, fn = match_boundaries_iou(gt_b, pred_b, iou_thr, method=matcher)
        c = acc.iou_counters[iou_thr]
        c.tp += tp
        c.fp += fp
        c.fn += fn
        acc.iou_per_record_prf[iou_thr].append(Accumulator._prf_from_counts(tp, fp, fn))


def compute_boundary_metrics(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
    *,
    tolerance_seconds: list[float] | None = None,
    tolerance_fractions: list[float] | None = None,
    tolerance_fractions_ep: list[float] | None = None,
    episode_ref: str = DEFAULT_EPISODE_REF,
    episode_thr_floor: float | None = DEFAULT_EPISODE_THR_FLOOR,
    iou_thresholds: list[float] | None = None,
    matcher: MatcherType = "hungarian",
    report_macro_mean: bool = False,
    n_bootstrap: int = 0,
    bootstrap_seed: int = 0,
) -> tuple[dict[str, float], Accumulator, dict[str, dict[str, float]]]:
    """Score loaded GT and prediction dicts and optionally compute bootstrap CIs."""
    if (
        (tolerance_seconds is None)
        and (tolerance_fractions is None)
        and (tolerance_fractions_ep is None)
        and (iou_thresholds is None)
    ):
        tolerance_seconds = DEFAULT_TOLERANCE_SECONDS
        tolerance_fractions = DEFAULT_TOLERANCE_FRACTIONS
        tolerance_fractions_ep = DEFAULT_TOLERANCE_FRACTIONS_EP

    acc = Accumulator(
        tolerance_seconds=list(tolerance_seconds or []),
        tolerance_fractions=list(tolerance_fractions or []),
        tolerance_fractions_ep=list(tolerance_fractions_ep or []),
        episode_ref=episode_ref,
        episode_thr_floor=episode_thr_floor,
        iou_thresholds=list(iou_thresholds or []),
    )

    unmatched_preds = set(pred_records.keys()) - set(gt_records.keys())
    if unmatched_preds:
        warnings.warn(
            f"{len(unmatched_preds)} prediction id(s) have no matching GT "
            f"and will be ignored (first: {next(iter(unmatched_preds))})"
        )

    n_missing = 0
    n_zero_length_segments = 0
    for rec_id, gt in gt_records.items():
        pred = pred_records.get(rec_id)
        if pred is None:
            n_missing += 1
            continue
        # Explicit boundary formats carry no segments by design; only records
        # with no usable boundary source at all are unscorable.
        has_explicit = (
            pred.boundary_seconds is not None
            or pred.boundary_chunk_seconds is not None
        )
        if not has_explicit and not pred.segments:
            n_zero_length_segments += 1
            continue
        evaluate_record_pair(gt, pred, acc, matcher=matcher)

    results = acc.compute()
    if not report_macro_mean:
        for k in ("macro_precision_mean", "macro_recall_mean", "macro_f1_mean"):
            results.pop(k, None)

    if n_missing > 0:
        warnings.warn(
            f"{n_missing} GT record(s) have no matching prediction "
            "and were excluded from evaluation"
        )

    if n_zero_length_segments > 0:
        warnings.warn(
            f"{n_zero_length_segments} prediction record(s) have zero-length "
            "segment(s) and were excluded from evaluation"
        )

    cis = (
        compute_bootstrap_cis(acc, n_bootstrap=n_bootstrap, seed=bootstrap_seed)
        if n_bootstrap > 0
        else {}
    )
    return results, acc, cis


def evaluate(
    gt_path: str | Path,
    pred_path: str | Path,
    tolerance_seconds: list[float] | None = None,
    tolerance_fractions: list[float] | None = None,
    tolerance_fractions_ep: list[float] | None = None,
    episode_ref: str = DEFAULT_EPISODE_REF,
    episode_thr_floor: float | None = DEFAULT_EPISODE_THR_FLOOR,
    iou_thresholds: list[float] | None = None,
    css_delta: float = 5.0,
    ncas_delta: float = 5.0,
    matcher: MatcherType = "hungarian",
    report_macro_mean: bool = False,
    completion_eps: float = DEFAULT_COMPLETION_EPS,
    raw_predictions: bool = False,
    n_bootstrap: int = 0,
    bootstrap_seed: int = 0,
) -> dict[str, object]:
    """Compare a prediction JSONL against a GT JSONL and return all metrics."""
    gt_records = load_gt_jsonl(gt_path)
    pred_records = load_pred_jsonl(
        pred_path,
        gt_records=None if raw_predictions else gt_records,
        completion_eps=completion_eps,
    )

    results, _, cis = compute_boundary_metrics(
        gt_records,
        pred_records,
        tolerance_seconds=tolerance_seconds,
        tolerance_fractions=tolerance_fractions,
        tolerance_fractions_ep=tolerance_fractions_ep,
        episode_ref=episode_ref,
        episode_thr_floor=episode_thr_floor,
        iou_thresholds=iou_thresholds,
        matcher=matcher,
        report_macro_mean=report_macro_mean,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    out: dict[str, object] = dict(results)

    css = compute_css(gt_records, pred_records, delta=css_delta)
    if css is not None:
        for k, v in css.items():
            out[k] = v

    ncas = compute_ncas(gt_records, pred_records, delta=ncas_delta)
    if ncas is not None:
        for k, v in ncas.items():
            if isinstance(v, (int, float)):
                out[k] = v

    if cis:
        out["bootstrap_ci"] = cis

    return out
