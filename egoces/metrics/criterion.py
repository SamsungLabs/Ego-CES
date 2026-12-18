"""Criterion-sensitivity and criterion-alignment metrics (OSPA, CSS, NCAS).

Implements the episode-local normalized order-1 OSPA distance ``d_delta``,
Criterion Sensitivity Score (``compute_css`` / legacy alias ``compute_csr``),
and Normalized Criterion Alignment Score (``compute_ncas``) with 100% exact
numerical parity with ``aaai_paper/aaai_appendix/evaluation/metrics.py``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from egoces.matching import (
    DEFAULT_EPISODE_THR_FLOOR,
    DEFAULT_TOLERANCE_FRACTIONS_EP,
)
from egoces.schema import (
    Boundaries,
    GTRecord,
    PredictionRecord,
    annotated_extent,
)


def boundaries_to_intervals(b: Boundaries) -> list[tuple[float, float]]:
    """Represent a boundary set as time-ordered closed intervals for OSPA.

    Instantaneous boundaries (label transitions) become zero-width intervals
    ``(t, t)``; gap chunks keep their ``(start, end)`` extent.
    """
    intervals: list[tuple[float, float]] = []
    for kind, val in b.all_items():
        if kind == "point":
            t = float(val)  # type: ignore[arg-type]
            intervals.append((t, t))
        else:
            lo, hi = val  # type: ignore[misc]
            intervals.append((float(lo), float(hi)))
    return sorted(intervals)


def local_tolerances(
    intervals: list[tuple[float, float]],
    extent: float | None,
    frac: float = DEFAULT_TOLERANCE_FRACTIONS_EP[0],
    floor: float | None = DEFAULT_EPISODE_THR_FLOOR,
) -> list[tuple[float, float]]:
    """Episode-local tolerance ``(tau_minus, tau_plus)`` per boundary interval.

    A boundary set partitions ``[0, extent]`` into episodes: each side's
    tolerance is ``max(floor, frac * duration)`` of the episode a prediction on
    that side would shorten.
    """
    n = len(intervals)
    if n == 0:
        return []
    right_edge = extent if extent is not None else intervals[-1][1]

    def _tol(duration: float) -> float:
        d = max(0.0, duration)
        return max(frac * d, floor) if floor is not None else frac * d

    tolerances: list[tuple[float, float]] = []
    for i, (lo, hi) in enumerate(intervals):
        prev_end = intervals[i - 1][1] if i > 0 else 0.0
        next_start = intervals[i + 1][0] if i + 1 < n else right_edge
        tolerances.append((_tol(lo - prev_end), _tol(next_start - hi)))
    return tolerances


@dataclass(frozen=True)
class BoundarySet:
    """A boundary set plus the episode-local tolerances it induces."""

    intervals: list[tuple[float, float]]
    tolerances: list[tuple[float, float]]

    def raw(self) -> np.ndarray:
        """Intervals as annotated or predicted, shape ``(n, 2)``."""
        return np.asarray(self.intervals, dtype=float).reshape(-1, 2)

    def expanded(self) -> np.ndarray:
        """Admissible matching intervals ``I(b)``, shape ``(n, 2)``."""
        arr = self.raw()
        tol = np.asarray(self.tolerances, dtype=float).reshape(-1, 2)
        return np.stack([arr[:, 0] - tol[:, 0], arr[:, 1] + tol[:, 1]], axis=1)

    def __len__(self) -> int:
        return len(self.intervals)


def make_boundary_set(
    b: Boundaries,
    extent: float | None = None,
    frac: float = DEFAULT_TOLERANCE_FRACTIONS_EP[0],
    floor: float | None = DEFAULT_EPISODE_THR_FLOOR,
) -> BoundarySet:
    """Build the OSPA view of a boundary set, with its episode-local tolerances."""
    intervals = boundaries_to_intervals(b)
    return BoundarySet(
        intervals=intervals,
        tolerances=local_tolerances(intervals, extent, frac, floor),
    )


def _clip_key(gt: GTRecord) -> tuple[str, float]:
    """Grouping key for records annotated on the same clip."""
    window = gt.annotation_window_start
    return (gt.video_path, gt.clip_start_second if window is None else window)


def interval_gap(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pairwise nonnegative temporal gap between closed intervals."""
    source = np.asarray(source, dtype=float).reshape(-1, 2)
    target = np.asarray(target, dtype=float).reshape(-1, 2)
    source_lo = source[:, 0][:, None]
    source_hi = source[:, 1][:, None]
    target_lo = target[:, 0][None, :]
    target_hi = target[:, 1][None, :]
    return np.maximum.reduce(
        [
            np.zeros((len(source), len(target)), dtype=float),
            target_lo - source_hi,
            source_lo - target_hi,
        ]
    )


def directed_ospa_cost(
    source: BoundarySet,
    target: BoundarySet,
    delta: float = 5.0,
) -> float:
    """Order-1 normalized directed OSPA discrepancy in ``[0, 1]``."""
    if delta <= 0:
        raise ValueError(f"`delta` must be positive, got {delta}.")

    m, n = len(source), len(target)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return 1.0

    cost = np.minimum(interval_gap(source.raw(), target.expanded()), delta)
    rows, cols = linear_sum_assignment(cost)
    cardinality_cost = delta * abs(m - n)
    return float((cost[rows, cols].sum() + cardinality_cost) / (max(m, n) * delta))


def symmetric_ospa_cost(
    a: BoundarySet,
    b: BoundarySet,
    delta: float = 5.0,
) -> float:
    """Symmetrized OSPA distance ``d_delta(A, B)``: mean of both directions."""
    return 0.5 * (
        directed_ospa_cost(a, b, delta) + directed_ospa_cost(b, a, delta)
    )


def _coerce_boundary_set(
    x: BoundarySet | list[tuple[float, float]],
    tols: list[tuple[float, float]] | None = None,
) -> BoundarySet:
    if isinstance(x, BoundarySet):
        return x
    intervals = [tuple(map(float, iv)) for iv in x]  # type: ignore[misc]
    if tols is None:
        tols_eff = [(0.0, 0.0)] * len(intervals)
    else:
        if len(tols) != len(intervals):
            raise ValueError(
                f"Length mismatch: {len(intervals)} intervals vs {len(tols)} tolerances"
            )
        tols_eff = [(float(tl), float(tr)) for tl, tr in tols]
    return BoundarySet(intervals=intervals, tolerances=tols_eff)


def directed_ospa_distance(
    a: BoundarySet | list[tuple[float, float]],
    b: BoundarySet | list[tuple[float, float]],
    delta: float = 5.0,
    *,
    b_tol: list[tuple[float, float]] | None = None,
) -> float:
    """Directed order-1 normalized OSPA distance ``d_delta(A | B)``."""
    return directed_ospa_cost(
        _coerce_boundary_set(a), _coerce_boundary_set(b, b_tol), delta
    )


def symmetric_ospa_distance(
    a: BoundarySet | list[tuple[float, float]],
    b: BoundarySet | list[tuple[float, float]],
    delta: float = 5.0,
    *,
    a_tol: list[tuple[float, float]] | None = None,
    b_tol: list[tuple[float, float]] | None = None,
) -> float:
    """Symmetrized order-1 OSPA distance ``0.5 * (d_delta(A | B) + d_delta(B | A))``."""
    return symmetric_ospa_cost(
        _coerce_boundary_set(a, a_tol), _coerce_boundary_set(b, b_tol), delta
    )


def ospa_distance(
    a: BoundarySet | list[tuple[float, float]],
    b: BoundarySet | list[tuple[float, float]],
    delta: float = 5.0,
) -> float:
    """Order-1 normalized symmetric OSPA distance in ``[0, 1]``."""
    if isinstance(a, BoundarySet) and isinstance(b, BoundarySet):
        return symmetric_ospa_cost(a, b, delta)
    return symmetric_ospa_distance(a, b, delta)


_ospa_distance = ospa_distance
_directed_ospa_cost = directed_ospa_cost
_symmetric_ospa_cost = symmetric_ospa_cost


def _compute_css_core(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
    delta: float = 5.0,
) -> tuple[float | None, float | None, int, int]:
    clip_to_ids: dict[tuple[str, float], list[str]] = defaultdict(list)
    for rec_id, gt in gt_records.items():
        clip_to_ids[_clip_key(gt)].append(rec_id)

    css_per_clip: list[float] = []
    css_star_per_clip: list[float] = []

    for rec_ids in clip_to_ids.values():
        if len(rec_ids) < 2:
            continue

        gt_by_q: dict[str, BoundarySet] = {}
        pred_by_q: dict[str, BoundarySet] = {}
        for rec_id in rec_ids:
            gt = gt_records[rec_id]
            extent = annotated_extent(gt.segments)
            gt_by_q[gt.query] = make_boundary_set(gt.boundaries(), extent)
            pred = pred_records.get(rec_id)
            if pred is not None:
                pred_by_q[gt.query] = make_boundary_set(
                    pred.boundaries(gt.fps), extent
                )

        gt_qs = sorted(gt_by_q)
        if len(gt_qs) >= 2:
            dists = [
                symmetric_ospa_cost(gt_by_q[q], gt_by_q[qp], delta)
                for q, qp in combinations(gt_qs, 2)
            ]
            css_star_per_clip.append(sum(dists) / len(dists))

        pred_qs = sorted(pred_by_q)
        if len(pred_qs) >= 2:
            dists = [
                symmetric_ospa_cost(pred_by_q[q], pred_by_q[qp], delta)
                for q, qp in combinations(pred_qs, 2)
            ]
            css_per_clip.append(sum(dists) / len(dists))

    css = (sum(css_per_clip) / len(css_per_clip)) if css_per_clip else None
    css_star = (
        (sum(css_star_per_clip) / len(css_star_per_clip))
        if css_star_per_clip
        else None
    )
    return css, css_star, len(css_per_clip), len(css_star_per_clip)


def compute_css(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
    delta: float = 5.0,
) -> dict[str, float] | None:
    """Criterion Sensitivity Score (CSS) via the symmetric OSPA distance."""
    css, css_star, n_css, n_star = _compute_css_core(gt_records, pred_records, delta)
    if css is None and css_star is None:
        return None
    out: dict[str, float] = {}
    if css is not None:
        out["css"] = css
        out["n_clips_css"] = float(n_css)
    if css_star is not None:
        out["css_star"] = css_star
        out["n_clips_css_star"] = float(n_star)
    return out


def compute_csr(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
    delta: float = 5.0,
) -> dict[str, float] | None:
    """Legacy alias for :func:`compute_css` returning ``csr`` / ``csr_star`` keys."""
    css, css_star, n_css, n_star = _compute_css_core(gt_records, pred_records, delta)
    if css is None and css_star is None:
        return None
    out: dict[str, float] = {}
    if css is not None:
        out["csr"] = css
        out["n_clips_csr"] = float(n_css)
    if css_star is not None:
        out["csr_star"] = css_star
        out["n_clips_csr_star"] = float(n_star)
    return out


def _ncas_boundary_groups(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
) -> tuple[
    dict[tuple, dict[str, BoundarySet]],
    dict[tuple, dict[str, BoundarySet]],
    int,
]:
    """Group boundary sets by (clip, criterion) for NCAS using ``_clip_key``."""
    gt_groups: dict[tuple, dict[str, BoundarySet]] = defaultdict(dict)
    pred_groups: dict[tuple, dict[str, BoundarySet]] = defaultdict(dict)
    n_missing = 0

    for rec_id, gt in gt_records.items():
        pred = pred_records.get(rec_id)
        if pred is None:
            n_missing += 1
            continue
        clip_id = _clip_key(gt)
        extent = annotated_extent(gt.segments)
        gt_groups[clip_id][gt.query] = make_boundary_set(gt.boundaries(), extent)
        pred_groups[clip_id][gt.query] = make_boundary_set(
            pred.boundaries(gt.fps), extent
        )

    return dict(gt_groups), dict(pred_groups), n_missing


def compute_ncas(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
    delta: float = 5.0,
) -> dict[str, float] | None:
    """Normalized Criterion Alignment Score (NCAS) for Ego-CES."""
    gt_groups, pred_groups, _ = _ncas_boundary_groups(gt_records, pred_records)

    ncas_all: list[float] = []
    ncas_eq: list[float] = []

    for clip_id, gt_crits in gt_groups.items():
        pred_crits = pred_groups.get(clip_id, {})
        crits = sorted(q for q in gt_crits if q in pred_crits)
        if len(crits) < 2:
            continue

        num = den = 0.0
        num_eq = den_eq = 0.0

        for q, qp in combinations(crits, 2):
            d_star = symmetric_ospa_cost(gt_crits[q], gt_crits[qp], delta)
            margin = 0.5 * (
                (
                    symmetric_ospa_cost(pred_crits[q], gt_crits[qp], delta)
                    - symmetric_ospa_cost(pred_crits[q], gt_crits[q], delta)
                )
                + (
                    symmetric_ospa_cost(pred_crits[qp], gt_crits[q], delta)
                    - symmetric_ospa_cost(pred_crits[qp], gt_crits[qp], delta)
                )
            )
            eq = len(gt_crits[q]) == len(gt_crits[qp])
            num += margin
            den += d_star
            if eq:
                num_eq += margin
                den_eq += d_star

        if den > 0:
            ncas_all.append(num / den)
        if den_eq > 0:
            ncas_eq.append(num_eq / den_eq)

    if not ncas_all:
        return None

    out: dict[str, float] = {
        "ncas": float(np.mean(ncas_all)),
        "n_clips_valid": len(ncas_all),
        "n_clips_ncas_gt1": float(sum(abs(v) > 1.0 for v in ncas_all)),
    }
    if ncas_eq:
        out["ncas_equal_count"] = float(np.mean(ncas_eq))
        out["n_clips_valid_eqcount"] = len(ncas_eq)
    return out
