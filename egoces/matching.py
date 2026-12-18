"""Boundary matching primitives for Ego-CES evaluation.

Implements maximum-cardinality one-to-one containment matching (Hungarian via
``scipy.optimize.linear_sum_assignment``, matching the camera-ready ``aaai_paper``
protocol) as well as optional greedy matching, episode-local asymmetric tolerances
``max(3.0, 0.05 * d)`` (``ref="side"``), fixed tolerances, and IoU matching.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from egoces.schema import (
    Boundaries,
    Segment,
    boundaries_with_local_duration,
)

DEFAULT_TOLERANCE_SECONDS: list[float] = [5]
FIXED_TOLERANCE_SECONDS: list[float] = [1.0, 2.0, 3.0, 5.0, 10.0]
DEFAULT_TOLERANCE_FRACTIONS: list[float] = []
DEFAULT_TOLERANCE_FRACTIONS_EP: list[float] = [0.05]
DEFAULT_EPISODE_REF: str = "side"
DEFAULT_EPISODE_THR_FLOOR: float | None = 3.0

MatcherType = Literal["hungarian", "greedy"]
BoundaryItem = tuple[str, float | tuple[float, float]]


def tolerance_to_frames(tol_sec: float, fps: float) -> int:
    """Convert tolerance seconds to frames (minimum 1)."""
    return max(1, round(tol_sec * fps))


def _gt_sort_key(item: BoundaryItem) -> float:
    kind, val = item
    return float(val) if kind == "point" else float(val[0])  # type: ignore[index]


def item_extent(
    kind: str, val: float | tuple[float, float]
) -> tuple[float, float]:
    """Return ``(lo, hi)``; points become zero-width intervals."""
    if kind == "point":
        t = float(val)  # type: ignore[arg-type]
        return t, t
    return float(val[0]), float(val[1])  # type: ignore[index]


def item_distance(
    gt_kind: str,
    gt_val: float | tuple[float, float],
    pred_kind: str,
    pred_val: float | tuple[float, float],
) -> float:
    """Symmetric temporal gap; zero when the two boundary intervals overlap."""
    gt_lo, gt_hi = item_extent(gt_kind, gt_val)
    pred_lo, pred_hi = item_extent(pred_kind, pred_val)
    return max(0.0, gt_lo - pred_hi, pred_lo - gt_hi)


def pred_matches_gt(
    gt_kind: str,
    gt_val: float | tuple[float, float],
    pred_kind: str,
    pred_val: float | tuple[float, float],
    tol_sec: float,
) -> bool:
    """Return whether a prediction is contained in tolerance-expanded GT."""
    return pred_matches_gt_asym(
        gt_kind, gt_val, pred_kind, pred_val, tol_sec, tol_sec
    )


def pred_matches_gt_asym(
    gt_kind: str,
    gt_val: float | tuple[float, float],
    pred_kind: str,
    pred_val: float | tuple[float, float],
    tol_left: float,
    tol_right: float,
) -> bool:
    """Return whether a prediction falls in the expanded GT interval.

    The GT interval is expanded by ``tol_left`` and ``tol_right``; a match
    requires ``[pred_lo, pred_hi]`` to lie inside ``[gt_lo - tol_left, gt_hi + tol_right]``.
    """
    gt_lo, gt_hi = item_extent(gt_kind, gt_val)
    pred_lo, pred_hi = item_extent(pred_kind, pred_val)
    return (gt_lo - tol_left <= pred_lo) and (pred_hi <= gt_hi + tol_right)


def _chunk_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0.0 else 0.0


def pred_matches_gt_iou(
    gt_kind: str,
    gt_val: float | tuple[float, float],
    pred_kind: str,
    pred_val: float | tuple[float, float],
    iou_threshold: float,
) -> bool:
    """Whether one prediction item matches one GT item under an IoU threshold."""
    if gt_kind == "chunk" and pred_kind == "chunk":
        return _chunk_iou(gt_val, pred_val) >= iou_threshold  # type: ignore[arg-type]
    if gt_kind == "point" and pred_kind == "point":
        return abs(float(gt_val) - float(pred_val)) < 1e-9  # type: ignore[arg-type]
    return False


def episode_local_tolerances(
    segments: list[Segment],
    fps: float,
    frac: float = 0.05,
    floor: float | None = DEFAULT_EPISODE_THR_FLOOR,
    ref: str = DEFAULT_EPISODE_REF,
) -> tuple[Boundaries, dict[tuple[str, object], tuple[float, float]]]:
    """Compute GT boundaries and per-boundary ``(tol_left, tol_right)`` windows."""
    gt_b, local_dur = boundaries_with_local_duration(segments, fps, ref=ref)

    def _tol(d: float) -> float:
        return max(frac * d, floor) if floor is not None else frac * d

    tol_by_item: dict[tuple[str, object], tuple[float, float]] = {
        k: (_tol(left), _tol(right)) for k, (left, right) in local_dur.items()
    }
    return gt_b, tol_by_item


def _maximum_cardinality_count(
    valid: np.ndarray,
    tie_cost: np.ndarray | None = None,
) -> int:
    """Maximum number of valid one-to-one matches, with optional tie-breaking.

    ``linear_sum_assignment`` is run on a matrix where every invalid edge has a
    penalty larger than the total cost of all valid edges. It therefore first
    maximizes match cardinality and then minimizes ``tie_cost`` among solutions
    with the same cardinality.
    """
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2:
        raise ValueError(f"`valid` must be a matrix, got shape {valid.shape}.")
    n_rows, n_cols = valid.shape
    if n_rows == 0 or n_cols == 0:
        return 0

    if tie_cost is None:
        normalized_tie = np.zeros(valid.shape, dtype=float)
    else:
        tie = np.asarray(tie_cost, dtype=float)
        if tie.shape != valid.shape:
            raise ValueError("`tie_cost` must have the same shape as `valid`.")
        tie = np.nan_to_num(tie, nan=np.inf, posinf=np.inf, neginf=0.0)
        normalized_tie = np.where(np.isfinite(tie), tie / (1.0 + tie), 1.0)

    invalid_penalty = float(min(n_rows, n_cols) + 1)
    cost = np.where(valid, normalized_tie, invalid_penalty)
    rows, cols = linear_sum_assignment(cost)
    return int(np.count_nonzero(valid[rows, cols]))


def _boundary_pair_matrices(
    gt_items: list[BoundaryItem],
    pred_items: list[BoundaryItem],
    tolerances: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build containment-validity and temporal tie-cost matrices."""
    valid = np.zeros((len(gt_items), len(pred_items)), dtype=bool)
    tie = np.zeros((len(gt_items), len(pred_items)), dtype=float)
    for gi, (gt_kind, gt_val) in enumerate(gt_items):
        tol_left, tol_right = tolerances[gi]
        for pi, (pred_kind, pred_val) in enumerate(pred_items):
            valid[gi, pi] = pred_matches_gt_asym(
                gt_kind, gt_val, pred_kind, pred_val, tol_left, tol_right
            )
            tie[gi, pi] = item_distance(gt_kind, gt_val, pred_kind, pred_val)
    return valid, tie


def match_boundaries_hungarian(
    gt: Boundaries,
    pred: Boundaries,
    tol_sec: float | None = None,
    tol_by_item: dict[tuple[str, object], float | tuple[float, float]] | None = None,
) -> tuple[float, float, float]:
    """Maximum-cardinality one-to-one containment matching via Hungarian."""
    gt_items = sorted(gt.all_items(), key=_gt_sort_key)
    pred_items = pred.all_items()
    if not gt_items and not pred_items:
        return 0.0, 0.0, 0.0

    tolerances: list[tuple[float, float]] = []
    for gt_kind, gt_val in gt_items:
        if tol_by_item is not None:
            tol = tol_by_item.get((gt_kind, gt_val), 0.0)
            tolerances.append(tol if isinstance(tol, tuple) else (tol, tol))
        else:
            t = 0.0 if tol_sec is None else float(tol_sec)
            tolerances.append((t, t))

    valid, tie = _boundary_pair_matrices(gt_items, pred_items, tolerances)
    tp = float(_maximum_cardinality_count(valid, tie))
    fp = float(len(pred_items)) - tp
    fn = float(len(gt_items)) - tp
    return tp, fp, fn


def match_boundaries(
    gt: Boundaries,
    pred: Boundaries,
    tol_sec: float,
    *,
    method: MatcherType = "hungarian",
) -> tuple[float, float, float]:
    """1-to-1 containment match between GT and pred boundary items (seconds).

    ``method="hungarian"`` (default) matches ``aaai_paper/evaluation/metrics.py``
    exactly via maximum-cardinality bipartite matching.
    """
    if method == "hungarian":
        return match_boundaries_hungarian(gt, pred, tol_sec=tol_sec)
    if method != "greedy":
        raise ValueError(f"Unknown matcher {method!r}; expected 'hungarian' or 'greedy'")

    gt_items = gt.all_items()
    pred_items = pred.all_items()
    if not gt_items and not pred_items:
        return 0.0, 0.0, 0.0

    matched_pred: set[int] = set()
    tp = 0.0
    for gt_kind, gt_val in sorted(gt_items, key=_gt_sort_key):
        for pi, (pred_kind, pred_val) in enumerate(pred_items):
            if pi in matched_pred:
                continue
            if pred_matches_gt(gt_kind, gt_val, pred_kind, pred_val, tol_sec):
                matched_pred.add(pi)
                tp += 1.0
                break
    fp = float(len(pred_items) - len(matched_pred))
    fn = float(len(gt_items)) - tp
    return tp, fp, fn


def match_boundaries_local(
    gt: Boundaries,
    pred: Boundaries,
    tol_by_item: dict[tuple[str, object], float | tuple[float, float]],
    *,
    method: MatcherType = "hungarian",
) -> tuple[float, float, float]:
    """1-to-1 containment match with per-GT left/right tolerances.

    ``method="hungarian"`` (default) uses maximum-cardinality matching
    (100% parity with ``aaai_paper/evaluation/metrics.py``).
    """
    if method == "hungarian":
        return match_boundaries_hungarian(gt, pred, tol_by_item=tol_by_item)
    if method != "greedy":
        raise ValueError(f"Unknown matcher {method!r}; expected 'hungarian' or 'greedy'")

    gt_items = gt.all_items()
    pred_items = pred.all_items()
    if not gt_items and not pred_items:
        return 0.0, 0.0, 0.0

    matched_pred: set[int] = set()
    tp = 0.0
    for gt_kind, gt_val in sorted(gt_items, key=_gt_sort_key):
        tol = tol_by_item.get((gt_kind, gt_val), 0.0)
        tol_left, tol_right = tol if isinstance(tol, tuple) else (tol, tol)
        best_pi = None
        best_dist = float("inf")
        for pi, (pred_kind, pred_val) in enumerate(pred_items):
            if pi in matched_pred:
                continue
            if not pred_matches_gt_asym(
                gt_kind, gt_val, pred_kind, pred_val, tol_left, tol_right
            ):
                continue
            dist = item_distance(gt_kind, gt_val, pred_kind, pred_val)
            if dist < best_dist:
                best_pi = pi
                best_dist = dist
        if best_pi is not None:
            matched_pred.add(best_pi)
            tp += 1.0

    fp = float(len(pred_items) - len(matched_pred))
    fn = float(len(gt_items)) - tp
    return tp, fp, fn


def match_boundaries_iou(
    gt: Boundaries,
    pred: Boundaries,
    iou_threshold: float,
    *,
    method: MatcherType = "hungarian",
) -> tuple[float, float, float]:
    """1-to-1 matching under the IoU criterion."""
    gt_items = sorted(gt.all_items(), key=_gt_sort_key)
    pred_items = pred.all_items()
    if not gt_items and not pred_items:
        return 0.0, 0.0, 0.0

    if method == "hungarian":
        valid = np.zeros((len(gt_items), len(pred_items)), dtype=bool)
        tie = np.ones((len(gt_items), len(pred_items)), dtype=float)
        for gi, (gt_kind, gt_val) in enumerate(gt_items):
            for pi, (pred_kind, pred_val) in enumerate(pred_items):
                valid[gi, pi] = pred_matches_gt_iou(
                    gt_kind, gt_val, pred_kind, pred_val, iou_threshold
                )
                if gt_kind == "chunk" and pred_kind == "chunk":
                    tie[gi, pi] = 1.0 - _chunk_iou(
                        gt_val, pred_val  # type: ignore[arg-type]
                    )
                elif gt_kind == "point" and pred_kind == "point":
                    tie[gi, pi] = abs(float(gt_val) - float(pred_val))  # type: ignore[arg-type]
        tp = float(_maximum_cardinality_count(valid, tie))
        fp = float(len(pred_items)) - tp
        fn = float(len(gt_items)) - tp
        return tp, fp, fn
    if method != "greedy":
        raise ValueError(f"Unknown matcher {method!r}; expected 'hungarian' or 'greedy'")

    matched_pred: set[int] = set()
    tp = 0.0
    for gt_kind, gt_val in gt_items:
        for pi, (pred_kind, pred_val) in enumerate(pred_items):
            if pi in matched_pred:
                continue
            if pred_matches_gt_iou(gt_kind, gt_val, pred_kind, pred_val, iou_threshold):
                matched_pred.add(pi)
                tp += 1.0
                break

    fp = float(len(pred_items) - len(matched_pred))
    fn = float(len(gt_items)) - tp
    return tp, fp, fn
