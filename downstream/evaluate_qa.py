"""Score SuperMemory-VQA answers with strict/partial accuracy, McNemar, and event-clustered CI.

Strict/partial scoring and the McNemar test match the original scorer:
  - Strict scoring: ``correct=1.0, vague=0.0, incorrect=0.0``
  - Partial scoring: ``correct=1.0, vague=0.5, incorrect=0.0``
  - Exact two-sided McNemar test vs. uniform baseline on paired strict outcomes
  - Event-clustered bootstrap 95% CI (resampling evidence-event clusters). This is a
    Monte-Carlo estimate; with the default ``--n-boot 10000 --seed 0`` it gives
    [+6.7, +26.8] pp for M_obj vs. M_uni, close to but not identical with the
    paper's [+7.0, +26.2] pp, whose generator was not preserved.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest

PARTIAL_VALUE = {"correct": 1.0, "vague": 0.5, "incorrect": 0.0}
STRICT_VALUE = {"correct": 1.0, "vague": 0.0, "incorrect": 0.0}
DEFAULT_SUBSET_PATH = Path(__file__).resolve().parent / "supermemory_subset.jsonl"


def event_key(question: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical key for the evidence event of a SuperMemory-VQA question."""
    spans = tuple(
        (float(s["start"]), float(s["end"]))
        for s in question.get("evidence_spans", [])
    )
    vid = str(question.get("video_id", ""))
    return (vid, spans) if vid else spans


def compute_chance_baselines(
    questions_by_id: dict[str, dict[str, Any]],
) -> tuple[float, float]:
    """Return expected ``(partial_chance, strict_chance)`` under uniform random choice."""
    if not questions_by_id:
        raise ValueError("questions_by_id must be non-empty")
    missing = [qid for qid, q in questions_by_id.items() if "choice_types" not in q]
    if missing:
        raise ValueError(
            f"{len(missing)} questions lack `choice_types` required for partial/chance scoring"
        )
    partial_chance = sum(
        sum(PARTIAL_VALUE.get(t, 0.0) for t in q["choice_types"]) / len(q["choice_types"])
        for q in questions_by_id.values()
    ) / len(questions_by_id)
    strict_chance = sum(
        sum(STRICT_VALUE.get(t, 0.0) for t in q["choice_types"]) / len(q["choice_types"])
        for q in questions_by_id.values()
    ) / len(questions_by_id)
    return float(partial_chance), float(strict_chance)


def score_answer_records(
    questions_by_id: dict[str, dict[str, Any]],
    answer_records: Sequence[dict[str, Any]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute per-arm, per-question ``partial`` and ``strict`` scores."""
    partial: dict[str, dict[str, float]] = defaultdict(dict)
    strict: dict[str, dict[str, float]] = defaultdict(dict)

    for rec in answer_records:
        if rec.get("error") is not None:
            continue
        qid = str(rec["question_id"])
        if qid not in questions_by_id:
            continue
        arm = str(rec["arm"])
        pred = rec.get("predicted_idx")
        q = questions_by_id[qid]
        types = q.get("choice_types")

        if types is not None:
            if pred is not None and 0 <= int(pred) < len(types):
                lbl = types[int(pred)]
                s_val = STRICT_VALUE.get(lbl, 0.0)
                p_val = PARTIAL_VALUE.get(lbl, 0.0)
            else:
                s_val = 0.0
                p_val = 0.0
        else:
            correct_idx = q.get("correct_idx")
            s_val = 1.0 if (pred is not None and pred == correct_idx) else 0.0
            p_val = s_val

        strict[arm][qid] = float(s_val)
        partial[arm][qid] = float(p_val)

    return {
        arm: {"partial": dict(partial[arm]), "strict": dict(strict[arm])}
        for arm in partial
    }


def exact_mcnemar_test(
    method_scores: dict[str, float],
    baseline_scores: dict[str, float],
) -> dict[str, float | int]:
    """Exact two-sided McNemar test on paired binary strict-correctness outcomes.

    Focuses on discordant pairs:
      - ``n10``: method correct (1), baseline incorrect (0)
      - ``n01``: method incorrect (0), baseline correct (1)
    Returns ``p_value``, ``n_paired``, ``n10``, ``n01``, ``n_both_correct``, ``n_both_wrong``.
    """
    shared = sorted(set(method_scores) & set(baseline_scores))
    n10 = n01 = n11 = n00 = 0
    for qid in shared:
        a = method_scores[qid] >= 0.5
        b = baseline_scores[qid] >= 0.5
        if a and not b:
            n10 += 1
        elif b and not a:
            n01 += 1
        elif a and b:
            n11 += 1
        else:
            n00 += 1

    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)

    return {
        "p_value": p_val,
        "n_paired": len(shared),
        "n10": n10,
        "n01": n01,
        "n_both_correct": n11,
        "n_both_wrong": n00,
    }


def event_clustered_bootstrap_ci(
    scores_by_qid: dict[str, float],
    questions_by_id: dict[str, dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Event-clustered bootstrap percentile CI over question-level scores.

    Questions sharing an evidence event (``event_key``) are resampled together
    with replacement, preserving within-event outcome correlation. Returns
    ``(point_estimate, ci_low, ci_high)``.
    """
    if not scores_by_qid:
        return 0.0, 0.0, 0.0

    clusters: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for qid, val in scores_by_qid.items():
        clusters[event_key(questions_by_id[qid])].append(float(val))

    cluster_sums = np.array([sum(vs) for vs in clusters.values()], dtype=np.float64)
    cluster_counts = np.array([len(vs) for vs in clusters.values()], dtype=np.float64)
    point = float(cluster_sums.sum() / cluster_counts.sum())

    n_clusters = len(cluster_sums)
    if n_boot <= 0 or n_clusters <= 1:
        return point, point, point

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = cluster_sums[idx].sum(axis=1) / cluster_counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return point, float(lo), float(hi)


def paired_event_clustered_bootstrap_ci(
    method_scores: dict[str, float],
    baseline_scores: dict[str, float],
    questions_by_id: dict[str, dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Event-clustered bootstrap 95% CI for paired difference ``method - baseline``."""
    shared = sorted(set(method_scores) & set(baseline_scores))
    diffs = {qid: float(method_scores[qid]) - float(baseline_scores[qid]) for qid in shared}
    return event_clustered_bootstrap_ci(
        diffs, questions_by_id, n_boot=n_boot, seed=seed, alpha=alpha
    )


def evaluate_answers(
    questions_by_id: dict[str, dict[str, Any]],
    answer_records: Sequence[dict[str, Any]],
    baseline_arm: str | None = "uniform",
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate all arms present in ``answer_records`` against ``questions_by_id``."""
    partial_chance, strict_chance = compute_chance_baselines(questions_by_id)
    by_arm = score_answer_records(questions_by_id, answer_records)

    arms_sorted = sorted(
        by_arm,
        key=lambda a: -sum(by_arm[a]["partial"].values()) / max(len(by_arm[a]["partial"]), 1),
    )
    n_events = len({event_key(q) for q in questions_by_id.values()})

    base_strict = (
        by_arm[baseline_arm]["strict"]
        if baseline_arm is not None and baseline_arm in by_arm
        else None
    )

    arm_rows: dict[str, Any] = {}
    for arm in arms_sorted:
        p_scores = by_arm[arm]["partial"]
        s_scores = by_arm[arm]["strict"]
        pa = sum(p_scores.values()) / len(p_scores)
        st = sum(s_scores.values()) / len(s_scores)
        _, p_lo, p_hi = event_clustered_bootstrap_ci(
            p_scores, questions_by_id, n_boot=n_boot, seed=seed
        )
        _, s_lo, s_hi = event_clustered_bootstrap_ci(
            s_scores, questions_by_id, n_boot=n_boot, seed=seed
        )
        row: dict[str, Any] = {
            "n": len(p_scores),
            "partial": round(pa, 4),
            "strict": round(st, 4),
            "partial_vs_chance": round(pa - partial_chance, 4),
            "strict_vs_chance": round(st - strict_chance, 4),
            "partial_ci95": [round(p_lo, 4), round(p_hi, 4)],
            "strict_ci95": [round(s_lo, 4), round(s_hi, 4)],
        }
        if base_strict is not None and arm != baseline_arm:
            mc = exact_mcnemar_test(s_scores, base_strict)
            diff, d_lo, d_hi = paired_event_clustered_bootstrap_ci(
                s_scores, base_strict, questions_by_id, n_boot=n_boot, seed=seed
            )
            row["strict_diff_vs_baseline"] = round(diff, 4)
            row["strict_diff_ci95_vs_baseline"] = [round(d_lo, 4), round(d_hi, 4)]
            row["mcnemar_p_vs_baseline"] = float(mc["p_value"])
            row["mcnemar_n10"] = int(mc["n10"])
            row["mcnemar_n01"] = int(mc["n01"])
        arm_rows[arm] = row

    return {
        "chance_partial": round(partial_chance, 4),
        "chance_strict": round(strict_chance, 4),
        "n_questions": len(questions_by_id),
        "n_events": n_events,
        "baseline_arm": baseline_arm if base_strict is not None else None,
        "arms": arm_rows,
    }


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--questions",
        default=str(DEFAULT_SUBSET_PATH),
        help="SuperMemory-VQA subset JSONL (defaults to bundled downstream/supermemory_subset.jsonl).",
    )
    ap.add_argument(
        "--answers",
        nargs="+",
        required=True,
        help="One or more answer JSONL files (combined across arms).",
    )
    ap.add_argument(
        "--baseline",
        default="uniform",
        help="Baseline arm name for paired McNemar & clustered diff CI (default: uniform).",
    )
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latex", action="store_true", help="Print LaTeX table rows.")
    ap.add_argument("--out", default=None, help="Optional JSON summary output path.")
    args = ap.parse_args(argv)

    qs = {str(q["question_id"]): q for q in _load_jsonl(args.questions)}
    ans: list[dict[str, Any]] = []
    for p in args.answers:
        ans.extend(_load_jsonl(p))

    summary = evaluate_answers(
        qs, ans, baseline_arm=args.baseline, n_boot=args.n_boot, seed=args.seed
    )

    print(
        f"\nchance (partial) = {summary['chance_partial']:.3f}  |  "
        f"chance (strict) = {summary['chance_strict']:.3f}"
    )
    print(f"{summary['n_questions']} questions -> {summary['n_events']} evidence events\n")
    print(
        f"{'arm':<18}{'PARTIAL':>9}{'vs ch.':>9}{'STRICT':>9}{'vs ch.':>9}"
        f"{'McNemar p':>12}{'Strict diff CI95':>20}"
    )
    print("-" * 86)
    for arm, r in summary["arms"].items():
        p_str = (
            f"{r['mcnemar_p_vs_baseline']:>12.4g}"
            if "mcnemar_p_vs_baseline" in r
            else f"{'-':>12}"
        )
        ci_str = (
            f"[{r['strict_diff_ci95_vs_baseline'][0]:+.3f}, "
            f"{r['strict_diff_ci95_vs_baseline'][1]:+.3f}]"
            if "strict_diff_ci95_vs_baseline" in r
            else "-"
        )
        print(
            f"{arm:<18}{r['partial']:>9.3f}{r['partial_vs_chance']:>+9.3f}"
            f"{r['strict']:>9.3f}{r['strict_vs_chance']:>+9.3f}"
            f"{p_str}{ci_str:>20}"
        )

    if args.latex:
        print("\nLaTeX rows:")
        for arm, r in summary["arms"].items():
            d_str = (
                "---"
                if "strict_diff_vs_baseline" not in r
                else f"${100.0 * r['strict_diff_vs_baseline']:+.1f}$"
            )
            p_tex = (
                "---"
                if "mcnemar_p_vs_baseline" not in r
                else f"${r['mcnemar_p_vs_baseline']:.2g}$"
            )
            print(
                f"{arm} & {100.0 * r['partial']:.1f} & {100.0 * r['strict']:.1f} & "
                f"{d_str} & {p_tex} \\\\"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[score] wrote {out_path}")


if __name__ == "__main__":
    main()
