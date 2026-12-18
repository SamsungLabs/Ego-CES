"""CLI entry point (``egoces-eval``) for Ego-CES evaluation.

Examples:
    egoces-eval --gt gt.jsonl --pred pred.jsonl
    egoces-eval --gt gt.jsonl --pred pred.jsonl --tolerances 1 2 3 5 10 --bootstrap 1000
    egoces-eval --gt gt.jsonl --pred pred.jsonl --ccsa --ccsa-cache ccsa_cache.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Sequence

from egoces.matching import (
    DEFAULT_EPISODE_REF,
    DEFAULT_EPISODE_THR_FLOOR,
    DEFAULT_TOLERANCE_FRACTIONS,
    DEFAULT_TOLERANCE_FRACTIONS_EP,
    DEFAULT_TOLERANCE_SECONDS,
)
from egoces.metrics.boundary import evaluate
from egoces.schema import DEFAULT_COMPLETION_EPS, EPISODE_REF_CHOICES

_ROWS = [
    (
        "Count",
        [
            ("mean_abs_count_error", "|K_hat - K*|", "{:.2f}"),
            ("over_seg_rate", "Over-seg", "{:.2f}"),
        ],
    ),
    (
        "Sensitivity",
        [
            ("css", "CSS", "{:.3f}"),
            ("css_star", "CSS* (GT)", "{:.3f}"),
        ],
    ),
    (
        "Alignment",
        [
            ("ncas", "NCAS", "{:.3f}"),
        ],
    ),
    (
        "Label",
        [
            ("ccsa", "CCSA", "{:.3f}"),
        ],
    ),
]

_LATEX_TAIL = [
    ("mean_abs_count_error", "{:.2f}"),
    ("over_seg_rate", "{:.2f}"),
    ("css", "{:.3f}"),
    ("ncas", "{:.3f}"),
    ("ccsa", "{:.3f}"),
]

_NUM = re.compile(r"[\d.]+")


def _tolerance_tokens(results: dict) -> tuple[list[str], list[str]]:
    ep: list[str] = []
    other: list[str] = []
    for key in results:
        if not key.startswith("macro_f1@"):
            continue
        tok = key[len("macro_f1@") :]
        (ep if tok.endswith("ep") else other).append(tok)

    def _num(tok: str) -> float:
        m = _NUM.search(tok)
        return float(m.group()) if m else 0.0

    def _rank(tok: str) -> tuple[int, float]:
        kind = 0 if tok.endswith("s") else 1 if tok.endswith("%") else 2
        return kind, _num(tok)

    return sorted(ep, key=_num), sorted(other, key=_rank)


def _tolerance_label(tok: str) -> str:
    if tok.endswith("ep"):
        return f"delta = {tok[:-2]} ep."
    if tok.endswith("%"):
        return f"delta = {tok} dur."
    if tok.startswith("iou"):
        return f"IoU >= {tok[3:]}"
    return f"delta = {tok[:-1]} s"


def _tolerance_cols(tok: str) -> list[tuple[str, str, str]]:
    return [
        (f"macro_precision@{tok}", "P", "{:.3f}"),
        (f"macro_recall@{tok}", "R", "{:.3f}"),
        (f"macro_f1@{tok}", "F1", "{:.3f}"),
    ]


def _compute_ccsa(args: argparse.Namespace, results: dict) -> None:
    from egoces.metrics.ccsa import Judge, compute_ccsa, extract_pairs, warm_cache
    from egoces.schema import load_gt_jsonl, load_pred_jsonl

    gt = load_gt_jsonl(args.gt)
    preds = load_pred_jsonl(
        args.pred,
        gt_records=None if args.raw_predictions else gt,
        completion_eps=args.completion_eps,
    )
    judge = Judge(
        model=args.ccsa_model,
        prompt_version=args.ccsa_prompt,
        cache_path=args.ccsa_cache,
    )
    pairs = list(extract_pairs(gt, preds).values())
    print(
        f"[ccsa] {len(pairs)} unique judge pair(s); model={args.ccsa_model} "
        f"prompt={args.ccsa_prompt}; cached results are reused free."
    )
    failed = warm_cache(pairs, judge, workers=args.ccsa_workers)
    if failed:
        print(
            f"[ccsa][warn] {len(failed)} pair(s) still failing after retry; "
            f"first: {failed[0][1]}",
            file=sys.stderr,
        )
    results.update(compute_ccsa(gt, preds, judge))


def _print_report(args: argparse.Namespace, results: dict) -> None:
    label = args.name or str(args.pred)
    print(f"\n{'=' * 66}\n{label}\n{'=' * 66}")
    n = results.get("n_records")
    if n is not None:
        print(f"records scored : {int(n)}")
    print(f"matcher        : {args.matcher}")
    print(
        "completion     : "
        + (
            "off (--raw-predictions)"
            if args.raw_predictions
            else f"on, eps={args.completion_eps:g}s"
        )
    )
    print(f"OSPA distance  : episode-local operator, cutoff {args.css_delta:g}s")
    if args.bootstrap > 0:
        print(f"bootstrap      : {args.bootstrap} video-level resamples (95% CI)")

    ep_toks, other_toks = _tolerance_tokens(results)
    cis: dict = results.get("bootstrap_ci") or {}

    def _fmt_val(k: str, fmt: str) -> str:
        val_str = fmt.format(results[k])
        if k in cis:
            ci = cis[k]
            val_str += f" [{fmt.format(ci['ci_low'])}, {fmt.format(ci['ci_high'])}]"
        return val_str

    def _emit(section: str, cols: list[tuple[str, str, str]], mark: str = " ") -> None:
        vals = [
            (lab, _fmt_val(k, fmt))
            for k, lab, fmt in cols
            if results.get(k) is not None
        ]
        if vals:
            print(
                f"{mark} {section:<17}"
                + "   ".join(f"{lab} {v}" for lab, v in vals)
            )

    print("\nSummary (P/R/F1 macro-averaged over records)")
    print("-" * 66)
    if ep_toks:
        floor = args.episode_thr_floor
        floor_txt = "off" if floor is None or floor < 0 else f"{floor:g}s"
        print(
            "  HEADLINE — episode-local tolerance "
            f"(ref={args.episode_ref}, floor={floor_txt})"
        )
        for tok in ep_toks:
            _emit(_tolerance_label(tok), _tolerance_cols(tok), mark="*")
        if other_toks:
            print("\n  Secondary")
    for tok in other_toks:
        _emit(_tolerance_label(tok), _tolerance_cols(tok))
    for section, cols in _ROWS:
        _emit(section, cols)
    if results.get("ccsa") is None:
        print(f"  {'Label':<17}CCSA not computed (pass --ccsa)")


def _print_latex(args: argparse.Namespace, results: dict) -> None:
    name = (args.name or str(args.pred)).replace("_", r"\_")
    ep_toks, other_toks = _tolerance_tokens(results)
    keys: list[tuple[str, str]] = []
    for tok in ep_toks:
        keys += [(k, fmt) for k, _, fmt in _tolerance_cols(tok)]
    keys += _LATEX_TAIL
    cells = [
        fmt.format(results[k]) if results.get(k) is not None else "---"
        for k, fmt in keys
    ]
    order = " | ".join(_tolerance_label(t) for t in ep_toks + other_toks)
    print("\nLaTeX row:")
    print(f"  P/R/F1 blocks in order: {order}")
    print(f"  {name} & " + " & ".join(cells) + r" \\")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="egoces-eval",
        description=(
            "Evaluate Ego-CES boundary and state-label predictions against "
            "ground truth."
        ),
    )
    parser.add_argument("--gt", required=True, help="Path to GT JSONL file")
    parser.add_argument("--pred", required=True, help="Path to prediction JSONL file")
    parser.add_argument("--name", default=None, help="Method name for report")
    parser.add_argument(
        "--matcher",
        choices=("hungarian", "greedy"),
        default="hungarian",
        help="Boundary matcher (default: hungarian)",
    )
    parser.add_argument(
        "--latex", action="store_true", help="Also print a LaTeX table row"
    )
    parser.add_argument(
        "--json-out",
        "--output",
        dest="json_out",
        default=None,
        help="Optional path to write all results as JSON",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also print every raw scalar metric key",
    )
    parser.add_argument(
        "--report-tolerance-mean",
        action="store_true",
        help="Include macro means across tolerances",
    )

    g_comp = parser.add_argument_group("partition completion")
    g_comp.add_argument(
        "--raw-predictions",
        action="store_true",
        help="Score predictions as emitted without head/tail completion",
    )
    g_comp.add_argument(
        "--completion-eps",
        type=float,
        default=DEFAULT_COMPLETION_EPS,
        help=f"Head/tail gap threshold in seconds (default: {DEFAULT_COMPLETION_EPS:g})",
    )

    g_tol = parser.add_argument_group("tolerances (defaults reproduce paper)")
    g_tol.add_argument(
        "--tolerances",
        "--tolerance-seconds",
        dest="tolerances",
        type=float,
        nargs="+",
        default=None,
        metavar="SEC",
        help=f"Fixed tolerances in seconds (default: {DEFAULT_TOLERANCE_SECONDS})",
    )
    g_tol.add_argument(
        "--tolerance-fractions",
        type=float,
        nargs="+",
        default=None,
        metavar="FRAC",
        help=f"Tolerances as fractions of record duration (default: {DEFAULT_TOLERANCE_FRACTIONS})",
    )
    g_tol.add_argument(
        "--tolerance-fractions-ep",
        type=float,
        nargs="+",
        default=None,
        metavar="FRAC",
        help=f"Episode-local tolerances (default: {DEFAULT_TOLERANCE_FRACTIONS_EP})",
    )
    g_tol.add_argument(
        "--episode-ref",
        choices=EPISODE_REF_CHOICES,
        default=DEFAULT_EPISODE_REF,
        help=f"Neighbouring episode reference (default: {DEFAULT_EPISODE_REF})",
    )
    g_tol.add_argument(
        "--episode-thr-floor",
        type=float,
        default=DEFAULT_EPISODE_THR_FLOOR,
        metavar="SEC",
        help=f"Lower floor in seconds for @X%%ep (negative disables; default: {DEFAULT_EPISODE_THR_FLOOR})",
    )
    g_tol.add_argument(
        "--iou-thresholds",
        type=float,
        nargs="+",
        default=None,
        metavar="IOU",
        help="IoU thresholds for chunk boundary matching",
    )
    g_tol.add_argument(
        "--css-delta",
        "--csr-delta",
        dest="css_delta",
        type=float,
        default=5.0,
        help="OSPA cutoff in seconds for CSS (default: 5.0)",
    )
    g_tol.add_argument(
        "--ncas-delta",
        type=float,
        default=5.0,
        help="OSPA cutoff in seconds for NCAS (default: 5.0)",
    )

    g_boot = parser.add_argument_group("confidence intervals")
    g_boot.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        metavar="N",
        help="Number of video-level bootstrap resamples for 95%% CIs (default: 0, off)",
    )
    g_boot.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="PRNG seed for video-level bootstrap (default: 0)",
    )

    g_ccsa = parser.add_argument_group("CCSA label metric (paid OpenAI calls)")
    g_ccsa.add_argument(
        "--ccsa",
        action="store_true",
        help="Compute CCSA with the locked gpt-5-mini rubric judge",
    )
    g_ccsa.add_argument(
        "--ccsa-model",
        default="gpt-5-mini",
        help="Judge model (default: gpt-5-mini)",
    )
    g_ccsa.add_argument(
        "--ccsa-prompt",
        default="v2",
        help="Judge prompt version (default: v2)",
    )
    g_ccsa.add_argument(
        "--ccsa-cache",
        default="ccsa_cache.jsonl",
        help="Judge cache path (default: ccsa_cache.jsonl)",
    )
    g_ccsa.add_argument(
        "--ccsa-workers",
        type=int,
        default=24,
        help="Concurrent judge requests (default: 24)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    floor = (
        None
        if args.episode_thr_floor is not None and args.episode_thr_floor < 0
        else args.episode_thr_floor
    )

    results = evaluate(
        args.gt,
        args.pred,
        tolerance_seconds=args.tolerances,
        tolerance_fractions=args.tolerance_fractions,
        tolerance_fractions_ep=args.tolerance_fractions_ep,
        episode_ref=args.episode_ref,
        episode_thr_floor=floor,
        iou_thresholds=args.iou_thresholds,
        css_delta=args.css_delta,
        ncas_delta=args.ncas_delta,
        matcher=args.matcher,
        report_macro_mean=args.report_tolerance_mean,
        completion_eps=args.completion_eps,
        raw_predictions=args.raw_predictions,
        n_bootstrap=args.bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )

    if args.ccsa:
        _compute_ccsa(args, results)

    _print_report(args, results)

    if args.all:
        print(f"\n{'All metrics':<30} {'Value':>10}\n" + "-" * 42)
        for k in sorted(results):
            v = results[k]
            if isinstance(v, (int, float)):
                print(f"{k:<30} {v:>10.4f}")

    if args.latex:
        _print_latex(args, results)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
