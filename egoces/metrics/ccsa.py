"""CCSA — Criterion-Conditioned State Accuracy (overlap-weighted label metric).

Implements:

    CCSA(V, q) = (1/N*) sum_i (1/|E_i|) sum_j |E_i ∩ s_hat_j| * J_q(l_hat_j, L_i, L_{V,q})

where ``E_i`` are ground-truth episodes, ``s_hat_j`` are predicted segments,
and ``J_q in {0, 0.5, 1}`` is the locked ``gpt-5-mini`` rubric judge
(``reasoning_effort="minimal"``) with persistent disk caching.

``openai`` is imported lazily inside :meth:`Judge._client_lazy` so all offline
boundary and criterion metrics work without ``openai`` installed.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from egoces.schema import BACKGROUND_LABEL, GTRecord, PredictionRecord


def _sorted_segs(segs) -> list[tuple[float, float, str]]:
    out = [(float(s.start_second), float(s.end_second), s.label) for s in (segs or [])]
    return sorted(out, key=lambda x: x[0])


def episodes(gt: GTRecord) -> list[tuple[float, float, str]]:
    """Ground-truth episodes: adjacent same-label segments merged into one run."""
    eps: list[tuple[float, float, str]] = []
    for a, b, label in _sorted_segs(gt.segments):
        if label == BACKGROUND_LABEL:
            continue
        if eps and eps[-1][2] == label and a <= eps[-1][1] + 1e-6:
            eps[-1] = (eps[-1][0], b, label)
        else:
            eps.append((a, b, label))
    return eps


def pred_segments(pred: PredictionRecord) -> list[tuple[float, float, str]]:
    """Predicted labeled segments excluding ``BACKGROUND_LABEL`` completion spans."""
    return [s for s in _sorted_segs(pred.segments) if s[2] != BACKGROUND_LABEL]


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


@dataclass(frozen=True)
class JudgePair:
    """Unique ``(criterion, predicted_label, reference_label, alternatives)`` tuple."""

    criterion: str
    predicted_label: str
    reference_label: str
    alternatives: tuple[str, ...]

    def key(self) -> tuple:
        return (
            self.criterion,
            self.predicted_label,
            self.reference_label,
            self.alternatives,
        )


def extract_pairs(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
) -> dict[tuple, JudgePair]:
    """Unique judge pairs needed for CCSA over these records (overlap > 0 only)."""
    pairs: dict[tuple, JudgePair] = {}
    for rec_id, gt in gt_records.items():
        pred = pred_records.get(rec_id)
        if pred is None:
            continue
        eps = episodes(gt)
        alts = tuple(sorted({e[2] for e in eps}))
        crit = gt.query
        psegs = pred_segments(pred)
        for ea, eb, el in eps:
            for pa, pb, pl in psegs:
                if _overlap((ea, eb), (pa, pb)) > 0.0:
                    jp = JudgePair(crit, pl, el, alts)
                    pairs.setdefault(jp.key(), jp)
    return pairs


_RUBRIC = (
    "1 = same criterion-relevant state (exact match, an equivalent paraphrase, or a "
    "more specific label whose added detail is compatible with the reference and does "
    "not change the state);\n"
    "0.5 = compatible with the reference state but too broad or vague to distinguish it "
    "from the other ALTERNATIVES for this clip;\n"
    "0 = a different, contradictory, or unrelated state."
)

PROMPTS: dict[str, str] = {
    "v2": (
        "You are a strict rubric judge for a video-segmentation benchmark. Given a "
        "segmentation CRITERION, a PREDICTED state label, the REFERENCE state label for "
        "the same time span, and the full set of ALTERNATIVE reference states for this "
        "clip, score how well the predicted label expresses the reference state:\n"
        f"{_RUBRIC}\n"
        "If the PREDICTED label names a momentary action or object rather than the "
        "ongoing state, judge it by whether that action/object uniquely indicates the "
        "reference state among the ALTERNATIVES: uniquely indicative -> 1; consistent "
        "with several alternatives -> 0.5; indicates a different alternative or none -> 0.\n"
        'Return ONLY JSON: {"score": 0, 0.5, or 1}.'
    ),
}

_VALID_SCORES = {0.0: 0.0, 0.5: 0.5, 1.0: 1.0}


class Judge:
    """Rubric judge with a persistent JSONL cache keyed on all judge inputs."""

    def __init__(
        self,
        model: str = "gpt-5-mini",
        prompt_version: str = "v2",
        cache_path: str | Path = "ccsa_cache.jsonl",
        reasoning_effort: str = "minimal",
    ) -> None:
        self.model = model
        self.prompt_version = prompt_version
        self.system = PROMPTS[prompt_version]
        self.reasoning_effort = reasoning_effort
        self.cache_path = Path(cache_path)
        self._lock = threading.Lock()
        self._cache: dict[str, float] = {}
        self._client = None
        self._load_cache()

    def _ckey(self, crit: str, pred: str, ref: str, alts: tuple[str, ...]) -> str:
        return json.dumps(
            [self.model, self.prompt_version, crit, pred, ref, list(alts)],
            ensure_ascii=False,
            sort_keys=True,
        )

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with open(self.cache_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                self._cache[obj["k"]] = float(obj["score"])

    def _persist(self, k: str, score: float) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "score": score}, ensure_ascii=False) + "\n")

    def _client_lazy(self):
        if self._client is None:
            with self._lock:
                if self._client is None:
                    from openai import OpenAI

                    self._client = OpenAI(max_retries=6)
        return self._client

    def _call_model(
        self, crit: str, pred: str, ref: str, alts: tuple[str, ...]
    ) -> float:
        user = (
            f"CRITERION: {crit}\nPREDICTED: {pred}\nREFERENCE: {ref}\n"
            f"ALTERNATIVES: {list(alts)}"
        )
        kwargs: dict = {}
        if self.model.startswith("gpt-5"):
            kwargs["reasoning_effort"] = self.reasoning_effort
        else:
            kwargs["temperature"] = 0
        resp = self._client_lazy().chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            **kwargs,
        )
        raw = resp.choices[0].message.content or "{}"
        try:
            score = float(json.loads(raw).get("score"))
        except (ValueError, TypeError, json.JSONDecodeError):
            score = 0.0
        return min(_VALID_SCORES, key=lambda v: abs(v - score))

    def score(self, crit: str, pred: str, ref: str, alts: tuple[str, ...]) -> float:
        if _norm(pred) == _norm(ref):
            return 1.0
        k = self._ckey(crit, pred, ref, alts)
        with self._lock:
            if k in self._cache:
                return self._cache[k]
        val = self._call_model(crit, pred, ref, alts)
        with self._lock:
            if k not in self._cache:
                self._cache[k] = val
                self._persist(k, val)
        return self._cache[k]


def warm_cache(
    pairs: list[JudgePair],
    judge: Judge,
    workers: int = 24,
    log=print,
) -> list[tuple[JudgePair, str]]:
    """Score *pairs* concurrently to fill the judge cache; returns failures.

    Pairs answered by an exact label match or by the cache are skipped, and the
    API client is built only if any pair is left, so a warm cache needs no key.
    """

    def _needs_model(jp: JudgePair) -> bool:
        if _norm(jp.predicted_label) == _norm(jp.reference_label):
            return False
        k = judge._ckey(jp.criterion, jp.predicted_label, jp.reference_label, jp.alternatives)
        return k not in judge._cache

    pairs = [jp for jp in pairs if _needs_model(jp)]
    if not pairs:
        log("[ccsa] every judge pair is cached")
        return []

    judge._client_lazy()
    t0 = time.perf_counter()
    done = 0
    failed: list[tuple[JudgePair, str]] = []

    def _score(jp: JudgePair) -> float:
        return judge.score(
            jp.criterion, jp.predicted_label, jp.reference_label, jp.alternatives
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_score, jp): jp for jp in pairs}
        for fut in as_completed(futs):
            done += 1
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                failed.append((futs[fut], str(exc)))
            if done % 500 == 0 or done == len(pairs):
                rate = done / max(1e-6, time.perf_counter() - t0)
                log(f"[ccsa]   {done}/{len(pairs)}  ({rate:.1f}/s, {len(failed)} failed)")

    if failed:
        log(f"[ccsa] retrying {len(failed)} failed pair(s) serially...")
        still: list[tuple[JudgePair, str]] = []
        for jp, _ in failed:
            try:
                _score(jp)
            except Exception as exc:  # noqa: BLE001
                still.append((jp, str(exc)))
        failed = still
    return failed


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).strip()


def compute_ccsa(
    gt_records: dict[str, GTRecord],
    pred_records: dict[str, PredictionRecord],
    judge: Judge,
) -> dict[str, float]:
    """Macro-averaged CCSA over records that have a prediction."""
    per_record: list[float] = []
    for rec_id, gt in gt_records.items():
        pred = pred_records.get(rec_id)
        if pred is None:
            continue
        eps = episodes(gt)
        if not eps:
            continue
        alts = tuple(sorted({e[2] for e in eps}))
        crit = gt.query
        psegs = pred_segments(pred)

        episode_scores: list[float] = []
        for ea, eb, el in eps:
            dur = eb - ea
            if dur <= 0:
                continue
            acc = 0.0
            covered = 0.0
            for pa, pb, pl in psegs:
                ov = _overlap((ea, eb), (pa, pb))
                if ov > 0.0:
                    acc += ov * judge.score(crit, pl, el, alts)
                    covered += ov
            # Overlapping predicted segments can cover an episode more than once;
            # normalize by the covered time in that case so the score stays in [0, 1].
            episode_scores.append(acc / max(dur, covered))
        if episode_scores:
            per_record.append(sum(episode_scores) / len(episode_scores))
        else:
            per_record.append(0.0)

    if not per_record:
        return {}
    return {
        "ccsa": sum(per_record) / len(per_record),
        "n_records_ccsa": float(len(per_record)),
    }
