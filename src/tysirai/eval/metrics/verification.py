"""Metrics of verification trials: equal error rate, TAR at a FAR, minDCF, their intervals.

A trial compares two samples (two voices, two faces) and has a score, higher for "same
relation". Positive trials are counted once each; negative trials are pooled, so a positive
paired with several negatives weighs once in the false rejection rate (the convention of
speaker verification: target trials once, non-target trials many-to-one).

A trial without a score (a failed clip) takes the lowest score (metric cards, `missing:
lowest`, decision 64): below the lowest score of the dataset, so it ranks below every scored
trial. A threshold at or below that score (`tar_at_far` when the failed trials tie at the
chosen false acceptance rate) still accepts the failed trials.

- EER: the threshold where the false acceptance rate (negatives at or above it) and the false
  rejection rate (positives below it) are closest, over the scores of the trials; the EER is
  their mean there.
- EER over the ROC (`eer_roc`): the same, over the operating points of scikit-learn
  `roc_curve` (collinear points dropped, as `drop_intermediate=True`), every trial counted
  (`compute_eer` of the ported code). It can differ from `eer` in the third decimal.
- EER interval: percentile bootstrap, 2,000 resamples, positives and negatives resampled
  independently with replacement at their own sizes, NumPy `RandomState(0)`; 95%. This takes the
  trials as independent. With clusters (the speaker of each clip) whole clusters are drawn, NumPy
  `default_rng(0)`: when `a` is drawn `w_a` times, a trial between the clusters `a` and `b` counts
  `w_a * w_b` times and a trial inside `a` counts `w_a` times (`eer_interval_clusters`).
- TAR@FAR=x%: the share of positives at or above the negative of rank `floor(x% * n)`
  from the top (`tar_at_far.py` of the ported code).
- TAR at a FAR below 1% (`tar@far0.1`, `0.01`, `0.001`, in percent): the highest share of accepted
  positives while at most `floor(rate * n)` negatives are accepted. With fewer than `1 / rate`
  negatives it is not defined (`VerificationScores.undefined` says why).
- minDCF (`min_dcf@<p>`, `p` the prior of a target trial): the lowest cost
  `p * FRR + (1 - p) * FAR` over all thresholds, also the one that refuses every trial, divided
  by `min(p, 1 - p)`: 1 is the cost of the better system that ignores the scores.
- Interval of these two, when one is the primary metric: percentile bootstrap, 2,000 resamples,
  NumPy `default_rng(0)`, 95%; positives and negatives, or whole clusters as for the EER.

Ported from a speaker verification evaluation code (MIT, see NOTICE): `evaluate.py`
(`compute_eer_weighted`, `compute_eer`, `bootstrap_eer_ci_weighted`) and `tar_at_far.py`;
`eer_roc` follows `roc_curve` of scikit-learn (BSD-3-Clause), so that the numbers of that code
are reproduced to the last digit.

Built on: numpy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

__all__ = ["VerificationScores", "eer", "eer_interval", "eer_interval_clusters", "eer_roc",
           "low_interval", "min_dcf", "score_trials", "tar_at_far", "tar_at_low_far"]  # fmt: skip

TAR = re.compile(r"^tar@far([1-9][0-9]?)$")
"""`tar@far1`: TAR at a FAR of 1%."""
LOW_FAR = {"tar@far0.1": 1_000, "tar@far0.01": 10_000, "tar@far0.001": 100_000}
"""The metrics below 1% (the name in percent) to the negatives per accepted one."""
MIN_DCF = {"min_dcf@0.01": 0.01, "min_dcf@0.05": 0.05}
"""The metrics to the prior of a target trial; a miss and a false acceptance cost 1."""
BOOTSTRAP = 2000


def eer(positives: np.ndarray, negatives: np.ndarray) -> float:
    """Equal error rate of positive and negative trial scores; NaN without one of the two."""
    pos = np.sort(np.asarray(positives, dtype=np.float64))
    neg = np.sort(np.asarray(negatives, dtype=np.float64))
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thresholds = np.unique(np.concatenate([pos, neg]))
    frr = np.searchsorted(pos, thresholds, side="left") / len(pos)
    far = (len(neg) - np.searchsorted(neg, thresholds, side="left")) / len(neg)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


def eer_roc(positives: np.ndarray, negatives: np.ndarray) -> float:
    """EER over the operating points of scikit-learn `roc_curve` (see the module docstring)."""
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores, kind="mergesort")[::-1]  # as `_binary_clf_curve`
    scores, labels = scores[order], labels[order]
    ends = np.r_[np.where(np.diff(scores))[0], len(labels) - 1]
    tps = np.cumsum(labels)[ends]
    fps = 1 + ends - tps
    if len(fps) > 2:  # drop_intermediate: keep the points where the curve turns
        keep = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps, tps = fps[keep], tps[keep]
    fpr = np.r_[0, fps] / fps[-1]
    fnr = 1 - np.r_[0, tps] / tps[-1]
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def eer_interval(
    positives: np.ndarray, negatives: np.ndarray, *, n: int = BOOTSTRAP, seed: int = 0
) -> tuple[float, float]:
    """95% percentile bootstrap interval of the EER (see the module docstring)."""
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    values = []
    for _ in range(n):
        p = pos[rng.randint(0, len(pos), size=len(pos))]
        q = neg[rng.randint(0, len(neg), size=len(neg))]
        values.append(eer(p, q))
    # the percentiles as the reference code writes them, bit for bit (2.500000000000002)
    low, high = np.percentile(values, [(1 - 0.95) / 2 * 100, (1 + 0.95) / 2 * 100])
    return float(low), float(high)


def eer_interval_clusters(
    scores: np.ndarray,
    labels: np.ndarray,
    clusters: np.ndarray,
    *,
    n: int = BOOTSTRAP,
    metric: str = "eer",
) -> tuple[tuple[float, float] | None, int]:
    """95% percentile bootstrap interval of the EER (or of a `metric` of `LOW_FAR` or `MIN_DCF`)
    with whole clusters drawn, and the resamples
    left out because they have no positive or no negative trial. `clusters` holds the cluster
    numbers of the two clips of each trial, `(trials, 2)`; one cluster gives no interval."""
    k = int(clusters.max()) + 1 if len(clusters) else 0
    if np.unique(clusters).size < 2:
        return None, 0
    # the scores are sorted once: a resample changes only how often each trial counts
    thresholds, place = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
    a, b = clusters.T
    same, pos = a == b, np.asarray(labels) == 1
    rng = np.random.default_rng(0)
    values = []
    for _ in range(n):
        drawn = rng.multinomial(k, np.full(k, 1 / k))
        weight = np.where(same, drawn[a], drawn[a] * drawn[b])
        p, q = (np.bincount(place[s], weight[s], len(thresholds)) for s in (pos, ~pos))
        if p.sum() == 0 or q.sum() == 0:
            continue
        if metric != "eer":
            values.append(_low_value(metric, p, q))
            continue
        frr = (np.cumsum(p) - p) / p.sum()
        far = (q.sum() - (np.cumsum(q) - q)) / q.sum()
        i = int(np.argmin(np.abs(far - frr)))
        values.append((far[i] + frr[i]) / 2)
    if not values:
        return None, n
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high)), n - len(values)


def tar_at_far(positives: np.ndarray, negatives: np.ndarray, far: float) -> float:
    """Share of positives at or above the threshold of FAR `far`: the negative of rank
    `floor(far * n)` from the top, counted from 0, as in the ported code. Without ties,
    `floor(far * n) + 1` negatives are at or above it, slightly more than a `far` share (10 of
    901 at 1%)."""
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.sort(np.asarray(negatives, dtype=np.float64))
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    k = max(0, min(int(np.floor(far * len(neg))), len(neg) - 1))
    return float(np.mean(pos >= neg[len(neg) - 1 - k]))


def _low_value(metric: str, p: np.ndarray, q: np.ndarray) -> float:
    """A metric of `LOW_FAR` or `MIN_DCF` from the numbers of positive (`p`) and negative (`q`)
    trials at each score, the scores in ascending order."""
    # one threshold at each score, and one above all of them, which refuses every trial
    missed = np.r_[0, np.cumsum(p)]
    accepted = q.sum() - np.r_[0, np.cumsum(q)]
    if metric in LOW_FAR:
        first = int(np.argmax(accepted <= q.sum() // LOW_FAR[metric]))
        return float(1 - missed[first] / missed[-1])
    prior = MIN_DCF[metric]
    cost = prior * missed / missed[-1] + (1 - prior) * accepted / q.sum()
    return float(cost.min() / min(prior, 1 - prior))


def _counts(positives: np.ndarray, negatives: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of positive and of negative trials at each score, in ascending order."""
    pos, neg = (np.asarray(x, dtype=np.float64) for x in (positives, negatives))
    every, place = np.unique(np.concatenate([pos, neg]), return_inverse=True)
    p = np.bincount(place[: len(pos)], minlength=len(every))
    return p, np.bincount(place[len(pos) :], minlength=len(every))


def tar_at_low_far(positives: np.ndarray, negatives: np.ndarray, metric: str) -> float:
    """The TAR of a metric of `LOW_FAR`; NaN without a positive or with too few negatives."""
    if len(positives) == 0 or len(negatives) < LOW_FAR[metric]:
        return float("nan")
    return _low_value(metric, *_counts(positives, negatives))


def min_dcf(positives: np.ndarray, negatives: np.ndarray, metric: str) -> float:
    """The normalized cost of a metric of `MIN_DCF`; NaN without one of the two."""
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    return _low_value(metric, *_counts(positives, negatives))


def low_interval(
    positives: np.ndarray, negatives: np.ndarray, metric: str, *, n: int = BOOTSTRAP
) -> tuple[float, float]:
    """95% percentile bootstrap interval of a metric of `LOW_FAR` or `MIN_DCF`, the trials taken
    as independent; the lists must not be empty."""
    p, q = _counts(positives, negatives)
    # Only the top of the negatives matters: no metric accepts more than `share` of them (above it a
    # detection cost is over 1). The scores below twice that share are drawn as one; with 2,000
    # negatives above, no resample loses half of them.
    share = 1 / LOW_FAR[metric] if metric in LOW_FAR else MIN_DCF[metric] / (1 - MIN_DCF[metric])
    top = np.cumsum(q[::-1])[::-1]
    keep = max(2_000, 2 * share * top[0])
    if top[0] > keep:
        cut = np.flatnonzero(top >= keep)[-1]
        p, q = (np.r_[x[:cut].sum(), x[cut:]] for x in (p, q))
    rng = np.random.default_rng(0)
    counts = (int(p.sum()), int(q.sum()))
    values = [
        _low_value(
            metric, *(rng.multinomial(c, x / c) for c, x in zip(counts, (p, q), strict=True))
        )
        for _ in range(n)
    ]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


@dataclass
class VerificationScores:
    """Scores of one dataset of trials."""

    n: int
    """Trials with a score."""
    positives: int
    negatives: int
    failures: int = 0
    """Trials with a clip without a finite embedding; scored with the lowest score."""
    values: dict[str, float | None] = field(default_factory=dict)
    interval: tuple[float, float] | None = None
    """95% bootstrap interval of the metric `interval_of`."""
    interval_of: str = "eer"
    undefined: dict[str, str] = field(default_factory=dict)
    """Why a metric has no value, for a FAR that the list cannot measure."""
    left_out: int = 0
    """Resamples without a positive or a negative trial, which the interval leaves out."""

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"n": self.n, "positives": self.positives}
        out |= {"negatives": self.negatives, "failures": self.failures, **self.values}
        if self.interval is not None:
            out[f"{self.interval_of}_interval"] = list(self.interval)
        if self.undefined:
            out["undefined"] = self.undefined
        return out


def score_trials(
    scores: list[float | None],
    labels: list[int],
    *,
    metrics: list[str],
    clusters: np.ndarray | None = None,
    primary: str | None = None,
) -> VerificationScores:
    """Score one dataset of trials: `scores[i]` of trial `i` (`None` when it failed),
    `labels[i]` 1 for a positive trial, 0 for a negative one. With `clusters`, the cluster numbers
    of the two clips of each trial (their speakers), the interval draws whole clusters. The
    interval is that of `primary` for a metric of `LOW_FAR` or `MIN_DCF`, otherwise of the EER."""
    if clusters is not None and clusters.shape != (len(scores), 2):
        raise ValueError("two cluster numbers per trial")
    given = [s for s in scores if s is not None]
    # below the lowest even where 1 is lost (2**54); no score at all: no trial, no metric
    low = float(np.nextafter(min(given) - 1.0, -np.inf)) if given else 0.0
    kept = [(low if s is None else s, y) for s, y in zip(scores, labels, strict=True) if given]
    pos = np.array([s for s, y in kept if y == 1], dtype=np.float64)
    neg = np.array([s for s, y in kept if y == 0], dtype=np.float64)
    values: dict[str, float | None] = {}
    undefined: dict[str, str] = {}
    interval, left_out = None, 0
    shown = primary if primary in LOW_FAR or primary in MIN_DCF else "eer"
    for metric in metrics:
        if metric == "eer":
            value = eer(pos, neg)
        elif metric in LOW_FAR:
            value = tar_at_low_far(pos, neg, metric)
            if len(neg) < LOW_FAR[metric]:
                undefined[metric] = (
                    f"{len(neg)} negative trials, at least {LOW_FAR[metric]} are needed"
                )
        elif metric in MIN_DCF:
            value = min_dcf(pos, neg, metric)
        elif metric == "eer_roc":
            value = eer_roc(pos, neg)
        elif (match := TAR.match(metric)) is not None:
            value = tar_at_far(pos, neg, int(match.group(1)) / 100)
        else:
            raise ValueError(f"not a verification metric: {metric!r}")
        values[metric] = None if np.isnan(value) else value
        if metric != shown or (metric != "eer" and np.isnan(value)):
            continue
        if clusters is None:
            interval = eer_interval(pos, neg) if metric == "eer" else low_interval(pos, neg, metric)
        elif kept:
            every, truth = (np.array(x) for x in zip(*kept, strict=True))
            interval, left_out = eer_interval_clusters(every, truth, clusters, metric=metric)
    return VerificationScores(
        n=len(given), positives=len(pos), negatives=len(neg),
        failures=len(scores) - len(given), values=values, interval=interval, left_out=left_out,
        interval_of=shown, undefined=undefined,
    )  # fmt: skip
