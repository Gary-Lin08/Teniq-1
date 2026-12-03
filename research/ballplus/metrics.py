"""WASB evaluator port; units are source pixels and fractions.

Reference: third_party/wasb/repo/src/utils/evaluator.py, Evaluator
(https://github.com/nttcom/WASB-SBDT/blob/main/src/utils/evaluator.py).
AP ranks only emitted predictions; its denominator is TP+FN, excluding FP1.
RMSE includes every prediction on a visible frame, including FP1.
Undefined AP (FPs but TP+FN=0) is NaN rather than the reference's division error;
empty detection AP is zero; empty squared errors give -inf as in the reference.

Portions derived from WASB-SBDT, MIT License,
Copyright (c) 2023 NTT Communications Corporation.
Full license retained in ballplus/WASB-LICENSE.md.
"""

from dataclasses import dataclass
import math
import random

import numpy as np

KEYS = ("precision", "recall", "f1", "accuracy", "rmse", "ap")
COUNTS = ("tp", "fp1", "fp2", "fn", "tn")


def average_precision(scores, ys, denominator: int) -> float:
    """Port reference rank integration, retaining NumPy's default tie ordering.

At each new recall, the maximum precision occurs at the positive detection
that introduced it. Thus sum(precision at TP)/(TP+FN) equals reference r2p
integration, without a precision envelope or interpolated recall grid.
"""
    if not len(scores):
        return 0.
    if denominator == 0:
        return float("nan")
    ranked = np.asarray(ys, dtype=np.int64)[np.argsort(-np.asarray(scores))]
    precision = ranked.cumsum() / np.arange(1, len(ranked) + 1)
    return float(precision[ranked == 1].sum() / denominator)


@dataclass
class ClipStats:
    """Sufficient counts, squared errors, and ordered detections for one clip."""

    counts: np.ndarray
    squared_sum: float
    squared_n: int
    scores: np.ndarray
    ys: np.ndarray


def score_clip(truth: dict, predictions: dict, threshold: float = 4.) -> ClipStats:
    """Score every CSV frame; predictions map frame ID to (x, y, own score)."""
    counts = dict.fromkeys(COUNTS, 0)
    errors, scores, ys = [], [], []
    for frame, (visible, point) in truth.items():
        pred = predictions.get(frame)
        if visible:
            if pred is None:
                counts["fn"] += 1
                continue
            squared = (pred[0] - point[0]) ** 2 + (pred[1] - point[1]) ** 2
            errors.append(squared)
            positive = math.sqrt(squared) < threshold
            counts["tp" if positive else "fp1"] += 1
        else:
            counts["tn" if pred is None else "fp2"] += 1
            if pred is None:
                continue
            positive = False
        scores.append(pred[2])
        ys.append(int(positive))
    return ClipStats(np.array([counts[k] for k in COUNTS]), sum(errors), len(errors),
                     np.array(scores), np.array(ys, dtype=np.int64))


def pooled(clips: list[ClipStats]) -> dict:
    """Pool frames before computing ratios and score-ranked AP."""
    if not clips:
        raise ValueError("no clips to score")
    tp, fp1, fp2, fn, tn = counts = np.sum([c.counts for c in clips], axis=0)
    p = tp / (tp + fp1 + fp2) if tp + fp1 + fp2 else 0.
    r = tp / (tp + fn) if tp + fn else 0.
    n = sum(c.squared_n for c in clips)
    result = dict(precision=float(p), recall=float(r), f1=float(2*p*r/(p+r)) if p+r else 0.,
                  accuracy=float((tp+tn)/sum(counts)) if sum(counts) else 0.,
                  rmse=math.sqrt(sum(c.squared_sum for c in clips)/n) if n else -math.inf,
                  ap=average_precision(np.concatenate([c.scores for c in clips]),
                                       np.concatenate([c.ys for c in clips]), int(tp+fn)))
    result.update({k: int(v) for k, v in zip(COUNTS, counts)})
    return result


def intervals(clips: list[ClipStats], replicates: int = 2000, seed: int = 20261201) -> dict:
    """Paired clip bootstrap; pooled metrics, percentile order statistics.

    Draw N whole clips with replacement per replicate, in sampled order. Bounds
    use indices floor(.025*B), floor(.975*B)-1 (same as bench.ball_wasb).
    A metric with any undefined replicate has an undefined interval.
    """
    if not clips or replicates < 40:
        raise ValueError("need clips and at least 40 replicates")
    rng = random.Random(seed)
    samples = [pooled([rng.choice(clips) for _ in clips]) for _ in range(replicates)]
    result = {}
    for key in KEYS:
        values = sorted(row[key] for row in samples)
        result[key] = [values[int(.025*replicates)], values[int(.975*replicates)-1]] if all(
            math.isfinite(v) for v in values) else [float("nan"), float("nan")]
    return result
