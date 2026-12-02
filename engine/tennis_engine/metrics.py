"""TrackNet frame statistics and clip-level percentile bootstrap intervals."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from math import dist

import numpy as np

from .ball import Point

TOLERANCES = (4, 5, 10)


def ratio(numerator: int, denominator: int) -> float | None:
    """Return an undefined ratio as None."""
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int
    tn: int
    fp_visible: int  # subset of fp


@dataclass(frozen=True)
class TrackingScores:
    precision: float | None
    recall: float | None
    f1: float | None
    accuracy: float | None
    mean_error_px: float | None
    median_error_px: float | None


@dataclass(frozen=True)
class ClipEvaluation:
    key: str
    truth: Sequence[Point | None]
    predictions: Sequence[Point | None]
    true_bounces: Sequence[int] = ()
    predicted_bounces: Sequence[int] = ()


@dataclass(frozen=True)
class TrackingSample:
    counts: Counts
    errors: np.ndarray


def frame_outcomes(
    truth: Sequence[Point | None], predictions: Sequence[Point | None], tolerance: float
) -> TrackingSample:
    """Count one outcome per frame and store distances for true positives."""
    if len(truth) != len(predictions) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected aligned frames and a finite, nonnegative tolerance")
    tp = fp = fn = tn = fp_visible = 0
    errors: list[float] = []
    for label, prediction in zip(truth, predictions):
        if prediction is None:
            fn += label is not None
            tn += label is None
        elif label is None:
            fp += 1
        else:
            error = dist(label, prediction)
            if error <= tolerance:
                tp += 1
                errors.append(error)
            else:
                fp += 1
                fp_visible += 1
    return TrackingSample(Counts(tp, fp, fn, tn, fp_visible), np.asarray(errors))


def tracking_scores(samples: Sequence[TrackingSample]) -> tuple[Counts, TrackingScores]:
    """Pool frame totals and TP errors across the supplied clips."""
    counts = Counts(*(sum(getattr(sample.counts, field.name) for sample in samples)
                      for field in fields(Counts)))
    tp, fp, fn, tn, fp_visible = counts.tp, counts.fp, counts.fn, counts.tn, counts.fp_visible
    predicted = tp + fp
    visible = tp + fn + fp_visible
    errors = np.concatenate([sample.errors for sample in samples]) if samples else np.empty(0)
    return counts, TrackingScores(
        precision=ratio(tp, predicted),
        recall=ratio(tp, visible),
        f1=ratio(2 * tp, predicted + visible),
        accuracy=ratio(tp + tn, tp + fp + fn + tn),
        mean_error_px=float(errors.mean()) if tp else None,
        median_error_px=float(np.median(errors)) if tp else None,
    )


@dataclass(frozen=True)
class BounceCounts:
    tp: int
    fp: int
    fn: int

    def scores(self) -> dict[str, float | None]:
        return {"precision": ratio(self.tp, self.tp + self.fp),
                "recall": ratio(self.tp, self.tp + self.fn)}


def match_events(
    truth: Sequence[int], predictions: Sequence[int], tolerance: int = 2
) -> BounceCounts:
    """Maximum-cardinality one-to-one matches within the inclusive frame window."""
    if tolerance < 0:
        raise ValueError("Event tolerance must be nonnegative")
    expected, found = sorted(truth), sorted(predictions)
    i = j = matches = 0
    while i < len(expected) and j < len(found):
        delta = found[j] - expected[i]
        if delta < -tolerance:
            j += 1
        elif delta > tolerance:
            i += 1
        else:
            matches += 1
            i += 1
            j += 1
    return BounceCounts(matches, len(found) - matches, len(expected) - matches)


# The TrackNet benchmark historically exposed this name.
match_bounces = match_events


def _intervals(
    replicates: Sequence[dict[str, float | None]], keys: Sequence[str]
) -> dict[str, dict[str, list[float] | int | None]]:
    result = {}
    for key in keys:
        values = [row[key] for row in replicates if row[key] is not None]
        result[key] = {
            "interval": np.percentile(values, [2.5, 97.5]).tolist() if values else None,
            "valid_replicates": len(values),
        }
    return result


def _pool_bounces(samples: Sequence[BounceCounts]) -> BounceCounts:
    return BounceCounts(*(sum(getattr(sample, field.name) for sample in samples)
                          for field in fields(BounceCounts)))


def evaluate_clips(
    clips: Sequence[ClipEvaluation], *, bootstrap_replicates: int = 2000, seed: int = 17
) -> dict:
    """Calculate pooled metrics and resample full clips with replacement."""
    if not clips or bootstrap_replicates < 0 or len({clip.key for clip in clips}) != len(clips):
        raise ValueError("Expected nonempty unique clips and nonnegative bootstrap replicates")
    rng = np.random.default_rng(seed)
    draws = (rng.integers(len(clips), size=(bootstrap_replicates, len(clips)))
             if len(clips) > 1 else [])
    tables = {}
    for tolerance in TOLERANCES:
        samples = [frame_outcomes(clip.truth, clip.predictions, tolerance) for clip in clips]
        counts, scores = tracking_scores(samples)
        score_values = asdict(scores)
        replicas = [asdict(tracking_scores([samples[i] for i in draw])[1]) for draw in draws]
        tables[str(tolerance)] = {"counts": asdict(counts), **score_values,
                                  "ci95": _intervals(replicas, tuple(score_values))}
    bounces = [
        match_bounces(clip.true_bounces, clip.predicted_bounces) for clip in clips
    ]
    bounce_counts = _pool_bounces(bounces)
    bounce_scores = bounce_counts.scores()
    bounce_replicas = [_pool_bounces([bounces[i] for i in draw]).scores() for draw in draws]
    return {
        "tracking": tables,
        "bounce": {"tolerance_frames": 2, "counts": asdict(bounce_counts), **bounce_scores,
                   "ci95": _intervals(bounce_replicas, tuple(bounce_scores))},
        "bootstrap": {"unit": "clip", "method": "percentile", "seed": seed,
                      "requested_replicates": bootstrap_replicates, "replicates": len(draws)},
    }
