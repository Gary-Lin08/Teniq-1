"""Evaluate localization and line intervals against shared, clip-local court pseudo-labels."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import dist
from pathlib import Path

import numpy as np

from .ball import clean_trajectory
from .benchmark_report import run_metadata
from .bounce import localize_bounce
from .court import LENGTH_M, sidelines
from .court_dataset import court_label, CourtLabel
from .court_track import CourtKeyframe, CourtSegment, CourtTrack
from .dataset import DATASET_FPS, LABEL_SIZE, GameSplit, clip_manifest, list_clips
from .event_dataset import TrajectoryClip, annotated_trajectories, tracknet_predictions
from .events import corrupt_trajectory
from .measurements import measure_bounce, signed_margin
from .metrics import _intervals, ratio
from .schema import Bounce, LineCall, Point
from .uncertainty import BallSigmaCalibration, inference_device, write_json

LINE_K = 1.96
REFERENCE_NOTE = (
    "The reference uses auto-labelled court homographies and ground-truth ball pixel labels. "
    "This measures internal pipeline consistency and has no independent Hawk-Eye comparison."
)


@dataclass(frozen=True)
class LineSample:
    reference_distance_m: float
    predicted_distance_m: float | None
    sigma_m: float | None
    call: LineCall | None
    position_error_m: float | None = None
    frame_snapped_error_m: float | None = None
    position_error_vs_gt_pixel_m: float | None = None
    frame_snapped_error_vs_gt_pixel_m: float | None = None
    reference_subframe: bool = False
    prediction_subframe: bool = False


def interval_contains(reference: float, predicted: float, sigma: float, k: float = LINE_K) -> bool:
    return abs(reference - predicted) <= k * sigma


def _errors(values: Sequence[float | None]) -> dict:
    distances = np.asarray([value for value in values if value is not None])
    return {
        "n": len(distances), "mean_m": float(distances.mean()) if len(distances) else None,
        "median_m": float(np.median(distances)) if len(distances) else None,
        "p90_m": float(np.percentile(distances, 90)) if len(distances) else None,
    }


def _statistics(samples: Sequence[LineSample]) -> dict[str, dict]:
    colocated = [s for s in samples if s.position_error_m is not None and s.frame_snapped_error_m is not None]
    joint = [s for s in colocated if s.reference_subframe and s.prediction_subframe]
    scored = [s for s in samples if s.predicted_distance_m is not None and s.sigma_m is not None]
    covered = sum(interval_contains(s.reference_distance_m, s.predicted_distance_m, s.sigma_m) for s in scored)
    calls = Counter(s.call for s in samples)
    agreed = sum(s.call == ("in" if s.reference_distance_m >= 0 else "out") for s in samples)
    issued = len(samples) - calls[None]
    return {
        "availability": {"reference_bounces": len(samples), "paired_positions": len(colocated),
                         "reference_subframe": sum(s.reference_subframe for s in samples),
                         "prediction_subframe": sum(s.prediction_subframe for s in samples),
                         "paired_position_rate": ratio(len(colocated), len(samples)),
                         "interval_rate": ratio(len(scored), len(samples)), "issued_call_rate": ratio(issued, len(samples))},
        "subframe_or_fallback": _errors([s.position_error_m for s in colocated]),
        "frame_snapped": _errors([s.frame_snapped_error_m for s in colocated]),
        "subframe_or_fallback_vs_gt_pixel": _errors([s.position_error_vs_gt_pixel_m for s in colocated]),
        "frame_snapped_vs_gt_pixel": _errors([s.frame_snapped_error_vs_gt_pixel_m for s in colocated]),
        "subframe_both_fits_supported": _errors([s.position_error_m for s in joint]),
        "frame_snapped_both_fits_supported": _errors([s.frame_snapped_error_m for s in joint]),
        "intervals_and_calls": {
            "intervals": len(scored), "covered": covered, "coverage": ratio(covered, len(scored)),
            "calls": issued, "agreement_among_issued": ratio(agreed, issued),
            "agreement_among_decisive": ratio(agreed, issued - calls["uncertain"]),
            "uncertain_rate": ratio(calls["uncertain"], issued),
        },
    }


def summarize_line_calls(clips: Sequence[Sequence[LineSample]], *, bootstrap_replicates: int, seed: int) -> dict:
    samples = [sample for clip in clips for sample in clip]
    totals = _statistics(samples)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(clips), size=(bootstrap_replicates, len(clips))) if len(clips) > 1 else []
    replicates = [_statistics([sample for i in draw for sample in clips[i]]) for draw in draws]
    for group, row in totals.items():
        keys = [key for key, value in row.items() if not isinstance(value, int)]
        row["ci95"] = _intervals([replicate[group] for replicate in replicates], keys)
    counts = Counter(("in" if s.reference_distance_m >= 0 else "out", s.call or "unavailable") for s in samples)
    return {"metrics": totals, "confusion_matrix": {
        reference: {call: counts[reference, call] for call in ("in", "out", "uncertain", "unavailable")}
        for reference in ("in", "out")}, "bootstrap_replicates": len(draws)}


def _project_error(predicted: Point | None, reference: Point) -> float | None:
    return dist(predicted, reference) if predicted is not None else None


def _evaluate_clip(truth: TrajectoryClip, prediction: TrajectoryClip | None, label: CourtLabel, *,
                   sigma: BallSigmaCalibration | None, seed: int,
                   already_clean: bool = False) -> tuple[list[LineSample], dict]:
    clip = truth.clip
    fit = label.calibration
    court = CourtTrack([CourtSegment(0, len(truth.points) - 1, (CourtKeyframe(0, fit),),
                                     label.corner_repeatability_rms_px)])
    if prediction is None:
        rng = np.random.default_rng([seed, clip.game, int(clip.label_sha256[:8], 16)])
        source = corrupt_trajectory(truth.points, LABEL_SIZE, rng)
    else:
        source = prediction.points
    points = source if already_clean else clean_trajectory(source, frame_width=LABEL_SIZE[0], fps=DATASET_FPS)
    bounds = (*sidelines("singles"), 0., LENGTH_M)
    samples = []
    omissions: Counter[str] = Counter()
    reference_methods: Counter[str] = Counter()
    prediction_methods: Counter[str] = Counter()
    evidence_reasons: Counter[str] = Counter()
    events = np.flatnonzero((truth.status == 1) | (truth.status == 2)).tolist()
    for i, frame in enumerate(events):
        if truth.status[frame] != 2:
            continue
        observed = truth.points[frame]
        if observed is None:
            omissions["gt_pixel_unavailable"] += 1
            continue
        raw_reference = fit.project(observed.xy)
        if raw_reference is None:
            omissions["gt_projection_unavailable"] += 1
            continue
        start = events[i - 1] + 1 if i else 0
        stop = events[i + 1] if i + 1 < len(events) else len(points)
        gt = localize_bounce(truth.points, frame, observed.xy, start=start, stop=stop)
        refined_reference = fit.project(gt.xy) if gt.reason is None else None
        reference = refined_reference if refined_reference is not None else raw_reference
        reference_distance, _ = signed_margin(reference, bounds)
        reference_methods["subframe_trajectory_intersection" if refined_reference is not None else
                          gt.reason or "subframe_court_projection_unavailable"] += 1
        point = points[frame]
        missing_window = prediction is not None and not prediction.eligible[frame]
        if missing_window or point is None:
            omissions["tracknet_window_unavailable" if missing_window else "predicted_pixel_unavailable"] += 1
            samples.append(LineSample(reference_distance, None, None, None,
                                      reference_subframe=refined_reference is not None))
        else:
            bounce = Bounce(frame=frame, time_s=frame / DATASET_FPS, position_px=point.xy,
                            court_position_m=None, line_call=None)
            estimate = measure_bounce(bounce, point, court, "singles", k=LINE_K, trajectory=points, fps=DATASET_FPS,
                                      trajectory_start=start, trajectory_stop=stop, ball_sigma_calibration=sigma)
            measurement = estimate.measurement
            localization = measurement.localization_evidence
            prediction_methods[localization.reason or localization.method] += 1
            if measurement.evidence.reason:
                evidence_reasons[measurement.evidence.reason] += 1
            snapped = fit.project(point.xy)
            samples.append(LineSample(
                reference_distance, measurement.signed_distance_m, measurement.sigma_m, estimate.line_call,
                _project_error(estimate.court_position_m, reference), _project_error(snapped, reference),
                _project_error(estimate.court_position_m, raw_reference), _project_error(snapped, raw_reference),
                refined_reference is not None, localization.reason is None,
            ))
    return samples, {
        "clip": clip.key, "court_audit_sha256": label.fingerprint, "court_rms_proxy_px": label.corner_repeatability_rms_px,
        "status_2_frames": int(np.sum(truth.status == 2)), "omissions": dict(omissions),
        "reference_methods": dict(reference_methods), "prediction_methods": dict(prediction_methods),
        "measurement_reasons": dict(evidence_reasons), "metrics": _statistics(samples),
    }


def benchmark_line_calls(data: Path, labels: Path, out: Path, *, weights: Path | None = None,
                         sigma: Path | None = None, device_choice: str = "auto", batch: int = 2,
                         max_clips: int | None = None, bootstrap_replicates: int = 2000, seed: int = 17) -> dict:
    if batch < 1 or (max_clips is not None and max_clips < 1) or min(bootstrap_replicates, seed) < 0:
        raise ValueError("Invalid line-call benchmark configuration")
    split = GameSplit()
    clips = list_clips(data, split.test)[:max_clips]
    audited = [(clip, court_label(labels, clip)) for clip in clips]
    accepted = [(clip, label) for clip, label in audited if label is not None]
    eligible = [clip for clip, _ in accepted]
    bounded = False
    predictions = {}
    fingerprint = None
    device = inference_device(device_choice) if weights is not None else "cpu"
    if weights is not None:
        predicted, fingerprint, bounded = tracknet_predictions(eligible, weights, split, device, batch=batch, held_out=True)
        predictions = {track.clip.key: track for track in predicted}
    calibration = None
    sigma_hash = None
    if sigma is not None:
        raw = sigma.read_bytes()
        sigma_hash = sha256(raw).hexdigest()
        calibration = BallSigmaCalibration.model_validate_json(raw)
        if fingerprint is not None and calibration.tracknet_sha256 not in (None, fingerprint):
            raise ValueError("Ball sigma calibration was fitted with a different TrackNet checkpoint")
    evaluated = [_evaluate_clip(track, predictions.get(clip.key), label, sigma=calibration, seed=seed)
                 for (clip, label), track in zip(accepted, annotated_trajectories(eligible))]
    summary = summarize_line_calls([samples for samples, _ in evaluated], bootstrap_replicates=bootstrap_replicates, seed=seed)
    report = {
        "schema_version": "tennis-engine.line-calls.v1", **run_metadata("TrackNet tennis dataset"),
        "split": "test", "game_split": split.to_dict(), "games_evaluated": sorted({c.game for c in clips}),
        "smoke": bounded or max_clips is not None or bool(calibration and calibration.smoke), "device": str(device),
        "tracknet_sha256": fingerprint, "sigma_sha256": sigma_hash,
        "mode": "tracknet" if weights is not None else "corrupted_ground_truth",
        "sigma_model": "validation_fit" if calibration and calibration.fit else "uncalibrated_heuristic",
        "protocol": {
            "reference": REFERENCE_NOTE, "event_anchor": "labelled_status_2_frame", "court_kind": "singles",
            "court_sigma": "radial_rms_of_audit_sample_corners_around_consensus; repeatability proxy",
            "interval_k": LINE_K, "nominal_coverage": .95,
            "comparisons": "paired predictions against the best available GT reference and the original GT pixel",
            "coverage_denominator": "references with a predicted signed distance and sigma",
            "synthetic_confidence": "simulated confidence values when running without TrackNet weights",
        },
        "clip_label_sha256": clip_manifest(clips), "rejected_audit_clips": [clip.key for clip, label in audited if label is None],
        "per_clip": [row for _, row in evaluated], "bootstrap": {"unit": "clip", "method": "percentile", "seed": seed,
            "requested_replicates": bootstrap_replicates, "replicates": summary.pop("bootstrap_replicates")},
        **summary,
    }
    write_json(out, report)
    return report
