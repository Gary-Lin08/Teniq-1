"""Orchestrate local analysis without calling Phase 1 scripts or the backend."""

from bisect import bisect_left
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from hashlib import file_digest
from math import isfinite
from os import getenv
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
import torch

from . import process_pool
from .ball import BallPoint, clean_trajectory, decode_candidates, decode_heatmap, interpolate_gaps
from .bounce import detect_bounces
from .camera import CourtCameras
from .court import NET_Y_M, Calibration, CourtKind, detect_court
from .court_alignment import PaintDistance, estimate_reprojection, exclusion_mask, paint_mask, refine_alignment
from .court_geometric import fit_geometric, fit_partial_geometric
from .coreml import CoreMLHeatmaps, CoreMLWindow, ball_geometry
from .court_keypoints import CourtFit, fit_keypoints, load_court_model, predict_keypoints
from .court_propagation import CourtObstacles, propagate_court
from .court_track import COURT_STRIDE, BackgroundMotion, CameraCuts, CourtKeyframe, CourtSampler, CourtSegment, CourtTrack
from .court_visibility import MIN_CALIBRATED_FRACTION, FrameMaps, court_verdict, frame_paint, line_distance, validate_court
from .events import EVENT_FORMAT, load_event_model, predict_events
from .far_players import merge_far_players, recover_far_players
from .hit_decoding import HIT_THRESHOLD, OVERHEAD_HIT_THRESHOLD, RECOVERY_THRESHOLD, Stroke, decode_strokes
from .players import (
    PLAYER_SHORT_SIDE, PLAYER_STRIDE, RALLY_CROP_STRIDE, Detection, PersonDetector, Player,
    detector_url, detector_weights_cache,
    court_foot, far_player_keyframes, hit_keyframes, interpolate_far_players, interpolate_players,
    player_keyframes, reusable_far_detections, sample_rally_far_players, select_singles_players,
)
from .match import measure_match
from .measurement_uncertainty import ball_image_uncertainty, bundled_ball_sigma
from .measurements import measure_bounce, measure_hit_time, player_foot_uncertainty
from .numeric_fields import numeric_uncertainty_rules
from .plausibility import plausible_bounce, plausible_hits
from .pose import pose_url
from .profiling import NO_TIMINGS, StageTimings
from .overlay import render_overlay as draw_overlay
from .schema import (
    Analysis, AnalysisMode, BallFrame, BallPeak, Bounce, Box, CameraMode, CourtAlignmentInfo, CourtInfo,
    CourtKeyframeInfo, CourtLandmarkFit, CourtReprojectionInfo,
    CourtQuality, CourtSegmentInfo,
    CourtVisibility, Evidence, Hand, HitterEvidence, ModelInfo, PlayerFrame, PlayerObservation, ScoreOptions, Shot,
    VideoInfo,
)
from .shots import shot_candidates
from .stats import recompute_match, summarize_rallies
from .tracknet import (
    CHECKPOINT_FORMAT, INPUT_SIZE, BallModel, analysis_batch, load_model, model_input,
    optimize_for_analysis, prepare_frame, resolve_device, stack_frames,
)
from .trajectory import CANDIDATE_COUNT, clean_candidates, resting_candidates
from .uncertainty import BallSigmaCalibration
from .video import open_video
from .weights_download import ensure_weights

# Flight fitting is pure Python and NumPy, so threads cannot share it.
SHOT_FIT_PROCESSES = 3


@dataclass(frozen=True)
class AnalysisConfig:
    video: Path
    out: Path
    weights: Path | None = None
    device: str = "auto"
    court: Calibration | None = None
    court_kind: CourtKind = "singles"
    line_uncertainty_m: float = 0.0
    fps_override: float | None = None
    overlay: bool = False
    track_players: bool = True
    player_weights: Path | None = None
    download_detector: bool = False
    progress: Callable[[str, float], None] | None = None
    allow_missing_overlay: bool = False
    court_weights: Path | None = None
    event_weights: Path | None = None
    line_sigma_multiplier: float = 1.96
    rally_gap_s: float = .40
    placement_bins: tuple[int, int] = (8, 12)
    score_options: ScoreOptions = field(default_factory=ScoreOptions)
    default_hand: Hand = "right"
    player_hands: dict[int, Hand] = field(default_factory=dict)
    trail_frames: int = 14
    camera_mode: CameraMode | None = None
    ball_sigma: Path | None = None
    ball_backend: str | None = None
    ball_package: Path | None = None
    player_package: Path | None = None
    coreml_compute_units: str = "ALL"
    ball_batch_size: int = 2
    player_stride: int = PLAYER_STRIDE
    player_short_side: int = PLAYER_SHORT_SIDE
    court_stride: int = COURT_STRIDE
    sequential: bool = False
    trajectory_cleaning: bool = True
    # Round 1 remains the default after the held-out broadcast comparison.
    hit_decoding_round2: bool = False
    analysis_mode: AnalysisMode = "accurate"
    landmark_fit: CourtLandmarkFit | None = None
    cached_analysis: Analysis | None = None
    frame_progress: Callable[[float, int, int | None], None] | None = None
    recover_hits: bool = False


def _court_info(court: Calibration) -> CourtInfo:
    return CourtInfo(source=court.source, corner_lines=court.corner_lines,
                     corners_px=court.corners_px, image_to_court=court.image_to_court.tolist(),
                     court_to_image=court.court_to_image.tolist(), support_polygon_px=court.support_polygon_px)


def _segment_info(segment: CourtSegment) -> CourtSegmentInfo:
    keys = [
        CourtKeyframeInfo(
            frame=key.frame, **_court_info(key.calibration).model_dump(),
            alignment=CourtAlignmentInfo(median_px=key.alignment.median_px, within_4px=key.alignment.within_4px,
                                         visible_samples=key.alignment.visible_samples) if key.alignment else None,
            reprojection=CourtReprojectionInfo(
                rms_px=key.calibration.reprojection_rms_px,
                paint_rms_px=key.calibration.reprojection.paint_rms_px,
                jitter_rms_px=key.calibration.reprojection.jitter_rms_px,
                warp_factor=key.calibration.reprojection.warp_factor.tolist(),
            ) if key.calibration.reprojection is not None else None,
        )
        for key in segment.keyframes
    ]
    alignments = [key.alignment for key in keys if key.alignment is not None]
    return CourtSegmentInfo(
        start_frame=segment.start_frame, end_frame=segment.end_frame,
        keyframes=keys,
        quality=CourtQuality(
            accepted_fits=segment.accepted_fits, median_inlier_rms_px=segment.inlier_rms_px,
            median_alignment_px=float(np.median([fit.median_px for fit in alignments])) if alignments else None,
            median_alignment_within_4px=float(np.median([fit.within_4px for fit in alignments])) if alignments else None,
            tracking_gap=True if segment.tracking_gap else None,
        ),
    )


def _ball_frames(
    points: list[BallPoint | None], peaks: list[list[BallPoint] | None], resting: list[list[BallPoint]],
    sigma: BallSigmaCalibration | None, image_size: tuple[int, int],
) -> list[BallFrame]:
    def records(row):
        return [BallPeak(position_px=p.xy, confidence=p.confidence) for p in row] if row is not None else None

    return [
        BallFrame(
            frame=index,
            position_px=point.xy if point is not None and not point.interpolated else None,
            interpolated_position_px=point.xy if point is not None and point.interpolated else None,
            confidence=point.confidence if point is not None else None,
            quality=point.quality if point is not None else None,
            trajectory_residual_px=point.residual_px if point is not None else None,
            candidate_peaks=records(peaks[index]), resting_ball=records(resting[index] or None),
            position_uncertainty=ball_image_uncertainty(point, sigma, image_size) if point is not None else None,
        )
        for index, point in enumerate(points)
    ]


def _player_frames(
    tracks: list[list[Player]], court: CourtTrack | None = None, image_size: tuple[int, int] | None = None,
) -> list[PlayerFrame]:
    frames = []
    for index, frame in enumerate(tracks):
        rows = {}
        for player in sorted(frame, key=lambda item: item.detection.confidence):
            side = 2 if player.far_side else None
            if player.foot_m is not None:
                side = 1 if player.foot_m[1] >= NET_Y_M else 2
            key = (side, None if side is not None else player.track_id)
            rows[key] = PlayerObservation(track_id=player.track_id, box_px=player.detection.box,
                                          foot_m=player.foot_m, confidence=player.detection.confidence, player_id=side)
        if court is not None and image_size is not None and any(player.foot_m is not None for player in rows.values()):
            fit = court.calibration_at(index)
            for player in rows.values():
                if player.foot_m is not None:
                    player.foot_uncertainty = player_foot_uncertainty(
                        player.box_px, player.foot_m, index, fit, court, image_size,
                    )
        frames.append(PlayerFrame(frame=index, players=list(rows.values())))
    return frames


def _checkpoint(path: Path, loader, device: torch.device):
    with path.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()
        file.seek(0)
        model, metadata = loader(file, device)
    info = {key: metadata[key] for key in ("format", "base_channels", "steps", "run_kind") if key in metadata}
    return model, info, checksum


def _detector(config: AnalysisConfig, warnings: list[str], reference: bool) -> PersonDetector | None:
    if not config.track_players:
        warnings.append("Player detection disabled.")
        return None
    package = None if reference else config.player_package
    if package is None and not reference:
        # A float32 Core ML backbone exported next to the weights replaces
        # the CPU backbone. Detections agree with it to float rounding.
        weights = config.player_weights if config.player_weights is not None else detector_weights_cache()
        package = weights.with_suffix(".mlpackage")
        package = package if package.is_dir() else None
    try:
        detector = PersonDetector(torch.device("cpu"), config.player_weights, download=config.download_detector,
                                  short_side=0 if reference else config.player_short_side)
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        if config.player_weights is not None or config.download_detector:
            raise
        warnings.append(f"Player detector unavailable: {exc}.")
        return None
    if package is not None:
        try:
            detector.use_coreml_backbone(package)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            if config.player_package is not None:
                raise ValueError(f"Could not load Core ML player package {package}. {exc}") from exc
            warnings.append(f"Could not load Core ML player package {package}. Using Torch. {exc}")
    return detector


def _ball_coreml(config: AnalysisConfig, warnings: list[str]) -> CoreMLHeatmaps | None:
    package = config.ball_package
    if package is None and config.weights is not None:
        # Only use a package exported next to the configured weights; without weights
        # there is no ball model, and a package elsewhere must be passed explicitly.
        package = config.weights.with_suffix(".mlpackage")
    required = config.ball_backend == "coreml"
    if package is None:
        if required:
            raise ValueError("Core ML ball backend requires TrackNet weights or an explicit package.")
        return None
    if not package.is_dir() and not required:
        return None
    try:
        model = CoreMLHeatmaps(package, config.coreml_compute_units)
        metadata = model.metadata
        if (metadata.get("tennis_engine_model") != "tracknet" or metadata.get("format") != CHECKPOINT_FORMAT
                or int(metadata.get("base_channels", 0)) < 1 or not metadata.get("checkpoint_sha256")):
            raise ValueError("Expected a tennis-engine TrackNet Core ML export")
        ball_geometry(metadata)
        if config.weights is not None:
            with config.weights.open("rb") as checkpoint:
                if file_digest(checkpoint, "sha256").hexdigest() != metadata["checkpoint_sha256"]:
                    raise ValueError("Core ML package was exported from different TrackNet weights")
        return model
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        if required:
            raise ValueError(f"Could not load Core ML TrackNet package {package}. {exc}") from exc
        warnings.append(f"Could not load Core ML TrackNet package {package}. Using Torch. {exc}")
        return None


@dataclass
class _SceneEvents:
    start: int
    track: list[BallPoint | None]
    hits: list[Shot]
    bounces: list[tuple[int, float | None]]
    proposal_threshold: float = HIT_THRESHOLD


@torch.inference_mode()
def _detect_player(detector: PersonDetector, frame: np.ndarray, timings: StageTimings) -> list[Detection]:
    with timings.measure("players", 1):
        timings.record_inference("players", 1)
        return detector.detect(frame)


class _PlayerPrefetch:
    """Cache raw detections from likely stride anchors while court and ball inference run."""

    def __init__(self, pool: ThreadPoolExecutor, config: AnalysisConfig, timings: StageTimings) -> None:
        self.pool = pool
        self.config = config
        self.timings = timings
        self.warnings: list[str] = []
        self._detector: Future[PersonDetector | None] | None = None
        self._cache: dict[int, Future[list[Detection] | None]] = {}
        self._pending: deque[Future[list[Detection] | None]] = deque()

    @torch.inference_mode()
    def _load(self) -> PersonDetector | None:
        with self.timings.measure("players"):
            return _detector(self.config, self.warnings, False)

    def _start(self) -> Future[PersonDetector | None]:
        if self._detector is None:
            self._detector = self.pool.submit(self._load)
        return self._detector

    def _detect(self, frame: np.ndarray, loaded: Future[PersonDetector | None]) -> list[Detection] | None:
        detector = loaded.result()
        return _detect_player(detector, frame, self.timings) if detector is not None else None

    def offer(self, index: int, frame: np.ndarray) -> None:
        while self._pending and self._pending[0].done():
            self._pending.popleft()
        if index not in self._cache and len(self._pending) < 16:
            future = self.pool.submit(self._detect, frame, self._start())
            self._cache[index] = future
            self._pending.append(future)

    def detector(self, warnings: list[str]) -> PersonDetector | None:
        detector = self._start().result()
        warnings.extend(self.warnings)
        return detector

    def get(self, index: int) -> list[Detection] | None:
        future = self._cache.get(index)
        return future.result() if future is not None and not future.cancelled() else None


@torch.inference_mode()
def analyze(
    config: AnalysisConfig, *, timings: StageTimings = NO_TIMINGS, reference: bool = False,
) -> Analysis:
    """Read frames, infer observed trajectories and serialize a versioned report."""
    with ExitStack() as workers:
        return _analyze(config, timings, reference, workers)


def _analyze(config: AnalysisConfig, timings: StageTimings, reference: bool, workers: ExitStack) -> Analysis:
    if not isfinite(config.line_uncertainty_m) or config.line_uncertainty_m < 0:
        raise ValueError("Line uncertainty must be finite and nonnegative")
    if not isfinite(config.line_sigma_multiplier) or config.line_sigma_multiplier <= 0:
        raise ValueError("Line sigma multiplier must be finite and positive")
    if not all(1 <= size <= 128 for size in config.placement_bins):
        raise ValueError("Placement bins must be between 1 and 128 in each dimension")
    if config.trail_frames < 1:
        raise ValueError("Trail frames must be positive")
    if min(config.player_stride, config.court_stride, config.ball_batch_size) < 1 or config.player_short_side < 0:
        raise ValueError("Strides and batch size must be positive. Player short side must be nonnegative.")
    if config.ball_backend not in (None, "torch", "coreml"):
        raise ValueError(f"Unknown ball backend: {config.ball_backend}")
    if config.landmark_fit is not None and config.court is None:
        raise ValueError("A landmark fit requires a court calibration")
    if config.overlay and (config.out / "overlay.mp4").resolve() == config.video.resolve():
        raise ValueError("The overlay output path is the input video")
    progress = config.progress
    if progress is not None:
        progress("loading_models", 0.0)
    device = resolve_device(config.device)
    cv2.setNumThreads(1)
    if device.type in ("cpu", "mps"):
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    warnings: list[str] = []
    metadata: dict[str, Any] = {}
    unavailable: dict[str, Evidence] = {}
    cached = config.cached_analysis
    if cached is not None and (
        (config.landmark_fit is None and not config.video.is_file()) or reference or not config.trajectory_cleaning
        or cached.analysis_mode != config.analysis_mode
        or (cached.ball is None and cached.players is None)
        or (cached.ball is None and config.weights is not None)
        or (cached.ball is not None and cached.ball_model is None)
    ):
        cached = None
    model = None
    coreml_ball = (_ball_coreml(config, warnings)
                   if cached is None and not reference and config.ball_backend != "torch" else None)
    ball_sha = None
    ball_model = None
    ball_sigma = None
    optimized_ball = False
    ball_size, ball_outputs = INPUT_SIZE, 1
    cached_ball = cached.ball_model if cached is not None and cached.ball is not None else None
    if cached_ball is not None:
        ball_sha = cached_ball.checkpoint_sha256
        ball_model = f"{cached_ball.format}@{ball_sha}" if ball_sha else cached_ball.format
        warnings.extend(w for w in cached.warnings if w.startswith("TrackNet checkpoint"))
    elif cached is None and (coreml_ball is not None or config.weights is not None):
        if coreml_ball is not None:
            metadata = coreml_ball.metadata
            ball_sha = metadata["checkpoint_sha256"]
            model = coreml_ball
            ball_size, ball_outputs = ball_geometry(metadata)
        else:
            model, metadata, ball_sha = _checkpoint(config.weights, load_model, device)
            if isinstance(model, BallModel):
                ball_size, ball_outputs = model.input_size, model.outputs_per_window
            optimized_ball = not reference and isinstance(model, BallModel)
            if optimized_ball:
                optimize_for_analysis(model)
        if coreml_ball is not None:
            timings.set_backend("ball_tracking", "coreml", precision=metadata.get("compute_precision"))
        else:
            timings.set_backend("ball_tracking", "torch", precision="float32")
        ball_model = f"{metadata['format']}@{ball_sha}"
        if metadata.get("run_kind") != "training":
            warnings.append("TrackNet checkpoint comes from a bounded or unverified run.")
    if ball_model is not None:
        sigma_path = config.ball_sigma
        if sigma_path is None and (models_dir := getenv("MODELS_DIR")):
            default_sigma = Path(models_dir) / "ball_sigma.json"
            if default_sigma.is_file():
                sigma_path = default_sigma
        if sigma_path is not None:
            try:
                candidate = BallSigmaCalibration.load(sigma_path)
                if candidate.tracknet_sha256 not in (None, ball_sha):
                    raise ValueError("Ball sigma calibration was fitted with a different TrackNet checkpoint")
                uses_quality = candidate.predictor == "trajectory_quality"
                if uses_quality != config.trajectory_cleaning and config.ball_sigma is not None:
                    raise ValueError("Ball sigma predictor must match the trajectory cleaning setting")
            except (OSError, ValueError) as exc:
                if config.ball_sigma is not None:
                    raise
                warnings.append(f"Could not use the configured ball sigma calibration. {exc}")
            else:
                if candidate.fit and uses_quality == config.trajectory_cleaning:
                    ball_sigma = candidate
                    if candidate.smoke:
                        warnings.append("Ball sigma calibration comes from a smoke run.")
        if ball_sigma is None and config.trajectory_cleaning:
            bundled = bundled_ball_sigma()
            if bundled.tracknet_sha256 == ball_sha:
                ball_sigma = bundled
    else:
        warnings.append("TrackNet weights absent. Ball observations and ball-derived events are unavailable.")
        for stage in ("ball", "shots", "bounces", "rallies"):
            unavailable[stage] = Evidence(method="tracknet", reason="ball_weights_unavailable")

    court_model = None
    court_model_name = None
    if config.court_weights is not None and config.landmark_fit is None:
        court_model, court_state, court_sha = _checkpoint(config.court_weights, load_court_model, device)
        court_model_name = f"court_keypoints@{court_sha}"
        if court_state.get("run_kind") == "bounded_training":
            warnings.append("Court keypoint weights come from a bounded training run.")
    timings.set_backend("court", "torch" if court_model is not None else "opencv")
    has_ball = model is not None or cached_ball is not None
    event_model = None
    event_model_name = None
    if has_ball:
        if config.event_weights is not None and config.event_weights.is_file():
            event_model, event_state, event_sha = _checkpoint(config.event_weights, load_event_model, device)
            event_model_name = f"{event_state.get('format', EVENT_FORMAT)}@{event_sha}"
            if event_state.get("run_kind") == "bounded_training":
                warnings.append("Event detector weights come from a bounded training run.")
        else:
            warnings.append("Event detector weights absent. Using heuristic hit and bounce detection.")
        timings.set_backend("events", "torch" if event_model is not None else "heuristic")

    # Fetch missing TorchVision weights now, inside the loading stage and on its bar, so the
    # downloads neither interrupt the frame loop nor force player detection to wait for its end.
    # Shot type needs the pose model, which is only useful once there is a ball track.
    detector_pending_download = config.download_detector
    if config.download_detector and config.track_players:
        urls = [detector_url()] if config.player_weights is None and cached is None else []
        if has_ball:
            urls.append(pose_url())
        ensure_weights(urls, None if progress is None else (lambda fraction: progress("loading_models", fraction)))
        detector_pending_download = False

    ball_points: list[BallPoint | None] = []
    candidates: list[list[BallPoint]] = []
    detections: dict[int, list[Detection]] = {}
    history: deque[np.ndarray] = deque(maxlen=3)
    coreml_window = CoreMLWindow(ball_size) if coreml_ball is not None else None
    pending_ball: list[tuple[int, tuple[np.ndarray, ...], int]] = []
    estimated_frames = 0

    def decode_window(start: int, maps: np.ndarray, valid: int) -> None:
        if len(maps) != ball_outputs:
            raise ValueError("TrackNet produced an unexpected number of output heatmaps")
        for offset, heatmap in enumerate(maps[:valid]):
            if config.trajectory_cleaning:
                candidates[start + offset] = decode_candidates(heatmap, (width, height), k=CANDIDATE_COUNT)
            else:
                ball_points[start + offset] = decode_heatmap(heatmap, (width, height))

    def infer_coreml(start: int, valid: int) -> None:
        (maps,) = coreml_ball.predict(coreml_window.inputs())
        timings.record_inference("ball_tracking", valid)
        decode_window(start, maps, valid)

    def flush_ball() -> None:
        windows = [window for _, window, _ in pending_ball]
        inputs = (analysis_batch(windows, device) if optimized_ball
                  else model_input(stack_frames(windows[0]).unsqueeze(0), device))
        heatmaps = model(inputs).sigmoid().cpu().numpy()
        timings.record_inference("ball_tracking", sum(valid for _, _, valid in pending_ball))
        for (start, _, valid), maps in zip(pending_ball, heatmaps, strict=True):
            decode_window(start, maps, valid)
        pending_ball.clear()

    def queue_ball(start: int, window: tuple[np.ndarray, ...], valid: int) -> None:
        pending_ball.append((start, window, valid))
        if len(pending_ball) == (config.ball_batch_size if optimized_ball else 1):
            flush_ball()

    def finish_ball_scene(end: int) -> None:
        if coreml_window is not None:
            if ball_outputs == 3 and coreml_window.count:
                valid = coreml_window.count
                infer_coreml(end - valid, valid)
            coreml_window.clear()
        elif ball_outputs == 3 and history:
            valid = len(history)
            padded = tuple(history) + (history[-1],) * (3 - valid)
            queue_ball(end - valid, padded, valid)
        history.clear()

    @torch.inference_mode()
    def ball_frame(index: int, frame: np.ndarray, cut: bool) -> None:
        with timings.measure("ball_tracking", 1):
            if cut:
                finish_ball_scene(index)
            prepared = prepare_frame(frame, ball_size)
            ball_points.append(None)
            candidates.append([])
            if coreml_window is not None:
                coreml_window.append(prepared)
                if coreml_window.count == 3:
                    infer_coreml(index - ball_outputs + 1, ball_outputs)
                    if ball_outputs == 3:
                        coreml_window.clear()
                return
            history.append(prepared)
            if len(history) == 3:
                queue_ball(index - ball_outputs + 1, tuple(history), ball_outputs)
                if ball_outputs == 3:
                    history.clear()

    def set_frame_count(count: int) -> None:
        nonlocal estimated_frames
        estimated_frames = count

    def report_frames(done: int, total: int | None, *, finished: bool = False) -> None:
        fraction = 1.0 if finished else min(done / total, 0.99) if total else 0.0
        if config.frame_progress is not None:
            config.frame_progress(fraction, done, total)
        elif progress is not None and not finished:
            progress("analyzing_frames", fraction)

    segments: list[CourtSegment] = []
    automatic_anchors: dict[int, Calibration] = {}
    cuts = CameraCuts()
    motion = BackgroundMotion()
    motion_anchors: set[int] = set()
    last_motion = -max(8, config.court_stride)
    camera_motion = cached.camera_motion if cached is not None else None
    scene_starts = [0]
    scene_start = 0
    fixed = config.court
    fixed_automatic = False
    fixed_legacy_rms = fixed.reprojection_rms_px if fixed is not None else None
    court_sampler: CourtSampler | None = None
    detector: PersonDetector | None = None
    detector_checked = False
    player_prefetch = None
    court_pool = ball_pool = court_maps = None
    if not (config.sequential or reference):
        if cached is None and config.track_players and not detector_pending_download:
            pool = workers.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="players"))
            player_prefetch = _PlayerPrefetch(pool, config, timings)
        if model is not None:
            ball_pool = workers.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="ball"))
        if cached is None:
            court_pool = workers.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="court"))
            court_maps = workers.enter_context(ThreadPoolExecutor(max_workers=2, thread_name_prefix="court_maps"))
    def infer_court(frame: np.ndarray) -> CourtFit | None:
        timings.record_inference("court", 1)
        jobs, maps = (), None
        if court_maps is not None:
            # Validation reads two frame-only maps. Build them while the model runs.
            jobs = court_maps.submit(line_distance, frame), court_maps.submit(frame_paint, frame)
            maps = FrameMaps(jobs[0].result, jobs[1].result)
        coords, confidence = predict_keypoints(court_model, frame, device)
        fit = fit_keypoints(coords, confidence, (width, height))
        if fit is None:
            for job in jobs:
                job.cancel()
            return None
        return fit if validate_court(fit.calibration, frame, maps).accepted else None

    def finish_scene(last: int) -> None:
        nonlocal court_sampler
        if fixed is not None:
            segments.append(CourtSegment(scene_start, last, (CourtKeyframe(scene_start, fixed),),
                                         inlier_rms_px=fixed_legacy_rms,
                                         accepted_fits=int(fixed_automatic)))
        elif court_sampler is not None:
            fitted = court_sampler.finish(scene_start, last, (width, height), min_fits=2)
            segments.extend(fitted)
            if config.camera_mode == "fixed":
                # Prefer the lowest-residual accepted fit in each short window.
                # Flow then carries that fit between anchor frames.
                accepted = CourtTrack(fitted)
                best: dict[int, tuple[int, CourtFit]] = {}
                for index, fit in court_sampler.observations:
                    if accepted.calibration_at(index) is None:
                        continue
                    window = (index - scene_start) // 12
                    if window not in best or fit.rms_px < best[window][1].rms_px:
                        best[window] = (index, fit)
                automatic_anchors.update(
                    (index, replace(fit.calibration, reprojection_rms_px=fit.rms_px))
                    for index, fit in best.values()
                )
        else:
            segments.append(CourtSegment(scene_start, last, ()))
        court_sampler = None

    @torch.inference_mode()
    def court_frame(index: int, frame: np.ndarray, cut: bool, moving: bool) -> None:
        nonlocal scene_start, fixed, fixed_automatic, fixed_legacy_rms, court_sampler
        with timings.measure("court", 1):
            if cut:
                finish_scene(index - 1)
                scene_start = index
                scene_starts.append(index)
                fixed = config.court if config.landmark_fit is not None else None
                fixed_automatic = False
                fixed_legacy_rms = fixed.reprojection_rms_px if fixed is not None else None
            if fixed_automatic and (index - scene_start) % config.court_stride == 0:
                if not validate_court(fixed, frame).accepted:
                    segments.append(CourtSegment(
                        scene_start, index - 1, (CourtKeyframe(scene_start, fixed),),
                        inlier_rms_px=fixed_legacy_rms, accepted_fits=1,
                    ))
                    scene_start = index
                    fixed = None
                    fixed_automatic = False
            if fixed is None and court_model is not None:
                if court_sampler is None:
                    court_sampler = CourtSampler(1 if reference else config.court_stride, (width, height), infer_court)
                court_sampler.update(index, frame, moving)
            elif fixed is None and (index - scene_start in (0, 2, 4, 6, 8)
                                    or (index - scene_start) % 60 == 0):
                timings.record_inference("court", 1)
                proposal = detect_court(frame)
                if proposal is not None and validate_court(proposal, frame).accepted:
                    geometric = replace(proposal, source="geometric")
                    paint = PaintDistance(paint_mask(frame))
                    alignment = paint.measure(geometric.court_to_image)
                    fixed = estimate_reprojection(geometric, alignment, paint)
                    fixed_legacy_rms = proposal.reprojection_rms_px
                    fixed_automatic = True
                    automatic_anchors[index] = geometric
                if fixed is not None and index > scene_start:
                    segments.append(CourtSegment(scene_start, index - 1, ()))
                    scene_start = index

    replay_landmarks = cached is not None and config.landmark_fit is not None
    if replay_landmarks:
        width, height, count, fps = (cached.video.width_px, cached.video.height_px, cached.video.frames,
                                     cached.video.fps)
        report_frames(0, count)
        check_motion = camera_motion is None and config.video.is_file()
        check_cuts = cached.camera_cuts is None
        scene_starts.extend(cached.camera_cuts or ())
        if check_cuts or check_motion:
            # Fill missing camera metadata from older jobs without rerunning the models.
            known_cuts = set(cached.camera_cuts or ())
            with timings.video(open_video, config.video, config.fps_override) as (_, frames):
                for index, frame in enumerate(frames):
                    cut = cuts.update(frame) if check_cuts else index in known_cuts
                    if check_cuts and cut:
                        scene_starts.append(index)
                    if check_motion:
                        motion.update(index, frame, cut=cut)
                        if motion.detected and not check_cuts:
                            break
                    if index % 32 == 0:
                        report_frames(index + 1, count)
        if check_motion:
            camera_motion = motion.detected
        for first, stop in zip(scene_starts, scene_starts[1:] + [count]):
            segments.append(CourtSegment(first, stop - 1, (CourtKeyframe(first, config.court),),
                                         inlier_rms_px=config.court.reprojection_rms_px))
    else:
        in_flight: deque[tuple[Future, ...]] = deque()
        reader = timings.video(open_video, config.video, config.fps_override,
                               on_frame_count=set_frame_count if progress is not None or config.frame_progress is not None else None)
        with reader as (fps, frames):
            count = 0
            report_frames(0, estimated_frames or None)
            for index, frame in enumerate(frames):
                if index == 0:
                    height, width = frame.shape[:2]
                elif frame.shape[:2] != (height, width):
                    raise ValueError("Video frame dimensions changed during decoding")
                count += 1
                with timings.measure("court"):
                    cut = cuts.update(frame)
                    motion.update(index, frame, cut=cut)
                    if cuts.moving and index - last_motion >= max(8, config.court_stride):
                        motion_anchors.add(index)
                        last_motion = index
                if court_pool is None:
                    court_frame(index, frame, cut, cuts.moving)
                    if model is not None:
                        ball_frame(index, frame, cut)
                else:
                    futures = [court_pool.submit(court_frame, index, frame, cut, cuts.moving)]
                    if ball_pool is not None:
                        futures.append(ball_pool.submit(ball_frame, index, frame, cut))
                    in_flight.append(tuple(futures))
                    if len(in_flight) >= 16:
                        for future in in_flight.popleft():
                            future.result()
                if player_prefetch is not None and index % config.player_stride == 0:
                    player_prefetch.offer(index, frame)
                if reference:
                    if not detector_checked:
                        with timings.measure("players"):
                            detector = _detector(config, warnings, reference)
                        detector_checked = True
                    if detector is not None:
                        with timings.measure("players", 1):
                            detections[index] = detector.detect(frame)
                            timings.record_inference("players", 1)
                if count % 16 == 0:
                    report_frames(count - len(in_flight), estimated_frames or None)
        for group in in_flight:
            for future in group:
                future.result()
        camera_motion = motion.detected
        if not count:
            raise ValueError("Video contains no decodable frames")
        if cached is not None and (width, height, count, fps) != (
            cached.video.width_px, cached.video.height_px, cached.video.frames, cached.video.fps
        ):
            raise ValueError("Cached observations do not match the source video")
        staged_frames = coreml_window.count if coreml_window is not None else len(history)
        if model is not None and (pending_ball or (ball_outputs == 3 and staged_frames)):
            with timings.measure("ball_tracking"):
                finish_ball_scene(count)
            if pending_ball:
                with timings.measure("ball_tracking"):
                    flush_ball()
    if not replay_landmarks:
        with timings.measure("court"):
            finish_scene(count - 1)

    if has_ball and fps is not None:
        # Shot flight fits run in helper processes. Start them now so their
        # imports overlap court tracking and player recovery.
        process_pool.start(SHOT_FIT_PROCESSES, ("tennis_engine.shot_flight",))
    stride = 1 if reference else config.player_stride
    player_anchors = player_keyframes(0, count, stride)
    cached_players = cached.players if cached is not None and config.track_players else None

    def observe(indices: set[int]) -> None:
        remaining = []
        for index in sorted(indices - detections.keys()):
            prefetched = player_prefetch.get(index) if player_prefetch is not None else None
            if prefetched is None:
                remaining.append(index)
            else:
                detections[index] = prefetched
        if remaining:
            with timings.video(open_video, config.video, config.fps_override, frame_indices=remaining) as (_, frames):
                for index, frame in zip(remaining, frames, strict=True):
                    detections[index] = _detect_player(detector, frame, timings)

    manual = config.court
    has_video = cached is None or config.video.is_file()
    landmark = config.landmark_fit
    propagate = bool(camera_motion and (manual is not None or config.camera_mode == "fixed")) or (
        landmark is not None and has_video and (landmark.line_agreement or len(scene_starts) > 1)
    )
    tracking_anchors = automatic_anchors
    if manual is not None:
        tracking_anchors = {**automatic_anchors, landmark.frame if landmark else 0: manual}
    if not reference and (cached is None or (has_video and config.track_players
                                            and (replay_landmarks or cached_players is None))):
        if player_prefetch is not None:
            detector = player_prefetch.detector(warnings)
        else:
            with timings.measure("players"):
                detector = _detector(config, warnings, reference)
    geometry_scenes: set[int] = set()
    boxed = {frame.frame: [player.box_px for player in frame.players] for frame in cached_players or ()}

    def player_boxes() -> dict[int, list[Box]]:
        if cached_players is not None:
            return boxed
        if detector is not None and not reference:
            observe(player_anchors)
        if not detections:
            return {}
        image_tracks = interpolate_players(detections, CourtTrack(), count, stride, scene_starts, image_only=True)
        return {index: [player.detection.box for player in players] for index, players in enumerate(image_tracks)}

    if manual is None:
        prior = CourtTrack(segments)
        interval = max(8, round((fps or 30.) * .48))
        scene_bounds = list(zip(scene_starts, [*scene_starts[1:], count], strict=True))
        probes = {index: (first, stop) for first, stop in scene_bounds
                  if not (config.camera_mode == "fixed" and any(first <= i < stop for i in automatic_anchors))
                  for index in (set(range(first, stop, interval)) | {stop - 1}
                                | {i for i in motion_anchors if first <= i < stop})}
        scene_anchors: dict[int, dict[int, Calibration]] = {}
        active: dict[int, Calibration] = {}
        retry_after: dict[int, int] = {}
        if probes:
            boxed = player_boxes()
            with timings.measure("court"), timings.video(open_video, config.video, config.fps_override) as (_, frames):
                for index, frame in enumerate(frames):
                    if index not in probes:
                        continue
                    first, stop = probes[index]
                    learned = prior.calibration_at(index)
                    if learned is None and index < retry_after.get(first, first) and index != stop - 1:
                        continue
                    if progress is not None:
                        progress("calibrating_court", .45 * index / count)
                    mask = paint_mask(frame)
                    paint = PaintDistance.from_mask(mask, boxed.get(index, ()))
                    alignment = paint.measure(learned.court_to_image) if learned is not None else None
                    anchors = scene_anchors.setdefault(first, {})
                    if (alignment is not None and alignment.automatic
                            and paint.support(learned) >= .89):
                        anchors[index] = active[first] = learned
                        continue
                    previous = active.get(first)
                    court_candidates = []
                    if alignment is not None and alignment.automatic:
                        court_candidates.append(learned)
                    local_coverage = 0.
                    local = None
                    if previous is not None and previous.support_polygon_px is None:
                        updated, quality = refine_alignment(previous, paint, max_update_px=18.)
                        if quality.automatic:
                            local = updated
                            if quality.within_4px >= .94:
                                local_coverage = paint.support(updated)
                    geometric = None
                    if local_coverage < .83:
                        timings.record_inference("court", 1)
                        # Two conventional anchors take precedence for this
                        # scene. A partial search cannot replace that track.
                        allow_partial = sum(fit.support_polygon_px is None for fit in anchors.values()) < 2
                        geometric = fit_geometric(frame, mask, paint, previous=previous, allow_partial=allow_partial)
                    # A refit of an old anchor may follow different markings
                    # when no anchor has been refreshed through the retry window.
                    # Prefer independently verified labels when search resumes.
                    if local is not None and (
                        geometric is None or geometric.calibration.support_polygon_px is not None
                        or local.corner_lines == geometric.calibration.corner_lines
                        or index - next(reversed(anchors)) <= 2 * interval
                    ):
                        court_candidates.append(local)
                    if geometric is not None:
                        court_candidates.append(geometric.calibration)
                    if court_candidates:
                        anchors[index] = active[first] = max(court_candidates, key=lambda fit: paint.rank(fit, previous))
                    else:
                        retry_after[first] = index + 2 * interval
        for first, stop in scene_bounds:
            anchors = scene_anchors.get(first, {})
            geometric_count = sum(fit.source == "geometric" for fit in anchors.values())
            if geometric_count and len(anchors) >= min(2, stop - first):
                geometry_scenes.add(first)
                tracking_anchors.update(anchors)

    cached_ball_positions = {frame.frame: frame.position_px for frame in cached.ball or ()} if cached else {}

    def obstacles(index: int) -> CourtObstacles:
        ball = cached_ball_positions.get(index)
        if ball is None and index < len(ball_points):
            point = ball_points[index] or (candidates[index][0] if candidates[index] else None)
            ball = point.xy if point is not None else None
        return CourtObstacles(boxed.get(index, ()), ball)

    if (propagate or geometry_scenes) and tracking_anchors:
        if detector is not None and not reference and cached_players is None:
            observe(player_anchors)
        if manual is not None:
            boxed = player_boxes()

        def tracking_progress(index: int) -> None:
            if progress is not None and index % 32 == 0:
                progress("calibrating_court", .45 + .55 * index / count)

        with timings.measure("court", count), timings.video(open_video, config.video, config.fps_override) as (_, frames):
            tracked = propagate_court(frames, count, scene_starts, tracking_anchors, obstacles,
                                      on_frame=tracking_progress if progress is not None else None)
        if propagate:
            segments = tracked
        else:
            by_start = {segment.start_frame: segment for segment in segments}
            tracked_by_start = {segment.start_frame: segment for segment in tracked}
            segments = []
            for first, stop in scene_bounds:
                source = tracked_by_start if first in geometry_scenes else by_start
                while first < stop:
                    segment = source[first]
                    segments.append(segment)
                    first = segment.end_frame + 1

    recovered_partial = False
    if (manual is None and camera_motion and config.camera_mode != "fixed" and has_video
            and sum(s.end_frame - s.start_frame + 1 for s in segments if s.keyframes)
            < MIN_CALIBRATED_FRACTION * count):
        # The clip-wide completeness gate belongs to the conventional track.
        # Recover independently verified stretches when a pan shows only
        # part of the court and the conventional track cannot be published.
        max_span = max(1, round((fps or 30.) * .20))
        step = max(4, max_span)
        partial_anchors = {i: fit for anchors in scene_anchors.values() for i, fit in anchors.items()
                           if fit.support_polygon_px is not None}
        partial_probes = sorted({i for first, stop in scene_bounds
                                 for i in (*range(first, stop, step), stop - 1)} - partial_anchors.keys())
        with timings.measure("court"):
            with timings.video(open_video, config.video, config.fps_override, frame_indices=partial_probes) as (_, frames):
                for index, frame in zip(partial_probes, frames, strict=True):
                    timings.record_inference("court", 1)
                    excluded = exclusion_mask((width, height), boxed.get(index, ()), padding=3)
                    candidate = fit_partial_geometric(frame, excluded)
                    if candidate is not None:
                        partial_anchors[index] = candidate.calibration
            if partial_anchors:
                with timings.video(open_video, config.video, config.fps_override) as (_, frames):
                    partial_track = propagate_court(frames, count, scene_starts, partial_anchors, obstacles,
                                                    partial_max_span=max_span)
                if any(s.keyframes for s in partial_track):
                    segments = partial_track
                    recovered_partial = True

    if progress is not None:
        progress("calibrating_court", 1.0)
    report_frames(count, count, finished=True)
    if fps is None:
        warnings.append("Video FPS unavailable. Time and duration fields are unavailable.")
    with timings.measure("court"):
        calibrated = sum(segment.end_frame - segment.start_frame + 1 for segment in segments if segment.keyframes)
        tracking_gaps = any(segment.tracking_gap for segment in segments)
        visible_evidence = False
        if not calibrated and court_model is not None:
            # A learned fit can be missing on a real court. Check independent line
            # hypotheses on a few frames for the diagnostic, without using them
            # to measure play in a video whose calibration failed.
            probes = sorted({0, count // 4, count // 2, count * 3 // 4, count - 1})
            supporting_probes = 0
            with timings.video(open_video, config.video, config.fps_override, frame_indices=probes) as (_, frames):
                for frame in frames:
                    hypothesis = detect_court(frame)
                    if hypothesis is not None and validate_court(hypothesis, frame).accepted:
                        supporting_probes += 1
                        if supporting_probes >= min(2, len(probes)):
                            visible_evidence = True
                            break
        verdict = "visible" if recovered_partial else court_verdict(calibrated, count, visible_evidence)
        visibility = CourtVisibility(verdict=verdict, calibrated_fraction=calibrated / count)
        court_track = CourtTrack(segments if verdict == "visible" or (tracking_gaps and not geometry_scenes) else [
            CourtSegment(segment.start_frame, segment.end_frame, ()) for segment in segments
        ])
        reference_court = next((segment.keyframes[0].calibration for segment in court_track.segments
                                if segment.keyframes), None)
        if reference_court is None:
            warnings.append("Court visibility is insufficient for court-relative analysis.")
            for stage in ("court", "shots", "bounces", "line_calls", "rallies", "score", "placement"):
                unavailable[stage] = Evidence(method="court_visibility", model=court_model_name, reason=verdict)
        if any(key.calibration.support_polygon_px is not None
               for segment in court_track.segments for key in segment.keyframes):
            warnings.append("Partial court calibration. Court positions and line calls are limited to supported paint regions.")
        if tracking_gaps:
            warnings.append("Court tracking gaps. Court positions and line calls are unavailable in those frames.")
        elif reference_court is not None and calibrated < count:
            warnings.append("Court calibration is unavailable for some frames.")

    if progress is not None:
        progress("events", 0.0)

    scenes: list[_SceneEvents] = []
    cameras = CourtCameras(court_track, (width, height))
    clean: list[BallPoint | None] = []
    cached_points = None
    cached_peaks = [None] * count
    if cached_ball is not None:
        cached_points = [None] * count
        for frame in cached.ball:
            pixel = frame.position_px or frame.interpolated_position_px
            if frame.frame >= count:
                continue
            if frame.candidate_peaks is not None:
                cached_peaks[frame.frame] = [BallPoint(p.position_px, p.confidence) for p in frame.candidate_peaks]
            if pixel is not None:
                cached_points[frame.frame] = BallPoint(pixel, frame.confidence, frame.position_px is None,
                                                       frame.quality, frame.trajectory_residual_px)
    all_peaks = [None] * count
    if cached_points is not None:
        all_peaks = cached_peaks
    elif config.trajectory_cleaning:
        all_peaks = candidates
    resting_evidence = [[] for _ in range(count)]
    with timings.measure("events", count if has_ball else 0):
        if has_ball:
            for start, end in zip(scene_starts, scene_starts[1:] + [count]):
                raw = ball_points[start:end]
                if config.hit_decoding_round2 and config.trajectory_cleaning:
                    scene_peaks = all_peaks[start:end]
                    old_track = cached_points[start:end] if cached_points is not None else [None] * (end - start)
                    rows = [row if row is not None else [point] if point is not None else []
                            for row, point in zip(scene_peaks, old_track, strict=True)]
                    resting = resting_candidates(rows, frame_width=width, static_camera=camera_motion is False,
                                                 calibration_at=lambda i: court_track.calibration_at(start + i))
                    resting_evidence[start:end] = resting
                    if any(row is not None for row in scene_peaks):
                        track = clean_candidates(rows, frame_width=width, fps=fps, resting=resting)
                    elif any(resting):
                        track = interpolate_gaps([None if rejected or (point is not None and point.interpolated) else point
                                                  for point, rejected in zip(old_track, resting, strict=True)], max_gap=3)
                    else:
                        track = old_track
                elif cached_points is not None:
                    track = cached_points[start:end]
                elif config.trajectory_cleaning:
                    track = clean_candidates(candidates[start:end], frame_width=width, fps=fps)
                else:
                    track = clean_trajectory(raw, frame_width=width, fps=fps)
                clean.extend(track)
                if reference_court is None:
                    continue
                threshold = HIT_THRESHOLD
                hits: list[Shot] = []
                landings: list[tuple[int, float | None]]
                if event_model is not None:
                    camera = cameras.at((start + end) // 2)
                    threshold = OVERHEAD_HIT_THRESHOLD if camera is not None and camera.overhead else HIT_THRESHOLD
                    learned = predict_events(event_model, track if config.trajectory_cleaning else raw,
                                             (width, height), device, fps=fps, fill_gaps=not config.trajectory_cleaning,
                                             homography_at=lambda i: court_track.homography_at(start + i),
                                             eligible=[point is not None for point in track],
                                             hit_threshold=min(threshold, RECOVERY_THRESHOLD)
                                             if config.recover_hits else threshold)
                    landings = [(event.frame, event.confidence) for event in learned if event.kind == "bounce"]
                    for event in learned:
                        point = track[event.frame]
                        if event.kind == "hit" and point is not None:
                            hits.append(Shot(frame=event.frame, time_s=None, player_id=None, position_px=point.xy,
                                             reversal_deg=None, method="learned", confidence=event.confidence))
                else:
                    hits = shot_candidates(track, frame_width=width, fps=fps) if config.track_players else []
                    landings = [(event.frame, None) for event in detect_bounces(track, frame_height=height, fps=fps)]
                hits = [hit for hit in hits if court_track.calibration_at(start + hit.frame) is not None]
                scenes.append(_SceneEvents(start, track, hits, landings, threshold))

    def build_player_tracks() -> list[list[Player]]:
        with timings.measure("players"):
            return interpolate_players(detections, court_track, count, stride, scene_starts, image_only=True)

    has_players = detector is not None or cached_players is not None

    def accepted_hits(scene: _SceneEvents) -> list[Shot]:
        local_players = player_tracks[scene.start:scene.start + len(scene.track)] if has_players else None
        proposals = scene.hits if event_model is None else [s for s in scene.hits if s.confidence >= HIT_THRESHOLD]
        return plausible_hits(proposals, scene.track, local_players, fps=fps)

    player_tracks: list[list[Player]] = []
    if cached_players is not None:
        player_tracks = [[] for _ in range(count)]
        for frame in cached_players:
            if frame.frame >= count:
                continue
            calibration = court_track.calibration_at(frame.frame)
            for player in frame.players:
                detection = Detection(player.box_px, player.confidence)
                foot = court_foot(detection, calibration) if calibration is not None else None
                if foot is not None or calibration is None:
                    player_tracks[frame.frame].append(Player(
                        player.track_id, detection, foot, far_side=calibration is None and player.player_id == 2,
                    ))
    elif detector is not None:
        timings.set_backend("players", detector.backend)
        if not reference:
            observe(player_anchors)
        player_tracks = build_player_tracks()
        if not reference:
            accepted = sorted(
                ((hit, scene.start + hit.frame) for scene in scenes for hit in accepted_hits(scene)
                 if hit.player_id is not None),
                key=lambda pair: (-float(pair[0].confidence or (pair[0].reversal_deg or 0) / 180), pair[1]),
            )
            forced = hit_keyframes((frame for _, frame in accepted), court_track, player_anchors)
            if forced:
                observe(forced)
                player_tracks = build_player_tracks()

    if detector is not None and reference_court is not None and has_video and not reference:
        gap_frames = config.rally_gap_s * (fps or 30.)
        max_gap = max(1, int(gap_frames) + 1 if config.hit_decoding_round2 else round(gap_frames))
        if not config.hit_decoding_round2:
            last_far_progress = -1

            def read(indices):
                nonlocal last_far_progress
                with timings.video(open_video, config.video, config.fps_override, frame_indices=indices) as (_, frames):
                    for ordinal, (index, frame) in enumerate(zip(indices, frames, strict=True)):
                        if progress is not None and ordinal % 8 == 0 and index > last_far_progress:
                            last_far_progress = index
                            progress("events", .8 * index / count)
                        yield index, frame

            def detect_crop(image, minimum_score, *, scale):
                # Crops run on worker threads inside the stage timed below.
                timings.record_inference("players_far", 1, processed=True)
                return detector.detect(image, minimum_score, scale=scale)

            with timings.measure("players_far"):
                far = recover_far_players(read, detect_crop, court_track, cameras, count, scene_starts,
                                          stride=stride, fps=fps or 30.)
                selected = select_singles_players(player_tracks, clean, scene_starts, max_gap=max_gap, far_crop=True)
                player_tracks = merge_far_players(selected, far, court_track, scene_starts)
            timings.set_backend("players_far", detector.backend)
        else:
            samples = sorted(i for i in far_player_keyframes(clean, count, scene_starts, stride=stride,
                                                            max_gap=max_gap, rally_only=True)
                             if court_track.calibration_at(i) is not None)
            if samples:
                reused = reusable_far_detections(samples, detections, court_track)
                pending = [index for index in samples if index not in reused]
                far = reused.copy()
                if pending:
                    with timings.video(open_video, config.video, config.fps_override, frame_indices=pending) as (_, frames):
                        def selected_frames():
                            for ordinal, (index, frame) in enumerate(zip(pending, frames, strict=True)):
                                if progress is not None and ordinal % 8 == 0:
                                    progress("events", .8 * ordinal / len(pending))
                                yield index, frame

                        def detect_batch(crops):
                            with timings.measure("players_far", len(crops)):
                                timings.record_inference("players_far", len(crops))
                                return detector.detect_far_batch(crops)

                        far.update(sample_rally_far_players(selected_frames(), court_track, detect_batch, clean))
                with timings.measure("players_far"):
                    next_id = max((p.track_id for row in player_tracks for p in row), default=0) + 1
                    far_tracks = interpolate_far_players(far, court_track, count, 2 * RALLY_CROP_STRIDE,
                                                        scene_starts, first_id=next_id)
                    player_tracks = select_singles_players(
                        [a + b for a, b in zip(player_tracks, far_tracks, strict=True)], clean,
                        scene_starts, max_gap=max_gap, far_crop=True,
                    )
                timings.set_backend("players_far", detector.backend)

    with timings.measure("events"):
        can_measure = has_ball and reference_court is not None
        bounces: list[Bounce] | None = [] if can_measure else None
        shots: list[Shot] | None = [] if can_measure and (event_model is not None or has_players) else None
        if not has_players:
            unavailable["players"] = Evidence(method="player_detection", reason=(
                "player_detection_disabled" if not config.track_players else "player_detector_unavailable"))
            if can_measure and shots is None:
                unavailable["shots"] = Evidence(method="hit_detection", reason="event_model_and_player_detector_unavailable")
        rallies = rally_stats = None
        players = _player_frames(player_tracks, court_track, (width, height)) if has_players else None
        if bounces is not None:
            gap_bounces: list[Bounce] = []
            for scene in scenes:
                start, track = scene.start, scene.track
                strokes: list[Stroke] = []
                if shots is not None:
                    if event_model is not None:
                        strokes = decode_strokes(
                            [s for s in scene.hits if s.confidence >= HIT_THRESHOLD], track,
                            player_tracks[start:start + len(track)] if has_players else None,
                            fps=fps, image_size=(width, height), gap_s=config.rally_gap_s,
                            calibration_at=lambda i: court_track.calibration_at(start + i),
                            camera_at=lambda i: cameras.at(start + i),
                            near_rule=config.hit_decoding_round2,
                            untracked_proposals=[s for s in scene.hits
                                                 if scene.proposal_threshold <= s.confidence < HIT_THRESHOLD],
                            recover_hits=config.recover_hits,
                            recovery_proposals=[s for s in scene.hits if s.confidence < HIT_THRESHOLD]
                            if config.recover_hits else (),
                            bounce_frames=[i for i, _ in scene.bounces] if config.recover_hits else (),
                        )
                        strokes = [stroke for stroke in strokes
                                   if court_track.calibration_at(start + stroke.shot.frame) is not None]
                    else:
                        strokes = [Stroke(hit, None, "image_racket_reach") for hit in accepted_hits(scene)]
                    for stroke in strokes:
                        hit = stroke.shot
                        frame = start + hit.frame
                        player = next((p for p in players[frame].players if p.track_id == hit.player_id
                                       and p.foot_m is not None), None) if players is not None else None
                        unverified = player is None
                        confidence = min(hit.confidence or .25, .25) if unverified else hit.confidence
                        shots.append(hit.model_copy(update={
                            "frame": frame, "time_s": frame / fps if fps is not None else None,
                            "player_id": player.rally_player_id if player is not None else None,
                            "hitter_side": ("near" if stroke.side == 1 else "far" if stroke.side == 2 else None),
                            "hitter_evidence": (HitterEvidence(method=stroke.reach_method, distance_m=stroke.reach_m,
                                                original_track_id=hit.player_id) if player is not None else None),
                            "confidence": confidence, "event_evidence": Evidence(
                                method=hit.method, model=event_model_name or ball_model, confidence=confidence,
                                reason=(hit.event_evidence.reason if hit.event_evidence is not None
                                        else "player_data_unavailable" if unverified else None),
                            ),
                        }))
                separation = max(1, round((fps or 30) / 15))
                suppressed = {stroke.shot.frame + offset for stroke in strokes
                              for offset in range(-separation, separation + 1)}
                for local_frame, confidence in scene.bounces:
                    point = track[local_frame]
                    frame = start + local_frame
                    if point is None or local_frame in suppressed:
                        continue
                    segment = court_track.segment_at(frame)
                    in_gap = segment is not None and segment.tracking_gap
                    if not in_gap and not plausible_bounce(point, court_track.calibration_at(frame)):
                        continue
                    method = "learned" if event_model is not None else "heuristic"
                    bounce = Bounce(
                        frame=frame, time_s=frame / fps if fps is not None else None,
                        position_px=point.xy, court_position_m=None, line_call=None,
                        method=method, confidence=confidence,
                        event_evidence=Evidence(method=method, model=event_model_name or ball_model,
                                                confidence=confidence),
                    )
                    if in_gap:
                        gap_bounces.append(measure_bounce(bounce, point, court_track, config.court_kind))
                    else:
                        bounces.append(bounce)
            match_points: list[BallPoint | None] = [None] * count
            for segment in court_track.segments:
                if segment.keyframes:
                    first, stop = segment.start_frame, segment.end_frame + 1
                    match_points[first:stop] = clean[first:stop]
            shots, bounces, rallies, pose_reason = measure_match(
                config.video, match_points, shots, bounces, players, court_track, fps=fps, image_size=(width, height),
                device=device, camera_cuts=scene_starts[1:], court_kind=config.court_kind,
                line_k=config.line_sigma_multiplier, line_floor_m=config.line_uncertainty_m, gap_s=config.rally_gap_s,
                ball_model=ball_model, court_model=court_model_name, default_hand=config.default_hand,
                player_hands=config.player_hands, ball_sigma_calibration=ball_sigma, timings=timings, reference=reference,
                flight_points=clean, flight_peaks=all_peaks,
                contact_detector=(lambda: detector or _detector(config, warnings, reference))
                if has_players and has_video else None,
            )
            if pose_reason is not None:
                warnings.append(pose_reason)
            rally_stats = summarize_rallies(rallies, bounces, calibrated=True)
            if gap_bounces:
                bounces = sorted([*bounces, *gap_bounces], key=lambda bounce: bounce.frame)
            if shots:
                boundaries = sorted({-1, count, *(cut - 1 for cut in scene_starts[1:]), *scene_starts[1:],
                                     *(shot.frame for shot in shots), *(bounce.frame for bounce in bounces)})
                for i, shot in enumerate(shots):
                    at = bisect_left(boundaries, shot.frame)
                    shots[i] = measure_hit_time(shot, clean, fps, (width, height), ball_sigma,
                                                start=boundaries[at - 1] + 1, stop=boundaries[at + 1])
    render_overlay = config.overlay
    if render_overlay and fps is None and config.allow_missing_overlay:
        render_overlay = False
        warnings.append("Overlay unavailable because video FPS is unknown. Supply an FPS override to render it.")
    if not render_overlay:
        unavailable["overlay"] = Evidence(method="overlay", reason="fps_unknown" if config.overlay else "overlay_not_requested")
    report = Analysis(
        video=VideoInfo(filename=config.video.name, width_px=width, height_px=height, frames=count,
                        fps=fps, duration_s=count / fps if fps is not None else None),
        camera_mode=config.camera_mode, analysis_mode=config.analysis_mode, camera_cuts=scene_starts[1:],
        camera_motion=camera_motion,
        court_landmark_fit=config.landmark_fit,
        court=_court_info(reference_court) if reference_court is not None else None,
        court_segments=[_segment_info(segment) for segment in court_track.segments],
        court_visibility=visibility,
        court_kind=config.court_kind, line_uncertainty_m=config.line_uncertainty_m,
        ball_model=cached_ball or (ModelInfo(format=metadata["format"], width_channels=int(metadata["base_channels"]),
                              training_steps=int(metadata.get("steps", 0)), checkpoint_sha256=ball_sha)
                    if model is not None else None),
        player_detector="torchvision.fasterrcnn_mobilenet_v3_large_fpn.COCO_V1" if has_players else None,
        ball=_ball_frames(clean, all_peaks, resting_evidence, ball_sigma, (width, height)) if has_ball else None,
        players=players, shots=shots,
        bounces=bounces, rallies=rallies, rally_stats=rally_stats,
        player_stats=None, line_sigma_multiplier=config.line_sigma_multiplier,
        placement_bins=config.placement_bins, score_options=config.score_options,
        warnings=warnings, overlay="overlay.mp4" if render_overlay else None, unavailable=unavailable,
        numeric_uncertainty=numeric_uncertainty_rules(),
    )
    with timings.measure("events"):
        report = recompute_match(report)
    config.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=config.out) as temporary:
        staging = Path(temporary)
        if render_overlay:
            if progress is not None:
                progress("overlay", 0.0)
            with timings.measure("overlay_render", count):
                draw_overlay(config.video, report, court_track, staging / "overlay.mp4",
                             fps_override=config.fps_override, trail_frames=config.trail_frames, progress=config.progress,
                             timings=timings)
                (staging / "overlay.mp4").replace(config.out / "overlay.mp4")
        if progress is not None:
            progress("saving_analysis", 0.0)
        json_path = staging / "analysis.json"
        json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        json_path.replace(config.out / "analysis.json")
    return report
