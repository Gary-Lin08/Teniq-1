"""Versioned local analysis contract. A null field denotes unavailable evidence."""

from math import isclose
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_serializer, model_validator

Point = tuple[float, float]
Matrix2 = tuple[Point, Point]
Box = tuple[float, float, float, float]
Matrix3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
CourtKind = Literal["singles", "doubles"]
CameraMode = Literal["fixed", "moving", "handheld"]
AnalysisMode = Literal["accurate", "fast"]
LineCall = Literal["in", "out", "uncertain"]
EventMethod = Literal["heuristic", "learned"]
ShotType = Literal["serve", "forehand", "backhand", "volley", "overhead", "unknown"]
Hand = Literal["right", "left"]
EndReason = Literal["tracking_gap", "out_bounce", "second_bounce", "net", "video_end", "camera_cut",
                    "next_serve", "serve_fault", "double_fault", "serve_let"]


class EngineModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Evidence(EngineModel):
    method: str
    model: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    reason: str | None = None


class MeasurementUncertainty(EngineModel):
    """A scalar interval, a joint ellipse, or the reason coverage is unavailable."""

    method: str
    scope: str | None = None
    level: float | None = Field(default=None, gt=0, lt=1)
    interval: Point | None = None
    covariance: Matrix2 | None = None
    ellipse_radius: PositiveFloat | None = None
    model_sigma: PositiveFloat | tuple[PositiveFloat, PositiveFloat] | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def validate_region(self) -> "MeasurementUncertainty":
        ellipse = self.covariance is not None and self.ellipse_radius is not None
        if (self.covariance is None) != (self.ellipse_radius is None):
            raise ValueError("An ellipse requires covariance and radius")
        if self.covariance is not None:
            (xx, xy), (yx, yy) = self.covariance
            if not isclose(xy, yx, rel_tol=1e-9, abs_tol=1e-12) or xx <= 0 or yy <= 0 or xy * yx >= xx * yy:
                raise ValueError("Ellipse covariance must be symmetric positive definite")
        if self.interval is not None and (ellipse or self.interval[0] > self.interval[1]):
            raise ValueError("Expected one ordered scalar interval or one ellipse")
        if self.level is None:
            if self.reason is None or ellipse or self.interval is not None:
                raise ValueError("Coverage unavailable requires a reason")
        elif self.scope is None or self.reason is not None or not (ellipse or self.interval is not None):
            raise ValueError("A region with stated coverage requires a scope")
        return self


class FlightInlier(EngineModel):
    frame: int = Field(ge=0)
    position_px: Point


class FlightReview(EngineModel):
    first_frame: int = Field(ge=0)
    path_m: list[tuple[float, float, float]]
    incoming: list[FlightInlier]
    rebound: list[FlightInlier] = Field(default_factory=list)
    fitted_through_frame: int = Field(ge=0)
    predicted_ground_frame: float | None = Field(default=None, ge=0)


class ShotSpeed(EngineModel):
    kind: Literal["average_horizontal", "launch"] = "average_horizontal"
    range_kmh: tuple[float, float] | None = None
    contact_ground_m: Point | None = None
    contact_height_band_m: tuple[float, float] | None = None
    bounce_frame: int | None = None
    uncertainty_reason: str | None = None
    evidence: Evidence
    contact_height_m: float | None = None
    average_to_bounce_kmh: float | None = None
    average_to_bounce_range_kmh: tuple[float, float] | None = None
    average_to_bounce_evidence: Evidence | None = None
    bounce_position_m: Point | None = None
    net_clearance_m: float | None = None
    detections: int | None = Field(default=None, ge=0)
    detections_before: int | None = Field(default=None, ge=0)
    associated_inliers: int | None = Field(default=None, ge=0)
    rebound_inliers: int | None = Field(default=None, ge=0)
    flight_review: FlightReview | None = None
    untracked_detections: int | None = Field(default=None, ge=0)
    outlier_detections: int | None = Field(default=None, ge=0)
    resting_detections: int | None = Field(default=None, ge=0)
    span_s: float | None = Field(default=None, ge=0)
    reprojection_rms_px: float | None = Field(default=None, ge=0)
    scaled_reprojection_rms_px: float | None = Field(default=None, ge=0)
    speed_uncertainty: MeasurementUncertainty | None = None
    bounce_position_uncertainty: MeasurementUncertainty | None = None
    net_clearance_uncertainty: MeasurementUncertainty | None = None
    peak_height_m: float | None = None
    peak_height_uncertainty: MeasurementUncertainty | None = None


class ShotSpin(EngineModel):
    kind: Literal["topspin", "backspin", "sidespin"] | None = None
    range_rpm: tuple[float, float] | None = None
    axis_court_xyz: tuple[float, float, float] | None = None
    evidence: Evidence
    rate_uncertainty: MeasurementUncertainty | None = None


class HitterEvidence(Evidence):
    original_track_id: PositiveInt
    distance_m: float | None = Field(default=None, ge=0)


class BounceTrajectory(EngineModel):
    position_m: Point
    time_s: float = Field(ge=0)
    covariance_m2: tuple[Point, Point]
    evidence: Evidence
    time_uncertainty: MeasurementUncertainty | None = None
    position_uncertainty: MeasurementUncertainty | None = None


class ShotClassification(EngineModel):
    type: ShotType
    handedness: Hand | None = None
    handedness_source: Literal["observed_serve", "observed_swing", "configured_default", "configured_player"] | None = None
    evidence: Evidence

    @property
    def serve_status_unresolved(self) -> bool:
        return self.type == "unknown" and self.evidence.reason not in (
            "contact_side_ambiguous", "handedness_ambiguous",
        )


class LineMeasurement(EngineModel):
    context: Literal["serve", "rally", "unknown"]
    context_reason: str | None = None
    service_box_m: tuple[float, float, float, float] | None = None  # left, right, top, bottom
    signed_distance_m: float | None = None
    sigma_m: float | None = Field(default=None, ge=0)
    ball_sigma_px: float | None = Field(default=None, ge=0)
    court_rms_px: float | None = Field(default=None, ge=0)
    evidence: Evidence
    localization_evidence: Evidence | None = None
    timing_sigma_s: float | None = Field(default=None, ge=0)
    signed_distance_uncertainty: MeasurementUncertainty | None = None


class RallyOverride(EngineModel):
    winner_player_id: PositiveInt | None = None
    server_player_id: PositiveInt | None = None
    evidence: Evidence = Field(default_factory=lambda: Evidence(method="user"))


class ScoreOptions(EngineModel):
    no_ad: bool = False
    sets_to_win: int = Field(default=2, ge=1)
    initial_server_player_id: PositiveInt | None = None


class ScoreSnapshot(EngineModel):
    sets: tuple[int, int]
    games: tuple[int, int]
    points: tuple[int, int]
    point_labels: tuple[str, str]
    completed_sets: list[tuple[int, int]]
    tiebreak: bool
    server_player_id: PositiveInt | None
    server_reason: str | None = None
    ends_swapped: bool
    match_winner_player_id: PositiveInt | None


class ScoreEntry(EngineModel):
    rally_id: PositiveInt
    end_frame: int
    after: ScoreSnapshot | None
    evidence: Evidence


class MatchScore(EngineModel):
    player_ids: tuple[PositiveInt, PositiveInt] | None
    timeline: list[ScoreEntry]
    evidence: Evidence


class Sample(EngineModel):
    n: int = Field(ge=0)
    value: float | None = None
    range: tuple[float, float] | None = None
    evidence: Evidence
    value_uncertainty: MeasurementUncertainty | None = None


class Distribution(EngineModel):
    n: int = Field(ge=0)
    counts: dict[str, int] | None = None
    evidence: Evidence


class PlacementGrid(EngineModel):
    n: int = Field(ge=0)
    bounds_m: tuple[float, float, float, float]
    bins: tuple[PositiveInt, PositiveInt]
    counts: list[list[int]] | None = None
    evidence: Evidence


class MatchPlayerStats(EngineModel):
    shots_by_type: Distribution
    average_speed_kmh: Sample
    max_speed_kmh: Sample
    first_serve_in_pct: Sample
    second_serve_in_pct: Sample
    winners: Sample
    errors: Sample
    forced_errors: Sample
    unforced_errors: Sample
    serve_placement: PlacementGrid
    groundstroke_placement: PlacementGrid
    depth: Distribution
    rally_length: Distribution


class VideoInfo(EngineModel):
    filename: str
    width_px: PositiveInt
    height_px: PositiveInt
    frames: PositiveInt
    fps: PositiveFloat | None
    duration_s: PositiveFloat | None


class CourtInfo(EngineModel):
    source: Literal["hough", "manual", "learned", "geometric"]
    corner_lines: CourtKind
    corners_px: tuple[Point, Point, Point, Point]
    image_to_court: Matrix3
    court_to_image: Matrix3
    support_polygon_px: Annotated[tuple[Point, ...], Field(min_length=3)] | None = None

    @model_serializer(mode="wrap")
    def omit_unavailable_support(self, serialize):
        data = serialize(self)
        if self.support_polygon_px is None:
            data.pop("support_polygon_px", None)
        return data


class CourtAlignmentInfo(EngineModel):
    median_px: float = Field(ge=0)
    within_4px: float = Field(ge=0, le=1)
    visible_samples: int = Field(ge=0)


WarpRow = Annotated[tuple[float, ...], Field(min_length=8, max_length=8)]


class CourtReprojectionInfo(EngineModel):
    rms_px: float = Field(ge=0)
    paint_rms_px: float = Field(ge=0)
    jitter_rms_px: float = Field(ge=0)
    warp_factor: tuple[WarpRow, ...] = Field(min_length=8, max_length=8)


class CourtKeyframeInfo(CourtInfo):
    frame: int = Field(ge=0)
    alignment: CourtAlignmentInfo | None = None
    reprojection: CourtReprojectionInfo | None = None

    @model_serializer(mode="wrap")
    def omit_unavailable_reprojection(self, serialize):
        data = serialize(self)
        if self.reprojection is None:
            data.pop("reprojection", None)
        if self.support_polygon_px is None:
            data.pop("support_polygon_px", None)
        return data


class CourtQuality(EngineModel):
    accepted_fits: int = Field(default=0, ge=0)
    median_inlier_rms_px: float | None = Field(default=None, ge=0)
    median_alignment_px: float | None = Field(default=None, ge=0)
    median_alignment_within_4px: float | None = Field(default=None, ge=0, le=1)
    tracking_gap: bool | None = None


class CourtSegmentInfo(EngineModel):
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    keyframes: list[CourtKeyframeInfo]
    quality: CourtQuality

    @model_validator(mode="after")
    def ordered_frames(self) -> "CourtSegmentInfo":
        frames = [item.frame for item in self.keyframes]
        if self.end_frame < self.start_frame or frames != sorted(set(frames)):
            raise ValueError("Unordered court segment bounds or keyframes")
        if frames and (frames[0] != self.start_frame or frames[-1] > self.end_frame
                       or (len(frames) > 1 and frames[-1] != self.end_frame)):
            raise ValueError("Court keyframes must bound the calibrated frame range")
        return self


class ModelInfo(EngineModel):
    format: str
    width_channels: PositiveInt
    training_steps: int = Field(ge=0)
    checkpoint_sha256: str | None = None


class CourtVisibility(EngineModel):
    verdict: Literal["visible", "not_visible", "fit_rejected"]
    calibrated_fraction: float = Field(ge=0, le=1)


class CourtLandmarkFit(EngineModel):
    frame: int = Field(ge=0)
    landmarks_px: dict[str, Point]
    reprojection_rms_px: float = Field(ge=0)
    line_agreement: bool
    line_support: float = Field(ge=0, le=1)


class BallPeak(EngineModel):
    position_px: Point
    confidence: float | None = Field(default=None, ge=0, le=1)


class BallFrame(EngineModel):
    frame: int = Field(ge=0)
    position_px: Point | None = None
    interpolated_position_px: Point | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    quality: float | None = Field(default=None, ge=0, le=1)
    trajectory_residual_px: float | None = Field(default=None, ge=0)
    candidate_peaks: list[BallPeak] | None = None
    resting_ball: list[BallPeak] | None = None
    position_uncertainty: MeasurementUncertainty | None = None


class PlayerObservation(EngineModel):
    track_id: PositiveInt
    box_px: Box
    foot_m: Point | None
    confidence: float = Field(ge=0, le=1)
    player_id: PositiveInt | None = None
    foot_uncertainty: MeasurementUncertainty | None = None

    @property
    def rally_player_id(self) -> int:
        return self.player_id or self.track_id


class PlayerFrame(EngineModel):
    frame: int = Field(ge=0)
    players: list[PlayerObservation]


class Shot(EngineModel):
    frame: int = Field(ge=0)
    time_s: float | None
    player_id: PositiveInt | None
    position_px: Point
    reversal_deg: float | None = Field(ge=0, le=180)
    speed_kmh: float | None = None
    method: EventMethod = "heuristic"
    confidence: float | None = Field(default=None, ge=0, le=1)
    event_evidence: Evidence | None = None
    classification: ShotClassification | None = None
    speed: ShotSpeed | None = None
    hitter_evidence: HitterEvidence | None = None
    hitter_side: Literal["near", "far"] | None = None
    spin_rpm: float | None = None
    spin: ShotSpin | None = None
    sidespin_rpm: float | None = None
    sidespin: ShotSpin | None = None
    subframe_time_s: float | None = Field(default=None, ge=0)
    time_uncertainty: MeasurementUncertainty | None = None


class Bounce(EngineModel):
    frame: int = Field(ge=0)
    time_s: float | None
    position_px: Point
    court_position_m: Point | None
    line_call: LineCall | None
    method: Literal["heuristic", "learned", "trajectory_3d"] = "heuristic"
    confidence: float | None = Field(default=None, ge=0, le=1)
    event_evidence: Evidence | None = None
    measurement: LineMeasurement | None = None
    trajectory: BounceTrajectory | None = None
    time_uncertainty: MeasurementUncertainty | None = None
    court_position_uncertainty: MeasurementUncertainty | None = None


class Rally(EngineModel):
    rally_id: PositiveInt
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    duration_s: float | None
    shot_frames: list[int] | None
    bounce_frames: list[int]
    end_reason: EndReason
    winner_player_id: PositiveInt | None = None
    model_winner_player_id: PositiveInt | None = None
    model_server_player_id: PositiveInt | None = None
    server_player_id: PositiveInt | None = None
    winner_evidence: Evidence | None = None
    server_evidence: Evidence | None = None
    end_evidence: Evidence | None = None
    model_server_evidence: Evidence | None = None
    model_winner_evidence: Evidence | None = None
    model_loser_player_id: PositiveInt | None = None
    terminal_shot_frame: int | None = None
    serve_frames: list[int] = Field(default_factory=list)
    serve_results: list[Literal["in", "fault", "let", "unknown"]] = Field(default_factory=list)
    participant_ids: list[PositiveInt] = Field(default_factory=list)
    play_intervals: list[tuple[int, int]] = Field(default_factory=list)


class RallyStats(EngineModel):
    rally_id: PositiveInt
    shots: int | None
    bounces: int
    in_bounces: int | None
    out_bounces: int | None
    uncertain_bounces: int | None


class PlayerStats(EngineModel):
    track_id: PositiveInt
    observed_frames: PositiveInt
    detected_shots: int | None
    detected_rallies_with_shot: int | None
    match: MatchPlayerStats | None = None


class Analysis(EngineModel):
    schema_version: Literal["tennis-engine.analysis.v3"] = "tennis-engine.analysis.v3"
    video: VideoInfo
    camera_mode: CameraMode | None = None
    analysis_mode: AnalysisMode = "accurate"
    camera_cuts: list[int] | None = None
    camera_motion: bool | None = None
    synthetic_demo: bool = False
    court: CourtInfo | None
    court_segments: list[CourtSegmentInfo] = Field(default_factory=list)
    court_visibility: CourtVisibility | None = None
    court_landmark_fit: CourtLandmarkFit | None = None
    court_kind: CourtKind
    line_uncertainty_m: float = Field(ge=0)
    ball_model: ModelInfo | None
    player_detector: str | None
    ball: list[BallFrame] | None
    players: list[PlayerFrame] | None
    shots: list[Shot] | None
    bounces: list[Bounce] | None
    rallies: list[Rally] | None
    rally_stats: list[RallyStats] | None
    player_stats: list[PlayerStats] | None
    warnings: list[str] = Field(default_factory=list)
    overlay: str | None = None
    line_sigma_multiplier: float = Field(default=1.96, gt=0)
    score_options: ScoreOptions = Field(default_factory=ScoreOptions)
    score: MatchScore | None = None
    rally_overrides: dict[PositiveInt, RallyOverride] = Field(default_factory=dict)
    placement_bins: tuple[PositiveInt, PositiveInt] = (8, 12)
    rally_length: Distribution | None = None
    unavailable: dict[str, Evidence] = Field(default_factory=dict)
    numeric_uncertainty: dict[str, str] | None = None


    @model_validator(mode="before")
    @classmethod
    def read_legacy(cls, raw: Any) -> Any:
        if not isinstance(raw, dict) or raw.get("schema_version") not in (
            "tennis-engine.analysis.v1", "tennis-engine.analysis.v2",
        ):
            return raw
        migrated = {**raw, "schema_version": "tennis-engine.analysis.v3"}
        if (raw["schema_version"].endswith(".v1") and isinstance(raw.get("court"), dict)
                and isinstance(raw.get("video"), dict)):
            video = VideoInfo.model_validate(raw["video"])
            migrated["court_segments"] = [{
                "start_frame": 0, "end_frame": video.frames - 1,
                "keyframes": [{**raw["court"], "frame": 0}], "quality": {},
            }]
        for key in ("shots", "bounces", "rallies"):
            if raw.get(key) is None:
                continue
            if key == "rallies":
                migrated[key] = [{**item, "model_winner_player_id": item.get("winner_player_id"),
                                  "model_winner_evidence": {"method": "legacy",
                                      "reason": "winner_unavailable" if item.get("winner_player_id") is None else None}}
                                 for item in raw[key]]
            else:
                migrated[key] = [{**item, "event_evidence": {"method": item.get("method", "heuristic"),
                    "confidence": item.get("confidence"), "reason": "legacy_model_metadata_unavailable"}}
                    for item in raw[key]]
        return migrated

    @model_validator(mode="after")
    def validate_court_segments(self) -> "Analysis":
        previous = -1
        for segment in self.court_segments:
            if segment.start_frame <= previous or segment.end_frame >= self.video.frames:
                raise ValueError("Court segments must be ordered, disjoint and within video bounds")
            previous = segment.end_frame
        return self
