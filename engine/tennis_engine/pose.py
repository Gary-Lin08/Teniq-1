"""Offline pose inference on candidate hit frames and shot classification rules."""

import logging
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil, dist, floor, hypot
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch

from .ball import BallPoint
from .court import LENGTH_M, NET_Y_M, SERVICE_DISTANCE_M, sidelines
from .court_track import CourtTrack
from .players import _iou
from .profiling import NO_TIMINGS, StageTimings
from .schema import Box, Evidence, Hand, PlayerObservation, Point, Shot, ShotClassification
from .video import open_video
from .weights_download import cache_path, ensure_weights

POSE_MODEL = "torchvision.keypointrcnn_resnet50_fpn.COCO_V1"
POSE_WEIGHTS_UNAVAILABLE = "pose weights unavailable"
# Torch releases the GIL during CPU inference, and crops are independent.
_POSE_WORKERS = 3
_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pose:
    head_px: Point
    shoulders_px: tuple[Point, Point]  # COCO left, right
    hips_px: tuple[Point, Point]
    wrists_px: tuple[Point, Point] | None
    confidence: float

    @property
    def torso_px(self) -> Point:
        return tuple(sum(values) / 4 for values in zip(*self.shoulders_px, *self.hips_px))

    @property
    def scale(self) -> float:
        return max(dist(self.head_px, self.torso_px), 1.)


def pose_url() -> str:
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights

    return KeypointRCNN_ResNet50_FPN_Weights.COCO_V1.url


def ensure_pose_weights() -> Path:
    """Download the COCO keypoint model into the Torch cache if it is absent; return its path."""
    return ensure_weights([pose_url()])[0]


class PoseDetector:
    @staticmethod
    def weights_path() -> Path:
        return cache_path(pose_url())

    def __init__(self, device: torch.device) -> None:
        from torchvision.models.detection import keypointrcnn_resnet50_fpn

        path = self.weights_path()
        if not path.is_file():
            raise FileNotFoundError(POSE_WEIGHTS_UNAVAILABLE)
        self.device = torch.device("cpu") if device.type == "mps" else device
        # TorchVision resizes each source crop before running the network.
        model = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=384, max_size=640)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()
        self.backend = "torchvision"

    def use_coreml_backbone(self, package: Path) -> None:
        """Replace the CPU ResNet-50 FPN backbone with a float32 Core ML export."""
        from .coreml import CoreMLBackbone

        if self.device.type != "cpu":
            raise ValueError("The Core ML pose backbone replaces the CPU model")
        self.model.backbone = CoreMLBackbone("pose", package, self.weights_path(), self.model.backbone)
        self.backend = "coreml"

    @torch.inference_mode()
    def detect(self, bgr: np.ndarray, player_box: Box) -> Pose | None:
        left, top, right, bottom = player_box
        height, width = bgr.shape[:2]
        pad = .35 * (bottom - top)
        x1, y1 = max(0, floor(left - pad)), max(0, floor(top - pad))
        x2, y2 = min(width, ceil(right + pad)), min(height, ceil(bottom + pad))
        if min(right - left, bottom - top, x2 - x1, y2 - y1) <= 0:
            return None
        rgb = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, dtype=torch.float32) / 255
        output = self.model([image])[0]
        target = left - x1, top - y1, right - x1, bottom - y1
        matches = [(index, _iou(target, box)) for index, box in enumerate(output["boxes"].cpu().tolist())]
        if not matches:
            return None
        index, overlap = max(matches, key=lambda item: item[1])
        score = float(output["scores"][index])
        if overlap < .35 or score < .65:
            return None
        points = output["keypoints"][index].cpu().numpy()
        logits = output["keypoints_scores"][index].cpu().numpy()
        head = max(range(5), key=lambda item: logits[item])
        if min(logits[[head, 5, 6, 11, 12]]) <= 0:
            return None

        def xy(key: int) -> Point:
            x, y = points[key, :2]
            return float(x) + x1, float(y) + y1

        wrists = (xy(9), xy(10)) if min(logits[[9, 10]]) > 0 else None
        return Pose(xy(head), (xy(5), xy(6)), (xy(11), xy(12)), wrists, min(score, overlap))


def poses_at_shots(
    video: Path, requests: dict[int, dict[int, Box]], device: torch.device,
    *, timings: StageTimings = NO_TIMINGS, reference: bool = False,
) -> tuple[dict[int, dict[int, Pose]], str | None]:
    if not requests:
        return {}, None
    try:
        detector = PoseDetector(device)
    except FileNotFoundError:
        return {}, POSE_WEIGHTS_UNAVAILABLE
    except (ImportError, RuntimeError):
        return {}, "pose_inference_unavailable"
    package = PoseDetector.weights_path().with_suffix(".mlpackage")
    if not reference and package.is_dir():
        # A float32 Core ML backbone exported next to the weights runs on the
        # GPU. Poses agree with the CPU backbone to float rounding.
        try:
            detector.use_coreml_backbone(package)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            _log.warning("Could not load Core ML pose package %s. Using Torch. %s", package, exc)
    timings.set_backend("pose", detector.backend)
    result: dict[int, dict[int, Pose]] = {}
    by_frame: dict[int, list[tuple[int, Box]]] = {}
    for contact, samples in requests.items():
        for frame, box in samples.items():
            by_frame.setdefault(frame, []).append((contact, box))
    if not by_frame:
        return {}, None
    indices = sorted(by_frame)
    options = {} if reference else {"frame_indices": indices}
    inferred: dict[tuple[int, Box], Future] = {}
    order: list[tuple[int, int, Box]] = []
    with ThreadPoolExecutor(max_workers=_POSE_WORKERS, thread_name_prefix="pose") as pool:
        with timings.video(open_video, video, **options) as (_, frames):
            pairs = enumerate(frames) if reference else zip(indices, frames)
            # Bound the decoded frames held by queued crops.
            in_flight: deque[Future] = deque()
            for index, image in pairs:
                for contact, box in by_frame.get(index, ()):
                    if (index, box) not in inferred:
                        inferred[index, box] = future = pool.submit(detector.detect, image, box)
                        in_flight.append(future)
                    order.append((contact, index, box))
                while len(in_flight) > 2 * _POSE_WORKERS:
                    in_flight.popleft().result()
                if index == indices[-1]:
                    break
        for contact, index, box in order:
            with timings.measure("pose", 1):
                pose = inferred[index, box].result()
                if pose is not None:
                    result.setdefault(contact, {})[index - contact] = pose
    return result, None


def serve_hand(pose: Pose, ball: Point) -> Hand | None:
    if pose.wrists_px is None:
        return None
    left, right = (dist(wrist, ball) for wrist in pose.wrists_px)
    scale = pose.scale
    if min(left, right) > .9 * scale or abs(left - right) < .25 * scale:
        return None
    return "left" if left < right else "right"


def ball_contact_reason(
    shot: Shot, box: Box, points: Sequence[BallPoint | None], court: CourtTrack,
    *, start: int, stop: int, fps: float,
) -> str | None:
    """Reject low vertical rebounds and require measured outgoing ball movement."""
    _, top, _, bottom = box
    height = bottom - top
    if height <= 0:
        return "racket_contact_unresolved"
    window = max(3, round(.23 * fps))
    calibration = court.calibration_at(shot.frame)

    def samples(first: int, end: int) -> list[tuple[int, Point]]:
        result = []
        for frame in range(max(start, first), min(stop, end)):
            ball = points[frame]
            if ball is None or ball.interpolated:
                continue
            xy = ball.xy
            view = court.calibration_at(frame) if calibration is not None else None
            if view is not None and view is not calibration:
                ground = view.project(xy)
                warped = calibration.unproject(ground) if ground is not None else None
                if warped is not None:
                    xy = warped
            result.append((frame, xy))
        return result

    after = samples(shot.frame + 1, shot.frame + window + 1)
    if len(after) < 2 or after[0][0] - shot.frame > max(2, round(.13 * fps)):
        return "outgoing_flight_unavailable"

    # Slopes between measured samples do not require trusting the contact-frame
    # peak. Retain the sign to recognize a descent followed by a vertical rebound.
    def velocity(leg: list[tuple[int, Point]]) -> Point:
        return tuple(median((b[axis] - a[axis]) * fps / (j - i)
                            for (i, a), (j, b) in zip(leg, leg[1:])) for axis in (0, 1))

    vx, vy = velocity(after)
    if hypot(vx, vy) < .55 * height:
        return "outgoing_flight_unavailable"
    if shot.position_px[1] >= top + .79 * height and vy < 0 and abs(vx) < .28 * abs(vy):
        before = samples(shot.frame - window, shot.frame)
        if len(before) >= 2:
            ux, uy = velocity(before)
            if uy > 0 and abs(ux) < .28 * uy:
                return "low_vertical_rebound"
    return None


def groundstroke_hand(shot: Shot, pose: Pose, swing: dict[int, Pose]) -> Hand | None:
    """Vote only on one clearly nearer wrist with a distinct swing excursion."""
    if pose.wrists_px is None or shot.position_px[1] < pose.head_px[1]:
        return None
    left, right = [dist(wrist, shot.position_px) / pose.scale for wrist in pose.wrists_px]
    if min(left, right) > 1.35 or abs(left - right) < .45:
        return None
    follow = [sample for offset, sample in sorted(swing.items()) if offset > 0 and sample.wrists_px is not None]
    if not follow:
        return None
    last = follow[-1]
    axis = pose.shoulders_px[1][0] - pose.shoulders_px[0][0]
    follow_axis = last.shoulders_px[1][0] - last.shoulders_px[0][0]
    if abs(axis) < .25 * pose.scale or abs(follow_axis) < .25 * last.scale or axis * follow_axis <= 0:
        return None

    def relative(sample: Pose, wrist: int) -> Point:
        return tuple((p - o) / sample.scale for p, o in zip(sample.wrists_px[wrist], sample.torso_px))

    active = int(right < left)
    travel = [dist(relative(pose, wrist), relative(last, wrist)) for wrist in (0, 1)]
    if travel[active] >= .75 and travel[active] - travel[1 - active] >= .65:
        return "right" if active else "left"
    return None


def _stroke_side(shot: Shot, pose: Pose, hand: Hand, swing: dict[int, Pose] | None, axis: float) -> bool | None:
    offset = (shot.position_px[0] - pose.torso_px[0]) / pose.scale
    if not axis:
        return None
    if swing is not None:
        # A reliable cross-body swing starts laterally and finishes on the
        # other side. Use it when the event falls late and the ball is central.
        # Check the shoulder ordering at the ends before treating the wrist
        # labels as a continuous anatomical limb.
        wrist = int(hand == "right")
        path = {frame: (sample.wrists_px[wrist][0] - sample.torso_px[0]) / sample.scale
                for frame, sample in sorted(swing.items()) if sample.wrists_px is not None}
        before, after = [i for i in path if i < 0], [i for i in path if i > 0]
        side = None
        if before and after:
            start, end = before[0], after[-1]
            if (all((swing[i].shoulders_px[1][0] - swing[i].shoulders_px[0][0]) * axis > 0
                    for i in (start, end))
                    and abs(path[start]) >= .55 and abs(path[end]) >= .28 and path[start] * path[end] < 0):
                side = path[start] > 0
        if abs(offset) < .30:
            if side is None:
                return None
            offset = 1. if side else -1.
        elif side is not None and (offset > 0) != side:
            return None
        elif len(path) < 2 or max(path.values()) - min(path.values()) < .40:
            return None
    elif abs(offset) < .30:
        return None
    return offset * axis > 0 if hand == "right" else offset * axis < 0


def classify_shot(
    shot: Shot, pose: Pose | None, player: PlayerObservation | None, *,
    first: bool, bounced: bool, hand: Hand = "right", hand_source="configured_default",
    pose_reason: str | None = None, contact_reason: str | None = None,
    swing: dict[int, Pose] | None = None, right_direction: float | None = None,
) -> ShotClassification:
    def result(kind, reason: str | None = None, confidence: float | None = None):
        return ShotClassification(type=kind, handedness=hand, handedness_source=hand_source,
                                  evidence=Evidence(method="pose_geometry_rules", model=POSE_MODEL,
                                                    confidence=confidence, reason=reason))

    if contact_reason is not None:
        return result("unknown", contact_reason)
    if pose_reason is not None:
        return result("unknown", pose_reason)
    if player is None:
        return result("unknown", "hitter_unavailable")
    if pose is None:
        return result("unknown", "pose_unavailable")
    if pose.wrists_px is not None and min(dist(w, shot.position_px) for w in pose.wrists_px) > 1.90 * pose.scale:
        return result("unknown", "racket_contact_unresolved")
    confidence = min(item for item in (player.confidence, pose.confidence, shot.confidence) if item is not None)
    x, y = player.foot_m
    above_head = shot.position_px[1] < pose.head_px[1]
    if above_head:
        if first and (y <= 0 or y >= LENGTH_M):
            return result("serve", confidence=confidence)
        if not first:
            return result("overhead", confidence=confidence)
        return result("unknown", "first_high_contact_ambiguous")
    left_line, right_line = sidelines("singles")
    if not first and not bounced and left_line <= x <= right_line and abs(y - NET_Y_M) <= SERVICE_DISTANCE_M:
        return result("volley", confidence=confidence)
    left, right = pose.shoulders_px
    shoulders = (right[0] - left[0]) / pose.scale
    # Court-facing lateral direction resolves flipped COCO labels at contact.
    # The swing can corroborate lateral contact even when the shoulders overlap.
    axis = right_direction if right_direction is not None else shoulders if abs(shoulders) >= .25 else 0.
    if swing is not None and hand_source == "configured_default":
        observed = groundstroke_hand(shot, pose, swing)
        if observed is not None and observed != hand:
            return result("unknown", "handedness_ambiguous")
    dominant_side = _stroke_side(shot, pose, hand, swing, axis)
    if dominant_side is None:
        return result("unknown", "contact_side_ambiguous")
    return result("forehand" if dominant_side else "backhand", confidence=confidence)
