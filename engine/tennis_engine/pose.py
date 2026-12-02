"""Offline pose inference on candidate hit frames and shot classification rules."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import torch

from .court import LENGTH_M, NET_Y_M, SERVICE_DISTANCE_M, sidelines
from .players import _iou
from .profiling import NO_TIMINGS, StageTimings
from .schema import Box, Evidence, Hand, PlayerObservation, Point, Shot, ShotClassification
from .video import open_video

POSE_MODEL = "torchvision.keypointrcnn_resnet50_fpn.COCO_V1"
POSE_WEIGHTS_UNAVAILABLE = "pose weights unavailable"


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


class PoseDetector:
    @staticmethod
    def weights_path() -> Path:
        from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights

        weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
        return Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name

    def __init__(self, device: torch.device) -> None:
        from torchvision.models.detection import keypointrcnn_resnet50_fpn

        path = self.weights_path()
        if not path.is_file():
            raise FileNotFoundError(POSE_WEIGHTS_UNAVAILABLE)
        self.device = torch.device("cpu") if device.type == "mps" else device
        model = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=640, max_size=960)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def detect(self, bgr: np.ndarray, player_box: Box) -> Pose | None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, dtype=torch.float32) / 255
        output = self.model([image])[0]
        matches = [(index, _iou(player_box, box)) for index, box in enumerate(output["boxes"].cpu().tolist())]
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
            return tuple(float(value) for value in points[key, :2])

        wrists = (xy(9), xy(10)) if min(logits[[9, 10]]) > 0 else None
        return Pose(xy(head), (xy(5), xy(6)), (xy(11), xy(12)), wrists, min(score, overlap))


def poses_at_shots(
    video: Path, shots: Sequence[Shot], at_hits: dict[int, PlayerObservation], device: torch.device,
    *, timings: StageTimings = NO_TIMINGS, reference: bool = False,
) -> tuple[dict[int, Pose], str | None]:
    if not shots:
        return {}, None
    try:
        if not at_hits:
            return {}, None if PoseDetector.weights_path().is_file() else POSE_WEIGHTS_UNAVAILABLE
        detector = PoseDetector(device)
    except FileNotFoundError:
        return {}, POSE_WEIGHTS_UNAVAILABLE
    except (ImportError, RuntimeError):
        return {}, "pose_inference_unavailable"
    result = {}
    indices = sorted(at_hits)
    options = {} if reference else {"frame_indices": indices}
    with timings.video(open_video, video, **options) as (_, frames):
        pairs = enumerate(frames) if reference else zip(indices, frames)
        for index, image in pairs:
            player = at_hits.get(index)
            if player is not None:
                with timings.measure("pose", 1):
                    pose = detector.detect(image, player.box_px)
                    if pose is not None:
                        result[index] = pose
            if index == indices[-1]:
                break
    return result, None


def serve_hand(pose: Pose, ball: Point) -> Hand | None:
    if pose.wrists_px is None:
        return None
    left, right = (dist(wrist, ball) for wrist in pose.wrists_px)
    scale = max(dist(pose.head_px, pose.torso_px), 1)
    if min(left, right) > .9 * scale or abs(left - right) < .25 * scale:
        return None
    return "left" if left < right else "right"


def classify_shot(
    shot: Shot, pose: Pose | None, player: PlayerObservation | None, *,
    first: bool, bounced: bool, hand: Hand = "right", hand_source="configured_default",
    pose_reason: str | None = None,
) -> ShotClassification:
    def result(kind, reason: str | None = None, confidence: float | None = None):
        return ShotClassification(type=kind, handedness=hand, handedness_source=hand_source,
                                  evidence=Evidence(method="pose_geometry_rules", model=POSE_MODEL,
                                                    confidence=confidence, reason=reason))

    if pose_reason is not None:
        return result("unknown", pose_reason)
    if player is None:
        return result("unknown", "hitter_unavailable")
    if pose is None:
        return result("unknown", "pose_unavailable")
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
    offset = shot.position_px[0] - pose.torso_px[0]
    left, right = pose.shoulders_px
    shoulder_width = dist(left, right)
    # A side-on torso or a central ball does not identify the stroke side.
    axis = right[0] - left[0]
    if abs(axis) < .35 * max(shoulder_width, 1) or abs(offset) < .25 * max(shoulder_width, 1):
        return result("unknown", "contact_side_ambiguous")
    dominant_side = offset * axis > 0 if hand == "right" else offset * axis < 0
    return result("forehand" if dominant_side else "backhand", confidence=confidence)
