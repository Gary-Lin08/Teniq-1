"""Court-relative singles player selection and short-term IoU tracking."""

import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
from itertools import islice
from math import dist
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import torch

from .weights_download import ensure_weights

from .ball import BallPoint, Point
from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, Calibration
from .court_track import CourtTrack

Box = tuple[float, float, float, float]
PLAYER_STRIDE = 15
PLAYER_SHORT_SIDE = 480
PLAYER_SCORE = .35
FAR_PLAYER_STRIDE = 3
FAR_PLAYER_HEIGHT_PX = 120
RALLY_CROP_STRIDE = 5
FAR_CROP_SIZE = (384, 160)
FAR_CROP_BATCH = 4
FORCED_FRACTION = .50
SIDELINE_MARGIN_M = 4.
BASELINE_MARGIN_M = 8.


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float

    @property
    def feet(self) -> Point:
        x1, _, x2, y2 = self.box
        return (x1 + x2) / 2, y2


@dataclass(frozen=True)
class Player:
    track_id: int
    detection: Detection
    foot_m: Point | None
    far_side: bool = False


def court_foot(detection: Detection, court: Calibration) -> Point | None:
    xy = detection.feet
    denominator = court.image_to_court[2]
    # Reject points across the vanishing line even if the divide returns a finite point.
    if (denominator @ (*xy, 1.)) * (denominator @ (*court.corners_px[0], 1.)) <= 0:
        return None
    foot = court.project(xy)
    if foot is None:
        return None
    x, y = foot
    if (-SIDELINE_MARGIN_M <= x <= DOUBLES_WIDTH_M + SIDELINE_MARGIN_M
            and -BASELINE_MARGIN_M <= y <= LENGTH_M + BASELINE_MARGIN_M):
        return foot
    return None


def detector_url() -> str:
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights

    return FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1.url


def ensure_detector_weights() -> Path:
    """Download the COCO person detector into the Torch cache if it is absent; return its path."""
    return ensure_weights([detector_url()])[0]


def detector_weights_cache() -> Path:
    """Where TorchVision keeps the official COCO person detector weights."""
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights

    name = Path(urlparse(FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1.url).path).name
    return Path(torch.hub.get_dir()) / "checkpoints" / name


class _CoreMLBackbone(torch.nn.Module):
    """Run the detector's MobileNetV3-FPN features through Core ML in float32.

    Inputs outside the exported shape range use the original Torch backbone.
    """

    def __init__(self, package: Path, weights_path: Path, fallback: torch.nn.Module) -> None:
        super().__init__()
        import coremltools as ct

        from .coreml import PLAYER_BATCH_RANGE, PLAYER_FEATURES, PLAYER_INPUT_RANGE

        model = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        metadata = model.user_defined_metadata
        if (metadata.get("tennis_engine_model") != "players" or metadata.get("compute_precision") != "float32"
                or json.loads(metadata.get("features", "[]")) != list(PLAYER_FEATURES)):
            raise ValueError("Expected a tennis-engine player detector Core ML export")
        with weights_path.open("rb") as checkpoint:
            if file_digest(checkpoint, "sha256").hexdigest() != metadata.get("checkpoint_sha256"):
                raise ValueError("Core ML package was exported from different detector weights")
        self.coreml = model
        self.fallback = fallback
        self.out_channels = fallback.out_channels
        self._features = PLAYER_FEATURES
        self._batch = PLAYER_BATCH_RANGE
        self._size = PLAYER_INPUT_RANGE
        # Calls arrive from several detector threads. One at a time keeps
        # the Core ML proxy single-threaded; the GPU serializes them anyway.
        self._lock = threading.Lock()

    def forward(self, images: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        batch, _, height, width = images.shape
        low, high = self._size
        if not (self._batch[0] <= batch <= self._batch[1] and low <= height <= high and low <= width <= high):
            return self.fallback(images)
        inputs = {"images": np.ascontiguousarray(images.numpy(), dtype=np.float32)}
        with self._lock:
            outputs = self.coreml.predict(inputs)
        return OrderedDict((name, torch.from_numpy(np.asarray(outputs[f"features_{name}"], dtype=np.float32)))
                           for name in self._features)

    def __deepcopy__(self, memo: dict) -> "_CoreMLBackbone":
        # Thread copies of the detector share one Core ML model.
        return self


class PersonDetector:
    """Load official COCO weights from the Torch cache or an explicit local path."""

    def __init__(
        self, device: torch.device, weights_path: Path | None = None, *, download: bool = False,
        short_side: int = 0,
    ) -> None:
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_fpn,
        )

        # Use the CPU detector on Apple Silicon to match the reference backend.
        self.device = torch.device("cpu") if device.type == "mps" else device
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        if weights_path is None and not download:
            weights_path = detector_weights_cache()
            if not weights_path.is_file():
                raise FileNotFoundError("COCO detector weights absent from the Torch cache")
        if weights_path is not None:
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
            model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        else:
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, weights_backbone=None)
            weights_path = detector_weights_cache()
        self.weights_path = weights_path
        self.backend = "torchvision"
        self.model = model.to(self.device).eval()
        # Each call sets the input size on the model. Threads other than the
        # first caller run their own copy so concurrent calls cannot interfere.
        self._owner: int | None = None
        self._copies = threading.local()
        self._copy_lock = threading.Lock()
        self.min_size = model.transform.min_size
        self.max_size = model.transform.max_size
        self.rpn_proposals = model.rpn._post_nms_top_n["testing"]
        self.short_side = short_side
        self.person_class = weights.meta["categories"].index("person")

    def use_coreml_backbone(self, package: Path) -> None:
        """Replace the CPU backbone before any detection runs."""
        if self.device.type != "cpu" or self._owner is not None:
            raise ValueError("The Core ML player backbone replaces an unused CPU detector")
        self.model.backbone = _CoreMLBackbone(package, self.weights_path, self.model.backbone)
        self.backend = "coreml"

    def _thread_model(self) -> torch.nn.Module:
        model = getattr(self._copies, "model", None)
        if model is None:
            with self._copy_lock:
                if self._owner is None:
                    self._owner = threading.get_ident()
                model = self.model if self._owner == threading.get_ident() else deepcopy(self.model)
            self._copies.model = model
        return model

    @torch.inference_mode()
    def detect(self, bgr: np.ndarray, minimum_score: float | None = None, *, scale: float = 1.) -> list[Detection]:
        model = self._thread_model()
        if minimum_score is None:
            minimum_score = PLAYER_SCORE if self.short_side else .65
        # TorchVision maps output boxes back to crop coordinates.
        height, width = bgr.shape[:2]
        if scale != 1.:
            model.transform.min_size = (round(scale * min(height, width)),)
            model.transform.max_size = round(scale * max(height, width))
            model.rpn._post_nms_top_n["testing"] = 160
        else:
            model.transform.min_size = ((min(self.short_side, height, width),)
                                             if self.short_side else self.min_size)
            model.transform.max_size = self.max_size
            model.rpn._post_nms_top_n["testing"] = self.rpn_proposals
        return self._detect_images(model, [bgr], minimum_score)[0]

    def _detect_images(self, model: torch.nn.Module, frames: Sequence[np.ndarray],
                       minimum_score: float) -> list[list[Detection]]:
        images = []
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, dtype=torch.float32) / 255
            images.append(image)
        results = []
        for output in model(images):
            people = (output["labels"] == self.person_class) & (output["scores"] >= minimum_score)
            boxes = output["boxes"][people].cpu().tolist()
            scores = output["scores"][people].cpu().tolist()
            results.append([Detection(tuple(box), score) for box, score in zip(boxes, scores, strict=True)])
        return results

    @torch.inference_mode()
    def detect_far_batch(self, crops: Sequence[np.ndarray]) -> list[list[Detection]]:
        width, height = FAR_CROP_SIZE
        model = self._thread_model()
        model.transform.min_size = (height,)
        model.transform.max_size = width
        model.rpn._post_nms_top_n["testing"] = 120
        images = [cv2.resize(image, FAR_CROP_SIZE, interpolation=cv2.INTER_LINEAR) for image in crops]
        return self._detect_images(model, images, PLAYER_SCORE)

    def detect_far(self, image: np.ndarray, court: Calibration, focus: Player | None = None) -> list[Detection]:
        """Search the far-court run-off and a band beyond the net in source pixels."""
        height, width = image.shape[:2]
        outline = [court.unproject((x, y)) for x in (-SIDELINE_MARGIN_M, DOUBLES_WIDTH_M + SIDELINE_MARGIN_M)
                   for y in (-BASELINE_MARGIN_M, NET_Y_M + 4.)]
        if any(point is None for point in outline):
            return []
        xs, ys = zip(*outline)
        # Budget for a standing or crouching player in the far run-off.
        baseline = (court.unproject((0., 0.)), court.unproject((DOUBLES_WIDTH_M, 0.)))
        if None in baseline:
            return []
        height_px = .085 * dist(*baseline)
        x1, x2 = max(0, int(min(xs))), min(width, int(np.ceil(max(xs))))
        y1, y2 = max(0, int(min(ys) - 2.5 * height_px)), min(height, int(np.ceil(max(ys))))
        if focus is not None:
            # A court-coordinate search window follows the player through a pan.
            x, y = focus.foot_m
            left, right = court.unproject((x - 2.5, y)), court.unproject((x + 2.5, y))
            projected = court.unproject(focus.foot_m)
            if left is not None and right is not None and projected is not None:
                x1, x2 = max(x1, int(min(left[0], right[0]))), min(x2, int(max(left[0], right[0])))
                _, top, _, bottom = focus.detection.box
                height_px = .85 * (bottom - top)
                y1 = max(y1, int(projected[1] - 1.7 * height_px))
                y2 = min(y2, int(projected[1] + .7 * height_px))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return []
        scale = max(1.01, min(4., FAR_PLAYER_HEIGHT_PX / max(1., height_px)))
        # A full-width search can be compressed horizontally before the
        # detector's uniform upscale. Focused crops keep the source aspect.
        crop = image[y1:y2, x1:x2]
        ratio = min(1., 1440 / ((x2 - x1) * scale))
        if ratio < 1.:
            crop = cv2.resize(crop, (round(crop.shape[1] * ratio), crop.shape[0]), interpolation=cv2.INTER_AREA)
            ratio = crop.shape[1] / (x2 - x1)
        detections = []
        for item in self.detect(crop, PLAYER_SCORE, scale=scale):
            left, top, right, bottom = item.box
            detection = Detection((left / ratio + x1, top + y1, right / ratio + x1, bottom + y1), item.confidence)
            foot = court_foot(detection, court)
            if foot is not None and foot[1] < NET_Y_M and (top > 1 or y1 == 0):
                detections.append(detection)
        return detections


def _iou(a: Box, b: Box) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def near_contact_player(
    detections: Sequence[Detection], court: Calibration, ball: Point,
) -> tuple[Detection, Point] | None:
    """Find one confidently detected, reachable person on the decoded near side."""
    candidates = []
    for detection in detections:
        if detection.confidence < .75 or (foot := court_foot(detection, court)) is None or foot[1] < NET_Y_M:
            continue
        left, top, right, bottom = detection.box
        height = bottom - top
        x, y = ball
        # The arm and racket can extend beyond a narrow upright detector box.
        if top - .45 * height <= y < top + .80 * height and abs(x - (left + right) / 2) <= .80 * height:
            candidates.append((detection, foot))
    return candidates[0] if len(candidates) == 1 else None


def _linear_box(left: Box, right: Box, fraction: float) -> Box:
    return tuple(a + (b - a) * fraction for a, b in zip(left, right, strict=True))


class PlayerTracker:
    """Choose one person per court half and track visible boxes across frames."""

    def __init__(self, max_missing: int = 5, *, predict_motion: bool = False) -> None:
        self.max_missing = max_missing
        self.predict_motion = predict_motion
        self.active: dict[int, tuple[int, Player]] = {}
        self.previous: dict[int, tuple[int, Box]] = {}
        self.next_id = 1

    def reset(self) -> None:
        self.active.clear()
        self.previous.clear()

    def update(
        self, detections: Sequence[Detection], court: Calibration | None, frame: int
    ) -> list[Player]:
        self.active = {key: value for key, value in self.active.items()
                       if frame - value[0] <= self.max_missing + 1}
        self.previous = {key: value for key, value in self.previous.items() if key in self.active}
        predicted: dict[int, Box] = {}
        for key, (last_frame, player) in self.active.items():
            box = player.detection.box
            if self.predict_motion and key in self.previous:
                earlier_frame, earlier_box = self.previous[key]
                elapsed = (frame - earlier_frame) / (last_frame - earlier_frame)
                predicted[key] = _linear_box(earlier_box, box, elapsed)

        def overlap(detection: Detection, key: int) -> float:
            stationary = _iou(detection.box, self.active[key][1].detection.box)
            return max(stationary, _iou(detection.box, predicted[key])) if key in predicted else stationary

        candidates: dict[bool, tuple[float, Detection, Point]] = {}
        for detection in detections if court is not None else ():
            position = court_foot(detection, court)
            if position is None:
                continue
            x, y = position
            continuity = max((overlap(detection, key) for key in self.active), default=0.0)
            outside = max(0.0, -x, x - DOUBLES_WIDTH_M, -y, y - LENGTH_M)
            score = detection.confidence + .35 * continuity - .08 * outside
            near = y >= NET_Y_M
            if near not in candidates or score > candidates[near][0]:
                candidates[near] = score, detection, position

        visible = ([(item[1], item[2]) for item in candidates.values()] if court is not None else
                   [(detection, None) for detection in detections])
        matches = sorted(
            ((overlap(detection, key), index, key)
             for index, (detection, _) in enumerate(visible) for key in self.active),
            reverse=True,
        )
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for score, index, key in matches:
            if score >= .25 and index not in assigned and key not in used:
                assigned[index] = key
                used.add(key)
        players = []
        for index, (detection, position) in enumerate(visible):
            key = assigned.get(index)
            if key is None:
                key = self.next_id
                self.next_id += 1
            player = Player(key, detection, position)
            if self.predict_motion and key in self.active:
                last_frame, last = self.active[key]
                self.previous[key] = last_frame, last.detection.box
            self.active[key] = frame, player
            players.append(player)
        return players


def player_keyframes(start: int, count: int, stride: int) -> set[int]:
    """Schedule stride anchors independently of whether the court is visible."""
    return set(range(start, count, stride)) | {count - 1}


def observed_play(points: Sequence[BallPoint | None], max_gap: int) -> list[tuple[int, int]]:
    """Half-open ball runs separated by a rally-sized observation gap."""
    spans: list[tuple[int, int]] = []
    for frame, point in enumerate(points):
        if point is None:
            continue
        if spans and frame - spans[-1][1] < max_gap:
            spans[-1] = spans[-1][0], frame + 1
        else:
            spans.append((frame, frame + 1))
    return spans


def far_player_keyframes(
    points: Sequence[BallPoint | None], count: int, scene_starts: Sequence[int], *, stride: int,
    max_gap: int, rally_only: bool = False,
) -> set[int]:
    anchors = set()
    for start, stop in zip(scene_starts, (*scene_starts[1:], count), strict=True):
        if not rally_only:
            anchors.update(player_keyframes(start, stop, stride))
        for first, end in observed_play(points[start:stop], max_gap):
            sample_stride = RALLY_CROP_STRIDE if rally_only else min(stride, FAR_PLAYER_STRIDE)
            anchors.update(player_keyframes(start + first, start + end, sample_stride))
    return anchors


def reusable_far_detections(
    frames: Iterable[int], detections: dict[int, list[Detection]], court: CourtTrack,
) -> dict[int, list[Detection]]:
    result = {}
    for frame in frames:
        calibration = court.calibration_at(frame)
        if calibration is None:
            continue
        boxes = [box for box in detections.get(frame, ()) if box.confidence >= .65
                 and (foot := court_foot(box, calibration)) is not None and foot[1] < NET_Y_M]
        if boxes:
            result[frame] = boxes
    return result


def sample_rally_far_players(
    frames: Iterable[tuple[int, np.ndarray]], court: CourtTrack,
    detect_batch: Callable[[Sequence[np.ndarray]], list[list[Detection]]],
    points: Sequence[BallPoint | None],
) -> dict[int, list[Detection]]:
    """Batch calibrated far-side regions and restore their source coordinates."""
    focus = None
    last_seen = -30
    focus_segment = None

    def crops():
        for frame, image in frames:
            calibration = court.calibration_at(frame)
            if calibration is None:
                continue
            outline = [calibration.unproject((x, y))
                       for x in (-SIDELINE_MARGIN_M, DOUBLES_WIDTH_M + SIDELINE_MARGIN_M)
                       for y in (-BASELINE_MARGIN_M, NET_Y_M + .75)]
            if any(point is None for point in outline):
                continue
            height, width = image.shape[:2]
            xs, ys = zip(*outline)
            far_left, far_right = calibration.corners_px[:2]
            left, right = max(0, int(min(xs))), min(width, int(np.ceil(max(xs))))
            top = max(0, int(min(ys) - .19 * dist(far_left, far_right)))
            bottom = min(height, int(np.ceil(max(ys))))
            center = None
            if focus is not None and frame - last_seen <= 25 and court.segment_at(frame) is focus_segment:
                center = calibration.unproject(focus)
            if center is None and (ball := points[frame]) is not None:
                ground = calibration.project(ball.xy)
                if ground is not None and -BASELINE_MARGIN_M <= ground[1] <= NET_Y_M:
                    center = ball.xy
            if center is not None:
                # Keep enough horizontal runoff for several stride-five
                # samples. Projecting the last feet follows camera pans.
                reach = .50 * dist(far_left, far_right)
                left, right = max(left, int(center[0] - reach)), min(right, int(center[0] + reach))
            if right - left >= 16 and bottom - top >= 16:
                yield frame, calibration, left, top, image[top:bottom, left:right]

    detections = {}
    pending = crops()
    while batch := list(islice(pending, 1 if focus is None else FAR_CROP_BATCH)):
        predictions = detect_batch([crop for _, _, _, _, crop in batch])
        for (frame, calibration, x, y, crop), boxes in zip(batch, predictions, strict=True):
            sy, sx = np.asarray(crop.shape[:2]) / FAR_CROP_SIZE[::-1]
            accepted = []
            for box in boxes:
                left, top, right, bottom = box.box
                detection = Detection((x + sx * left, y + sy * top, x + sx * right, y + sy * bottom),
                                      box.confidence)
                foot = court_foot(detection, calibration)
                if foot is not None and foot[1] < NET_Y_M and (top > 1 or y == 0):
                    accepted.append(detection)
            detections[frame] = accepted
            if accepted:
                best = max(accepted, key=lambda box: box.confidence)
                focus = court_foot(best, calibration)
                last_seen = frame
                focus_segment = court.segment_at(frame)
    return detections


def sample_far_players(
    frames: Iterable[tuple[int, np.ndarray]], court: CourtTrack,
    detect: Callable[[np.ndarray, Calibration, Player | None], list[Detection]], *, stride: int,
) -> dict[int, list[Detection]]:
    """Search the full far side periodically and keep a smaller motion window between searches."""
    detections = {}
    previous_segment = None
    last_wide = last_seen = -2 * stride
    focus = None
    stable = False
    for frame, image in frames:
        segment = court.segment_at(frame)
        calibration = court.calibration_at(frame)
        if calibration is None:
            continue
        lost = segment is not previous_segment or frame - last_seen > stride
        wide = lost or frame - last_wide >= 2 * stride
        if not wide and stable and frame - last_seen < min(stride, 2 * FAR_PLAYER_STRIDE):
            continue
        if lost:
            focus = None
        if wide:
            last_wide = frame
        previous_segment = segment
        boxes = detections[frame] = detect(image, calibration, None if wide else focus)
        stable = False
        if boxes:
            best = max(boxes, key=lambda box: box.confidence)
            foot = court_foot(best, calibration)
            if foot is not None:
                stable = (focus is not None and best.confidence >= .80 and
                          dist(foot, focus.foot_m) <= .12 * (frame - last_seen))
                last_seen = frame
                focus = Player(1, best, foot)
    return detections


def interpolate_far_players(
    detections: dict[int, list[Detection]], court: CourtTrack, count: int, stride: int,
    scene_starts: Sequence[int], *, first_id: int,
) -> list[list[Player]]:
    """Associate all eligible far boxes before ranking persistent tracks."""
    tracks: list[list[Player]] = [[] for _ in range(count)]
    next_id = first_id
    active: dict[int, tuple[int, Player]] = {}
    previous_segment = None
    boundaries = iter(scene_starts)
    next_boundary = next(boundaries, count)
    for frame, boxes in sorted(detections.items()):
        segment = court.segment_at(frame)
        if frame >= next_boundary or segment is not previous_segment:
            active.clear()
        while frame >= next_boundary:
            next_boundary = next(boundaries, count)
        previous_segment = segment
        calibration = court.calibration_at(frame)
        if calibration is None:
            continue
        active = {key: observation for key, observation in active.items() if frame - observation[0] <= stride}
        candidates = [(box, foot) for box in boxes
                      if (foot := court_foot(box, calibration)) is not None and foot[1] < NET_Y_M]
        pairs = []
        for index, (box, foot) in enumerate(candidates):
            for key, (last, player) in active.items():
                metres = dist(foot, player.foot_m)
                overlap = _iou(box.box, player.detection.box)
                if metres <= 1. + .16 * (frame - last):
                    pairs.append((metres / (1. + overlap), index, key))
        assigned, used = {}, set()
        for _, index, key in sorted(pairs):
            if index not in assigned and key not in used:
                assigned[index] = key
                used.add(key)
        for index, (box, foot) in enumerate(candidates):
            key = assigned.get(index)
            if key is None:
                key, next_id = next_id, next_id + 1
            else:
                last, left = active[key]
                for i in range(last + 1, frame):
                    frame_court = court.calibration_at(i)
                    if frame_court is None:
                        continue
                    fraction = (i - last) / (frame - last)
                    a = left.detection
                    interp = Detection(_linear_box(a.box, box.box, fraction),
                                       a.confidence + fraction * (box.confidence - a.confidence))
                    foot_m = court_foot(interp, frame_court)
                    if foot_m is not None and foot_m[1] < NET_Y_M:
                        tracks[i].append(Player(key, interp, foot_m))
            player = Player(key, box, foot)
            tracks[frame].append(player)
            active[key] = frame, player
    return tracks


def select_singles_players(
    tracks: list[list[Player]], points: Sequence[BallPoint | None], scene_starts: Sequence[int], *,
    max_gap: int, far_crop: bool,
) -> list[list[Player]]:
    """Keep one persistent track on each court half within each observed run."""
    result: list[list[Player]] = [[] for _ in tracks]
    for start, stop in zip(scene_starts, (*scene_starts[1:], len(tracks)), strict=True):
        cuts = sorted({start, stop} | {start + frame for span in observed_play(points[start:stop], max_gap)
                                      for frame in span})
        for first, end in zip(cuts, cuts[1:]):
            sides: dict[bool, dict[int, list[float]]] = {True: {}, False: {}}
            for frame in tracks[first:end]:
                for player in frame:
                    if player.foot_m is None:
                        continue
                    x, y = player.foot_m
                    x1, y1, x2, y2 = player.detection.box
                    outside = max(0., -x, x - DOUBLES_WIDTH_M) + .35 * max(0., -y, y - LENGTH_M)
                    # Count sustained on-court support first. Prefer larger
                    # boxes when tracks have comparable support.
                    size = np.sqrt((x2 - x1) * (y2 - y1))
                    sides[y >= NET_Y_M].setdefault(player.track_id, []).append(
                        player.detection.confidence * (1. + min(size, 200.) / 200.) / (1. + outside)
                    )
            selected = {
                near: max(candidates, key=lambda key: sum(candidates[key]))
                for near, side in sides.items()
                if (candidates := {key: scores for key, scores in side.items()
                                    if near or not far_crop or len(scores) >= min(3, end - first)})
            }
            for i in range(first, end):
                seen: set[bool] = set()
                for player in tracks[i]:
                    if player.foot_m is None:
                        result[i].append(player)
                        continue
                    near = player.foot_m[1] >= NET_Y_M
                    if player.track_id == selected.get(near) and near not in seen:
                        result[i].append(player)
                        seen.add(near)
    return result


def hit_keyframes(
    hits: Iterable[int], court: CourtTrack, anchors: set[int],
) -> set[int]:
    """Add at most half the stride budget, prioritizing hit frames before neighbors."""
    eligible = [(frame, court.segment_at(frame)) for frame in hits]
    selected: set[int] = set()
    budget = int(FORCED_FRACTION * len(anchors))
    for offset in (0, -1, 1):
        for frame, segment in eligible:
            index = frame + offset
            if len(selected) >= budget:
                return selected
            if (segment is not None and segment.keyframes and segment.start_frame <= index <= segment.end_frame
                    and index not in anchors):
                selected.add(index)
    return selected


def sample_players(
    frames: Iterable[tuple[int, np.ndarray]], anchors: set[int], court: CourtTrack,
    detect: Callable[[np.ndarray], list[Detection]],
    *, prefetched: Callable[[int], list[Detection] | None] | None = None,
) -> dict[int, list[Detection]]:
    """Sample anchors and bisect intervals when boxes cannot be reliably interpolated."""
    detections: dict[int, list[Detection]] = {}
    visible: dict[int, list[Player]] = {}
    pending: dict[int, np.ndarray] = {}
    left = None
    last_segment = None

    def observe(index: int) -> None:
        cached = prefetched(index) if prefetched is not None else None
        detections[index] = cached if cached is not None else detect(pending[index])
        calibration = court.calibration_at(index)
        visible[index] = PlayerTracker().update(detections[index], calibration, index) if calibration else []

    def refine(first: int, last: int) -> None:
        if last - first < 2:
            return
        a, b = visible[first], visible[last]
        both_matched = len(a) == len(b) and all(
            max((_iou(x.detection.box, y.detection.box) for y in b), default=0.0) >= .50 for x in a
        )
        if not both_matched:
            middle = (first + last) // 2
            observe(middle)
            refine(first, middle)
            refine(middle, last)

    for index, image in frames:
        segment = court.segment_at(index)
        if segment is not last_segment:
            pending.clear()
            left = None
            last_segment = segment
        pending[index] = image
        if index in anchors:
            observe(index)
            if left is not None:
                refine(left, index)
            pending.clear()
            left = index
    return detections


def interpolate_players(
    detections: dict[int, list[Detection]], court: CourtTrack, count: int, stride: int,
    scene_starts: Sequence[int] = (0,), *, image_only: bool = False,
) -> list[list[Player]]:
    """Interpolate constant-velocity boxes between consecutive, associated detections."""
    tracks: list[list[Player]] = [[] for _ in range(count)]
    tracker = PlayerTracker(predict_motion=stride > 1)
    boundaries = iter(scene_starts)
    next_boundary = next(boundaries, count)
    previous_frame = -1
    previous_segment = None
    uncalibrated_groups: list[list[int]] = []
    uncalibrated_anchors: list[int] = []
    for frame, boxes in sorted(detections.items()):
        while next_boundary <= frame:
            tracker.reset()
            previous_frame = -1
            uncalibrated_anchors = []
            next_boundary = next(boundaries, count)
        calibration = court.calibration_at(frame)
        if calibration is None and not image_only:
            continue
        segment = court.segment_at(frame)
        if segment is not previous_segment and image_only:
            tracker.reset()
            uncalibrated_anchors = []
        # Permit association over a regular sampling interval inside a calibrated segment.
        tracker.max_missing = max(5, stride - 1) if segment is previous_segment else 5
        current = tracker.update(boxes, calibration, frame)
        tracks[frame] = current
        if calibration is None:
            if not uncalibrated_anchors:
                uncalibrated_groups.append(uncalibrated_anchors)
            uncalibrated_anchors.append(frame)
        else:
            uncalibrated_anchors = []
        if segment is previous_segment and previous_frame >= 0 and 1 < frame - previous_frame <= stride:
            right = {player.track_id: player for player in current}
            for index in range(previous_frame + 1, frame):
                fraction = (index - previous_frame) / (frame - previous_frame)
                frame_court = court.calibration_at(index)
                if frame_court is None and not image_only:
                    continue
                for left in tracks[previous_frame]:
                    other = right.get(left.track_id)
                    if other is None:
                        continue
                    a, b = left.detection, other.detection
                    box = _linear_box(a.box, b.box, fraction)
                    detection = Detection(box, a.confidence + fraction * (b.confidence - a.confidence))
                    foot = court_foot(detection, frame_court) if frame_court is not None else None
                    if foot is not None or (frame_court is None and image_only):
                        tracks[index].append(Player(left.track_id, detection, foot))
        previous_frame, previous_segment = frame, segment

    for group in uncalibrated_groups:
        observations: dict[int, list[float]] = {}
        for frame in group:
            for player in tracks[frame]:
                left, top, right, bottom = player.detection.box
                # Use lower feet as a prior when detections are from the stands.
                observations.setdefault(player.track_id, []).append((right - left) * (bottom - top) * bottom**2)
        persistent = [key for key, scores in observations.items() if len(scores) >= min(2, len(group))]
        selected = set(sorted(persistent, key=lambda key: -sum(observations[key]))[:2])
        for frame in range(group[0], group[-1] + 1):
            tracks[frame] = [player for player in tracks[frame] if player.track_id in selected]
    return tracks
