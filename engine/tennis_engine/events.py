"""Trajectory features, temporal event classification and confidence-based suppression."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import torch
from torch import Tensor, nn

from .ball import BallPoint, interpolate_gaps
from .court import DOUBLES_WIDTH_M, LENGTH_M, project_points
from .dataset import DATASET_FPS

EVENT_FORMAT = "tennis-engine.events.v1"
EVENT_CONTEXT = 7
FEATURE_COUNT = 14
EVENT_NAMES = ("none", "hit", "bounce")
EVENT_THRESHOLDS = (.35, .35)  # hit, bounce
EventKind = Literal["hit", "bounce"]
HomographyAt = Callable[[int], np.ndarray | None]


@dataclass(frozen=True)
class Event:
    frame: int
    kind: EventKind
    confidence: float


class EventNet(nn.Module):
    """A dilated temporal CNN with a seven-sample radius at 30 Hz."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(FEATURE_COUNT if i == 0 else width, width, 3,
                                              dilation=dilation, padding=dilation)
                                    for i, dilation in enumerate((1, 2, 4)))
        self.head = nn.Conv1d(width, len(EVENT_NAMES), 1)

    def forward(self, features: Tensor) -> Tensor:
        mask = features[:, -1:]  # Valid timeline slots, including frames with no ball.
        for layer in self.layers:
            features = torch.relu(layer(features)) * mask
        return self.head(features)


def trajectory_features(
    raw: Sequence[BallPoint | None], size: tuple[int, int], homography_at: HomographyAt | None = None,
    *, fill_gaps: bool = True,
) -> np.ndarray:
    """Extract features on a 30 Hz grid. Missing and interpolated positions carry separate masks."""
    points = interpolate_gaps(raw, max_gap=3) if fill_gaps else raw
    result = np.zeros((len(points), FEATURE_COUNT), dtype=np.float32)
    result[:, -1] = 1
    for i, point in enumerate(points):
        if point is None:
            continue
        result[i, :2] = np.asarray(point.xy) / size
        result[i, 2] = 1
        result[i, 3] = not point.interpolated
        result[i, 4] = point.confidence or 0
        transform = homography_at(i) if homography_at is not None else None
        if transform is not None:
            world = project_points(np.asarray([point.xy]), transform)[0] / (DOUBLES_WIDTH_M, LENGTH_M)
            if np.isfinite(world).all() and (np.abs(world) <= 4).all():
                result[i, 10:12] = world
                result[i, 12] = 1
    if len(points) > 1:
        pair = (result[:-1, 2] * result[1:, 2])[:, None]
        velocity = np.diff(result[:, :2], axis=0) * pair * DATASET_FPS
        result[1:, 5:7] = velocity
        if len(points) > 2:
            before, after = velocity[:-1], velocity[1:]
            valid = pair[1:] * pair[:-1]
            result[1:-1, 7:9] = (after - before) * valid
            norms = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
            cosine = np.divide(np.sum(before * after, axis=1), norms, out=np.ones_like(norms),
                               where=norms > 1e-6)
            result[1:-1, 9] = (1 - np.clip(cosine, -1, 1)) / 2
    return result


def corrupt_trajectory(
    points: Sequence[BallPoint | None], size: tuple[int, int], rng: np.random.Generator,
) -> list[BallPoint | None]:
    """Simulate resolution-scaled jitter, intermittent misses, clustered misses and distractors."""
    if not points:
        return []
    missing = rng.random(len(points)) < rng.uniform(.02, .12)
    for start in np.flatnonzero(rng.random(len(points)) < .025):
        missing[start:start + rng.integers(2, 8)] = True
    distractors = rng.random(len(points)) < rng.uniform(.005, .035)
    jitter = rng.normal(0, rng.uniform(1, 5), (len(points), 2)) * np.asarray(size) / (1280, 720)
    result: list[BallPoint | None] = []
    for i, point in enumerate(points):
        if distractors[i]:
            xy = rng.uniform(0, 1, 2) * size
            result.append(BallPoint(tuple(xy.tolist()), float(rng.uniform(.5, .9))))
        elif point is None or missing[i]:
            result.append(None)
        else:
            xy = np.clip(np.asarray(point.xy) + jitter[i], 0, np.asarray(size) - 1)
            result.append(BallPoint(tuple(xy.tolist()), float(rng.uniform(.66, 1))))
    return result


def pick_events(
    probabilities: np.ndarray, *, separation: int = 5,
    thresholds: tuple[float, float] = EVENT_THRESHOLDS, eligible: np.ndarray | None = None,
    independent_hits: bool = False,
) -> list[Event]:
    """Pick local class peaks, then suppress nearby candidates across both classes."""
    if probabilities.ndim != 2 or probabilities.shape[1] != 3 or separation < 1:
        raise ValueError("Expected per-frame probabilities for none, hit and bounce")
    candidates = []
    kinds: tuple[EventKind, EventKind] = ("hit", "bounce")
    for channel, kind in enumerate(kinds, start=1):
        scores = probabilities[:, channel]
        if not len(scores):
            continue
        if eligible is not None:
            scores = np.where(eligible, scores, -np.inf)
        previous = np.r_[-np.inf, scores[:-1]]
        following = np.r_[scores[1:], -np.inf]
        peaks = np.flatnonzero((scores >= thresholds[channel - 1]) & (scores > previous) & (scores >= following))
        candidates.extend(Event(int(i), kind, float(scores[i])) for i in peaks)
    suppressed = np.zeros(len(probabilities), dtype=bool)
    kept = []
    for event in sorted(candidates, key=lambda item: (-item.confidence, item.frame)):
        if independent_hits and event.kind == "hit":
            kept.append(event)
            continue
        if not suppressed[event.frame]:
            kept.append(event)
            suppressed[max(0, event.frame - separation + 1):event.frame + separation] = True
    return sorted(kept, key=lambda item: item.frame)


@torch.inference_mode()
def predict_events(
    model: EventNet, points: Sequence[BallPoint | None], size: tuple[int, int], device: torch.device,
    *, fps: float | None = None, homography_at: HomographyAt | None = None,
    eligible: Sequence[bool] | None = None, fill_gaps: bool = True,
    hit_threshold: float | None = None,
) -> list[Event]:
    """Evaluate on the training time grid and map scores back to native frame indices."""
    if not points:
        return []
    fps = fps or DATASET_FPS
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Event inference requires positive finite FPS")
    source = np.arange(len(points), dtype=float)
    grid = np.arange(int(np.ceil(source[-1] * DATASET_FPS / fps)) + 1) * fps / DATASET_FPS
    indices = np.minimum(source[-1], np.rint(grid)).astype(int)
    sampled = [points[i] for i in indices]

    def sampled_court(i: int) -> np.ndarray | None:
        return homography_at(int(indices[i])) if homography_at is not None else None

    features = trajectory_features(sampled, size, sampled_court, fill_gaps=fill_gaps)
    tensor = torch.from_numpy(features.T.copy()).unsqueeze(0).to(device)
    scores = model(tensor).softmax(dim=1)[0].T.cpu().numpy()
    probabilities = np.column_stack([np.interp(source, grid, scores[:, c]) for c in range(3)])
    visible = np.asarray([p is not None for p in (interpolate_gaps(points, 3) if fill_gaps else points)])
    if eligible is not None:
        visible &= np.asarray(eligible, dtype=bool)
    thresholds = EVENT_THRESHOLDS if hit_threshold is None else (hit_threshold, EVENT_THRESHOLDS[1])
    return pick_events(probabilities, separation=max(1, round(5 * fps / DATASET_FPS)), eligible=visible,
                       thresholds=thresholds, independent_hits=hit_threshold is not None)


def load_event_model(path: Path | BinaryIO, device: torch.device) -> tuple[EventNet, dict[str, Any]]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != EVENT_FORMAT:
        raise ValueError("Expected a native tennis-engine event checkpoint")
    model = EventNet(state["base_channels"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state
