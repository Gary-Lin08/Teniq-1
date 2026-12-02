"""Read cached TrackNet components without running the ball model."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ball import BallPoint, Point
from .dataset import DATASET_FPS, LABEL_SIZE, Clip, GameSplit
from .trajectory import TrajectoryConfig, clean_candidates


@dataclass(frozen=True)
class PeakClip:
    game: int
    frames: tuple[int, ...]
    truth: list[Point | None]
    status: list[int | None]
    candidates: list[list[BallPoint] | None]

    def eligible(self) -> np.ndarray:
        return np.asarray([row is not None for row in self.candidates])

    def raw(self) -> list[BallPoint | None]:
        """Replay the strongest cached component above the original confidence threshold."""
        return [row[0] if row and row[0].confidence >= .50 else None for row in self.candidates]

    def clean(self, config: TrajectoryConfig = TrajectoryConfig()) -> list[BallPoint | None]:
        return clean_candidates([row or [] for row in self.candidates],
                                frame_width=LABEL_SIZE[0], fps=DATASET_FPS, config=config)

    def check_labels(self, clip: Clip) -> None:
        for label in clip.labels:
            index = label.frame - self.frames[0]
            if (not 0 <= index < len(self.frames) or self.truth[index] != label.point
                    or self.status[index] != label.status):
                raise ValueError(f"Cached peaks and dataset labels differ for {clip.key}")
        if not any(row is not None for row in self.candidates):
            raise ValueError(f"No decoded windows for {clip.key}")


@dataclass(frozen=True)
class PeakDataset:
    tracknet_sha256: str
    sha256: str
    split: GameSplit
    clips: dict[str, PeakClip]

    @classmethod
    def load(cls, path: Path) -> "PeakDataset":
        source = path.read_bytes()
        raw = json.loads(source)
        if raw["label_size"] != list(LABEL_SIZE) or raw["peak_format"] != ["x", "y", "peak", "area_px"]:
            raise ValueError("Expected 1280x720 TrackNet component export")
        clips = {}
        for key, clip in raw["clips"].items():
            frames = clip["frames"]
            columns = (clip["gt"], clip["status"], clip["peaks"])
            if (not frames or frames != sorted(set(frames))
                    or any(len(column) != len(frames) for column in columns)):
                raise ValueError(f"Invalid frame alignment for {key}")
            timeline = tuple(range(frames[0], frames[-1] + 1))
            truth: list[Point | None] = [None] * len(timeline)
            status: list[int | None] = [None] * len(timeline)
            candidates: list[list[BallPoint] | None] = [None] * len(timeline)
            for frame, pt, event, row in zip(frames, *columns, strict=True):
                i = frame - frames[0]
                if pt is not None:
                    truth[i] = tuple(pt)
                if event not in (None, 0, 1, 2):
                    raise ValueError(f"Unknown TrackNet event status for {key}, frame {frame}")
                status[i] = event
                if row is not None:
                    candidates[i] = sorted((BallPoint((x, y), peak, area_px=area)
                                            for x, y, peak, area in row),
                                           key=lambda point: point.confidence, reverse=True)
            clips[key] = PeakClip(clip["game"], timeline, truth, status, candidates)
        return cls(raw["tracknet_sha256"], hashlib.sha256(source).hexdigest(), GameSplit.from_dict(raw["split"]), clips)
