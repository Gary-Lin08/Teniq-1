"""Game-level splits and clip-local TrackNet windows from TrackNet tennis labels."""

import csv
import hashlib
import io
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .tracknet import INPUT_SIZE, prepare_frame, stack_frames

LABEL_SIZE = (1280, 720)
DATASET_FPS = 30.0
SplitName = Literal["train", "validation", "test"]
Point = tuple[float, float]


@dataclass(frozen=True)
class GameSplit:
    train: tuple[int, ...] = tuple(range(1, 8))
    validation: tuple[int, ...] = (8,)
    test: tuple[int, ...] = (9, 10)

    def __post_init__(self) -> None:
        groups = (self.train, self.validation, self.test)
        games = [game for group in groups for game in group]
        if (not all(groups) or any(type(game) is not int or game < 1 for game in games)
                or len(set(games)) != len(games)):
            raise ValueError("Split groups must be nonempty, disjoint lists of positive game IDs")

    @classmethod
    def from_dict(cls, raw: dict[str, Sequence[int]]) -> "GameSplit":
        if not isinstance(raw, dict) or set(raw) != {"train", "validation", "test"}:
            raise ValueError("Split JSON requires train, validation and test arrays")
        if any(not isinstance(group, (list, tuple)) for group in raw.values()):
            raise ValueError("Split groups must be arrays")
        return cls(tuple(raw["train"]), tuple(raw["validation"]), tuple(raw["test"]))

    @classmethod
    def load(cls, path: Path | None) -> "GameSplit":
        return cls() if path is None else cls.from_dict(json.loads(path.read_text()))

    def games(self, split: SplitName) -> tuple[int, ...]:
        return getattr(self, split)

    def to_dict(self) -> dict[str, tuple[int, ...]]:
        return asdict(self)


@dataclass(frozen=True)
class FrameLabel:
    file_name: str
    frame: int
    point: Point | None
    status: int | None


@dataclass(frozen=True)
class Clip:
    path: Path
    game: int
    labels: tuple[FrameLabel, ...]
    label_sha256: str

    @property
    def key(self) -> str:
        return f"game{self.game}/{self.path.name}"


def list_clips(root: Path, games: Sequence[int]) -> list[Clip]:
    """Read labels sorted by game, clip number and numeric JPEG frame ID."""
    if not (root / f"game{games[0]}").is_dir() and (root / "Dataset").is_dir():
        root = root / "Dataset"
    clips: list[Clip] = []
    for game in games:
        paths = sorted((root / f"game{game}").glob("Clip*"),
                       key=lambda path: (len(path.name), path.name))
        paths = [path for path in paths if path.is_dir()]
        if not paths:
            raise ValueError(f"No clips found for game{game} under {root}")
        clips.extend(_read_clip(path, game) for path in paths)
    return clips


def _read_clip(path: Path, game: int) -> Clip:
    source = (path / "Label.csv").read_bytes()
    reader = csv.DictReader(io.StringIO(source.decode("utf-8-sig")), skipinitialspace=True)
    columns = {"file name", "visibility", "x-coordinate", "y-coordinate", "status"}
    if reader.fieldnames is None or set(reader.fieldnames) != columns:
        raise ValueError(f"Unexpected label columns in {path / 'Label.csv'}")
    labels: list[FrameLabel] = []
    for row in reader:
        try:
            name = row["file name"].strip()
            if Path(name).name != name or Path(name).suffix.lower() not in {".jpg", ".jpeg"}:
                raise ValueError("expected a numeric JPEG basename")
            frame = int(Path(name).stem)
            visibility = int(row["visibility"])
            status = int(row["status"]) if row["status"].strip() else None
            if frame < 0 or visibility not in (0, 1, 2, 3) or status not in (None, 0, 1, 2):
                raise ValueError("invalid frame, visibility or status code")
            point = (float(row["x-coordinate"]), float(row["y-coordinate"])) if visibility else None
            # This release includes a game 8 annotation exactly at y = 720.
            if point is not None and not all(0 <= p <= limit for p, limit in zip(point, LABEL_SIZE)):
                raise ValueError("ball coordinate outside annotation bounds")
            labels.append(FrameLabel(name, frame, point, status))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid label in {path / 'Label.csv'} row {reader.line_num}: {exc}") from exc
    labels.sort(key=lambda label: label.frame)
    if not labels or len({label.frame for label in labels}) != len(labels):
        raise ValueError(f"Empty labels or duplicate frame IDs in {path}")
    return Clip(path, game, tuple(labels), hashlib.sha256(source).hexdigest())


def clip_manifest(clips: Sequence[Clip]) -> dict[str, str]:
    """Fingerprint the label files used in a split, independent of its root path."""
    return {clip.key: clip.label_sha256 for clip in clips}


def gaussian_target(point: Point | None, sigma: float = 1.6, *, input_size: tuple[int, int] = INPUT_SIZE) -> Tensor:
    """Create a local Gaussian in network pixels, with zeros for an absent ball."""
    width, height = input_size
    heatmap = np.zeros((1, height, width), dtype=np.float32)
    if point is not None:
        x, y = (p * size / source for p, size, source in zip(point, input_size, LABEL_SIZE))
        radius = 4 * sigma
        x0, x1 = max(0, int(x - radius)), min(width, int(x + radius) + 1)
        y0, y1 = max(0, int(y - radius)), min(height, int(y + radius) + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        heatmap[0, y0:y1, x0:x1] = np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * sigma**2))
    return torch.from_numpy(heatmap)


def trailing_frame_indices(clip: Clip) -> list[int]:
    """Frames eligible for the legacy newest-frame model and shared benchmarks."""
    return [index for index in range(2, len(clip.labels))
            if clip.labels[index].frame - clip.labels[index - 2].frame == 2]


class TrackNetDataset(Dataset[tuple[Tensor, Tensor, int]]):
    """Read clip-local windows with either a newest-frame or three chronological targets."""

    def __init__(
        self, clips: Sequence[Clip], *, with_targets: bool = True,
        input_size: tuple[int, int] = INPUT_SIZE, outputs_per_window: int = 1,
    ) -> None:
        if outputs_per_window not in (1, 3):
            raise ValueError("TrackNet windows must output one or three heatmaps")
        self.clips = tuple(clips)
        self.with_targets = with_targets
        self.input_size = input_size
        self.outputs_per_window = outputs_per_window
        self.windows: list[tuple[int, int]] = []
        self._starts: list[int] = []
        for clip_index, clip in enumerate(clips):
            if outputs_per_window == 1:
                self.windows.extend((clip_index, end) for end in trailing_frame_indices(clip))
                continue
            start = 0
            for end in range(len(clip.labels)):
                if (end - start == 2 or end + 1 == len(clip.labels)
                        or clip.labels[end + 1].frame != clip.labels[end].frame + 1):
                    self.windows.append((clip_index, end))
                    self._starts.append(start)
                    start = end + 1

    def __len__(self) -> int:
        return len(self.windows)

    def output_indices(self, index: int) -> range:
        """Return only real frame indices in output-channel order."""
        _, end = self.windows[index]
        start = end if self.outputs_per_window == 1 else self._starts[index]
        return range(start, end + 1)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        clip_index, end = self.windows[index]
        clip = self.clips[clip_index]
        indices = self.output_indices(index)
        start = end - 2 if self.outputs_per_window == 1 else indices.start
        frames = []
        for label in clip.labels[start:end + 1]:
            path = clip.path / label.file_name
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Could not decode dataset image: {path}")
            if bgr.shape[:2] != LABEL_SIZE[::-1]:
                raise ValueError(f"Expected a 1280×720 dataset image: {path}")
            frames.append(prepare_frame(bgr, self.input_size))
        frames.extend([frames[-1]] * (3 - len(frames)))
        target = torch.empty(0)
        if self.with_targets:
            targets = [gaussian_target(clip.labels[i].point, input_size=self.input_size) for i in indices]
            targets.extend([torch.full_like(targets[-1], -1.)] * (self.outputs_per_window - len(indices)))
            target = torch.cat(targets)
        return stack_frames(frames), target, index
