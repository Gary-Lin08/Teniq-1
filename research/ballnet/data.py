"""TrackNet tennis dataset windows for the ball network.

Coordinate convention (one convention everywhere, so no half-pixel bias):
a label (x, y) is a source pixel index; its centre is at continuous (x + .5, y + .5).
Continuous coordinates scale linearly with resolution; heatmap pixel j has its centre at j + .5.
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SOURCE = (1280, 720)
VISIBLE = {1, 2}  # WASB protocol: flags 1 and 2 are visible, 0 (absent) and 3 (occluded) are not
TRAIN_GAMES, TEST_GAMES = (1, 2, 3, 4, 5, 6, 7), (8, 9, 10)
cv2.setNumThreads(0)


class Clip:
    def __init__(self, root: Path, game: int, folder: Path):
        self.key = f"game{game}/{folder.name}"
        self.game, self.folder = game, folder
        self.files, self.points, self.visible, self.status = [], [], [], []
        with open(folder / "Label.csv", newline="") as handle:
            for row in csv.DictReader(handle):
                self.files.append(row["file name"])
                has_point = bool(row["x-coordinate"]) and bool(row["y-coordinate"])
                self.points.append((float(row["x-coordinate"]), float(row["y-coordinate"])) if has_point else None)
                self.visible.append(has_point and int(row["visibility"]) in VISIBLE)
                self.status.append(int(row["status"]) if row["status"] else 0)

    def __len__(self):
        return len(self.files)

    def frame(self, index: int, size: tuple[int, int]) -> np.ndarray:
        image = cv2.imread(str(self.folder / self.files[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(self.folder / self.files[index])
        if (image.shape[1], image.shape[0]) != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return image


def load_clips(root: Path, games) -> list[Clip]:
    clips = []
    for game in games:
        for folder in sorted((root / f"game{game}").glob("Clip*"), key=lambda p: int(p.name[4:])):
            clips.append(Clip(root, game, folder))
    return clips


def disk_target(centre, size, radius):
    """Binary disk around a continuous centre; pixel (i, j) is on if its centre is within the radius."""
    width, height = size
    target = np.zeros((height, width), dtype=np.float32)
    if centre is None:
        return target
    cx, cy = centre
    x0, x1 = max(0, int(cx - radius - 1)), min(width, int(cx + radius + 2))
    y0, y1 = max(0, int(cy - radius - 1)), min(height, int(cy + radius + 2))
    if x0 >= x1 or y0 >= y1:
        return target
    yy, xx = np.mgrid[y0:y1, x0:x1]
    target[y0:y1, x0:x1] = ((xx + .5 - cx) ** 2 + (yy + .5 - cy) ** 2 <= radius ** 2)
    return target


class Windows(Dataset):
    """Every run of `frames` consecutive frames of every clip."""

    def __init__(self, clips, size=(512, 288), frames=3, augment=False, radius=None, seed=0):
        self.clips, self.size, self.frames, self.augment = clips, size, frames, augment
        self.radius = radius if radius is not None else 2.5 * size[0] / 512
        self.index = [(c, i) for c, clip in enumerate(clips) for i in range(len(clip) - frames + 1)]
        self.seed = seed

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        clip_index, start = self.index[item]
        clip = self.clips[clip_index]
        width, height = self.size
        rng = np.random.default_rng() if self.augment else None
        images = [clip.frame(start + k, self.size) for k in range(self.frames)]
        scale = np.asarray([width / SOURCE[0], height / SOURCE[1]])
        centres = [(np.asarray(clip.points[start + k]) + .5) * scale if clip.visible[start + k] else None
                   for k in range(self.frames)]
        if self.augment:
            if rng.random() < .5:
                images = [image[:, ::-1] for image in images]
                centres = [None if c is None else np.asarray([width - c[0], c[1]]) for c in centres]
            if rng.random() < .7:  # one similarity transform for the whole window
                zoom = rng.uniform(.8, 1.25)
                angle = np.deg2rad(rng.uniform(-4, 4))
                shift = rng.uniform(-.08, .08, 2) * (width, height)
                cos, sin = zoom * np.cos(angle), zoom * np.sin(angle)
                linear = np.asarray([[cos, -sin], [sin, cos]])
                middle = np.asarray([width / 2, height / 2])
                offset = middle + shift - linear @ middle  # continuous coordinates
                matrix = np.c_[linear, linear @ (.5, .5) + offset - .5]  # pixel-index coordinates for OpenCV
                images = [cv2.warpAffine(np.ascontiguousarray(image), matrix, self.size, flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REFLECT_101) for image in images]
                centres = [None if c is None else linear @ c + offset for c in centres]
                centres = [None if c is None or not (0 <= c[0] < width and 0 <= c[1] < height) else c for c in centres]
            gain, bias = rng.uniform(.75, 1.3), rng.uniform(-20, 20)
            tint = rng.uniform(.92, 1.08, 3)
            images = [np.clip(image.astype(np.float32) * gain * tint + bias, 0, 255) for image in images]
        stacked = np.concatenate([np.ascontiguousarray(image, dtype=np.float32) for image in images], axis=2)
        inputs = torch.from_numpy(stacked.transpose(2, 0, 1) / 255.)
        targets = torch.from_numpy(np.stack([disk_target(c, self.size, self.radius) for c in centres]))
        return inputs, targets


def decode(heatmap: np.ndarray, threshold=.5, top=3):
    """Blobs above the threshold as (x, y, peak, area) in SOURCE pixel indices, strongest first."""
    height, width = heatmap.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats((heatmap >= threshold).astype(np.uint8), connectivity=8)
    found = []
    for component in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[component])
        patch = heatmap[y:y + h, x:x + w] * (labels[y:y + h, x:x + w] == component)
        total = float(patch.sum())
        ys, xs = np.mgrid[y:y + h, x:x + w]
        cx, cy = float((patch * (xs + .5)).sum() / total), float((patch * (ys + .5)).sum() / total)
        found.append((cx * SOURCE[0] / width - .5, cy * SOURCE[1] / height - .5, float(patch.max()), area))
    found.sort(key=lambda c: -c[2])
    return found[:top]
