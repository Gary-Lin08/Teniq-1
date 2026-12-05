"""Frame-indexed MP4 windows; padding is zero AFTER ImageNet normalization.

Training starts follow E2E-Spot's five-frame boundary padding and length-weighted
video sampling. Temporal stride is always one; evaluation stride moves windows.
"""
from __future__ import annotations

import json
import hashlib
import os
import random
from pathlib import Path

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'threads;1')  # one decode thread per reader
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

from spotalign.protocol import Timeline

MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
cv2.setNumThreads(1)  # loader workers are the unit of parallelism


def open_capture(path) -> cv2.VideoCapture:
    """Software decode only: identical frames on every machine, and no GPU decoder in loader workers."""
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])


def load_classes(path: str | Path) -> list[str]:
    names = Path(path).read_text().splitlines()
    if len(names) != 6 or len(set(names)) != 6 or any(not n for n in names):
        raise ValueError('Expected six unique foreground classes')
    return names


class ClipReader:
    """Lazy per-process verified frame-count cache, invalidated by file stat.

    First uncached access decodes the entire selected clip to verify actual readability,
    rather than trusting CAP_PROP_FRAME_COUNT. An optional disk cache survives worker restarts. Each window then seeks once and
    reads sequentially. With done_records, label f reads physical lead+f+offset;
    padding remains relative to the labelled clip. No directory scan or eager dataset decode is performed.
    """

    def __init__(self, root: str | Path, cache_dir: str | Path | None = None,
                 done_records: str | Path | None = None, offsets: str | Path | None = None):
        self.root = Path(root)
        self.timeline = Timeline(done_records, offsets)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache: dict[str, tuple[int, int, int, int, int]] = {}

    def path(self, video: str) -> Path:
        # Clips use <match>/<video>.mp4; labels append two frame indices.
        relative = Path(video)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unsafe video id: {video}')
        match = video.rsplit('_', 2)[0]
        candidates = [self.root / match / f'{video}.mp4', self.root / f'{video}.mp4']
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f'Missing clip {video}; tried {candidates}')

    def verify(self, video: str, expected: int) -> tuple[Path, int, int]:
        path = self.path(video)
        stat = path.stat()
        cached = self.cache.get(str(path))
        cache_path = None
        if self.cache_dir is not None:
            digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
            cache_path = self.cache_dir / f'{digest}.json'
            if cached is None and cache_path.exists():
                try:
                    values = json.loads(cache_path.read_text())
                    if len(values) == 5 and all(isinstance(v, int) for v in values):
                        cached = tuple(values)
                except (TypeError, ValueError, OSError):
                    pass  # A damaged cache is recomputed, never used as evidence.
        if cached is None or cached[:2] != (stat.st_size, stat.st_mtime_ns):
            cap = open_capture(path)
            count, width, height = 0, 0, 0
            try:
                if not cap.isOpened():
                    raise RuntimeError(f'Cannot open {path}')
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    if count and (w, h) != (width, height):
                        raise RuntimeError(f'Variable frame size in {path}')
                    width, height = w, h
                    count += 1
            finally:
                cap.release()
            cached = (stat.st_size, stat.st_mtime_ns, count, width, height)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_suffix(f'.{os.getpid()}.tmp')
                temporary.write_text(json.dumps(cached))
                os.replace(temporary, cache_path)
        self.cache[str(path)] = cached
        if cached[2] != expected or expected <= 0:
            raise RuntimeError(f'Frame count mismatch {path}: decoded {cached[2]}, label {expected}')
        return path, cached[3], cached[4]

    def read(self, video: str, expected: int, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return RGB float [T,C,H,W] and a real-frame mask, with zero padding."""
        frames, valid = self.read_uint8(video, expected, start, length)
        return frames.float().div_(255), valid

    def read_uint8(self, video: str, expected: int, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return RGB uint8 [T,C,H,W] and a real-frame mask, with zero padding."""
        first, physical_count = self.timeline.window(video, expected)
        path, width, height = self.verify(video, physical_count)
        frames = np.zeros((length, height, width, 3), dtype=np.uint8)
        valid = torch.zeros(length, dtype=torch.bool)
        lo, hi = max(0, start), min(expected, start + length)
        if hi > lo:
            cap = open_capture(path)
            try:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, first + lo):
                    raise RuntimeError(f'Seek failed: {path}:{lo}')
                position = cap.get(cv2.CAP_PROP_POS_FRAMES)
                if abs(position - (first + lo)) > .1:
                    raise RuntimeError(f'Inexact seek {path}: requested {first + lo}, got {position}')
                for i in range(lo, hi):
                    ok, bgr = cap.read()
                    if not ok:
                        raise RuntimeError(f'Decode failed: {path}:{i}')
                    frames[i - start] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    valid[i - start] = True
            finally:
                cap.release()
        return torch.from_numpy(frames).permute(0, 3, 1, 2), valid


def window_starts(n: int, length: int, stride: int, pad: int = 5) -> list[int]:
    """Reference overlapping starts, plus tail coverage for arbitrary strides."""
    if n <= 0 or length <= pad or not 1 <= stride <= length or pad < 0:
        raise ValueError('Need n>0, length>pad>=0 and 1<=stride<=length')
    overlap = length - stride
    starts = list(range(-pad, max(0, n - overlap), stride))
    while starts[-1] + length < n:
        starts.append(starts[-1] + stride)
    return starts


class TennisDataset(Dataset):
    """Training uses integer labels, including when optional mixup is enabled.

    Mixup returns a second integer target and weight for loss interpolation.
    Dilation overwrites in annotation order, matching the reference dataset.
    Offset target is event_frame - current_frame, clipped and scaled by length.
    """

    def __init__(self, labels: str | Path, clips: str | Path, classes: list[str],
                 length: int = 100, training: bool = False, samples: int = 10000,
                 stride: int | None = None, pad: int = 5, crop_width: int = 224,
                 flip: bool = False, jitter: bool = True, mixup: bool = False,
                 dilation: int = 0, count_cache: str | Path | None = None,
                 done_records: str | Path | None = None, offsets: str | Path | None = None,
                 raw: bool = False):
        # raw=True: return uint8 frames and a `valid` mask; colour jitter, normalization, padding
        # and mixup are then applied on the training device by prepare_batch().
        self.raw = raw
        self.labels = json.loads(Path(labels).read_text())
        self.classes = classes
        self.class_ids = {label: i + 1 for i, label in enumerate(classes)}
        self.length, self.training, self.samples = length, training, samples
        self.pad, self.crop_width = pad, crop_width
        self.flip, self.jitter, self.mixup, self.dilation = flip, jitter, mixup, dilation
        if length <= pad or pad < 0 or dilation < 0 or samples <= 0:
            raise ValueError('Invalid window, padding, dilation or sample count')
        if not self.labels or len({v['video'] for v in self.labels}) != len(self.labels):
            raise ValueError('Empty split or duplicate videos')
        for meta in self.labels:
            if meta['num_frames'] <= 0:
                raise ValueError(f'Empty clip: {meta["video"]}')
            for event in meta['events']:
                if event['label'] not in self.class_ids or not 0 <= event['frame'] < meta['num_frames']:
                    raise ValueError(f'Invalid annotation in {meta["video"]}: {event}')
        self.reader = ClipReader(clips, count_cache, done_records, offsets)
        self.weights = [v['num_frames'] for v in self.labels]
        self.windows = [] if training else [
            (i, start) for i, meta in enumerate(self.labels)
            for start in window_starts(meta['num_frames'], length,
                                       stride if stride is not None else length // 2, pad)]
        self.colour = ColorJitter(.3, .3, .3, .2)

    def __len__(self) -> int:
        return self.samples if self.training else len(self.windows)

    def sample_start(self, n: int) -> int:
        return -self.pad + random.randint(0, max(0, n - 1 + 2 * self.pad - self.length))

    def _one(self, index: int) -> dict:
        if self.training:
            meta = random.choices(self.labels, weights=self.weights, k=1)[0]
            start = self.sample_start(meta['num_frames'])
        else:
            video_index, start = self.windows[index]
            meta = self.labels[video_index]
        frames, valid = (self.reader.read_uint8 if self.raw else self.reader.read)(
            meta['video'], meta['num_frames'], start, self.length)
        target = torch.zeros(self.length, dtype=torch.long)
        for event in meta['events']:
            center = event['frame'] - start
            lo, hi = max(0, center - self.dilation), min(self.length, center + self.dilation + 1)
            if lo < hi:
                target[lo:hi] = self.class_ids[event['label']]
        offset = torch.zeros(self.length)
        offset_valid = valid.clone()
        if meta['events']:
            events = torch.tensor([e['frame'] for e in meta['events']])
            delta = events[None] - (torch.arange(self.length) + start)[:, None]
            nearest = delta.abs().argmin(1)
            offset = delta[torch.arange(self.length), nearest].float().clamp(-self.length, self.length) / self.length
        else:
            offset_valid.zero_()
        if self.training:
            if frames.shape[-1] < self.crop_width:
                raise ValueError('Frame narrower than training crop')
            left = random.randint(0, frames.shape[-1] - self.crop_width)
            frames = frames[..., left:left + self.crop_width]
            if self.flip and random.random() < .5:
                frames = frames.flip(-1)
            if self.jitter and not self.raw:
                frames = self.colour(frames)  # same transform for the whole window
        if self.raw:
            return dict(frame=frames.contiguous(), valid=valid, target=target, offset=offset,
                        offset_valid=offset_valid, video=meta['video'], start=start)
        frames = (frames - MEAN) / STD
        frames[~valid] = 0
        return dict(frame=frames, target=target, offset=offset, offset_valid=offset_valid,
                    video=meta['video'], start=start)

    def __getitem__(self, index: int) -> dict:
        result = self._one(index)
        if self.training and self.mixup:
            other = self._one(index)
            weight = random.betavariate(.2, .2)
            if self.raw:
                result.update(mix_frame=other['frame'], mix_valid=other['valid'])
            else:
                result['frame'] = result['frame'] * weight + other['frame'] * (1 - weight)
            result.update(mix_target=other['target'], mix_weight=weight,
                          mix_offset=other['offset'], mix_offset_valid=other['offset_valid'])
        return result


_GREY = torch.tensor([.299, .587, .114]).view(1, 1, 3, 1, 1)
_YIQ = torch.tensor([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]])


def colour_jitter(x: torch.Tensor, brightness: float = .3, contrast: float = .3,
                  saturation: float = .3, hue: float = .2) -> torch.Tensor:
    """Batched colour jitter for [B,T,3,H,W] in [0,1]; one random draw per window, shared by its frames.

    Brightness, contrast (about the window's mean grey level) and saturation are scale factors in
    [1-a, 1+a]; hue rotates chroma in YIQ space by up to +-hue turns.  Fixed order, clamped after
    each step.  Runs on the tensor's device, which is what makes it affordable for 100-frame windows.
    """
    count, device = x.shape[0], x.device

    def factor(amount):
        return torch.empty(count, 1, 1, 1, 1, device=device).uniform_(1 - amount, 1 + amount)

    grey = _GREY.to(device)
    x = (x * factor(brightness)).clamp_(0, 1)
    mean = (x * grey).sum(2, keepdim=True).mean((1, 3, 4), keepdim=True)
    x = ((x - mean) * factor(contrast) + mean).clamp_(0, 1)
    level = (x * grey).sum(2, keepdim=True)
    x = ((x - level) * factor(saturation) + level).clamp_(0, 1)
    angle = torch.empty(count, device=device).uniform_(-hue, hue) * (2 * torch.pi)
    cos, sin, zero, one = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
    rotation = torch.stack([one, zero, zero, zero, cos, -sin, zero, sin, cos], 1).view(count, 3, 3)
    yiq = _YIQ.to(device)
    matrix = torch.linalg.inv(yiq) @ rotation @ yiq
    return torch.einsum('bij,btjhw->btihw', matrix, x).clamp_(0, 1)


def prepare_batch(batch: dict, device: torch.device, jitter: bool = False) -> torch.Tensor:
    """Model input [B,T,C,H,W] from a loader batch, on `device`.

    Float batches (raw=False datasets) are already normalized and are only moved. For raw uint8
    batches this applies, per window, the same colour jitter to every frame, then ImageNet
    normalization, zero padding of frames outside the clip, and finally mixup with the paired window.
    """
    frames = batch['frame']
    if frames.dtype != torch.uint8:
        return frames.to(device, non_blocking=True)
    mean, std = MEAN.to(device), STD.to(device)

    def one(frames, valid):
        x = frames.to(device, non_blocking=True).float().div_(255)
        if jitter:
            x = colour_jitter(x)
        x = (x - mean) / std
        x[~valid.to(device)] = 0
        return x

    x = one(frames, batch['valid'])
    if 'mix_frame' in batch:
        weight = batch['mix_weight'].to(device).float().view(-1, 1, 1, 1, 1)
        x = x * weight + one(batch['mix_frame'], batch['mix_valid']) * (1 - weight)
    return x
