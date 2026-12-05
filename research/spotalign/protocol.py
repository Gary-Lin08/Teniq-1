"""Shared protocol: half-open clip-start ranges; physical frame = lead+f+offset."""
from __future__ import annotations
import gzip
import json
from pathlib import Path


def load_json(path: str | Path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def video_parts(video: str) -> tuple[str, int, int]:
    if Path(video).name != video or video in ('.', '..'):
        raise ValueError(f'Unsafe video: {video}')
    match, start, end = video.rsplit('_', 2)
    start, end = int(start), int(end)
    if not match or not 0 <= start < end:
        raise ValueError(f'Invalid video: {video}')
    return match, start, end


def entries(paths: list[Path]) -> list[dict]:
    result = {}
    for path in paths:
        for row in load_json(path):
            video_parts(row['video'])
            if not isinstance(row['num_frames'], int) or row['num_frames'] <= 0:
                raise ValueError('num_frames must be positive')
            if row['video'] in result and row != result[row['video']]:
                raise ValueError(f'Conflicting labels: {row["video"]}')
            result[row['video']] = row
    return list(result.values())


class Timeline:
    """Optional done directory and offsets; missing margin info retains legacy reads.

    Supplying offsets requires coverage of every requested clip. Done counts are
    checked against the margin protocol, then verified against decoded files.
    """
    def __init__(self, done_records: str | Path | None = None,
                 offsets: str | Path | None = None):
        self.done = Path(done_records) if done_records is not None else None
        self.offsets = load_json(offsets) if offsets is not None else None
        self.records: dict[str, dict] = {}

    def window(self, video: str, num_frames: int) -> tuple[int, int]:
        match, start, end = video_parts(video)
        offset = 0
        if self.offsets is not None:
            segments = [s for s in self.offsets.get(match, [])
                        if s['from_start'] <= start and
                        (s['to_start'] is None or start < s['to_start'])]
            if len(segments) != 1 or type(segments[0]['offset']) is not int:
                raise ValueError(f'Offsets need unique integer coverage: {video}')
            offset = segments[0]['offset']
        record = {}
        if self.done is not None:
            if match not in self.records:
                path = self.done / f'{match}.json'
                self.records[match] = load_json(path) if path.exists() else {}
            record = self.records[match]
        if 'margin' not in record:
            if offset:
                raise ValueError(f'Nonzero offset requires margin info: {video}')
            return 0, num_frames
        margin = record['margin']
        if type(margin) is not int or margin < 0 or end - start != num_frames:
            raise ValueError(f'Invalid margin protocol: {video}')
        lead = min(margin, start)
        expected = num_frames + lead + margin
        if record.get('frames_per_point', {}).get(video) != expected:
            raise ValueError(f'Missing/inconsistent done count: {video}')
        first = lead + offset
        if first < 0 or first + num_frames > expected:
            raise ValueError(f'Window leaves margin clip: {video}')
        return first, expected
