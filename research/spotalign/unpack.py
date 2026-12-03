"""Sequential margin-aware JPEG export; no resampling, resizing, or frame seeking.

Resume trusts matching source stat, offset, count and JPEG quality only, and
rechecks every JPEG by decoding it. Every source is decoded to EOF on every run.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import cv2
from spotalign.protocol import Timeline, entries, video_parts


def extract(task: tuple[dict, str, str, int, int, int]) -> dict:
    """Stage output until the complete source count and selected window pass."""
    cv2.setNumThreads(1)
    entry, source, output, quality, first, expected = task
    video, n = entry['video'], entry['num_frames']
    source_path, dest = Path(source), Path(output) / video
    result = dict(video=video, first=first, expected_source_frames=expected,
                  decoded_frames=0, written_frames=0, reused_frames=0, bytes=0)
    cap = None
    try:
        stat = source_path.stat()
        signature = dict(source=str(source_path.resolve()), size=stat.st_size,
                         mtime_ns=stat.st_mtime_ns, first=first, num_frames=n,
                         expected_source_frames=expected, quality=quality, protocol=1)
        dest.mkdir(parents=True, exist_ok=True)
        marker = dest / '.complete.json'
        try:
            reusable = json.loads(marker.read_text()) == signature
        except (OSError, ValueError):
            reusable = False
        marker.unlink(missing_ok=True)
        if first < 0 or first+n > expected:
            raise ValueError('Window leaves margin clip')
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise ValueError(f'Cannot open {source}')
        with tempfile.TemporaryDirectory(prefix='.stage-', dir=dest) as temporary:
            stage = Path(temporary)
            count = selected = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if first <= count < first+n:
                    index = count-first
                    target = dest / f'{index:06d}.jpg'
                    prior = cv2.imread(str(target)) if reusable and target.exists() else None
                    if prior is not None and prior.shape == frame.shape:
                        result['reused_frames'] += 1
                    else:
                        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                        if not ok:
                            raise OSError(f'JPEG encode failed at {index}')
                        (stage / target.name).write_bytes(encoded.tobytes())
                        result['written_frames'] += 1
                    selected += 1
                count += 1
            result['decoded_frames'] = count
            after = source_path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('Source changed during decode')
            if count != expected or selected != n:
                raise ValueError(f'Count mismatch: decoded {count}, expected {expected}; selected {selected}/{n}')
            for path in stage.iterdir():
                path.replace(dest / path.name)
        wanted = {f'{i:06d}.jpg' for i in range(n)}
        for path in dest.glob('*.jpg'):
            if path.name not in wanted:
                path.unlink()
        if {p.name for p in dest.glob('*.jpg')} != wanted:
            raise ValueError('Output JPEG count mismatch')
        result['bytes'] = sum((dest / name).stat().st_size for name in wanted)
        temp_marker = marker.with_suffix('.tmp')
        temp_marker.write_text(json.dumps(signature)+'\n')
        temp_marker.replace(marker)
        result['status'] = 'ok'
    except Exception as error:
        result.update(status='error', error=f'{type(error).__name__}: {error}')
    finally:
        if cap is not None:
            cap.release()
    return result


def unpack(clips: Path, labels: list[Path], output: Path, done_records: Path | None = None,
           offsets: Path | None = None, workers: int = 2, quality: int = 88,
           dry_run: bool = False, bytes_per_frame: int = 20000) -> dict:
    """Resolve only labelled paths; dry-run estimates disk from an explicit JPEG size assumption."""
    if workers < 1 or not 1 <= quality <= 100 or bytes_per_frame <= 0:
        raise ValueError('Invalid workers, JPEG quality, or size estimate')
    timeline = Timeline(done_records, offsets)
    tasks = []
    for row in entries(labels):
        match, _, _ = video_parts(row['video'])
        first, count = timeline.window(row['video'], row['num_frames'])
        source = clips / match / f'{row["video"]}.mp4'
        if not source.is_file():
            raise FileNotFoundError(source)
        tasks.append((row, str(source), str(output), quality, first, count))
    frames = sum(t[0]['num_frames'] for t in tasks)
    summary = dict(labels_used=[str(p) for p in labels], clips_total=len(tasks),
                   frames=frames, quality=quality, dry_run=dry_run,
                   estimated_jpeg_bytes=frames*bytes_per_frame,
                   assumed_bytes_per_frame=bytes_per_frame,
                   estimate_note='Heuristic, excludes filesystem overhead; staging can temporarily require one extra clip per worker.')
    if dry_run:
        return summary
    output.mkdir(parents=True, exist_ok=True)
    if workers == 1:
        results = [extract(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(extract, tasks))
    summary.update(clips_ok=sum(r['status'] == 'ok' for r in results), clips=results)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clips', type=Path, required=True)
    parser.add_argument('--labels', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--done-records', type=Path)
    parser.add_argument('--offsets', type=Path, help='Omit for offset zero')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--quality', type=int, default=88)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--bytes-per-frame', type=int, default=20000)
    args = parser.parse_args()
    summary = unpack(args.clips, args.labels, args.output, args.done_records, args.offsets,
                     args.workers, args.quality, args.dry_run, args.bytes_per_frame)
    print(json.dumps({k: v for k, v in summary.items() if k != 'clips'}, indent=2))
    return int(not args.dry_run and summary['clips_ok'] != summary['clips_total'])


if __name__ == '__main__':
    raise SystemExit(main())
