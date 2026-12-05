"""Estimate offsets from offset-zero predictions; uses labels from all supplied splits.

Differences d=label-prediction obey d=bias-offset. Integer offset and model
bias are unidentifiable without zero anchors. Explicit anchors are preferred;
automatic anchors assume contiguous blocks with mean |d|<=anchor_tolerance
are unshifted. These are assumptions, never independent alignment validation.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from spotalign.protocol import entries, load_json, video_parts


def evidence(labels: list[dict], predictions: list[dict], confidence: float) -> list[dict]:
    lookup = {}
    for row in predictions:
        if row['video'] in lookup:
            raise ValueError(f'Duplicate prediction: {row["video"]}')
        lookup[row['video']] = row['events']
    unknown = set(lookup) - {r['video'] for r in labels}
    if unknown:
        raise ValueError(f'Predictions without labels: {sorted(unknown)[:3]}')
    result = []
    for row in labels:
        match, start, _ = video_parts(row['video'])
        hist = np.zeros(7, dtype=int)
        # Dense recall output is first reduced to local maxima of the same class.
        by_class = {}
        for event in lookup.get(row['video'], []):
            if not np.isfinite(event['score']) or not 0 <= event['score'] <= 1 or type(event['frame']) is not int:
                raise ValueError('Invalid prediction frame/score')
            if event['score'] >= confidence:
                scores = by_class.setdefault(event['label'], {})
                scores[event['frame']] = max(scores.get(event['frame'], 0), event['score'])
        peaks = {label: [(f, s) for f, s in scores.items()
                         if s >= scores.get(f-1, -1) and s >= scores.get(f+1, -1)]
                 for label, scores in by_class.items()}
        for event in row['events']:
            near = [(abs(event['frame']-f), -s, f) for f, s in peaks.get(event['label'], [])
                    if abs(event['frame']-f) <= 3]
            if near:
                hist[event['frame'] - min(near)[2] + 3] += 1
        result.append(dict(video=row['video'], match=match, start=start,
                           histogram=hist.tolist(), predicted=row['video'] in lookup))
    return sorted(result, key=lambda r: (r['match'], r['start']))


def calibrate(rows: list[dict], anchors: dict | None, minimum: int,
              tolerance: float = .4) -> tuple[np.ndarray, list[str]]:
    selected = []
    if anchors is not None:
        for r in rows:
            if any(s['from_start'] <= r['start'] and
                   (s['to_start'] is None or r['start'] < s['to_start'])
                   for s in anchors.get(r['match'], [])):
                selected.append(r)
    else:
        # Non-overlapping chronological blocks avoid selecting individual jitter errors.
        for match in sorted({r['match'] for r in rows}):
            group = [r for r in rows if r['match'] == match and sum(r['histogram'])]
            for i in range(0, len(group)-minimum+1, minimum):
                block = group[i:i+minimum]
                h = np.sum([r['histogram'] for r in block], axis=0)
                if abs(float(h @ np.arange(-3, 4) / h.sum())) <= tolerance:
                    selected.extend(block)
    if sum(bool(sum(r['histogram'])) for r in selected) < minimum:
        raise ValueError('Insufficient zero-anchor clips; provide --anchors with known unshifted ranges')
    h = np.sum([r['histogram'] for r in selected], axis=0).astype(float)
    # Positive pseudocounts permit rare tail errors and integer translations.
    p = np.full(13, .5)
    p[3:10] += h
    return p / p.sum(), [r['video'] for r in selected]


def fit(hist: np.ndarray, probability: np.ndarray, states: list[int], penalty: float,
        minimum: int) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Exact penalized segmentation; every segment needs N informative clips.

    Each state also needs N clips individually preferring it (ties allowed).
    Equal objectives prefer fewer segments. Log probabilities are conditioned
    on the +/-3 matching window to account for truncated observations.
    """
    logp = []
    for offset in states:
        p = probability[np.arange(-3, 4) + offset + 6]
        logp.append(np.log(p / p.sum()))
    scores = hist @ np.array(logp).T
    prefix = np.vstack([np.zeros(len(states)), scores.cumsum(0)])
    counts = np.r_[0, (hist.sum(1) > 0).cumsum()]
    votes = ((scores >= scores.max(1, keepdims=True)-1e-10) & (hist.sum(1, keepdims=True)>0))
    support_prefix = np.vstack([np.zeros(len(states), dtype=int), votes.cumsum(0)])
    n = len(hist)
    dp = np.full(n+1, -np.inf)
    changes = np.full(n+1, n+1)
    back = {}
    dp[0], changes[0] = 0, 0
    for end in range(1, n+1):
        for start in range(end):
            if counts[end]-counts[start] < minimum or not np.isfinite(dp[start]):
                continue
            values = prefix[end]-prefix[start]
            supported = support_prefix[end]-support_prefix[start] >= minimum
            if not supported.any():
                continue
            k = int(np.where(supported, values, -np.inf).argmax())
            value = dp[start] + values[k] - (penalty if start else 0)
            count = changes[start] + 1
            if value > dp[end]+1e-10 or (abs(value-dp[end]) <= 1e-10 and count < changes[end]):
                dp[end], changes[end], back[end] = value, count, (start, k)
    if n not in back:
        # Insufficient evidence: conservative zero offset, explicitly flagged by caller.
        return [(0, n, states.index(0))], prefix
    segments = []
    end = n
    while end:
        start, k = back[end]
        segments.append((start, end, k))
        end = start
    return list(reversed(segments)), prefix


def estimate(rows: list[dict], probability: np.ndarray, penalty: float = 12,
             minimum: int = 8, states: list[int] | None = None) -> tuple[dict, list[dict]]:
    states = [0, -1, 1, -2, 2, -3, 3] if states is None else states
    offsets, changes = {}, []
    for match in sorted({r['match'] for r in rows}):
        group = [r for r in rows if r['match'] == match]
        hist = np.array([r['histogram'] for r in group])
        segs, prefix = fit(hist, probability, states, penalty, minimum)
        output = []
        scores = np.diff(prefix, axis=0)
        for a, b, k in segs:
            values = prefix[b]-prefix[a]
            alternatives = np.delete(values, k)
            supporting = int(((scores[a:b, k] >= scores[a:b].max(1)-1e-10) &
                              (hist[a:b].sum(1)>0)).sum())
            support = dict(events=int(hist[a:b].sum()),
                           informative_clips=int((hist[a:b].sum(1)>0).sum()),
                           supporting_clips=supporting,
                           log_likelihood=float(values[k]),
                           gain_over_next_offset=float(values[k]-alternatives.max()),
                           insufficient_evidence=supporting < minimum)
            output.append(dict(from_start=0 if a == 0 else group[a]['start'],
                               to_start=group[b]['start'] if b < len(group) else None,
                               offset=states[k], clips=b-a, support=support))
            for r in group[a:b]:
                r['offset'] = states[k]
        for (a, b, k), (_, c, j) in zip(segs, segs[1:]):
            gain = (prefix[b]-prefix[a])[k] + (prefix[c]-prefix[b])[j] - (prefix[c]-prefix[a]).max()
            changes.append(dict(match=match, from_start=group[b]['start'],
                                previous_clip_start=group[b-1]['start'], likelihood_gain=float(gain),
                                gain_after_penalty=float(gain-penalty)))
        offsets[match] = output
    return offsets, changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True)
    parser.add_argument('--labels', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--anchors', type=Path, help='JSON match -> [{from_start,to_start}] known offset-zero ranges')
    parser.add_argument('--confidence', type=float, default=.5)
    parser.add_argument('--penalty', type=float, default=12)
    parser.add_argument('--min-clips', type=int, default=8)
    parser.add_argument('--anchor-tolerance', type=float, default=.4)
    args = parser.parse_args()
    if args.min_clips < 1 or args.penalty < 0 or not 0 <= args.confidence <= 1 or args.anchor_tolerance < 0:
        parser.error('Invalid confidence, penalty, minimum or anchor tolerance')
    rows = evidence(entries(args.labels), [r for p in args.predictions for r in load_json(p)], args.confidence)
    probability, anchor_ids = calibrate(rows, load_json(args.anchors) if args.anchors else None,
                                        args.min_clips, args.anchor_tolerance)
    offsets, changes = estimate(rows, probability, args.penalty, args.min_clips)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'offsets.json').write_text(json.dumps(offsets, indent=2)+'\n')
    metadata = dict(labels_used=[str(p) for p in args.labels], splits_used=[p.stem for p in args.labels],
                    predictions=[str(p) for p in args.predictions],
                    calibration='explicit zero anchors' if args.anchors else 'ASSUMED zero blocks near d=0',
                    anchors=anchor_ids, bias_mean=float(probability @ np.arange(-6, 7)),
                    residual_probability=probability.tolist(), changes=changes,
                    confidence=args.confidence, penalty=args.penalty, min_clips=args.min_clips,
                    missing_predictions=sum(not r['predicted'] for r in rows))
    (args.output / 'diagnostics.json').write_text(json.dumps(metadata, indent=2)+'\n')
    with (args.output / 'clips.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['video', 'match', 'start', 'predicted', 'offset', 'events', 'mean_d']+[f'd_{i}' for i in range(-3, 4)])
        for r in rows:
            h = np.array(r['histogram'])
            writer.writerow([r['video'], r['match'], r['start'], r['predicted'], r['offset'], int(h.sum()),
                             float(h @ np.arange(-3, 4)/h.sum()) if h.sum() else '']+h.tolist())
    report = ['Label splits used: '+', '.join(metadata['labels_used']),
              'Labels from validation/test are calibration inputs: downstream results are not blind test results.',
              'Sign: physical frame = lead + label frame + offset; d = bias - offset.',
              'Ranges are half-open clip-start ranges, not exact source-frame change locations.',
              'Calibration: '+metadata['calibration'], f'Model mean d: {metadata["bias_mean"]:.6f}',
              f'Missing prediction clips: {metadata["missing_predictions"]}',
              'No evidence / fewer than N informative clips: offset 0, insufficient_evidence=true.',
              'Likelihoods assume independent event errors; gains are diagnostics, not calibrated p-values.',
              'Changes:'] + [json.dumps(c) for c in changes]
    (args.output / 'report.txt').write_text('\n'.join(report)+'\n')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
