"""Post-processing variants for saved spotting scores, chosen on the validation split.

Recent papers on the E2E-Spot tennis benchmark (T-DEED, AdaSpot) report mAP after soft
non-maximum suppression rather than the hard NMS of the original paper, and AdaSpot's re-runs of
the E2E-Spot checkpoints gain about one mAP@1 point from that alone.  This module scores the
per-frame class probabilities written by tspot.evaluate (OUTPUT/scores/*.npz) under several
post-processing rules, optionally after averaging the probabilities of several models.

Soft NMS here: per video and class, repeatedly take the highest-scoring remaining event, keep it,
and multiply the score of every other event within `window` frames by d^2 / (window + 1)^2, where
d is the frame distance; stop below `threshold`.  (Quadratic decay as in the public T-DEED code,
written from its description; the rule is selected on validation data, so an inexact match to
another paper's implementation cannot leak test information.)
"""

import argparse
import copy
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metric import compute_mAPs, non_maximum_supression, score_events


def soft_non_maximum_suppression(pred, window=2, threshold=.01):
    if window < 0:
        raise ValueError('window must be nonnegative')
    result = []
    for video in pred:
        grouped = defaultdict(list)
        for event in video['events']:
            grouped[event['label']].append(dict(event))
        kept = []
        for events in grouped.values():
            frames = np.array([e['frame'] for e in events])
            scores = np.array([e['score'] for e in events], dtype=np.float64)
            alive = np.ones(len(events), bool)
            while alive.any():
                best = int(np.argmax(np.where(alive, scores, -np.inf)))
                if scores[best] < threshold:
                    break
                alive[best] = False
                kept.append({**events[best], 'score': float(scores[best])})
                distance = np.abs(frames - frames[best])
                near = alive & (distance <= window)
                scores[near] *= distance[near] ** 2 / (window + 1) ** 2
        kept.sort(key=lambda e: (e['frame'], e['label']))
        output = copy.deepcopy(video)
        output['events'] = kept
        output['num_events'] = len(kept)
        result.append(output)
    return result


RULES = {
    'raw': lambda p: p,
    'nms1': lambda p: non_maximum_supression(p, 1),
    'nms2': lambda p: non_maximum_supression(p, 2),
    'snms1': lambda p: soft_non_maximum_suppression(p, 1),
    'snms2': lambda p: soft_non_maximum_suppression(p, 2),
    'snms3': lambda p: soft_non_maximum_suppression(p, 3),
}


def load_scores(folders, labels):
    """Average per-frame probabilities over models; every model must cover every video."""
    predictions = []
    classes = None
    for item in labels:
        name = item['video'].replace('/', '__') + '.npz'
        stack = [np.load(Path(folder) / 'scores' / name)['scores'] for folder in folders]
        if len({s.shape for s in stack}) != 1:
            raise ValueError(f"score shapes differ for {item['video']}")
        predictions.append((item, np.mean(stack, axis=0)))
    return predictions, classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True, help='tspot.evaluate output folders (averaged if several)')
    parser.add_argument('--labels', required=True, help='split json, e.g. LABELS/val.json')
    parser.add_argument('--classes', required=True, help='class.txt')
    parser.add_argument('--rules', nargs='+', default=list(RULES), choices=list(RULES))
    parser.add_argument('--out')
    parser.add_argument('--dump-events', help='write the averaged, unsuppressed events (json.gz), usable as --reference of tspot.paired')
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text())
    classes = [line.strip() for line in Path(args.classes).read_text().splitlines() if line.strip()]
    scored, _ = load_scores(args.runs, labels)
    predictions = [score_events(item['video'], scores, classes, item['fps']) for item, scores in scored]
    if args.dump_events:
        with gzip.open(args.dump_events, 'wt') as stream:
            json.dump(predictions, stream)
    report = {'runs': args.runs, 'labels': args.labels, 'videos': len(labels), 'units': 'fraction', 'rules': {}}
    for rule in args.rules:
        maps, tolerances = compute_mAPs(labels, RULES[rule](predictions))
        report['rules'][rule] = dict(zip([f'mAP@{t}' for t in tolerances], maps))
        print(f'{rule:6} ' + '  '.join(f'@{t} {m * 100:6.2f}' for t, m in zip(tolerances, maps)))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
