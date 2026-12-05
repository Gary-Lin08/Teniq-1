"""E2E-Spot metric port (BSD-3-Clause).

Copyright 2022 James Hong, Haotian Zhang, Matthew Fisher, Michael Gharbi,
Kayvon Fatahalian

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation and/or
other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
from collections import defaultdict
from bisect import bisect_left, bisect_right
import copy
import numpy as np


def parse_ground_truth(truth):
    label_dict = defaultdict(lambda: defaultdict(list))
    for video in truth:
        for event in video['events']:
            label_dict[event['label']][video['video']].append(event['frame'])
    return label_dict


def get_predictions(pred, label=None):
    result = [(v['video'], e['frame'], e['score']) for v in pred for e in v['events']
              if label is None or e['label'] == label]
    result.sort(key=lambda x: x[-1], reverse=True)
    return result


def compute_average_precision(pred, truth, tolerance=0, min_precision=0):
    """Reference ranked greedy matching and interpolated precision integral.

    Equal-distance ties follow annotation order. Only unrecalled ground-truth
    frames compete. AP is a fraction; absent predicted positives yield zero.
    """
    total = sum(len(x) for x in truth.values())
    if not total:
        raise ValueError('AP requires a class with ground truth')
    recalled, precisions = set(), []
    previous = 1
    for rank, (video, frame, score) in enumerate(pred, 1):
        if not 0 <= score <= previous:
            raise ValueError('Predictions must have descending probabilities')
        previous = score
        closest = None
        for gt in truth.get(video, []):
            if (video, gt) in recalled:
                continue
            if closest is None or abs(frame - closest) > abs(frame - gt):
                closest = gt
        if closest is not None and abs(frame - closest) <= tolerance:
            recalled.add((video, closest))
            precision = len(recalled) / rank
            precisions.append(precision)
            if precision < min_precision:
                break
    interpolated, maximum = [], 0
    for precision in reversed(precisions):
        maximum = max(maximum, precision)
        interpolated.append(maximum)
    return sum(reversed(interpolated)) / total


def compute_mAPs(truth, pred, tolerances=(0, 1, 2, 4)):
    """Return (fractional mAPs, tolerances), averaging truth-present classes."""
    if {v['video'] for v in truth} != {v['video'] for v in pred}:
        raise ValueError('Video set mismatch')
    by_label = parse_ground_truth(truth)
    if not by_label:
        raise ValueError('No ground-truth events')
    maps = [float(np.mean([compute_average_precision(get_predictions(pred, label), events, tol)
                           for label, events in sorted(by_label.items())])) for tol in tolerances]
    return maps, list(tolerances)


def non_maximum_supression(pred, window=1):
    """Reference local maxima (not greedy NMS), inclusive radius, ties kept.

    Even a peak itself suppressed by a stronger neighbor suppresses lower peaks.
    Distinct events at the same frame do not suppress one another.
    """
    if window < 0:
        raise ValueError('NMS window must be nonnegative')
    result = []
    for video in pred:
        grouped = defaultdict(list)
        for event in video['events']:
            grouped[event['label']].append(event)
        kept = []
        for events in grouped.values():
            events = sorted(events, key=lambda e: e['frame'])
            frames = [e['frame'] for e in events]
            for event in events:
                lo = bisect_left(frames, event['frame'] - window)
                hi = bisect_right(frames, event['frame'] + window)
                if not any(other['frame'] != event['frame'] and other['score'] > event['score']
                           for other in events[lo:hi]):
                    kept.append(event)
        kept.sort(key=lambda e: e['frame'])
        output = copy.deepcopy(video)
        output['events'] = copy.deepcopy(kept)
        output['num_events'] = len(kept)
        result.append(output)
    return result


def score_events(video: str, scores: np.ndarray, classes: list[str], fps: float,
                 threshold: float = .01) -> dict:
    """Reference high-recall events: all foreground probabilities >= .01."""
    events = [dict(frame=i, label=classes[j - 1], score=float(scores[i, j]))
              for i in range(len(scores)) for j in range(1, len(classes) + 1)
              if scores[i, j] >= threshold]
    return dict(video=video, fps=fps, events=events)
