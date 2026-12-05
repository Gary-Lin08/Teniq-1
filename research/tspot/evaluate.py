"""Full-width sliding-window inference and reference raw/NMS mAP reporting."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TennisDataset, load_classes, prepare_batch
from .metric import compute_mAPs, non_maximum_supression, score_events
from .model import Spotter, autocast_context


@torch.inference_mode()
def evaluate(model: Spotter, dataset: TennisDataset, device: torch.device,
             dtype: str = 'bf16', batch_size: int = 1, workers: int = 0,
             output: str | Path | None = None, nms_window: int = 1,
             flip_average: bool = False) -> dict:
    """Average overlapping softmax scores; padded frames never get support.

    With `flip_average`, each window is also run mirrored left-right and the two probability
    maps are averaged (the six classes are near/far court events, unchanged by a mirror).

    Output scores are probabilities. Selection metric follows reference training:
    mean raw (pre-NMS) mAP at tolerances 1,2,4, with no test-set selection.
    """
    if dataset.training:
        raise ValueError('Evaluation requires deterministic full-width windows')
    was_training = model.training
    model.eval()
    sums = {v['video']: np.zeros((v['num_frames'], len(dataset.classes) + 1), np.float32)
            for v in dataset.labels}
    support = {v: np.zeros(len(s), np.int32) for v, s in sums.items()}
    try:
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, multiprocessing_context='forkserver' if workers else None,
                            pin_memory=device.type == 'cuda', shuffle=False)
        for batch in loader:
            frames = prepare_batch(batch, device)
            with autocast_context(device, dtype):
                logits = model(frames)['logits']
            probabilities = logits.float().softmax(-1)
            if flip_average:
                with autocast_context(device, dtype):
                    mirrored = model(frames.flip(-1))['logits']
                probabilities = (probabilities + mirrored.float().softmax(-1)) / 2
            probabilities = probabilities.cpu().numpy()
            for i, video in enumerate(batch['video']):
                start = int(batch['start'][i])
                lo, hi = max(0, start), min(len(sums[video]), start + dataset.length)
                if hi > lo:
                    sums[video][lo:hi] += probabilities[i, lo-start:hi-start]
                    support[video][lo:hi] += 1
        root = Path(output) if output else None
        if root:
            (root / 'scores').mkdir(parents=True, exist_ok=True)
        by_video = {v['video']: v for v in dataset.labels}
        predictions = []
        for video, scores in sorted(sums.items()):
            counts = support[video]
            if np.any(counts == 0):
                raise RuntimeError(f'Uncovered frames in {video}')
            scores /= counts[:, None]
            if not np.isfinite(scores).all():
                raise FloatingPointError(f'Non-finite inference scores: {video}')
            predictions.append(score_events(video, scores, dataset.classes, by_video[video]['fps']))
            if root:
                # Dataset identifiers may contain directories; keep outputs flat.
                filename = video.replace('/', '__') + '.npz'
                np.savez_compressed(root / 'scores' / filename, scores=scores, support=counts)
        suppressed = non_maximum_supression(predictions, nms_window)
        raw, tolerances = compute_mAPs(dataset.labels, predictions)
        nms, _ = compute_mAPs(dataset.labels, suppressed)
        metrics = dict(tolerances=tolerances, raw_mAP=raw, nms_mAP=nms,
                       selection_mAP=float(np.mean(raw[1:])), nms_window=nms_window,
                       threshold=.01, units='fraction')
        if root:
            for name, value in [('events.raw.json.gz', predictions), ('events.nms.json.gz', suppressed)]:
                with gzip.open(root / name, 'wt') as stream:
                    json.dump(value, stream)
            (root / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        return metrics
    finally:
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--labels', default='third_party/spot/data/tennis')
    parser.add_argument('--clips', default='data/spot_clips')
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--output', required=True)
    parser.add_argument('--done-records')
    parser.add_argument('--offsets')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dtype', choices=('bf16', 'fp32'), default='bf16')
    parser.add_argument('--length', type=int)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--nms-window', type=int, default=1)
    parser.add_argument('--flip-average', action='store_true',
                        help='average each window with its left-right mirror')
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    names = load_classes(Path(args.labels) / 'class.txt')
    if checkpoint['classes'] != names:
        raise ValueError('Checkpoint class order does not match labels')
    model = Spotter(**checkpoint['model_config']).to(args.device)
    # Evaluation defaults to the same EMA state used for validation selection.
    model.load_state_dict(checkpoint['ema']['shadow'])
    length = args.length or checkpoint['args']['length']
    dataset = TennisDataset(Path(args.labels) / f'{args.split}.json', args.clips,
                            names, length=length, stride=args.stride,
                            count_cache=Path(args.output) / 'frame-counts',
                            done_records=args.done_records, offsets=args.offsets, raw=True)
    result = evaluate(model, dataset, torch.device(args.device), args.dtype,
                      args.batch_size, args.workers, args.output, args.nms_window, args.flip_average)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
