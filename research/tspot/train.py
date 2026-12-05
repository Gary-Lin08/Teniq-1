"""AdamW training, EMA validation selection, resumable epoch rollback.

Only trusted local checkpoints should be resumed (they contain Python RNG state).
No real training is performed by importing this module.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import TennisDataset, load_classes, prepare_batch
from .evaluate import evaluate
from .model import Spotter, autocast_context


class EMA:
    """EMA floating tensors, copy integer buffers; include BN running statistics."""

    def __init__(self, model: nn.Module, decay: float = .999):
        if not 0 <= decay < 1:
            raise ValueError('EMA decay must be in [0,1)')
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[key].lerp_(value.detach(), 1 - self.decay)
            else:
                self.shadow[key].copy_(value)

    def state_dict(self):
        return dict(decay=self.decay, shadow=self.shadow)

    def load_state_dict(self, state):
        self.decay = state['decay']
        for key, value in state['shadow'].items():
            self.shadow[key].copy_(value)

    @contextmanager
    def apply(self, model: nn.Module):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


class NonFiniteError(RuntimeError):
    """An epoch must be rolled back before another optimization step."""


def seed_worker(_worker_id: int):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)


def make_scheduler(optimizer, total: int, warmup: int):
    if total <= 0 or not 0 <= warmup < total:
        raise ValueError('Need 0 <= warmup steps < total steps')

    def multiplier(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        fraction = min(1., (step - warmup) / max(1, total - warmup))
        return .5 * (1 + math.cos(math.pi * fraction))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def save_checkpoint(path: str | Path, model, optimizer, scheduler, ema,
                    epoch: int, best: float, args: dict, classes: list[str]):
    """Atomic epoch snapshot, including all state required for rollback/resume."""
    path = Path(path)
    snapshot = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), ema=ema.state_dict(), epoch=epoch,
                    best=best, args=args, classes=classes, model_config=model.config,
                    rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                             torch=torch.get_rng_state(),
                             cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    temporary = path.with_name(path.name + '.tmp')
    torch.save(snapshot, temporary)
    os.replace(temporary, path)


def copy_checkpoint(source: Path, destination: Path):
    """Atomically replace checkpoint aliases without duplicating serialization."""
    temporary = destination.with_name(destination.name + '.tmp')
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def restore_checkpoint(path, model, optimizer=None, scheduler=None, ema=None,
                       restore_rng: bool = True):
    """Restore parameters, BN buffers, optimizer moments, LR schedule, EMA and RNG."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(state['scheduler'])
    if ema is not None:
        ema.load_state_dict(state['ema'])
    if restore_rng:
        rng = state['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    return state


def finite_model(model: nn.Module) -> bool:
    checks = [torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()]
    return bool(torch.stack(checks).all()) if checks else True


def batch_loss(output: dict, batch: dict, device: torch.device,
               class_weights: torch.Tensor, offset_weight: float = .1):
    logits = output['logits'].float().transpose(1, 2)
    target = batch['target'].to(device)
    # Per-sample weighted CE normalization equals probability-target CE for mixup.
    def classification(y):
        return F.cross_entropy(logits, y, weight=class_weights, reduction='none').mean(1)
    if 'mix_target' in batch:
        weight = batch['mix_weight'].to(device).float()
        classification_loss = (weight * classification(target) +
                               (1 - weight) * classification(batch['mix_target'].to(device))).mean()
    else:
        classification_loss = F.cross_entropy(logits, target, weight=class_weights)
    if 'offset' not in output:
        return classification_loss

    def regression(key, mask_key):
        valid = batch[mask_key].to(device)
        values = F.smooth_l1_loss(output['offset'].float(), batch[key].to(device), reduction='none')
        return (values * valid).sum(1) / valid.sum(1).clamp_min(1)

    auxiliary = regression('offset', 'offset_valid')
    if 'mix_target' in batch:
        auxiliary = weight * auxiliary + (1 - weight) * regression('mix_offset', 'mix_offset_valid')
    return classification_loss + offset_weight * auxiliary.mean()


def train_epoch(model, loader, optimizer, scheduler, ema, device, dtype,
                class_weights, offset_weight=.1, grad_clip=5., jitter=False) -> float:
    model.train()
    total, count = 0., 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, dtype):
            with torch.no_grad(), torch.autocast(device.type, enabled=False):
                frames = prepare_batch(batch, device, jitter)
            output = model(frames)
            loss = batch_loss(output, batch, device, class_weights, offset_weight)
        if not bool(torch.isfinite(loss)):
            raise NonFiniteError('Non-finite loss')
        loss.backward()
        # BF16 has no loss scaler; fp16 is intentionally unsupported.
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if not bool(torch.isfinite(norm)):
            raise NonFiniteError('Non-finite gradient norm')
        optimizer.step()
        if not finite_model(model):
            raise NonFiniteError('Non-finite parameters or buffers after optimizer step')
        scheduler.step()
        ema.update(model)
        total += float(loss.detach())
        count += 1
    if not count:
        raise ValueError('Training loader contains no batches')
    return total / count


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', default='third_party/spot/data/tennis')
    parser.add_argument('--clips', default='data/spot_clips')
    parser.add_argument('--output', required=True)
    parser.add_argument('--done-records', help='Folder of per-match download records (clips carry a frame margin)')
    parser.add_argument('--offsets', help='Frame-offset calibration from spotalign.estimate')
    parser.add_argument('--count-cache', help='Shared folder for verified frame counts (default OUTPUT/frame-counts)')
    parser.add_argument('--no-test', action='store_true', help='Stop after training; do not score the test split')
    parser.add_argument('--backbone', choices=('regnet_y_400mf', 'regnet_y_800mf'), default='regnet_y_400mf')
    parser.add_argument('--temporal', choices=('shift', 'gate', 'none'), default='gate')
    parser.add_argument('--weights', help='Local torchvision ImageNet state_dict; otherwise random init')
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--auxiliary', action='store_true')
    parser.add_argument('--offset-weight', type=float, default=.1)
    parser.add_argument('--length', type=int, default=100)
    parser.add_argument('--stride', type=int, help='Evaluation window stride (default length//2)')
    parser.add_argument('--dilation', type=int, default=0)
    parser.add_argument('--flip', action='store_true')
    parser.add_argument('--mixup', action='store_true')
    parser.add_argument('--no-jitter', action='store_true')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--samples-per-epoch', type=int, default=10000)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--foreground-weight', type=float, default=5.)
    parser.add_argument('--ema-decay', type=float, default=.999)
    parser.add_argument('--val-every', type=int, default=5)
    parser.add_argument('--max-rollbacks', type=int, default=2)
    parser.add_argument('--resume', help='Trusted epoch checkpoint, normally OUTPUT/last.pt')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dtype', choices=('bf16', 'fp32'), default='bf16')
    parser.add_argument('--seed', type=int, default=2022)
    return parser


def main():
    args = get_parser().parse_args()
    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.epochs <= 0 or args.val_every <= 0 or args.max_rollbacks < 0 or args.foreground_weight <= 0:
        raise ValueError('Invalid epoch count, validation interval, rollback count or class weight')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    labels = Path(args.labels)
    classes = load_classes(labels / 'class.txt')
    dataset = TennisDataset(labels / 'train.json', args.clips, classes, args.length, True,
                            args.samples_per_epoch, flip=args.flip, mixup=args.mixup,
                            jitter=not args.no_jitter, dilation=args.dilation, count_cache=args.count_cache or root / 'frame-counts',
                            done_records=args.done_records, offsets=args.offsets, raw=True)
    val = TennisDataset(labels / 'val.json', args.clips, classes, args.length, stride=args.stride, count_cache=args.count_cache or root / 'frame-counts',
                        done_records=args.done_records, offsets=args.offsets, raw=True)
    # Worker processes are recreated each epoch, allowing RNG restoration on rollback.
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, multiprocessing_context='forkserver' if args.workers else None,
                        worker_init_fn=seed_worker, pin_memory=device.type == 'cuda')
    model = Spotter(args.backbone, args.temporal, args.hidden, args.auxiliary,
                    weights=None if args.resume else args.weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args.epochs * len(loader), args.warmup_epochs * len(loader))
    ema = EMA(model, args.ema_decay)
    first_epoch, best = 0, -1.
    best_path = root / 'best.pt'
    if args.resume:
        state = restore_checkpoint(args.resume, model, optimizer, scheduler, ema)
        # Scheduler closures are constructed here: reject silently changed recipes.
        exceptions = {'resume', 'output', 'weights', 'device', 'workers', 'clips', 'labels', 'eval_batch_size', 'done_records', 'offsets', 'no_test', 'count_cache'}
        for key, value in vars(args).items():
            if key not in exceptions and state['args'].get(key) != value:
                raise ValueError(f'Resume configuration changed: {key}')
        if state['classes'] != classes:
            raise ValueError('Resume class order mismatch')
        first_epoch, best = state['epoch'] + 1, state['best']
        if best >= 0 and not best_path.exists():
            source = Path(args.resume).parent / 'best.pt'
            if not source.exists():
                raise FileNotFoundError('Resume requires sibling best.pt to preserve validation selection')
            # No symlink to another agent or run: copy the selected trusted file.
            copy_checkpoint(source, best_path)
        if best >= 0:
            selected_state = torch.load(best_path, map_location='cpu', weights_only=False)
            if selected_state['best'] != best or selected_state['epoch'] > state['epoch']:
                raise ValueError('best.pt does not belong to the resumed checkpoint history')
    (root / 'config.json').write_text(json.dumps(vars(args), indent=2))
    last = root / 'last.pt'
    save_checkpoint(last, model, optimizer, scheduler, ema, first_epoch - 1, best, vars(args), classes)
    weights = torch.tensor([1.] + [args.foreground_weight] * 6, device=device)

    def log(record):
        print(json.dumps(record), flush=True)
        with (root / 'train.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')

    for epoch in range(first_epoch, args.epochs):
        for attempt in range(args.max_rollbacks + 1):
            try:
                loss = train_epoch(model, loader, optimizer, scheduler, ema, device, args.dtype,
                                   weights, args.offset_weight, jitter=not args.no_jitter)
                break
            except NonFiniteError as error:
                restore_checkpoint(last, model, optimizer, scheduler, ema)
                log(dict(epoch=epoch, rollback=attempt + 1, error=str(error)))
                if attempt == args.max_rollbacks:
                    raise RuntimeError('Repeated non-finite epoch; last good state restored') from error
        record = dict(epoch=epoch, train_loss=loss, lr=optimizer.param_groups[0]['lr'])
        selected = False
        if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
            with ema.apply(model):
                metrics = evaluate(model, val, device, args.dtype, args.eval_batch_size, args.workers)
            record['validation'] = metrics
            if metrics['selection_mAP'] > best:
                best = metrics['selection_mAP']
                selected = True
        checkpoint = root / f'epoch-{epoch:04d}.pt'
        save_checkpoint(checkpoint, model, optimizer, scheduler, ema, epoch, best, vars(args), classes)
        # All snapshots contain optimizer, RNG, scheduler and EMA for exact rollback.
        copy_checkpoint(checkpoint, last)
        if selected:
            copy_checkpoint(checkpoint, best_path)
        log(record)
    if not best_path.exists():
        raise RuntimeError('No validation-selected checkpoint exists')
    if args.no_test:
        return
    state = restore_checkpoint(best_path, model, ema=ema, restore_rng=False)
    test = TennisDataset(labels / 'test.json', args.clips, classes, args.length, stride=args.stride, count_cache=args.count_cache or root / 'frame-counts',
                         done_records=args.done_records, offsets=args.offsets, raw=True)
    with ema.apply(model):
        result = evaluate(model, test, device, args.dtype, args.eval_batch_size, args.workers,
                          root / 'test-best')
    log(dict(test_checkpoint_epoch=state['epoch'], test=result))


if __name__ == '__main__':
    main()
