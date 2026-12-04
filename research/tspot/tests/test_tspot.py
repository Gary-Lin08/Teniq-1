from __future__ import annotations
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)

from tspot.data import ClipReader, TennisDataset, window_starts
from tspot.evaluate import evaluate
from tspot.metric import compute_average_precision, compute_mAPs, get_predictions, non_maximum_supression, parse_ground_truth
from tspot.model import Spotter, TemporalMix, autocast_context
from tspot.train import EMA, NonFiniteError, batch_loss, make_scheduler, restore_checkpoint, save_checkpoint, train_epoch
from tspot.tests import reference_metric as reference

CLASSES = ['far_court_bounce', 'far_court_swing', 'far_court_serve',
           'near_court_bounce', 'near_court_swing', 'near_court_serve']


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='tspot-', dir=Path(__file__).parent)
        self.root = Path(self.temp.name)
        self.video = 'synthetic_match_0_12'
        folder = self.root / 'synthetic_match'
        folder.mkdir()
        self.path = folder / f'{self.video}.mp4'
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), 25., (96, 64))
        self.assertTrue(writer.isOpened())
        for i in range(12):
            # Large intensity intervals survive lossy MP4 and distinguish all indices.
            image = np.full((64, 96, 3), i * 18 + 10, np.uint8)
            writer.write(image)
        writer.release()
        self.meta = [dict(video=self.video, num_frames=12, num_events=2, fps=25.,
                          events=[dict(frame=0, label=CLASSES[0]), dict(frame=10, label=CLASSES[1])])]
        self.labels = self.root / 'labels.json'
        self.labels.write_text(json.dumps(self.meta))

    def tearDown(self):
        self.temp.cleanup()

    def test_frame_exact_seeks_counts_and_padding(self):
        reader = ClipReader(self.root)
        full, valid = reader.read(self.video, 12, 0, 12)
        self.assertTrue(valid.all())
        # Verify every encoded frame has the expected index, allowing codec loss.
        decoded = full.mean((1, 2, 3)).numpy() * 255
        np.testing.assert_allclose(decoded, np.arange(12) * 18 + 10, atol=5)
        for start in (-3, 0, 1, 5, 10):
            window, mask = reader.read(self.video, 12, start, 8)
            for j in range(8):
                real = 0 <= start + j < 12
                self.assertEqual(bool(mask[j]), real)
                torch.testing.assert_close(window[j], full[start+j] if real else torch.zeros_like(full[0]))
        self.assertEqual(len(reader.cache), 1)
        disk = self.root / 'counts'
        ClipReader(self.root, disk).verify(self.video, 12)
        from unittest.mock import patch
        with patch('tspot.data.cv2.VideoCapture', side_effect=AssertionError('unexpected decode')):
            self.assertEqual(ClipReader(self.root, disk).verify(self.video, 12)[1:], (96, 64))
        with self.assertRaisesRegex(RuntimeError, 'Frame count mismatch'):
            reader.read(self.video, 13, 0, 1)

    def test_sampling_augmentation_dilation_mixup(self):
        dataset = TennisDataset(self.labels, self.root, CLASSES, length=8, training=True,
                                samples=4, crop_width=64, jitter=False, flip=True, dilation=1, mixup=True)
        random.seed(15)
        starts = [dataset.sample_start(12) for _ in range(300)]
        self.assertEqual((min(starts), max(starts)), (-5, 8))
        item = dataset[0]
        self.assertEqual(item['frame'].shape, (8, 3, 64, 64))
        self.assertEqual(item['target'].dtype, torch.long)
        self.assertEqual(item['mix_target'].dtype, torch.long)
        self.assertTrue(0 <= item['mix_weight'] <= 1)
        self.assertTrue(torch.isfinite(item['frame']).all())
        evaluation = TennisDataset(self.labels, self.root, CLASSES, length=8, stride=4, dilation=1)
        first = evaluation[0]
        self.assertEqual(first['frame'].shape, (8, 3, 64, 96))
        self.assertTrue((first['frame'][:5] == 0).all())
        self.assertEqual(first['target'].tolist(), [0, 0, 0, 0, 1, 1, 1, 0])
        self.assertAlmostEqual(float(first['offset'][5]), 0.)
        self.assertAlmostEqual(float(first['offset'][6]), -1/8)

    def test_windows_cover_short_and_awkward_tails(self):
        self.assertEqual(window_starts(260, 100, 50), [-5, 45, 95, 145, 195])
        for n in (1, 3, 12, 101, 105, 149, 260):
            for stride in (1, 4, 7, 8):
                support = np.zeros(n)
                for start in window_starts(n, 8, stride):
                    support[max(0, start):min(n, start+8)] += 1
                self.assertTrue((support > 0).all(), (n, stride))

    def test_training_entrypoint_rolls_back_selects_and_resumes(self):
        import contextlib
        import io
        from unittest.mock import patch
        from tspot import train
        for split in ('train', 'val', 'test'):
            (self.root / f'{split}.json').write_text(json.dumps(self.meta))
        (self.root / 'class.txt').write_text('\n'.join(CLASSES))
        output = self.root / 'run'
        argv = ['tspot.train', '--output', str(output), '--labels', str(self.root),
                '--clips', str(self.root), '--device', 'cpu', '--dtype', 'fp32',
                '--length', '8', '--epochs', '2', '--warmup-epochs', '0',
                '--samples-per-epoch', '2', '--batch-size', '2', '--workers', '0',
                '--val-every', '1', '--no-jitter']
        actual_dataset = train.TennisDataset
        def small_dataset(*args, **kwargs):
            return actual_dataset(*args, **dict(kwargs, crop_width=64))
        actual_epoch = train.train_epoch
        calls = 0
        def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                with torch.no_grad():
                    next(args[0].parameters()).fill_(float('nan'))
                raise NonFiniteError('injected non-finite epoch')
            return actual_epoch(*args, **kwargs)
        with patch('sys.argv', argv), patch.object(train, 'Spotter', side_effect=lambda *a, **k: Tiny()), \
             patch.object(train, 'TennisDataset', side_effect=small_dataset), \
             patch.object(train, 'train_epoch', side_effect=fail_once), contextlib.redirect_stdout(io.StringIO()):
            train.main()
        records = [json.loads(line) for line in (output / 'train.jsonl').read_text().splitlines()]
        self.assertEqual(sum('rollback' in row for row in records), 1)
        validations = [r['validation']['selection_mAP'] for r in records if 'validation' in r]
        checkpoint = torch.load(output / 'best.pt', weights_only=False, map_location='cpu')
        self.assertEqual(checkpoint['best'], max(validations))
        self.assertTrue((output / 'epoch-0001.pt').exists())
        self.assertTrue((output / 'test-best' / 'metrics.json').exists())
        self.assertIn('test', records[-1])
        with patch('sys.argv', argv + ['--resume', str(output / 'last.pt')]), \
             patch.object(train, 'Spotter', side_effect=lambda *a, **k: Tiny()), \
             patch.object(train, 'TennisDataset', side_effect=small_dataset), contextlib.redirect_stdout(io.StringIO()):
            train.main()
        final = torch.load(output / 'last.pt', weights_only=False, map_location='cpu')
        self.assertEqual(final['epoch'], 1)
        self.assertEqual(final['scheduler']['last_epoch'], 2)

    def test_inference_artifacts_and_overlap(self):
        class Constant(nn.Module):
            def forward(self, x):
                logits = x.new_zeros(x.shape[0], x.shape[1], 7)
                logits[..., 1] = 2
                return {'logits': logits}
        model = Constant().train()
        dataset = TennisDataset(self.labels, self.root, CLASSES, length=8, stride=4)
        output = self.root / 'predictions'
        result = evaluate(model, dataset, torch.device('cpu'), dtype='fp32', batch_size=2, output=output)
        self.assertTrue(model.training)
        scores = np.load(output / 'scores' / f'{self.video}.npz')
        self.assertEqual(scores['scores'].shape, (12, 7))
        self.assertTrue((scores['support'] > 0).all())
        np.testing.assert_allclose(scores['scores'].sum(1), 1, atol=1e-6)
        self.assertEqual(result['tolerances'], [0, 1, 2, 4])
        self.assertTrue((output / 'events.nms.json.gz').is_file())

    def test_flip_average_is_the_mean_of_both_views(self):
        class LeftBright(nn.Module):
            # Depends on which half of the picture is brighter, so a mirror changes the output.
            def forward(self, x):
                logits = x.new_zeros(x.shape[0], x.shape[1], 7)
                width = x.shape[-1]
                logits[..., 1] = 3 * (x[..., :width // 2].mean((-3, -2, -1)) - x[..., width // 2:].mean((-3, -2, -1)))
                return {'logits': logits}
        class Mirrored(LeftBright):
            def forward(self, x):
                return super().forward(x.flip(-1))
        dataset = TennisDataset(self.labels, self.root, CLASSES, length=8, stride=4)
        def run(model, name, flip):
            evaluate(model, dataset, torch.device('cpu'), dtype='fp32', batch_size=2, output=self.root / name, flip_average=flip)
            return np.load(self.root / name / 'scores' / f'{self.video}.npz')['scores']
        import tspot.evaluate as module
        prepare = module.prepare_batch
        def lopsided(batch, device):
            frames = prepare(batch, device).clone()
            frames[..., :frames.shape[-1] // 2] += 1
            return frames
        module.prepare_batch = lopsided
        try:
            plain, mirror, both = run(LeftBright(), 'plain', False), run(Mirrored(), 'mirror', False), run(LeftBright(), 'both', True)
        finally:
            module.prepare_batch = prepare
        self.assertGreater(np.abs(plain - mirror).max(), .1)
        np.testing.assert_allclose(both, (plain + mirror) / 2, atol=1e-6)


class ModelTests(unittest.TestCase):
    def test_forward_backward_regnet400_both_temporal_modes(self):
        for mode in ('shift', 'gate'):
            with self.subTest(mode=mode):
                model = Spotter(temporal=mode, hidden=16, auxiliary=True)
                frames = torch.randn(2, 16, 3, 64, 96)
                result = model(frames)
                self.assertEqual(result['logits'].shape, (2, 16, 7))
                self.assertEqual(result['offset'].shape, (2, 16))
                loss = result['logits'].square().mean() + result['offset'].square().mean()
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                if mode == 'gate':
                    gates = [m.gate.weight for m in model.modules() if isinstance(m, TemporalMix)]
                    self.assertTrue(any(p.grad.abs().sum() > 0 for p in gates))
                self.assertTrue(next(model.backbone.parameters()).is_contiguous(memory_format=torch.channels_last))

    def test_800_bf16_dynamic_length(self):
        model = Spotter('regnet_y_800mf', hidden=8).eval()
        with torch.no_grad(), autocast_context(torch.device('cpu'), 'bf16'):
            out = model(torch.randn(1, 3, 3, 32, 48))
        self.assertEqual(out['logits'].shape, (1, 3, 7))
        self.assertTrue(torch.isfinite(out['logits']).all())
        with self.assertRaises(ValueError):
            autocast_context(torch.device('cpu'), 'fp16')

    def test_shift_no_cross_video_and_gate_identity(self):
        x = torch.arange(2*3*16.).reshape(6, 16, 1, 1)
        shift = TemporalMix(16, 'shift')
        shift.length = 3
        result = shift(x).reshape(2, 3, 16)
        self.assertTrue((result[:, -1, :2] == 0).all())
        self.assertTrue((result[:, 0, 2:4] == 0).all())
        self.assertEqual(float(result[1, 0, 0]), float(x[4, 0]))
        gate = TemporalMix(16, 'gate')
        gate.length = 3
        torch.testing.assert_close(gate(x), x)


class MetricTests(unittest.TestCase):
    def test_random_metric_and_nms_equivalence(self):
        rng = np.random.default_rng(2022)
        for _ in range(40):
            truth, pred = [], []
            for video in ('a', 'b', 'c'):
                events = [dict(frame=int(frame), label=label) for label in CLASSES
                          for frame in rng.choice(80, 5, replace=False)]
                predictions = [dict(frame=int(rng.integers(0, 80)), label=label,
                                    score=float(rng.integers(1, 101)/100))
                               for label in CLASSES for _ in range(30)]
                truth.append(dict(video=video, events=events))
                pred.append(dict(video=video, events=predictions))
            expected = []
            by_label = reference.parse_ground_truth(truth)
            for tol in (0, 1, 2, 4):
                aps = []
                for label, events in sorted(by_label.items()):
                    ranked = reference.get_predictions(pred, label)
                    ap = reference.compute_average_precision(ranked, events, tol)
                    self.assertEqual(compute_average_precision(ranked, events, tol), ap)
                    aps.append(ap)
                expected.append(float(np.mean(aps)))
            self.assertEqual(compute_mAPs(truth, pred)[0], expected)
            for radius in (0, 1, 2, 4):
                self.assertEqual(non_maximum_supression(pred, radius), reference.non_maximum_supression(pred, radius))

    def test_nms_equal_peaks_and_non_greedy_chain(self):
        pred = [dict(video='a', events=[dict(frame=f, label='hit', score=s)
                                      for f, s in [(0, .9), (1, .8), (2, .7), (5, .9), (6, .9)]])]
        self.assertEqual([e['frame'] for e in non_maximum_supression(pred, 1)[0]['events']], [0, 5, 6])
        truth = [dict(video='a', events=[dict(frame=1, label='hit')])]
        self.assertEqual(compute_mAPs(truth, [dict(video='a', events=[])])[0], [0., 0., 0., 0.])
        perfect = [dict(video='a', events=[dict(frame=1, label='hit', score=1.)])]
        self.assertEqual(compute_mAPs(truth, perfect)[0], [1., 1., 1., 1.])
        with self.assertRaises(ValueError):
            compute_mAPs(truth, [])


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 7)
        self.register_buffer('counter', torch.tensor(0))
        self.config = {'tiny': True}

    def forward(self, frames):
        return {'logits': self.linear(frames.mean((-1, -2)))}


class TrainingTests(unittest.TestCase):
    def test_ema_and_context_restoration(self):
        model = Tiny()
        ema = EMA(model, .5)
        original = copy.deepcopy(model.state_dict())
        with torch.no_grad():
            model.linear.weight.add_(2)
            model.counter.add_(3)
        ema.update(model)
        torch.testing.assert_close(ema.shadow['linear.weight'], original['linear.weight'] + 1)
        self.assertEqual(int(ema.shadow['counter']), 3)
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with ema.apply(model):
                torch.testing.assert_close(model.linear.weight, original['linear.weight'] + 1)
                raise RuntimeError('test')
        torch.testing.assert_close(model.linear.weight, original['linear.weight'] + 2)

    def test_checkpoint_rollback_after_nonfinite(self):
        torch.manual_seed(8)
        model = Tiny()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = make_scheduler(optimizer, 10, 2)
        ema = EMA(model, .8)
        batch = dict(frame=torch.randn(2, 4, 3, 2, 2), target=torch.ones(2, 4, dtype=torch.long))
        class_weights = torch.tensor([1.] + [5.]*6)
        train_epoch(model, [batch], optimizer, scheduler, ema, torch.device('cpu'), 'fp32', class_weights)
        with tempfile.TemporaryDirectory(prefix='tspot-', dir=Path(__file__).parent) as directory:
            path = Path(directory) / 'last.pt'
            random.seed(8)
            np.random.seed(8)
            save_checkpoint(path, model, optimizer, scheduler, ema, 0, .3, {}, CLASSES)
            expected_model = copy.deepcopy(model.state_dict())
            expected_ema = copy.deepcopy(ema.state_dict())
            expected_optim = copy.deepcopy(optimizer.state_dict())
            expected_scheduler = copy.deepcopy(scheduler.state_dict())
            expected_random = (random.random(), float(np.random.rand()), torch.rand(1))
            train_epoch(model, [batch], optimizer, scheduler, ema, torch.device('cpu'), 'fp32', class_weights)
            corrupted = dict(batch, frame=torch.full_like(batch['frame'], float('nan')))
            with self.assertRaises(NonFiniteError):
                train_epoch(model, [corrupted], optimizer, scheduler, ema, torch.device('cpu'), 'fp32', class_weights)
            state = restore_checkpoint(path, model, optimizer, scheduler, ema)
            self.assertEqual(state['epoch'], 0)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, expected_model[key])
                torch.testing.assert_close(ema.shadow[key], expected_ema['shadow'][key])
            self.assertEqual(scheduler.state_dict(), expected_scheduler)
            self.assertEqual(optimizer.param_groups[0]['lr'], expected_optim['param_groups'][0]['lr'])
            for key, values in expected_optim['state'].items():
                for name, value in values.items():
                    torch.testing.assert_close(optimizer.state_dict()['state'][key][name], value)
            self.assertEqual(random.random(), expected_random[0])
            self.assertEqual(float(np.random.rand()), expected_random[1])
            torch.testing.assert_close(torch.rand(1), expected_random[2])
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_mixup_integer_targets_and_auxiliary_loss(self):
        logits = torch.randn(2, 4, 7, requires_grad=True)
        offsets = torch.randn(2, 4, requires_grad=True)
        batch = dict(target=torch.ones(2, 4, dtype=torch.long), mix_target=torch.zeros(2, 4, dtype=torch.long),
                     mix_weight=torch.tensor([.2, .8]), offset=torch.zeros(2, 4),
                     offset_valid=torch.ones(2, 4, dtype=torch.bool), mix_offset=torch.ones(2, 4),
                     mix_offset_valid=torch.zeros(2, 4, dtype=torch.bool))
        loss = batch_loss(dict(logits=logits, offset=offsets), batch, torch.device('cpu'), torch.tensor([1.] + [5.]*6))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.isfinite(offsets.grad).all())


if __name__ == '__main__':
    unittest.main()
