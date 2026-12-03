from __future__ import annotations
import contextlib
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from spotalign.estimate import calibrate, estimate, evidence, main
from spotalign.protocol import Timeline
from spotalign.unpack import unpack


def synthetic():
    """Deterministic simulated d: biased jitter, with a single physical -1 slip."""
    labels, predictions = [], []
    for match in ('clean', 'step'):
        for i in range(40):
            offset = -1 if match == 'step' and i >= 20 else 0
            video = f'{match}_{i*100}_{i*100+90}'
            truth, pred = [], []
            for j, jitter in enumerate([-1, 0, 0, 0, 0, 1, 1, 1]):
                frame = 8+j*10
                truth.append(dict(frame=frame, label='hit'))
                pred.append(dict(frame=frame-jitter+offset, label='hit', score=.95))
            labels.append(dict(video=video, num_frames=90, events=truth))
            predictions.append(dict(video=video, events=pred))
    return labels, predictions


class EstimateTests(unittest.TestCase):
    def test_known_change_and_bias(self):
        labels, predictions = synthetic()
        rows = evidence(labels, predictions, .5)
        anchors = {'clean': [dict(from_start=0, to_start=None)]}
        probability, selected = calibrate(rows, anchors, 8)
        self.assertEqual(len(selected), 40)
        self.assertAlmostEqual(float(probability @ np.arange(-6, 7)), .25, delta=.01)
        offsets, changes = estimate(rows, probability)
        self.assertEqual([s['offset'] for s in offsets['clean']], [0])
        self.assertEqual([s['offset'] for s in offsets['step']], [0, -1])
        self.assertLessEqual(abs(changes[0]['from_start']-2000), 100)
        self.assertGreater(changes[0]['gain_after_penalty'], 0)
        auto_p, _ = calibrate(rows, None, 8)
        auto, _ = estimate(rows, auto_p)
        self.assertEqual([s['offset'] for s in auto['step']], [0, -1])

    def test_minimum_sparse_and_short_excursion(self):
        labels, predictions = synthetic()
        rows = evidence(labels, predictions, .5)
        probability, _ = calibrate(rows, {'clean': [dict(from_start=0, to_start=None)]}, 8)
        clean = [r for r in rows if r['match'] == 'clean']
        for r in clean[18:21]:
            r['histogram'] = [0, 0, 0, 0, 80, 0, 0]
        offsets, _ = estimate(clean, probability, minimum=8, penalty=12)
        # No segment can rest on just the three excursion clips.
        self.assertEqual([s['offset'] for s in offsets['clean']], [0])
        empty = evidence(labels[:3], [], .5)
        offsets, _ = estimate(empty, probability)
        self.assertEqual(offsets['clean'][0]['offset'], 0)
        self.assertTrue(offsets['clean'][0]['support']['insufficient_evidence'])
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            calibrate(empty, None, 8)

    def test_peaks_threshold_and_cli_artifacts(self):
        labels, predictions = synthetic()
        predictions[0]['events'] += [dict(frame=7, label='hit', score=.6),
                                     dict(frame=8, label='other', score=1.)]
        rows = evidence(labels, predictions, .9)
        self.assertEqual(sum(rows[0]['histogram']), 8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = []
            for name, records in zip(('train', 'val', 'test'), (labels[:30], labels[30:60], labels[60:])):
                path = root / f'{name}.json'
                path.write_text(json.dumps(records))
                files.append(str(path))
            pred = root / 'pred.recall.json.gz'
            with gzip.open(pred, 'wt') as stream:
                json.dump(predictions, stream)
            argv = ['estimate', '--labels', *files, '--predictions', str(pred), '--output', str(root / 'out')]
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            out = root / 'out'
            self.assertEqual(json.loads((out/'diagnostics.json').read_text())['splits_used'], ['train', 'val', 'test'])
            self.assertEqual(len((out/'clips.csv').read_text().splitlines()), 81)
            self.assertIn('not blind test', (out/'report.txt').read_text())


class UnpackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = 'margin_match_3_11'
        self.clips = self.root / 'clips'
        folder = self.clips / 'margin_match'
        folder.mkdir(parents=True)
        writer = cv2.VideoWriter(str(folder/f'{self.video}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 25., (48, 32))
        self.assertTrue(writer.isOpened())
        for i in range(14):
            writer.write(np.full((32, 48, 3), 10+i*15, np.uint8))
        writer.release()
        self.labels = self.root/'train.json'
        self.labels.write_text(json.dumps([dict(video=self.video, num_frames=8, events=[])]))
        self.done = self.root/'done'
        self.done.mkdir()
        (self.done/'margin_match.json').write_text(json.dumps(dict(margin=3, frames_per_point={self.video:14})))
        self.offsets = self.root/'offsets.json'
        self.offsets.write_text(json.dumps({'margin_match':[dict(from_start=0, to_start=None, offset=-1)]}))
        self.out = self.root/'out'

    def tearDown(self):
        self.temp.cleanup()

    def run_unpack(self, **kw):
        return unpack(self.clips, [self.labels], self.out, self.done, self.offsets, workers=1, **kw)

    def test_exact_frames_resume_corruption_and_quality(self):
        result = self.run_unpack()
        self.assertEqual(result['clips_ok'], 1)
        dest = self.out/self.video
        self.assertEqual(len(list(dest.glob('*.jpg'))), 8)
        values = [cv2.imread(str(dest/f'{i:06d}.jpg')).mean() for i in range(8)]
        np.testing.assert_allclose(values, 10+np.arange(2, 10)*15, atol=5)
        self.assertEqual(self.run_unpack()['clips'][0]['reused_frames'], 8)
        (dest/'000002.jpg').write_bytes(b'broken')
        (dest/'999999.jpg').write_bytes(b'stale')
        self.assertEqual(self.run_unpack()['clips'][0]['written_frames'], 1)
        self.assertEqual(len(list(dest.glob('*.jpg'))), 8)
        self.assertEqual(self.run_unpack(quality=90)['clips'][0]['written_frames'], 8)
        # Changing offsets also invalidates resume provenance.
        self.offsets.write_text(json.dumps({'margin_match':[dict(from_start=0, to_start=None, offset=0)]}))
        self.assertEqual(self.run_unpack()['clips'][0]['written_frames'], 8)
        self.assertAlmostEqual(cv2.imread(str(dest/'000000.jpg')).mean(), 55, delta=5)

    def test_dry_run_multiprocess_and_reject_bad_count(self):
        result = self.run_unpack(dry_run=True)
        self.assertEqual(result['estimated_jpeg_bytes'], 8*20000)
        self.assertFalse(self.out.exists())
        command = [sys.executable, '-m', 'spotalign.unpack', '--clips', str(self.clips), '--labels', str(self.labels),
                   '--output', str(self.out), '--done-records', str(self.done), '--offsets', str(self.offsets), '--workers', '2']
        run = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stderr)
        # Done record is internally valid but disagrees with the real file.
        self.labels.write_text(json.dumps([dict(video='margin_match_3_12', num_frames=9, events=[])]))
        old = self.clips/'margin_match'/f'{self.video}.mp4'
        old.rename(old.with_name('margin_match_3_12.mp4'))
        (self.done/'margin_match.json').write_text(json.dumps(dict(margin=3, frames_per_point={'margin_match_3_12':15})))
        result = self.run_unpack()
        self.assertEqual(result['clips_ok'], 0)
        self.assertFalse((self.out/'margin_match_3_12'/'.complete.json').exists())

    def test_bounds_and_legacy(self):
        timeline = Timeline(self.done, self.offsets)
        self.assertEqual(timeline.window(self.video, 8), (2, 14))
        self.assertEqual(Timeline().window(self.video, 8), (0, 8))
        self.offsets.write_text(json.dumps({'margin_match':[dict(from_start=0, to_start=None, offset=-4)]}))
        with self.assertRaisesRegex(ValueError, 'Window leaves'):
            Timeline(self.done, self.offsets).window(self.video, 8)
        with self.assertRaisesRegex(ValueError, 'margin info'):
            Timeline(None, self.offsets).window(self.video, 8)
        self.offsets.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'coverage'):
            Timeline(self.done, self.offsets).window(self.video, 8)


if __name__ == '__main__':
    unittest.main()
