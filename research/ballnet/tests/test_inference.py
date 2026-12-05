"""CPU-only synthetic protocol tests; never read the training dataset."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

from ballnet.infer import Letterbox, decode_source, infer_video, iter_heatmaps, load_checkpoint
from ballnet.overlay import iter_records, overlay_video
from ballnet.tracking import expected, scaled_reach, track

ROOT = Path(__file__).resolve().parents[2]
torch.set_num_threads(2)


class Brightest(nn.Module):
    """Mark the brightest pixel(s) independently in each of the three frames."""
    def forward(self, x):
        brightness = x.reshape(x.shape[0], 3, 3, x.shape[-2], x.shape[-1]).mean(2)
        maximum = brightness.amax(dim=(-2, -1), keepdim=True)
        return torch.where((brightness == maximum) & (maximum > .1), 20., -20.)


class ConfidenceBrightest(Brightest):
    """Bright pixels are anchors; grey pixels are weak candidates."""
    def forward(self, x):
        maps = super().forward(x)
        maximum = x.reshape(x.shape[0], 3, 3, x.shape[-2], x.shape[-1]).amax((2, 3, 4))
        logits = torch.where(maximum > .8, 2.1972246, -.4054651)
        return torch.where(maps > 0, logits[:, :, None, None], -20.)


class Slots(nn.Module):
    def forward(self, x):
        return torch.tensor([-2., 0., 2.], device=x.device)[None, :, None, None].expand(x.shape[0], 3, *x.shape[-2:])


def write_video(path, size, length=6, fps=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("MJPG video writer unavailable")
    points = []
    for i in range(length):
        image = np.zeros((size[1], size[0], 3), np.uint8)
        point = (size[0] // 3 + i * 2, size[1] // 2)
        cv2.circle(image, point, max(4, max(size) // 128), (255, 255, 255), -1)
        writer.write(image)
        points.append(point)
    writer.release()
    return points


class Coordinates(unittest.TestCase):
    def test_exact_affine_round_trip_and_synthetic_dot(self):
        for source in ((1280, 720), (640, 480), (300, 700), (401, 399), (1920, 1080)):
            box = Letterbox(source, (128, 72))
            for point in ((0., 0.), (source[0] - 1., source[1] - 1.), (17.25, 29.75)):
                self.assertTrue(np.allclose(box.to_source(*box.to_model(*point)), point, atol=1e-10))
            rw, rh, left, top = box.geometry
            mx, my = left + rw // 2, top + rh // 2
            heatmap = np.zeros((72, 128), np.float32)
            heatmap[my, mx] = .9
            # A larger peak in the padding must not displace the source dot.
            if top:
                heatmap[0, 0] = 1.
            elif left:
                heatmap[0, 0] = 1.
            candidate = decode_source(heatmap, box)[0]
            self.assertTrue(np.allclose(candidate[:2], box.to_source(mx, my), atol=1e-10))

    def test_video_coordinates_schema_and_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for size in ((320, 180), (320, 240), (180, 320), (256, 256), (512, 288)):
                with self.subTest(size=size):
                    video, output = root / 'dot.avi', root / 'track.json'
                    points = write_video(video, size, fps=24)
                    metadata = infer_video(video, output, model=Brightest(), size=(128, 72),
                                           batch=2, flip=True, device='cpu')
                    data = json.loads(output.read_text())
                    self.assertEqual(data['fps'], 24)
                    self.assertEqual(data['size'], list(size))
                    self.assertIsNone(data['checkpoint_sha256'])
                    self.assertEqual(metadata['frame_count'], 6)
                    self.assertEqual(data['parameters']['channel_order'], 'BGR')
                    self.assertEqual(list(iter_records(output)), data['frames'])
                    for i, (row, point) in enumerate(zip(data['frames'], points)):
                        self.assertEqual(set(row), {'frame', 'x', 'y', 'score', 'source', 'candidates'})
                        self.assertEqual(row['frame'], i)
                        self.assertEqual(row['source'], 'detected')
                        self.assertLessEqual(len(row['candidates']), 3)
                        self.assertGreaterEqual(row['score'], .5)
                        tolerance = max(size[0] / 128, size[1] / 72) + 1
                        self.assertLess(np.linalg.norm(np.array([row['x'], row['y']]) - point), tolerance)
                    if size == (320, 240):
                        rendered = root / 'overlay.mp4'
                        self.assertEqual(overlay_video(video, output, rendered), 6)
                        cap = cv2.VideoCapture(str(rendered))
                        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 6)
                        self.assertEqual((int(cap.get(3)), int(cap.get(4))), size)
                        self.assertTrue(cap.read()[0])
                        cap.release()

    def test_tracked_json_confidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, output = root / 'weak.avi', root / 'weak.json'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 30, (128, 72))
            for i, value in enumerate((255, 128, 255)):
                image = np.zeros((72, 128, 3), np.uint8)
                cv2.circle(image, (50 + i * 3, 36), 4, (value,) * 3, -1)
                writer.write(image)
            writer.release()
            infer_video(video, output, model=ConfidenceBrightest(), size=(128, 72), batch=2, device='cpu')
            records = json.loads(output.read_text())['frames']
            self.assertEqual([r['source'] for r in records], ['detected', 'tracked', 'detected'])
            self.assertAlmostEqual(records[1]['score'], .4, places=5)

    def test_short_videos_and_missing_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for n in (1, 2):
                write_video(root / 'short.avi', (128, 72), length=n)
                infer_video(root / 'short.avi', root / 'short.json', model=Brightest(), size=(128, 72))
                self.assertEqual(len(json.loads((root / 'short.json').read_text())['frames']), n)
            # A dark frame produces no detection and JSON nulls, not zero coordinates.
            writer = cv2.VideoWriter(str(root / 'dark.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 30, (128, 72))
            writer.write(np.zeros((72, 128, 3), np.uint8))
            writer.release()
            infer_video(root / 'dark.avi', root / 'dark.json', model=Brightest(), size=(128, 72))
            row = json.loads((root / 'dark.json').read_text())['frames'][0]
            self.assertEqual([row[k] for k in ('x', 'y', 'score', 'source')], [None] * 4)
            self.assertEqual(row['candidates'], [])


class Averaging(unittest.TestCase):
    def test_every_window_and_edges(self):
        frames = [np.zeros((8, 16, 3), np.uint8) for _ in range(6)]
        p = torch.tensor([-2., 0., 2.]).sigmoid().numpy()
        wanted = [p[0], (p[0] + p[1]) / 2, p.mean(), p.mean(), (p[1] + p[2]) / 2, p[2]]
        for batch in (1, 2, 5):
            rows = list(iter_heatmaps(Slots(), iter(frames), batch=batch))
            self.assertEqual([r[2] for r in rows], [1, 2, 3, 3, 2, 1])
            for (index, heatmap, _), value in zip(rows, wanted):
                np.testing.assert_allclose(heatmap, value, atol=1e-7)
        self.assertEqual(list(iter_heatmaps(Slots(), [])), [])
        one = list(iter_heatmaps(Slots(), frames[:1]))
        self.assertEqual(one[0][2], 3)
        np.testing.assert_allclose(one[0][1], p.mean(), atol=1e-7)
        two = list(iter_heatmaps(Slots(), frames[:2]))
        self.assertEqual([r[2] for r in two], [1, 2])
        np.testing.assert_allclose(two[1][1], (p[1] + p[2]) / 2, atol=1e-7)

    def test_lazy_consumption(self):
        consumed = []
        def frames():
            for i in range(100):
                consumed.append(i)
                yield np.zeros((8, 16, 3), np.uint8)
        stream = iter_heatmaps(Slots(), frames(), batch=2)
        self.assertEqual(next(stream)[0], 0)
        self.assertEqual(len(consumed), 4)
        stream.close()


class Tracking(unittest.TestCase):
    def test_gate_and_no_fabricated_points(self):
        rows = [[(100., 100., .9)], [(110., 105., .4)], [(120., 100., .9)]]
        self.assertEqual(track(rows)[1].xy, (110., 105.))
        rows[1] = [(110., 150., .4)]
        self.assertIsNone(track(rows)[1])
        rows[1] = []
        self.assertIsNone(track(rows)[1])
        rows[1] = [(110., 100., .29)]
        self.assertIsNone(track(rows)[1])
        self.assertIsNone(track([[(110, 100, .4)]])[0])
        self.assertEqual(expected({0: (0, 0), 1: (10, 0)}, 2), ((20., 0.), 10.))

    def test_resolution_and_fps_scaling(self):
        self.assertEqual(scaled_reach(60), 6)
        self.assertEqual(scaled_reach(15), 2)
        base = [[(100., 100., .9)], [(110., 130., .4)], [(120., 100., .9)]]
        half = [[(x / 2, y / 2, s) for x, y, s in row] for row in base]
        self.assertEqual(track(half, width=640)[1].xy, tuple(v / 2 for v in track(base)[1].xy))
        faster = [[(0, 0, .9)], [], [], [], [(40, 0, .4)], [], [], [], [(80, 0, .9)]]
        self.assertIsNone(track(faster)[4])
        self.assertEqual(track(faster, fps=60)[4].xy, (40, 0))
        # Same physical speed at twice fps gives the same speed-dependent gate.
        self.assertIsNotNone(track([[(0, 0, .9)], [(5, 34, .4)], [(10, 0, .9)]], fps=60)[1])
        self.assertIsNone(track([[(0, 0, .9)], [(5, 36, .4)], [(10, 0, .9)]], fps=60)[1])

    def test_benchmark_prints_unchanged_on_peaks_file(self):
        original = (Path(__file__).parent / 'legacy_hysteresis.txt').read_text()
        current = (ROOT / 'bench/track_hysteresis.py').read_text()
        rows = [[(100., 100., .9)], [(110., 105., .4)], [(120., 100., .9)],
                [(130., 150., .4)], [], [(150., 100., .9)], [(160., 100., .4)]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clips = {}
            for game in (1, 8, 9):
                key = f'game{game}/Clip1'
                folder = root / key
                folder.mkdir(parents=True)
                (folder / 'Label.csv').write_text('file name,visibility,x-coordinate,y-coordinate\n' +
                    ''.join(f'{i}.jpg,1,{100 + 10 * i},100\n' for i in range(len(rows))))
                clips[key] = {'game': game, 'frames': list(range(len(rows))), 'peaks': rows}
            peaks = root / 'peaks.json'
            peaks.write_text(json.dumps({'clips': clips}))
            outputs, reports = [], []
            for script in (original, current):
                output = root / 'report.json'
                stdout = io.StringIO()
                with patch.object(sys, 'argv', ['track_hysteresis.py', '--peaks', str(peaks), '--data', str(root), '--out', str(output)]), redirect_stdout(stdout):
                    exec(compile(script, str(ROOT / 'bench/track_hysteresis.py'), 'exec'),
                         {'__name__': '__main__', '__file__': str(ROOT / 'bench/track_hysteresis.py')})
                outputs.append(stdout.getvalue())
                reports.append(json.loads(output.read_text()))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(reports[0], reports[1])


class CheckpointSmoke(unittest.TestCase):
    def test_six_frames_cpu(self):
        checkpoint = ROOT / 'runs/wasb512/final.pt'
        if not checkpoint.exists():
            self.skipTest('trained checkpoint is not distributed with this repository')
        model, size = load_checkpoint(checkpoint)
        self.assertEqual(size, (512, 288))
        with tempfile.TemporaryDirectory() as directory:
            video, output = Path(directory) / 'smoke.avi', Path(directory) / 'smoke.json'
            write_video(video, size, length=6)
            result = infer_video(video, output, checkpoint=checkpoint, model=model, size=size, batch=1, device='cpu')
            self.assertEqual(result['frame_count'], 6)
            self.assertEqual(len(result['checkpoint_sha256']), 64)
            self.assertEqual(len(json.loads(output.read_text())['frames']), 6)


if __name__ == '__main__':
    unittest.main()
