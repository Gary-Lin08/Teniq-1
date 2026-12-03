"""Raw uint8 batches prepared on the device must equal the CPU float pipeline."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from tspot.data import TennisDataset, prepare_batch


class RawBatchTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        (root / 'clips').mkdir()
        writer = cv2.VideoWriter(str(root / 'clips' / 'm_0_30.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 25, (240, 224))
        rng = np.random.default_rng(0)
        for _ in range(30):
            writer.write(rng.integers(0, 255, (224, 240, 3), dtype=np.uint8))
        writer.release()
        self.labels = root / 'val.json'
        self.labels.write_text(json.dumps([dict(video='m_0_30', num_frames=30, fps=25,
                                                events=[dict(frame=12, label='a')])]))
        self.clips = root / 'clips'

    def tearDown(self):
        self.folder.cleanup()

    def batches(self, **kwargs):
        dataset = TennisDataset(self.labels, self.clips, ['a'], length=20, stride=10, **kwargs)
        return list(DataLoader(dataset, batch_size=2))

    def test_evaluation_windows_match(self):
        for floats, raw in zip(self.batches(), self.batches(raw=True)):
            self.assertEqual(raw['frame'].dtype, torch.uint8)
            prepared = prepare_batch(raw, torch.device('cpu'))
            self.assertTrue(torch.allclose(prepared, prepare_batch(floats, torch.device('cpu')), atol=1e-6))
            self.assertTrue(torch.equal(raw['target'], floats['target']))

    def test_mixup_and_jitter_shapes(self):
        dataset = TennisDataset(self.labels, self.clips, ['a'], length=20, training=True, samples=4,
                                mixup=True, raw=True)
        batch = next(iter(DataLoader(dataset, batch_size=4)))
        prepared = prepare_batch(batch, torch.device('cpu'), jitter=True)
        self.assertEqual(tuple(prepared.shape), (4, 20, 3, 224, 224))
        self.assertTrue(torch.isfinite(prepared).all())
        padded = ~batch['valid'] & ~batch['mix_valid']
        self.assertTrue((prepared[padded] == 0).all())


if __name__ == '__main__':
    unittest.main()


class ColourJitterTest(unittest.TestCase):
    def test_identity_and_range(self):
        from tspot.data import colour_jitter
        torch.manual_seed(0)
        x = torch.rand(3, 4, 3, 8, 8)
        self.assertTrue(torch.allclose(colour_jitter(x, 0, 0, 0, 0), x, atol=1e-5))
        y = colour_jitter(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(((y >= 0) & (y <= 1)).all())
        self.assertFalse(torch.allclose(y, x))

    def test_grey_is_unchanged_by_hue_and_saturation(self):
        from tspot.data import colour_jitter
        torch.manual_seed(1)
        x = torch.rand(2, 3, 1, 8, 8).expand(2, 3, 3, 8, 8).contiguous()
        self.assertTrue(torch.allclose(colour_jitter(x, 0, 0, .3, .2), x, atol=1e-3))
