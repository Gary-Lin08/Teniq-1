"""Small synthetic margin clips; no real dataset traversal."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
import torch
from tspot.data import ClipReader, TennisDataset, MEAN, STD

torch.set_num_threads(2)


class MarginTests(unittest.TestCase):
    def test_physical_offset_and_label_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            match, video = 'test_match', 'test_match_2_10'
            (root/match).mkdir()
            writer = cv2.VideoWriter(str(root/match/f'{video}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 25., (48, 32))
            self.assertTrue(writer.isOpened())
            for i in range(13):
                writer.write(np.full((32, 48, 3), 10+i*16, np.uint8))
            writer.release()
            done = root/'done'
            done.mkdir()
            (done/f'{match}.json').write_text(json.dumps(dict(margin=3, frames_per_point={video:13})))
            offsets = root/'offsets.json'
            offsets.write_text(json.dumps({match: [dict(from_start=0, to_start=None, offset=-1)]}))
            reader = ClipReader(root, done_records=done, offsets=offsets)
            frame, valid = reader.read(video, 8, -2, 12)
            self.assertEqual(valid.tolist(), [False, False]+[True]*8+[False, False])
            np.testing.assert_allclose(frame[2:10].mean((1, 2, 3)).numpy()*255, 10+np.arange(1,9)*16, atol=5)
            self.assertTrue((frame[~valid] == 0).all())
            labels = root/'labels.json'
            labels.write_text(json.dumps([dict(video=video, num_frames=8, events=[dict(frame=0, label='hit')])]))
            dataset = TennisDataset(labels, root, ['hit'], length=8, done_records=done, offsets=offsets)
            item = dataset[0]
            self.assertTrue((item['frame'][:5] == 0).all())
            self.assertEqual(item['target'][5], 1)
            pixel = (item['frame'][5:6]*STD+MEAN).mean()*255
            self.assertAlmostEqual(float(pixel), 26, delta=5)
            with self.assertRaisesRegex(RuntimeError, 'Frame count mismatch'):
                ClipReader(root).read(video, 8, 0, 1)


if __name__ == '__main__':
    unittest.main()
