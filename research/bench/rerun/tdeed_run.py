"""Re-run the T-DEED authors' released tennis checkpoint on OUR copies of the E2E-Spot clips.

Run from inside a checkout of github.com/arturxe2/T-DEED (GPL-3.0; used unmodified, not vendored):

  cd /root/autodl-tmp/tdeed/repo
  python /root/autodl-tmp/tennis/bench/rerun/tdeed_run.py --name Tennis_big --checkpoint CKPT \
      --labels LABELS/test.json --aligned-frames ALIGN/frames-aligned --frame-dir /root/autodl-tmp/tdeed/frames \
      --out OUT_PREFIX

The model, the frame reader, the window schedule (clip 100, 3/4 overlap), the horizontal-flip second
view and the conversion of frame scores to events are the authors' code (the loop below is copied
from util/eval.py:evaluate, test branch).  What this script adds: a symlink farm that presents our
aligned frames in the layout their tennis reader expects, stubs for two logging/soccer packages the
tennis path never calls, and a dump of the raw high-recall events (before any NMS) so that the same
post-processing rules and the same scorer can be applied to their model and to ours.
"""
import argparse
import gzip
import json
import os
import sys
import types
from pathlib import Path

for _name in ("wandb", "SoccerNet", "SoccerNet.Evaluation", "SoccerNet.Evaluation.ActionSpotting", "SoccerNet.Evaluation.utils"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["SoccerNet.Evaluation.ActionSpotting"].average_mAP = None
sys.modules["SoccerNet.Evaluation.utils"].LoadJsonFromZip = None
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import torch  # noqa: E402
import timm  # noqa: E402

# The authors build the backbone with ImageNet weights and then load their checkpoint over it.  The
# checkpoint is loaded strictly (every weight replaced), so the ImageNet download is skipped.
_create_model = timm.create_model
timm.create_model = lambda *a, **k: _create_model(*a, **{**k, "pretrained": False})
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402


def link_frames(labels, aligned: Path, frame_dir: Path):
    """frame_dir/<match>/frame<absolute index>.jpg -> aligned/<clip>/<index in clip>.jpg"""
    made = 0
    for item in labels:
        match, start, end = item["video"].rsplit("_", 2)
        start, end = int(start), int(end)
        if end - start != item["num_frames"]:
            raise ValueError(f"{item['video']}: name and num_frames disagree")
        folder = frame_dir / match
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(item["num_frames"]):
            source = aligned / item["video"] / f"{i:06d}.jpg"
            target = folder / f"frame{start + i}.jpg"
            if not target.is_symlink():
                if not source.is_file():
                    raise FileNotFoundError(source)
                target.symlink_to(source)
                made += 1
    return made


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Tennis_big or Tennis_small (config/Tennis/<name>.json)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--aligned-frames", type=Path, required=True)
    parser.add_argument("--frame-dir", type=Path, required=True)
    parser.add_argument("--out", required=True, help="prefix; writes <out>.recall.json.gz and <out>.summary.json")
    parser.add_argument("--limit", type=int, default=0, help="first N clips only (pipeline test)")
    args = parser.parse_args()

    from dataset.frame import ActionSpotVideoDataset
    from model.model import TDEEDModel
    from util.dataset import load_classes
    import util.eval as E
    from util.score import compute_mAPs

    config = json.loads(Path("config/Tennis", f"{args.name}.json").read_text())
    labels = json.loads(Path(args.labels).read_text())
    if args.limit:
        labels = labels[:args.limit]
    labels_path = Path(args.out + ".labels.json")
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(json.dumps(labels))
    print("linked", link_frames(labels, args.aligned_frames, args.frame_dir), "frames", flush=True)

    classes = load_classes("data/tennis/class.txt")
    model_args = argparse.Namespace(**config, model=args.name, pretrain=None, seed=1)
    model = TDEEDModel(args=model_args)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load(state)

    clip_len = config["clip_len"]
    dataset = ActionSpotVideoDataset(classes, str(labels_path), str(args.frame_dir), config["modality"], clip_len,
                                     overlap_len=clip_len // 4 * 3, stride=1, dataset="tennis")
    pred_dict = {video: (np.zeros((length, len(classes) + 1), np.float32), np.zeros(length, np.int32))
                 for video, length, _ in dataset.videos}
    # --- copied from util/eval.py:evaluate (augment=True branch: batch of one clip, plus a flipped view) ---
    for clip in tqdm(DataLoader(dataset, num_workers=8, pin_memory=True, batch_size=1), mininterval=30):
        scores, support = pred_dict[clip["video"][0]]
        for augment_inference in (False, True):
            start = clip["start"][0].item()
            _, pred_scores = model.predict(clip["frame"], augment_inference=augment_inference)
            if start < 0:
                pred_scores = pred_scores[:, -start:, :]
                start = 0
            end = start + pred_scores.shape[1]
            if end >= scores.shape[0]:
                end = scores.shape[0]
                pred_scores = pred_scores[:, :end - start, :]
            scores[start:end, :] += np.sum(pred_scores, axis=0)
            support[start:end] += pred_scores.shape[0]
    err, f1, pred_events, high_recall, _ = E.process_frame_predictions(dataset, classes, pred_dict, high_recall_score_threshold=0.01)
    # --- end of copied block ---
    with gzip.open(args.out + ".recall.json.gz", "wt") as handle:
        json.dump(high_recall, handle)

    summary = {"name": args.name, "checkpoint": args.checkpoint, "labels": args.labels, "clips": len(labels),
               "their_scorer": {}}
    tolerances = E.TOLERANCES
    for title, events in (("raw", high_recall),
                          ("nms1", E.non_maximum_supression(high_recall, window=E.WINDOWS_T[0], threshold=0.01)),
                          ("snms3", E.soft_non_maximum_supression(high_recall, window=E.WINDOWS_T[1], threshold=0.01))):
        maps, _ = compute_mAPs(dataset.labels, events, tolerances=tolerances, printed=False)
        summary["their_scorer"][title] = {f"mAP@{t}": float(m) for t, m in zip(tolerances, maps)}
        print(title, "  ".join(f"@{t} {m * 100:.2f}" for t, m in zip(tolerances, maps)), flush=True)
    Path(args.out + ".summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
