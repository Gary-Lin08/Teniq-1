"""Re-run the AdaSpot authors' released tennis checkpoint on OUR 796x448 copies of the test clips.

Run from inside a checkout of github.com/arturxe2/AdaSpot (MIT; used unmodified):

  cd ~/tennis-models/third_party/adaspot/repo
  python ~/tennis-models/bench/rerun/adaspot_run.py --name Tennis_big --checkpoint CKPT \
      --labels MATCH_LABELS.json --clips WORK448/clips --done-records WORK448/done --offsets OFFSETS.json \
      --frames SCRATCH_DIR --out OUT_PREFIX --device mps

The model, the frame reader, the window schedule (clip 100, half overlap) and the conversion of frame
scores to events are the authors' code (the loop is copied from util/eval.py:evaluate).  Added here:
clips are unpacked to JPEG frames a few at a time with our calibrated frame offsets (the disk cannot
hold a whole match), and the raw high-recall events are dumped before any NMS so that the same rules
and the same scorer can be applied to their model and to ours.  Differences from the authors' own
run that cannot be avoided here: Apple-silicon inference in 32-bit floats instead of CUDA bfloat16
autocast, and frames that come from our H.264 copies of the broadcast.
"""
import argparse
import gzip
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

for _name in ("wandb", "SoccerNet", "SoccerNet.Evaluation", "SoccerNet.Evaluation.ActionSpotting", "SoccerNet.Evaluation.utils"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["SoccerNet.Evaluation.ActionSpotting"].average_mAP = None
sys.modules["SoccerNet.Evaluation.utils"].LoadJsonFromZip = None
sys.modules["SoccerNet.Evaluation.utils"].AverageMeter = None
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import torch  # noqa: E402
import timm  # noqa: E402

# The authors build the backbone with ImageNet weights and then load their checkpoint over it.  The
# checkpoint is loaded strictly (every weight replaced), so the ImageNet download is skipped.
_create_model = timm.create_model
timm.create_model = lambda *a, **k: _create_model(*a, **{**k, "pretrained": False})
from torch.utils.data import DataLoader  # noqa: E402


def namespace(d):
    return argparse.Namespace(**{k: namespace(v) for k, v in d.items()}) if isinstance(d, dict) else d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--done-records", type=Path, required=True)
    parser.add_argument("--offsets", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True, help="scratch folder for unpacked JPEG frames (emptied chunk by chunk)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tennis-root", type=Path, required=True, help="folder that contains our spotalign package")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--chunk", type=int, default=24, help="clips unpacked at a time")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=1, help="windows per forward pass (authors use 4 on a 24 GB GPU; results do not depend on it)")
    args = parser.parse_args()

    sys.path.append(str(args.tennis_root))
    from spotalign.unpack import unpack
    from dataset.frame import ActionSpotVideoDataset
    from model.model import AdaSpot
    from util.dataset import load_classes
    import util.eval as E

    config = json.loads(Path("config/Tennis", f"{args.name}.json").read_text())
    labels = json.loads(Path(args.labels).read_text())
    if args.limit:
        labels = labels[:args.limit]
    classes = load_classes("data/tennis/class.txt")
    device = torch.device(args.device)
    model_args = namespace(config["model"])      # same three copies as main.py:update_args
    model_args.clip_len, model_args.dataset, model_args.num_classes = (
        config["data"]["clip_len"], config["data"]["dataset"], config["data"]["num_classes"])
    for key in ("lowres_loss", "highres_loss"):
        if not hasattr(model_args, key):
            setattr(model_args, key, config["training"][key])
    model = AdaSpot(device=device, args_model=model_args, args_training=namespace(config["training"]),
                    classes=classes, elements=None)
    model.load(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.clean_modules()
    clip_len = config["data"]["clip_len"]

    events, started, frames_done = [], time.time(), 0
    for first in range(0, len(labels), args.chunk):
        chunk = labels[first:first + args.chunk]
        chunk_path = Path(args.out + ".chunk.json")
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_text(json.dumps(chunk))
        shutil.rmtree(args.frames, ignore_errors=True)
        summary = unpack(args.clips, [chunk_path], args.frames, args.done_records, args.offsets, workers=args.workers, quality=92)
        if summary.get("clips_ok") != len(chunk):
            raise SystemExit(f"unpack failed: {json.dumps(summary)[:600]}")
        dataset = ActionSpotVideoDataset(str(chunk_path), classes=classes, frame_dir=str(args.frames), clip_len=clip_len,
                                         dataset="tennis", stride=1, overlap_len=clip_len // 2)
        pred_dict = {video: (np.zeros((length, len(classes) + 1), np.float32), np.zeros(length, np.int32))
                     for video, length, _ in dataset.videos}
        # --- copied from util/eval.py:evaluate ---
        for clip in DataLoader(dataset, num_workers=args.workers, batch_size=args.batch, prefetch_factor=1):
            _, batch_pred_scores = model.predict(clip["frame"], use_amp=False)
            for i in range(clip["frame"].shape[0]):
                video = clip["video"][i]
                scores, support = pred_dict[video]
                pred_scores = batch_pred_scores[i]
                start = clip["start"][i].item()
                if start < 0:
                    pred_scores = pred_scores[-start:, :]
                    start = 0
                end = start + pred_scores.shape[0]
                if end >= scores.shape[0]:
                    end = scores.shape[0]
                    pred_scores = pred_scores[:end - start, :]
                scores[start:end, :] += pred_scores
                support[start:end] += (pred_scores.sum(axis=1) != 0) * 1
        _, _, _, high_recall, _ = E.process_frame_predictions(dataset, classes, pred_dict, high_recall_score_threshold=0.01)
        # --- end of copied block ---
        events.extend(high_recall)
        frames_done += sum(item["num_frames"] for item in chunk)
        print(json.dumps({"clips": first + len(chunk), "of": len(labels), "frames": frames_done,
                          "frames_per_second": round(frames_done / (time.time() - started), 1)}), flush=True)
    shutil.rmtree(args.frames, ignore_errors=True)
    with gzip.open(args.out + ".recall.json.gz", "wt") as handle:
        json.dump(events, handle)
    Path(args.out + ".summary.json").write_text(json.dumps(
        {"name": args.name, "checkpoint": args.checkpoint, "clips": len(labels), "frames": frames_done, "device": args.device,
         "precision": "fp32", "minutes": round((time.time() - started) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
