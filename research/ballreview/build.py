"""Build the amateur ball-tracking review set: sample frames, freeze predictions, export JPEGs.

Protocol: docs/amateur-ball-protocol.md (registered before any label existed).
For every video two contiguous, non-overlapping segments are drawn with a fixed seed:
  * "prelabel" frames, shown to the reviewer with the model's prediction, and
  * "blind" frames, shown without it (to measure how much seeing the prediction sways the reviewer).
Frames are decoded exactly like ballnet.infer (OpenCV, orientation applied), so indices match.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SEED, PRELABEL, BLIND = 20261202, 124, 30


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, default=ROOT / "data/amateur")
    parser.add_argument("--predictions", type=Path, default=ROOT / "out/amateur-ball")
    parser.add_argument("--out", type=Path, default=ROOT / "ballreview/set")
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--max-side", type=int, default=1920, help="JPEGs are downscaled to this longer side; coordinates stay in source pixels")
    args = parser.parse_args()
    rng = random.Random(SEED)
    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    items, registry = [], {}
    for video in sorted(args.videos.glob("*.mp4")):
        name = video.stem
        pred_path = args.predictions / f"{name}.json"
        pred = json.loads(pred_path.read_text())
        n = pred["frame_count"]
        registry[name] = {"video_sha256": sha256(video), "prediction_sha256": sha256(pred_path), "frames": n,
                          "size": pred["size"], "fps": pred["fps"], "checkpoint_sha256": pred["checkpoint_sha256"]}
        need = PRELABEL + BLIND
        if n < need:
            raise SystemExit(f"{name}: only {n} frames")
        start = rng.randrange(0, n - need + 1)
        blind_first = rng.random() < .5
        a = range(start, start + (BLIND if blind_first else PRELABEL))
        b = range(a.stop, start + need)
        segments = {"blind": a, "prelabel": b} if blind_first else {"prelabel": a, "blind": b}
        wanted = {f: mode for mode, frames in segments.items() for f in frames}
        registry[name]["segments"] = {mode: [frames.start, frames.stop] for mode, frames in segments.items()}
        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        index = 0
        while index <= max(wanted):
            ok, frame = capture.read()
            if not ok:
                raise SystemExit(f"{name}: decode stopped at {index}")
            if index in wanted:
                h, w = frame.shape[:2]
                assert [w, h] == pred["size"], (name, w, h, pred["size"])
                scale = min(1., args.max_side / max(w, h))
                small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame
                file = f"frames/{name}_{index:05d}.jpg"
                cv2.imwrite(str(args.out / file), small, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                row = pred["frames"][index]
                assert row["frame"] == index
                items.append({"id": f"{name}/{index}", "video": name, "frame": index, "mode": wanted[index], "image": file,
                              "size": [w, h], "pred": None if row["x"] is None else [round(row["x"], 2), round(row["y"], 2)],
                              "pred_score": row["score"]})
            index += 1
        capture.release()
        print(name, registry[name]["segments"], flush=True)
    # reviewing order: video by video, frames in order (motion helps the eye), blind segment first
    items.sort(key=lambda it: (it["video"], it["mode"] != "blind", it["frame"]))
    manifest = {"seed": SEED, "prelabel_per_video": PRELABEL, "blind_per_video": BLIND, "videos": registry, "items": items}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (args.out / "manifest.js").write_text("window.MANIFEST = " + json.dumps({"items": items, "seed": SEED}) + ";\n")
    print(len(items), "frames;", sum(i["mode"] == "blind" for i in items), "blind")


if __name__ == "__main__":
    main()
