"""Prepare the 13 amateur videos for the video spotters (docs/amateur-event-protocol.md).

Each video is scaled to 224 pixels high (aspect ratio, frame count and frame rate kept, rotation
applied), named amateur_<id>_0_<frames> so the existing clip readers resolve it, and listed in an
E2E-Spot style label file with no events (the truth is labelled separately and never given to a model).
"""
import json
import subprocess
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "amevents" / "input"


def count_frames(path):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    n, size = 0, None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        n, size = n + 1, (frame.shape[1], frame.shape[0])
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return n, size, fps


def main():
    items = []
    for video in sorted((ROOT / "data/amateur").glob("*.mp4")):
        n, (w, h), fps = count_frames(video)
        name = f"amateur_{video.stem}_0_{n}"
        target = OUT / "clips" / f"amateur_{video.stem}" / f"{name}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        size = (int(w / h * 224), 224)          # same rule and same cv2.resize default as spotdata/fetch_clips.py
        writer = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                                   "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                                   "-pix_fmt", "yuv420p", "-g", "30", str(target)], stdin=subprocess.PIPE)
        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.stdin.write(cv2.resize(frame, size).tobytes())
        capture.release()
        writer.stdin.close()
        if writer.wait() != 0:
            raise SystemExit(f"ffmpeg failed for {video.name}")
        m, (sw, sh), _ = count_frames(target)
        if m != n:
            raise SystemExit(f"{video.name}: {n} frames in, {m} out")
        items.append({"video": name, "num_frames": n, "num_events": 0, "events": [], "fps": fps, "width": sw, "height": sh,
                      "source": video.name, "source_size": [w, h]})
        print(name, (w, h), "->", (sw, sh), round(fps, 3), flush=True)
    labels = OUT / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "test.json").write_text(json.dumps(items, indent=1))
    (labels / "class.txt").write_text((ROOT / "third_party/spot/data/tennis/class.txt").read_text())


if __name__ == "__main__":
    main()
