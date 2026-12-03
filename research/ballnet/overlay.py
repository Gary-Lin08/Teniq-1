"""Draw streaming inference JSON on an orientation-corrected video, with a short trail."""

import argparse
from collections import deque
import json
from pathlib import Path

import cv2

cv2.setNumThreads(0)


def iter_records(path):
    """Read the frames array emitted by infer_video without loading the document."""
    decoder = json.JSONDecoder()
    with open(path) as handle:
        buffer = ""
        while '"frames": [' not in buffer:
            block = handle.read(65536)
            if not block:
                raise ValueError("Missing frames array")
            buffer += block
        buffer = buffer.split('"frames": [', 1)[1]
        while True:
            buffer = buffer.lstrip(" \r\n\t,")
            if buffer.startswith("]"):
                return
            try:
                record, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                block = handle.read(65536)
                if not block:
                    raise ValueError("Truncated frames array") from None
                buffer += block
                continue
            yield record
            buffer = buffer[end:]


def overlay_video(video, predictions, output, *, trail=12):
    """Write mp4 in source orientation; clear the trail on missing predictions."""
    if trail < 1:
        raise ValueError("trail must be positive")
    capture = cv2.VideoCapture(str(video))
    writer = None
    count = 0
    history = deque(maxlen=trail)
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        for record in iter_records(predictions):
            ok, image = capture.read()
            if not ok:
                raise ValueError("Predictions contain more frames than video")
            if record["frame"] != count:
                raise ValueError("Predictions must have consecutive zero-based frames")
            if writer is None:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (image.shape[1], image.shape[0]))
                if not writer.isOpened():
                    raise ValueError(f"Cannot create mp4: {output}")
            if record["source"] is None:
                history.clear()
            else:
                point = (round(record["x"]), round(record["y"]))
                history.append(point)
                for a, b in zip(history, list(history)[1:]):
                    cv2.line(image, a, b, (0, 220, 255), 2, cv2.LINE_AA)
                color = (0, 255, 0) if record["source"] == "detected" else (0, 180, 255)
                cv2.circle(image, point, 5, color, 2, cv2.LINE_AA)
            writer.write(image)
            count += 1
        if capture.read()[0]:
            raise ValueError("Video contains more frames than predictions")
        return count
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trail", type=int, default=12)
    args = parser.parse_args()
    print(f"Wrote {overlay_video(args.video, args.predictions, args.out, trail=args.trail)} frames")


if __name__ == "__main__":
    main()
