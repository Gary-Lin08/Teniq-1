"""Compare hit decoding from a 30 Hz sequence of ball centres and event scores."""

import argparse
from dataclasses import asdict
import csv
import json
from pathlib import Path

import numpy as np

from tennis_engine.ball import BallPoint
from tennis_engine.events import EVENT_THRESHOLDS, pick_events
from tennis_engine.hit_decoding import HIT_THRESHOLD, RECOVERY_THRESHOLD, decode_strokes
from tennis_engine.schema import Shot


def replay(path: Path, size: tuple[int, int], *, review=False, cuts=()) -> dict:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(int(row["frame"]) != i for i, row in enumerate(rows)):
        raise ValueError("Expected consecutive rows starting at frame zero")
    points = [BallPoint((float(r["x"]), float(r["y"])), float(r["confidence"]))
              if r["x"] and r["y"] else None for r in rows]
    scores = np.array([[float(r.get("none", 0)), float(r["hit"]), float(r["bounce"])] for r in rows])
    if "none" in rows[0]:
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores.sum(axis=1) > 1.00001).any():
        raise ValueError("Expected hit and bounce probabilities, or all three logits including none")
    events = pick_events(scores, thresholds=(RECOVERY_THRESHOLD, EVENT_THRESHOLDS[1]),
                         eligible=np.array([p is not None for p in points]), independent_hits=True)
    hits = [Shot(frame=e.frame, time_s=e.frame / 30, position_px=points[e.frame].xy, player_id=None,
                 reversal_deg=None, method="learned", confidence=e.confidence)
            for e in events if e.kind == "hit"]
    bounces = [e.frame for e in events if e.kind == "bounce"]

    def frames(enabled):
        strokes = decode_strokes(
            [s for s in hits if s.confidence >= HIT_THRESHOLD], points, None, fps=30,
            image_size=size, calibration_at=lambda _: None, recover_hits=enabled,
            recovery_proposals=[s for s in hits if s.confidence < HIT_THRESHOLD], bounce_frames=bounces,
        )
        return [s.shot.frame for s in strokes]

    result = {"baseline": frames(False), "recovered": frames(True), "bounces": bounces}
    if review:
        from tennis_engine.contact_review import review_contacts
        extra = review_contacts([p.xy if p else None for p in points], scores[:, 1], scores[:, 2],
                                size, occupied=result["recovered"], cuts=cuts)
        result["review"] = [asdict(p) for p in extra]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("--review", action="store_true", help="Return manual-review suggestions separately")
    parser.add_argument("--cut", type=int, default=[], action="append", help="Cut frame (repeatable)")
    args = parser.parse_args()
    print(json.dumps(replay(args.csv, (args.width, args.height), review=args.review, cuts=args.cut)))
