"""Audit a saved court track against freshly decoded source video."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tennis_engine.court import court_corner_displacement, court_lines, project_points
from tennis_engine.court_alignment import exclusion_mask, paint_mask
from tennis_engine.court_track import CourtTrack
from tennis_engine.schema import Analysis
from tennis_engine.video import open_video


def full_court_coverage(frame, homography, player_boxes):
    """Measure all nine lines at one-pixel spacing in the source image."""
    height, width = frame.shape[:2]
    paint = paint_mask(frame)
    excluded = exclusion_mask((width, height), player_boxes, padding=3)
    if excluded is not None:
        paint &= ~excluded
    distance = cv2.distanceTransform(255 - paint, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    lines = project_points(court_lines().reshape(-1, 2), homography).reshape(-1, 2, 2)
    hits = samples = 0
    for segment in lines:
        if not np.isfinite(segment).all():
            continue
        start, end = np.rint(segment).astype(int)
        visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
        if not visible:
            continue
        count = int(np.ceil(np.linalg.norm(np.subtract(end, start)))) + 1
        x, y = np.rint(np.linspace(start, end, count)).astype(int).T
        if excluded is not None:
            keep = excluded[y, x] == 0
            x, y = x[keep], y[keep]
        hits += np.count_nonzero(distance[y, x] <= 4.)
        samples += len(x)
    return float(hits / samples) if samples else None


def audit(report: Analysis, source: Path) -> dict:
    track = CourtTrack.from_analysis(report)
    cuts = set(report.camera_cuts or ())
    boxes = {frame.frame: [player.box_px for player in frame.players] for frame in report.players or ()}
    coverage = {}
    jumps = {}
    previous = None
    indices = range(report.video.frames)
    with open_video(source) as (_, frames):
        for index, frame in zip(indices, frames, strict=True):
            fit = track.calibration_at(index)
            if fit is not None:
                value = full_court_coverage(frame, fit.court_to_image, boxes.get(index, ()))
                if value is not None:
                    coverage[index] = value
                if previous is not None and index not in cuts:
                    jumps[index] = court_corner_displacement(fit, previous)
            previous = fit
    values = list(coverage.values())
    windows = []
    for first in range(report.video.frames - 9):
        last = first + 9
        if all(index in coverage for index in range(first, last + 1)) and not cuts.intersection(range(first + 1, last + 1)):
            windows.append({
                "first_frame": first,
                "last_frame": last,
                "mean_within_4px": float(np.mean([coverage[index] for index in range(first, last + 1)])),
                "max_corner_jump_px": max(jumps[index] for index in range(first + 1, last + 1)),
            })
    worst = min(windows, key=lambda window: window["mean_within_4px"], default=None)
    largest_jump = max(jumps, key=jumps.get) if jumps else None
    return {
        "min_within_4px": min(values, default=None),
        "median_within_4px": float(np.median(values)) if values else None,
        "max_corner_jump_px": jumps.get(largest_jump),
        "max_corner_jump_frame": largest_jump,
        "worst_10_frame_window": worst,
        "within_4px_by_frame": coverage,
        "corner_jump_px_by_frame": jumps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(audit(Analysis.model_validate_json(args.analysis.read_bytes()), args.video), indent=2))
