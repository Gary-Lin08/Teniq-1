"""Draw a compact, fixed-FPS match review overlay."""

from bisect import bisect_right
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .court import COURT_KEYPOINTS, DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, court_lines, project_points
from .court_track import CourtTrack
from .profiling import NO_TIMINGS, StageTimings
from .schema import Analysis, Point, ScoreSnapshot
from .video import open_video

BALL = (74, 232, 216)
INK = (214, 234, 241)
DARK = (34, 46, 21)
OUT = (43, 56, 161)
OUT_MARK = (180, 193, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _pixel(point: Point) -> tuple[int, int]:
    return round(point[0]), round(point[1])


def _label(image: np.ndarray, text: str, x: float, y: float, scale: float, background=DARK) -> None:
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, 1)
    x = max(5, min(round(x), image.shape[1] - width - 9))
    y = max(height + 8, min(round(y), image.shape[0] - baseline - 6))
    cv2.rectangle(image, (x - 5, y - height - 4), (x + width + 5, y + baseline + 2), background, -1)
    cv2.putText(image, text, (x, y), FONT, scale, INK, 1, cv2.LINE_AA)


def _dot(image: np.ndarray, point: Point, size: int, alpha: float) -> None:
    x, y = _pixel(point)
    left, right = max(0, x - size - 1), min(image.shape[1], x + size + 2)
    top, bottom = max(0, y - size - 1), min(image.shape[0], y + size + 2)
    if left >= right or top >= bottom:
        return
    region = image[top:bottom, left:right]
    patch = region.copy()
    cv2.circle(patch, (x - left, y - top), size, BALL, -1, cv2.LINE_AA)
    cv2.addWeighted(patch, alpha, region, 1 - alpha, 0, dst=region)


def _minimap(image: np.ndarray, bounces, scale: float) -> None:
    w, h = round(65 * scale), round(122 * scale)
    left = image.shape[1] - w - 17
    top = round(image.shape[0] * .28)
    cv2.rectangle(image, (left - 7, top - 7), (left + w + 7, top + h + 7), DARK, -1)

    def xy(point: Point) -> tuple[int, int]:
        x, y = point
        return left + round(w * x / DOUBLES_WIDTH_M), top + round(h * y / LENGTH_M)

    for start, end in court_lines():
        cv2.line(image, xy(start), xy(end), INK, 1, cv2.LINE_AA)
    cv2.line(image, xy((0, NET_Y_M)), xy((DOUBLES_WIDTH_M, NET_Y_M)), INK, 1, cv2.LINE_AA)
    for bounce in bounces:
        if bounce.court_position_m is None:
            continue
        x, y = bounce.court_position_m
        if -1 <= x <= DOUBLES_WIDTH_M + 1 and -1 <= y <= LENGTH_M + 1:
            color = OUT_MARK if bounce.line_call in ("out", "uncertain") else INK
            cv2.circle(image, xy((x, y)), max(2, round(3 * scale)), color, -1, cv2.LINE_AA)


def _score_bug(image: np.ndarray, score: ScoreSnapshot, player_ids: tuple[int, int], scale: float) -> None:
    scale = min(scale, (image.shape[1] - 12) / 260)
    left, top = 10, 10
    columns = (8, 88, 140, 208)
    cv2.rectangle(image, (left, top), (left + round(248 * scale), top + round(68 * scale)), DARK, -1)
    rows = [("Player", "Sets", "Games", "Pts")]
    for i, player in enumerate(player_ids):
        server = "*" if score.server_player_id == player else ""
        rows.append((f"P{player}{server}", str(score.sets[i]), str(score.games[i]), score.point_labels[i]))
    for row, fields in enumerate(rows):
        for offset, text in zip(columns, fields):
            origin = left + round(offset * scale), top + round((16 + 22 * row) * scale)
            cv2.putText(image, text, origin, FONT, .51 * scale, INK, 1, cv2.LINE_AA)


def render_overlay(
    video: Path, analysis: Analysis, court: CourtTrack, path: Path, *, fps_override: float | None = None,
    trail_frames: int = 14, progress: Callable[[str, float], None] | None = None,
    timings: StageTimings = NO_TIMINGS,
) -> None:
    fps = analysis.video.fps
    if fps is None:
        raise ValueError("Overlay requires known FPS. Supply --fps to set it explicitly")
    shape = analysis.video.width_px, analysis.video.height_px
    scale = max(.36, shape[1] / 720)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, shape)
    try:
        if not writer.isOpened():
            raise ValueError("OpenCV could not open the MP4 encoder")
        shots = {shot.frame: shot for shot in analysis.shots or ()}
        bounces = {bounce.frame: bounce for bounce in analysis.bounces or ()}
        balls = {point.frame: point for point in analysis.ball or ()}
        players = {frame.frame: frame.players for frame in analysis.players or ()}
        score_entries = analysis.score.timeline if analysis.score else []
        score_frames = [entry.end_frame for entry in score_entries]
        trail = deque()
        marks = deque()
        recent = None
        camera = None
        with timings.video(open_video, video, fps_override) as (_, frames):
            count = 0
            for index, image in enumerate(frames):
                segment = court.segment_at(index)
                if camera is not segment:
                    trail.clear()
                    marks.clear()
                    recent = None
                    camera = segment
                calibration = court.calibration_at(index)
                if calibration is not None:
                    region = calibration.support_polygon_px
                    outline = (np.asarray(region) if region is not None else
                               project_points(np.asarray(COURT_KEYPOINTS[:4]), calibration.court_to_image))
                    if np.isfinite(outline).all():
                        cv2.polylines(image, [np.rint(outline).astype(np.int32)], True, INK, 1, cv2.LINE_AA)
                item = balls.get(index)
                if item is not None and item.position_px is not None and item.confidence is not None:
                    trail.append((index, item.position_px, item.confidence))
                while trail and index - trail[0][0] >= trail_frames:
                    trail.popleft()
                for frame, position, confidence in trail:
                    fade = 1 - (index - frame) / trail_frames
                    _dot(image, position, max(2, round((2 + 3 * fade) * scale)), fade * confidence)
                if index in bounces and (segment is None or not segment.tracking_gap):
                    marks.append(bounces[index])
                while marks and index - marks[0].frame > 12 * fps:
                    marks.popleft()
                for bounce in marks:
                    if index - bounce.frame <= .55 * fps:
                        center = _pixel(bounce.position_px)
                        flagged = bounce.line_call in ("out", "uncertain")
                        cv2.circle(image, center, max(4, round(8 * scale)), OUT_MARK if flagged else INK, 1, cv2.LINE_AA)
                        if bounce.line_call is not None:
                            call = {"in": "IN", "out": "OUT", "uncertain": "CLOSE"}[bounce.line_call]
                            distance_m = bounce.measurement.signed_distance_m if bounce.measurement is not None else None
                            if distance_m is not None:
                                call += f"  {distance_m * 100:+.0f} cm"
                            _label(image, call, center[0] + 9, center[1] + 20, .56 * scale, OUT if flagged else DARK)
                if marks:
                    _minimap(image, marks, scale)
                if index in shots:
                    recent = shots[index]
                if recent is not None:
                    speed = recent.speed_kmh
                    measured_at = recent.frame
                    suffix = " launch" if recent.speed is not None and recent.speed.kind == "launch" else " avg"
                    if speed is None and recent.speed is not None and recent.speed.bounce_frame is not None:
                        speed, suffix = recent.speed.average_to_bounce_kmh, " avg to bounce"
                        measured_at = recent.speed.bounce_frame
                    if speed is not None and 0 <= index - measured_at <= .8 * fps:
                        player = next((p for p in players.get(index, ()) if p.rally_player_id == recent.player_id), None)
                        x, y = player.box_px[:2] if player is not None else recent.position_px
                        _label(image, f"{speed:.0f} km/h{suffix}", x + 8, y - 8, .58 * scale)
                cursor = bisect_right(score_frames, index) - 1
                if cursor >= 0 and score_entries[cursor].after is not None and analysis.score.player_ids is not None:
                    _score_bug(image, score_entries[cursor].after, analysis.score.player_ids, scale)
                writer.write(image)
                count += 1
                if progress is not None and count % 16 == 0:
                    progress("overlay", min(count / analysis.video.frames, 1.0))
            if count != analysis.video.frames:
                raise ValueError("Decoded frame count changed during overlay rendering")
    finally:
        writer.release()
