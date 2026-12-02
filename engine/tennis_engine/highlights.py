"""Select observed rallies and export local clips and reels with ffmpeg."""

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .schema import Analysis

FFMPEG_FALLBACK = Path("/opt/miniconda3/bin/ffmpeg")


@dataclass(frozen=True)
class FeaturedRally:
    rally_id: int
    score: float
    n_shots: int
    max_average_speed_kmh: float | None
    n_close_calls: int
    inferred_winner_shot: bool


def rank_rallies(report: Analysis) -> list[FeaturedRally]:
    shots = {shot.frame: shot for shot in report.shots or ()}
    bounces = {bounce.frame: bounce for bounce in report.bounces or ()}
    ranks = []
    for rally in report.rallies or ():
        frames = rally.shot_frames or ()
        speeds = [shots[frame].speed_kmh for frame in frames if frame in shots and shots[frame].speed_kmh is not None]
        close = sum(frame in bounces and bounces[frame].line_call == "uncertain" for frame in rally.bounce_frames)
        winner = (rally.end_reason == "second_bounce" and rally.model_winner_player_id is not None
                  and rally.winner_player_id == rally.model_winner_player_id)
        top = max(speeds, default=None)
        score = len(frames) + (top or 0) / 40 + 2 * close + 2 * winner
        ranks.append(FeaturedRally(rally.rally_id, score, len(frames), top, close, winner))
    return sorted(ranks, key=lambda item: (-item.score, item.rally_id))


def clip_command(binary: str, source: Path, output: Path, start: float, end: float) -> list[str]:
    return [binary, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start:.6f}", "-protocol_whitelist", "file", "-i", str(source.resolve()), "-t", f"{end - start:.6f}",
            "-map", "0:V:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(output.resolve())]


def concat_command(binary: str, manifest: Path, output: Path) -> list[str]:
    return [binary, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-protocol_whitelist", "file", "-f", "concat", "-safe", "1", "-i", str(manifest.resolve()),
            "-c", "copy", "-movflags", "+faststart", str(output.resolve())]


def _run(args: list[str]) -> None:
    try:
        subprocess.run(args, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is required to export highlights. Add it to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg could not export highlights: {exc.stderr.strip()[-800:]}") from exc


def _concat(binary: str, directory: Path, files: list[str], name: str) -> None:
    manifest = directory / f"{name}.concat"
    # All basenames are generated here, and ffmpeg concat safe mode stays enabled.
    manifest.write_text("".join(f"file {filename}\n" for filename in files), encoding="ascii")
    _run(concat_command(binary, manifest, directory / name))


def export_highlights(
    report: Analysis, video: Path, out: Path, *, padding_s: float = .5, limit: int = 8,
) -> dict:
    binary = shutil.which("ffmpeg") or (str(FFMPEG_FALLBACK) if FFMPEG_FALLBACK.is_file() else None)
    if binary is None:
        raise RuntimeError("ffmpeg is required to export highlights. Add it to PATH.")
    if not video.is_file():
        raise ValueError("The source video is unavailable")
    if not isfinite(padding_s) or padding_s < 0 or limit < 1:
        raise ValueError("Highlight padding must be finite and nonnegative and the limit must be positive")
    fps = report.video.fps
    if fps is None:
        raise ValueError("Highlight export requires known FPS")
    duration = report.video.frames / fps
    ranks = rank_rallies(report)
    rallies = {rally.rally_id: rally for rally in report.rallies or ()}
    if not rallies:
        raise ValueError("No observed rallies are available to export")

    def seconds(start: int, end: int) -> tuple[float, float]:
        return max(0, start / fps - padding_s), min(duration, (end + 1) / fps + padding_s)

    specs = []
    for rank in ranks[:limit]:
        rally = rallies[rank.rally_id]
        start, end = seconds(rally.start_frame, rally.end_frame)
        specs.append({**asdict(rank), "file": f"rally-{rally.rally_id}.mp4", "start_s": start, "end_s": end})

    intervals: list[tuple[float, float]] = []
    active_ranges = (bounds for rally in rallies.values()
                     for bounds in (rally.play_intervals or [(rally.start_frame, rally.end_frame)]))
    for start, end in sorted(seconds(*bounds) for bounds in active_ranges):
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = intervals[-1][0], max(intervals[-1][1], end)
        else:
            intervals.append((start, end))
    manifest = {"method": "rally_highlight_rules", "model": "rally_event_summary", "clips": specs,
                "highlight_reel": "highlights.mp4",
                "condensed_match": "condensed.mp4", "condensed_intervals_s": intervals, "padding_s": padding_s}
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temporary:
        stage = Path(temporary)
        files = [item["file"] for item in specs]
        clip_by_interval = {}
        for item in specs:
            start, end = item["start_s"], item["end_s"]
            _run(clip_command(binary, video, stage / item["file"], start, end))
            clip_by_interval[(start, end)] = item["file"]
        _concat(binary, stage, files, manifest["highlight_reel"])
        segments = []
        for index, (start, end) in enumerate(intervals, 1):
            name = clip_by_interval.get((start, end))
            if name is None:
                name = f"segment-{index}.mp4"
                _run(clip_command(binary, video, stage / name, start, end))
            segments.append(name)
        _concat(binary, stage, segments, manifest["condensed_match"])
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in (*files, manifest["highlight_reel"], manifest["condensed_match"], "manifest.json"):
            (stage / name).replace(out / name)
    return manifest
