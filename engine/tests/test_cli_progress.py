import io
import json

import cv2
import numpy as np
import pytest

from tennis_engine.cli import main
from tennis_engine.cli_progress import Progress


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_progress_draws_frame_counts_eta_and_closes_each_stage():
    stream, clock = io.StringIO(), FakeClock()
    bars = Progress(stream, clock=clock)
    bars.stage("loading_models", 0)
    clock.now = 2
    bars.frames(.25, 50, 200)
    clock.now = 6
    bars.frames(.5, 100, 200)
    clock.now = 7
    bars.stage("calibrating_court", 0)
    clock.now = 9
    assert bars.close() == 9

    text = stream.getvalue()
    finished = [line.split("\r\x1b[2K")[-1] for line in text.split("\n") if line]
    assert finished[0].startswith("Loading models") and "done in 00:02" in finished[0]
    assert finished[1].startswith("Ball & players") and "200/200 frames" in finished[1] and "done in 00:05" in finished[1]
    assert finished[2].startswith("Court") and "100%" in finished[2] and "done in 00:02" in finished[2]
    # Live line at 50% after 4 s in the stage: 4 s left.
    assert "100/200 frames" in text and "00:04 elapsed, 00:04 left" in text


def test_progress_drops_empty_stages_and_late_frame_completion():
    stream, clock = io.StringIO(), FakeClock()
    bars = Progress(stream, clock=clock)
    bars.stage("calibrating_court", 0)
    clock.now = .1
    bars.frames(.5, 10, 20)
    clock.now = 3
    bars.stage("calibrating_court", .5)
    clock.now = 4
    bars.frames(1, 20, 20)
    bars.stage("events", 0)
    clock.now = 6
    bars.close()
    finished = [line.split("\r\x1b[2K")[-1] for line in stream.getvalue().split("\n") if line.split("\r\x1b[2K")[-1]]
    assert [line.split()[0] for line in finished] == ["Ball", "Court", "Hits"]
    assert "done in 00:01" in finished[1] and "fps" not in finished[1]


def test_progress_throttles_redraws():
    stream, clock = io.StringIO(), FakeClock()
    bars = Progress(stream, clock=clock)
    for i in range(100):
        clock.now = i * .001
        bars.frames(i / 100, i, 100)
    assert stream.getvalue().count("\r") == 1


def _video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
    try:
        for _ in range(4):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    finally:
        writer.release()


def test_analyze_prints_summary_by_default_and_json_on_request(tmp_path, capsys):
    video = tmp_path / "clip.mp4"
    _video(video)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"corners_px": [[48, 28], [112, 28], [146, 98], [14, 98]]}))
    base = ["analyze", str(video), "--calibration", str(calibration), "--device", "cpu", "--no-players"]

    assert main([*base, "-o", str(tmp_path / "a")]) == 0
    captured = capsys.readouterr()
    assert "Analyzed 4 frames" in captured.out and "calibrated (manual)" in captured.out
    assert "Ball          unavailable" in captured.out
    assert "done in" in captured.err

    assert main([*base, "-o", str(tmp_path / "b"), "--json", "--no-progress"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["frames"] == 4 and captured.err == ""


def test_summary_counts_shot_types():
    from pathlib import Path
    from types import SimpleNamespace

    from tennis_engine.cli_progress import summary

    def shot(kind):
        return SimpleNamespace(speed_kmh=None, classification=None if kind is None else SimpleNamespace(type=kind))

    model = SimpleNamespace(
        video=SimpleNamespace(frames=10), court=None, ball=[], players=None, bounces=[], overlay=None, warnings=[],
        shots=[shot("forehand"), shot("backhand"), shot("forehand"), shot("unknown"), shot(None)],
    )
    assert "  Shot types    2 forehand, 1 backhand, 1 undecided" in summary(model, Path("out"), 1.0).splitlines()
    model.shots = [shot(None)]
    assert "Shot types" not in summary(model, Path("out"), 1.0)


def test_ticker_keeps_elapsed_time_counting_while_a_stage_is_silent():
    import time

    stream = io.StringIO()
    bars = Progress(stream)
    bars.stage("loading_models", 0)
    bars.start_ticker(interval=.05)
    time.sleep(.6)  # longer than SKIP_S, so close() keeps the finished bar
    bars.close()
    live = [part for part in stream.getvalue().split("\r\x1b[2K") if part.startswith("Loading models")]
    assert len(live) >= 4 and live[-1].endswith("\n") and "done in" in live[-1]
    assert bars.ticker is None


def test_abort_clears_the_live_bar_and_stops_the_ticker():
    stream = io.StringIO()
    bars = Progress(stream)
    bars.stage("loading_models", 0)
    bars.start_ticker(interval=.05)
    bars.abort()
    text = stream.getvalue()
    assert text.endswith("\r\x1b[2K") and "\n" not in text
    assert bars.ticker is None and bars.current is None


def test_analyze_draws_the_first_bar_before_validation_and_clears_it_on_error(tmp_path, capsys):
    video = tmp_path / "clip.mp4"
    _video(video)
    with pytest.raises(SystemExit):
        main(["analyze", str(video), "-o", str(tmp_path / "a"), "--corner-lines", "singles"])
    captured = capsys.readouterr()
    assert captured.err.startswith("\rLoading models") or captured.err.startswith("\r\x1b[2KLoading models")
    assert "\r\x1b[2K" in captured.err and "done in" not in captured.err
    assert "--corner-lines requires" in captured.err


def test_time_left_counts_from_when_work_began_not_from_stage_setup():
    stream, clock = io.StringIO(), FakeClock()
    bars = Progress(stream, clock=clock)
    bars.stage("loading_models", 0)
    clock.now = 47  # imports and model loading, no measurable progress
    bars.stage("loading_models", 0)
    clock.now = 50
    bars.stage("loading_models", .1)
    assert stream.getvalue().endswith("00:50 elapsed, 00:27 left")
