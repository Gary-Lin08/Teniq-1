from itertools import groupby

import cv2
import numpy as np

from tennis_engine.analysis import AnalysisConfig, analyze
from tennis_engine.court import calibrate

# The order in which analysis performs the work behind each progress stage.
ORDER = ("loading_models", "analyzing_frames", "calibrating_court", "events", "overlay", "saving_analysis")


def _video(path, frames=6):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
    try:
        for _ in range(frames):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    finally:
        writer.release()


def test_progress_reports_stages_in_the_order_the_work_runs(tmp_path):
    video = tmp_path / "clip.mp4"
    _video(video)
    reported = []
    analyze(AnalysisConfig(
        video=video, out=tmp_path / "out", device="cpu", track_players=False,
        court=calibrate([(48, 28), (112, 28), (146, 98), (14, 98)], "doubles"),
        progress=lambda stage, fraction: reported.append(stage),
    ))
    stages = [stage for stage, _ in groupby(reported)]
    assert "analyzing_frames" in stages
    # Court calibration follows the frame pass. Reporting it first made
    # progress consumers place the whole frame pass inside the court stage.
    assert stages == [stage for stage in ORDER if stage in stages]
