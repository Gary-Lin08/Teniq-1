import json

import cv2
import numpy as np
import pytest

from tennis_engine.cli import _named_court_points, main
from tennis_engine.court import COURT_LANDMARKS, calibrate, calibrate_landmarks, project_points
from tennis_engine.court_track import CourtTrack
from tennis_engine.schema import Analysis


@pytest.fixture
def cropped_marks():
    truth = calibrate([(270, 155), (706, 166), (1070, 610), (-92, 590)])
    names = ["far_left_doubles", "far_right_doubles", "far_left_service", "far_right_service",
             "near_left_service", "near_right_service", "near_service_t"]
    marks = {name: truth.unproject(COURT_LANDMARKS[name]) for name in names}
    return truth, marks


@pytest.mark.parametrize("form", ["cli", "json"])
def test_analyze_named_points_with_missing_near_corners(tmp_path, cropped_marks, form, capsys):
    truth, marks = cropped_marks
    video = tmp_path / "cropped.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (960, 540))
    assert writer.isOpened()
    try:
        for _ in range(3):
            writer.write(np.zeros((540, 960, 3), np.uint8))
    finally:
        writer.release()
    if form == "cli":
        flags = ["--court-points", *[f"{name}={x},{y}" for name, (x, y) in marks.items()]]
    else:
        path = tmp_path / "court.json"
        path.write_text(json.dumps({"points_px": marks}))
        flags = ["--calibration", str(path)]
    out = tmp_path / "analysis"
    assert main(["analyze", str(video), "-o", str(out), "--no-players", "--no-progress", *flags]) == 0
    assert "calibrated (7 marked points, fit RMS 0.0 px)" in capsys.readouterr().out
    report = Analysis.model_validate_json((out / "analysis.json").read_text())
    assert report.court.source == "manual"
    assert report.court_landmark_fit.landmarks_px == marks
    assert report.court_landmark_fit.reprojection_rms_px < 1e-6
    track = CourtTrack.from_analysis(report)
    for index in range(3):
        fit = track.calibration_at(index)
        np.testing.assert_allclose(project_points(np.array([[3., 10.], [7., 18.]]), fit.court_to_image),
                                   project_points(np.array([[3., 10.], [7., 18.]]), truth.court_to_image), atol=1e-6)
    assert report.court_segments[0].quality.median_inlier_rms_px == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("entries", [
    ["far_service_t=1,2", "far_service_t=3,4"], ["far_service_t:1,2"],
    ["far_service_t=1,2,3"], ["far_service_t=a,2"],
])
def test_cli_points_syntax_errors(entries):
    with pytest.raises(ValueError, match="--court-points"):
        _named_court_points(entries)


@pytest.mark.parametrize("case", ["three", "three_on_line", "near_collinear", "nonfinite", "malformed", "inconsistent"])
def test_points_refuse_bad_geometry(cropped_marks, case):
    _, marks = cropped_marks
    if case == "three":
        marks = dict(list(marks.items())[:3])
    elif case == "three_on_line":
        names = ["far_left_doubles", "far_left_singles", "far_right_doubles", "near_service_t"]
        marks = dict(zip(names, [(10., 10.), (20., 20.), (30., 30.), (100., 200.)]))
    elif case == "near_collinear":
        marks = {name: (100. + 20 * i, 100. + i * 1e-7) for i, name in enumerate(marks)}
    elif case == "nonfinite":
        marks["far_service_t"] = (float("nan"), 150.)
    elif case == "malformed":
        marks["far_service_t"] = {"x": 2}
    else:
        marks["far_service_t"] = (600., 400.)
    with pytest.raises(ValueError):
        calibrate_landmarks(marks, (960, 540))


@pytest.mark.parametrize("raw", [
    '{"points_px": {"far_service_t": [1,2], "far_service_t": [3,4]}}',
    '{"points_px": [], "corners_px": []}', '{"points_px": []}',
    '{"points_px": {}, "corner_lines": "singles"}', '{"corners_px": null}',
])
def test_calibration_json_refuses_ambiguous_input(tmp_path, raw):
    path = tmp_path / "court.json"
    path.write_text(raw)
    with pytest.raises(SystemExit) as error:
        main(["analyze", "unused.mp4", "-o", str(tmp_path / "out"), "--calibration", str(path)])
    assert error.value.code == 1
