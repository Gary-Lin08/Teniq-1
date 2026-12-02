import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from tennis_engine.cli import main
from tennis_engine.dataset import GameSplit, TrackNetDataset, gaussian_target, list_clips
from tennis_engine.schema import Analysis
from tennis_engine.tracknet import CHECKPOINT_FORMAT, create_model, load_model, model_info, read_checkpoint
from tennis_engine.training import _loss, _training_loss

TINY_SPLIT = GameSplit(train=(1,), validation=(8,), test=(9,))


def _write_clip(root: Path, game: int, clip: int, frames: list[int]) -> None:
    folder = root / f"game{game}" / f"Clip{clip}"
    folder.mkdir(parents=True)
    with (folder / "Label.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file name", "visibility", "x-coordinate", "y-coordinate", "status"])
        for frame in frames:
            name = f"{frame:04}.jpg"
            writer.writerow([name, 1, 400 + 2 * frame, 300, 2 if frame == 3 else 0])
            image = np.full((720, 1280, 3), (40, 80, 120), dtype=np.uint8)
            cv2.circle(image, (400 + 2 * frame, 300), 4, (20, 230, 245), -1)
            assert cv2.imwrite(str(folder / name), image)


@pytest.fixture
def fake_data(tmp_path):
    root = tmp_path / "Dataset"
    _write_clip(root, 1, 1, [0, 1, 2, 3])
    _write_clip(root, 8, 1, [0, 1, 2])
    _write_clip(root, 9, 1, [0, 1, 2, 3, 4])
    split = tmp_path / "split.json"
    split.write_text(json.dumps(TINY_SPLIT.to_dict()))
    return root, split


def test_windows_are_chronological_rgb_and_do_not_cross_a_gap_or_clip(tmp_path):
    _write_clip(tmp_path, 1, 1, [0, 1, 2, 4, 5, 6])
    _write_clip(tmp_path, 1, 2, [7, 8])
    data = TrackNetDataset(list_clips(tmp_path, (1,)))
    assert data.windows == [(0, 2), (0, 5)]
    stack, target, index = data[1]
    assert stack.shape == (9, 360, 640)
    assert stack[:3, 0, 0].tolist() == pytest.approx([120, 80, 40], abs=3)
    assert target.shape == (1, 360, 640)
    assert target[0, 150, 206] == 1
    assert index == 1
    assert torch.count_nonzero(gaussian_target(None)).item() == 0
    with pytest.raises(ValueError, match="disjoint"):
        GameSplit(train=(1, 8), validation=(8,), test=(9,))


def test_two_step_training_resume_and_benchmark_cli(fake_data, tmp_path):
    data, split = fake_data
    flags = ["train-tracknet", "--data", str(data), "--split-config", str(split),
             "--device", "cpu", "--batch", "1", "--base-channels", "2", "--epochs", "1"]
    out = tmp_path / "two_steps"
    assert main([*flags, "--max-steps", "2", "--out", str(out)]) == 0
    full = read_checkpoint(out / "last.pt")
    assert full["steps"] == 2 and full["epoch"] == 1 and full["run_kind"] == "bounded_training"
    assert (out / "best.pt").is_file()
    events = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["start", "validation", "stop"]
    assert events[1]["validation_samples"] == 1 and events[1]["epoch_complete"]

    resumed_dir = tmp_path / "resumed"
    assert main([*flags, "--max-steps", "1", "--out", str(resumed_dir)]) == 0
    last = resumed_dir / "last.pt"
    assert read_checkpoint(last)["batch_index"] == 1
    assert main([*flags, "--max-steps", "2", "--out", str(resumed_dir), "--resume", str(last)]) == 0
    resumed = read_checkpoint(last)
    assert resumed["steps"] == 2
    for name, weights in full["model"].items():
        assert torch.equal(weights, resumed["model"][name])

    report_dir = tmp_path / "benchmark"
    assert main(["benchmark-tracknet", "--data", str(data), "--weights", str(last),
                 "--device", "cpu", "--max-clips", "1", "--out", str(report_dir)]) == 0
    report = json.loads((report_dir / "benchmark.json").read_text())
    assert report["smoke"] and report["games_evaluated"] == [9]
    assert report["frames_scored"] == 3 and report["frames_excluded"] == 2
    assert report["bounce"]["counts"]["fn"] == 1
    assert "Smoke run" in (report_dir / "benchmark.md").read_text()


def test_lite_model_shapes_and_flop_budget():
    info = {row["arch"]: row for row in model_info()}
    assert info["lite"]["input_size"] == (512, 288)
    assert info["lite"]["conv_flops_per_window"] <= info["tracknet"]["conv_flops_per_window"] / 10
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with torch.inference_mode():
        assert create_model("lite").eval()(torch.zeros(1, 9, 288, 512)).shape == (1, 3, 288, 512)
        assert create_model("lite", 24, (64, 48)).eval()(torch.zeros(2, 9, 48, 64)).shape == (2, 3, 48, 64)
    with pytest.raises(ValueError, match="multiples of 8"):
        create_model("lite", input_size=(64, 47))


def test_distillation_uses_frozen_newest_frame_teacher_and_masks_padding():
    class Teacher(torch.nn.Module):
        input_size = (24, 16)

        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, images):
            assert images.shape == (2, 9, 16, 24)
            assert not self.training and not torch.is_grad_enabled()
            return self.logit.expand(2, 1, 16, 24)

    teacher = Teacher().eval()
    logits = torch.zeros(2, 3, 24, 32, requires_grad=True)
    targets = torch.zeros_like(logits)
    targets[1, 2] = -1
    inputs = torch.ones(2, 9, 24, 32)
    gt = _loss(logits, targets)
    result = _training_loss(logits, targets, inputs, teacher, .5)
    expected_mse = (0.5 - teacher.logit.detach().sigmoid()) ** 2
    torch.testing.assert_close(result, gt + .5 * expected_mse)
    (result - gt).backward()
    assert teacher.logit.grad is None
    assert torch.count_nonzero(logits.grad[:, :2]) == 0
    assert torch.count_nonzero(logits.grad[1]) == 0
    assert torch.count_nonzero(logits.grad[0, 2]) == 24 * 32


def test_lite_checkpoint_round_trip_distilled_resume_and_benchmark(fake_data, tmp_path):
    data, split = fake_data
    teacher_path = tmp_path / "teacher.pt"
    teacher = create_model("tracknet", 2, (32, 24))
    torch.save({"format": CHECKPOINT_FORMAT, "base_channels": 2, "input_size": (32, 24),
                "model": teacher.state_dict(), "split": TINY_SPLIT.to_dict()}, teacher_path)
    out = tmp_path / "lite"
    args = ["train-tracknet", "--data", str(data), "--split-config", str(split), "--out", str(out),
            "--arch", "lite", "--base-channels", "4", "--input-size", "48", "32", "--batch", "1",
            "--device", "cpu", "--teacher", str(teacher_path), "--distill-weight", ".5"]
    assert main([*args, "--max-steps", "1"]) == 0
    checkpoint = out / "last.pt"
    assert main([*args, "--max-steps", "2", "--resume", str(checkpoint)]) == 0
    model, state = load_model(checkpoint, torch.device("cpu"))
    assert (state["arch"], state["input_size"], state["outputs_per_window"]) == ("lite", (48, 32), 3)
    assert state["teacher_sha256"] and state["distill_weight"] == .5 and state["steps"] == 2
    assert (model.arch, model.input_size, model.outputs_per_window) == ("lite", (48, 32), 3)
    torch.testing.assert_close(model.head.weight, state["model"]["head.weight"])

    dataset = TrackNetDataset(list_clips(data, (9,)), input_size=model.input_size, outputs_per_window=3)
    images, targets, _ = dataset[1]
    assert list(dataset.output_indices(1)) == [3, 4]
    assert torch.equal(images[3:6], images[6:9])
    assert bool((targets[2] == -1).all())
    result = tmp_path / "metrics"
    assert main(["benchmark-tracknet", "--data", str(data), "--weights", str(checkpoint),
                 "--device", "cpu", "--out", str(result), "--bootstrap-replicates", "0"]) == 0
    report = json.loads((result / "benchmark.json").read_text())
    assert report["checkpoint"]["arch"] == "lite"
    assert report["frames_scored"] == 3 and report["frames_excluded"] == 2


def test_analysis_cli_manual_calibration_and_overlay(tmp_path):
    video = tmp_path / "input.mp4"
    out = tmp_path / "analysis"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    finally:
        writer.release()
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"corners_px": [[48, 28], [112, 28], [146, 98], [14, 98]]}))
    assert main(["analyze", str(video), "-o", str(out), "--calibration", str(calibration),
                 "--device", "cpu", "--overlay", "--no-players"]) == 0
    report = Analysis.model_validate_json((out / "analysis.json").read_text())
    assert report.video.frames == 4 and report.video.fps == pytest.approx(24)
    assert report.court.source == "manual"
    assert report.ball is report.rallies is report.player_stats is None
    cap = cv2.VideoCapture(str(out / report.overlay))
    try:
        assert cap.isOpened() and cap.read()[0]
    finally:
        cap.release()


def test_e1_events_resume_and_native_tracknet_input(fake_data, tmp_path):
    from tennis_engine.events import EVENT_FORMAT
    from tennis_engine.tracknet import CHECKPOINT_FORMAT, TrackNet

    data, split = fake_data
    output = tmp_path / "event-model"
    native = tmp_path / "tracknet.pt"
    torch.save({"format": CHECKPOINT_FORMAT, "base_channels": 2, "model": TrackNet(2).state_dict(),
                "split": TINY_SPLIT.to_dict()}, native)
    flags = ["--data", str(data), "--split-config", str(split), "--device", "cpu", "--batch", "1"]
    args = ["train-events", *flags, "--out", str(output), "--base-channels", "2", "--epochs", "2",
            "--trajectories-from", str(native)]
    assert main([*args, "--max-steps", "1"]) == 0
    last = output / "last.pt"
    assert main([*args, "--max-steps", "2", "--resume", str(last)]) == 0
    state = torch.load(last, weights_only=True)
    assert state["format"] == EVENT_FORMAT
    assert state["steps"] == 2 and state["epoch"] == 2
    assert state["trajectories_sha256"] is not None

    out = tmp_path / "event-bench"
    assert main(["benchmark-events", *flags, "--weights", str(last), "--out", str(out),
                 "--trajectories-from", str(native), "--bootstrap-replicates", "2"]) == 0
    report = json.loads((out / "event-benchmark.json").read_text())
    assert report["tracknet_sha256"] == state["trajectories_sha256"]
    assert set(report["conditions"]) == {"ground_truth", "corrupted_ground_truth", "tracknet"}
    assert report["conditions"]["tracknet"]["learned"]["bounce"]["2"]["counts"]["fn"] == 1
