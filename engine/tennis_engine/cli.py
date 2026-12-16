"""Command-line entry points for analysis, training and benchmarking."""

import argparse
import json
from collections.abc import Sequence
from os import getenv
from pathlib import Path

DEVICES = ("auto", "cpu", "mps", "cuda")
COREML_COMPUTE_UNITS = ("ALL", "CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE")


def _add_inference_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ball-backend", choices=("torch", "coreml"), help="Auto-select if omitted")
    parser.add_argument("--ball-package", type=Path, help="Core ML TrackNet package")
    parser.add_argument("--coreml-compute-units", choices=COREML_COMPUTE_UNITS, default="ALL")
    parser.add_argument("--ball-batch-size", type=int, help="Torch sliding-window batch size (default: 2)")
    parser.add_argument("--player-stride", type=int, help="Player detector stride (default: 15)")
    parser.add_argument("--player-package", type=Path,
                        help="Core ML player detector backbone (default: next to the detector weights, if exported)")
    parser.add_argument("--player-short-side", type=int, help="CPU detector short side (default: 480, 0 for original)")
    parser.add_argument("--court-stride", type=int, help="Learned court stride when stable (default: 6)")
    parser.add_argument("--no-trajectory-cleaning", dest="trajectory_cleaning", action="store_false",
                        help="Use the original single-point tracking pipeline")
    parser.add_argument("--sequential", action="store_true", help="Run stages without inference workers")


def _inference_options(args: argparse.Namespace) -> dict:
    return {key: getattr(args, key) for key in
            ("ball_backend", "ball_package", "coreml_compute_units", "ball_batch_size", "player_package",
             "player_stride", "player_short_side", "court_stride", "sequential", "trajectory_cleaning")
            if getattr(args, key) is not None}


def build_parser() -> argparse.ArgumentParser:
    """Build the parser without importing model or video dependencies."""
    parser = argparse.ArgumentParser(prog="tennis-engine")
    subcommands = parser.add_subparsers(dest="command", required=True)

    analyze = subcommands.add_parser("analyze", help="Analyze a video locally")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("-o", "--out", type=Path, required=True)
    analyze.add_argument("--weights", type=Path, help="Native TrackNet checkpoint")
    analyze.add_argument("--court-weights", type=Path, help="Native court keypoint checkpoint")
    analyze.add_argument("--event-weights", type=Path, help="Native event detector checkpoint")
    analyze.add_argument("--ball-sigma", type=Path, help="Validation ball sigma calibration JSON")
    analyze.add_argument("--device", choices=DEVICES, default="auto")
    analyze.add_argument("--recover-hits", action="store_true",
                         help="Experimental second pass for missed learned hits with measured ball turns")
    analyze.add_argument("--overlay", action="store_true", help="Write overlay.mp4")
    analyze.add_argument("--fps", type=float, help="Override nominal source frame rate")
    manual = analyze.add_mutually_exclusive_group()
    manual.add_argument("--calibration", type=Path, help="JSON with corners_px or named points_px")
    manual.add_argument("--corners", type=float, nargs=8, metavar="PX",
                        help="x y for far-left, far-right, near-right, near-left")
    manual.add_argument("--court-points", nargs="+", metavar="NAME=X,Y",
                        help="Four or more named court landmarks in source pixels")
    analyze.add_argument("--corner-lines", choices=("singles", "doubles"),
                         help="Which sidelines the manual corners use (default: doubles)")
    analyze.add_argument("--court-kind", choices=("singles", "doubles"), default="singles",
                         help="Boundary lines for bounce calls")
    analyze.add_argument("--line-uncertainty-m", type=float, default=0, help="Optional minimum close-call band")
    analyze.add_argument("--line-k", type=float, default=1.96, help="Close-call multiplier for propagated sigma")
    analyze.add_argument("--court-rms-px", type=float, help="Independently measured RMS for manual calibration")
    analyze.add_argument("--rally-gap-s", type=float, default=.40)
    analyze.add_argument("--placement-bins", nargs=2, type=int, default=(8, 12), metavar=("X", "Y"))
    analyze.add_argument("--default-hand", choices=("right", "left"), default="right")
    analyze.add_argument("--player-hand", action="append", default=[], metavar="PLAYER_ID=right|left")
    analyze.add_argument("--no-ad", action="store_true")
    analyze.add_argument("--sets-to-win", type=int, default=2)
    analyze.add_argument("--initial-server", type=int)
    analyze.add_argument("--trail-frames", type=int, default=14)
    analyze.add_argument("--json", action="store_true", help="Print a JSON result line on stdout instead of a summary")
    analyze.add_argument("--no-progress", dest="show_progress", action="store_false",
                         help="Do not draw progress bars on stderr")
    detector = analyze.add_mutually_exclusive_group()
    detector.add_argument("--no-players", action="store_true")
    detector.add_argument("--player-weights", type=Path, help="Local TorchVision COCO_V1 state dict")
    detector.add_argument("--download-detector", action="store_true",
                          help="Fetch the official TorchVision COCO_V1 person detector and, with a ball model, "
                               "the pose model used for shot type")
    _add_inference_options(analyze)

    profile = subcommands.add_parser("profile", help="Time the local analysis pipeline with overlay")
    profile.add_argument("--video", type=Path, required=True)
    profile.add_argument("--out", type=Path, required=True, help="Output profile JSON file")
    profile.add_argument("--device", choices=DEVICES, default="auto")
    profile.add_argument("--weights", type=Path, help="Native TrackNet checkpoint (default: models/tracknet.pt)")
    profile.add_argument("--court-weights", type=Path, help="Native court checkpoint (default: models/court.pt)")
    profile.add_argument("--event-weights", type=Path, help="Native event checkpoint (default: models/events.pt)")
    profile.add_argument("--player-weights", type=Path, help="Local TorchVision COCO_V1 state dict")
    profile.add_argument("--models-dir", type=Path, default=Path(getenv("MODELS_DIR") or "models"),
                         help="Directory for default checkpoint lookup")
    profile.add_argument("--reference", action="store_true", help="Measure the original inference paths")
    _add_inference_options(profile)

    export = subcommands.add_parser("export-coreml", help="Convert a native checkpoint to Core ML offline")
    export.add_argument("--weights", type=Path, required=True,
                        help="Checkpoint; for --model players or pose, the TorchVision COCO_V1 state dict")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--model", choices=("tracknet", "court", "players", "pose"), default="tracknet")
    export.add_argument("--precision", choices=("float16", "float32", "mixed"),
                        help="Core ML compute precision (default: float32 for players and pose, float16 otherwise)")
    export.add_argument("--compute-plan-out", type=Path, help="Write per-operation Core ML compute devices to JSON")
    export.add_argument("--coreml-compute-units", choices=COREML_COMPUTE_UNITS, default="ALL")
    plan = subcommands.add_parser("coreml-compute-plan", help="Inspect an existing Core ML package or compiled model")
    plan.add_argument("--package", type=Path, required=True)
    plan.add_argument("--compute-plan-out", type=Path, help="Default: PACKAGE.compute-plan.json beside the package")
    plan.add_argument("--coreml-compute-units", choices=COREML_COMPUTE_UNITS, default="ALL")

    train = subcommands.add_parser("train-tracknet", help="Train TrackNet from scratch or resume")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=20, help="Total target epochs")
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--device", choices=DEVICES, default="auto")
    train.add_argument("--max-steps", type=int, help="Cumulative optimization-step limit for smoke runs")
    train.add_argument("--resume", type=Path, help="Continue a native last.pt checkpoint")
    train.add_argument("--split-config", type=Path, help="JSON with disjoint game lists")
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--arch", choices=("tracknet", "lite"), default="tracknet")
    train.add_argument("--base-channels", type=int, help="Architecture width (default: tracknet 64, lite 16)")
    train.add_argument("--input-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                       help="Model resolution (default: tracknet 640×360, lite 512×288)")
    train.add_argument("--teacher", type=Path, help="Native newest-frame TrackNet teacher checkpoint")
    train.add_argument("--distill-weight", type=float, default=.5, help="Teacher heatmap MSE weight")
    train.add_argument("--learning-rate", type=float, default=.001)
    train.add_argument("--checkpoint-every", type=int, default=250, metavar="STEPS",
                       help="Intermediate checkpoint interval (0 disables)")
    subcommands.add_parser("model-info", help="Estimate TrackNet and Lite parameter counts and FLOPs")

    bench = subcommands.add_parser("benchmark-tracknet", help="Evaluate a native TrackNet checkpoint")
    bench.add_argument("--data", type=Path, required=True)
    bench.add_argument("--weights", type=Path, required=True)
    bench.add_argument("-o", "--out", type=Path, default=Path("benchmark-output"))
    bench.add_argument("--split", choices=("train", "validation", "test"), default="test")
    bench.add_argument("--split-config", type=Path, help="Cross-check the checkpoint's game lists")
    bench.add_argument("--device", choices=DEVICES, default="auto")
    bench.add_argument("--batch", type=int, default=2)
    bench.add_argument("--max-clips", type=int, help="Limit evaluation and label it as a smoke run")
    bench.add_argument("--bootstrap-replicates", type=int, default=2000)
    bench.add_argument("--seed", type=int, default=17)
    bench.add_argument("--ball-package", type=Path, help="Benchmark the Core ML export of --weights")
    bench.add_argument("--coreml-compute-units", choices=COREML_COMPUTE_UNITS, default="ALL")
    for name, partition in (("calibrate-uncertainty", "validation"), ("benchmark-line-calls", "test")):
        line = subcommands.add_parser(name, help=("Fit TrackNet pixel uncertainty on validation clips"
                                      if partition == "validation" else "Evaluate line calls on audited test clips"))
        line.add_argument("--data", type=Path, required=True)
        line.add_argument("--weights", type=Path, required=partition == "validation")
        line.add_argument("-o", "--out", type=Path, required=True, help="Output JSON file")
        line.add_argument("--split", choices=(partition,), default=partition)
        line.add_argument("--device", choices=DEVICES, default="auto")
        line.add_argument("--batch", type=int, default=2)
        line.add_argument("--max-clips", type=int, help="Limit evaluation and mark the result as a smoke run")
        if partition == "validation":
            line.add_argument("--bins", type=int, default=10)
        else:
            line.add_argument("--labels", type=Path, required=True, help="Private court-audit directory")
            line.add_argument("--sigma", type=Path, help="Validation ball sigma calibration JSON")
            line.add_argument("--bootstrap-replicates", type=int, default=2000)
            line.add_argument("--seed", type=int, default=17)
    audit = subcommands.add_parser("court-audit", help="Generate and inspect court pseudo-labels")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("-o", "--out", type=Path, required=True, help="Private directory outside the repository")
    audit.add_argument("--split-config", type=Path)
    audit.add_argument("--partition", choices=("all", "train", "validation", "test"), default="all")
    audit.add_argument("--samples", type=int, default=5)
    audit.add_argument("--max-clips", type=int, help="Limit clips per selected partition")
    audit.add_argument("--no-contact-sheets", action="store_true")

    for task, width in (("court", 16), ("events", 32)):
        fit = subcommands.add_parser(f"train-{task}", help=f"Train the {task} model")
        fit.add_argument("--data", type=Path, required=True)
        fit.add_argument("-o", "--out", type=Path, required=True)
        fit.add_argument("--labels", type=Path, required=task == "court", help="Private court-audit directory")
        fit.add_argument("--split-config", type=Path)
        fit.add_argument("--device", choices=DEVICES, default="auto")
        fit.add_argument("--epochs", type=int, default=20)
        fit.add_argument("--batch", type=int, default=4)
        fit.add_argument("--workers", type=int, default=0)
        fit.add_argument("--seed", type=int, default=17)
        fit.add_argument("--max-steps", type=int, help="Cumulative optimization-step limit")
        fit.add_argument("--base-channels", type=int, default=width)
        fit.add_argument("--learning-rate", type=float, default=.001)
        fit.add_argument("--checkpoint-every", type=int, default=250)
        fit.add_argument("--resume", type=Path)

        evaluate = subcommands.add_parser(f"benchmark-{task}", help=f"Evaluate {task} on held-out games")
        evaluate.add_argument("--data", type=Path, required=True)
        evaluate.add_argument("--labels", type=Path, required=task == "court", help="Private court-audit directory")
        evaluate.add_argument("--weights", type=Path, required=True)
        evaluate.add_argument("-o", "--out", type=Path, required=True)
        evaluate.add_argument("--split-config", type=Path)
        evaluate.add_argument("--device", choices=DEVICES, default="auto")
        evaluate.add_argument("--max-clips", type=int)
        evaluate.add_argument("--seed", type=int, default=17)
        evaluate.add_argument("--bootstrap-replicates", type=int, default=2000)
        if task == "court":
            fit.add_argument("--frames-per-clip", type=int, default=24)
            evaluate.add_argument("--frames-per-clip", type=int, default=12)
        else:
            source = fit.add_mutually_exclusive_group()
            source.add_argument("--trajectories-from", type=Path, help="Train on native TrackNet predictions")
            source.add_argument("--peaks", type=Path, help="Train on cleaned trajectories from a TrackNet peak export")
            fit.add_argument("--initialize-from", type=Path, help="Start a new run from an event checkpoint")
            evaluate.add_argument("--trajectories-from", type=Path, help="Also score native TrackNet predictions")
            evaluate.add_argument("--player-weights", type=Path, help="Also score the production player-gated heuristic")
            evaluate.add_argument("--player-clips-per-game", type=int,
                                  help="Bound player-gated evaluation to the shortest audited clips per game")
            evaluate.add_argument("--batch", type=int, default=2)
    for command in ("label-shots", "benchmark-shots", "highlights"):
        action = subcommands.add_parser(command)
        action.add_argument("--analysis", type=Path, required=True)
        if command == "benchmark-shots":
            action.add_argument("--labels", type=Path, required=True)
            action.add_argument("--bootstrap-replicates", type=int, default=2000)
            action.add_argument("--seed", type=int, default=17)
            action.add_argument("--out", type=Path, help="Directory to write shot-benchmark.json")
        else:
            action.add_argument("--video", type=Path, required=True)
            action.add_argument("--out", type=Path, required=True)
            if command == "highlights":
                action.add_argument("--padding-s", type=float, default=.5)
                action.add_argument("--limit", type=int, default=8)
            else:
                action.add_argument("--dataset")
                action.add_argument("--split")
    report = subcommands.add_parser("benchmarks-report", help="Summarize engine benchmark JSON files")
    report.add_argument("--runs", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    return parser


def _named_court_points(entries: Sequence[str]) -> dict[str, tuple[float, float]]:
    points = {}
    for entry in entries:
        name, separator, coordinates = entry.partition("=")
        try:
            x, y = map(float, coordinates.split(","))
        except ValueError as exc:
            raise ValueError("--court-points requires NAME=X,Y entries") from exc
        if not separator or not name or name in points:
            raise ValueError("--court-points requires different named court landmarks")
        points[name] = (x, y)
    return points


def _unique_calibration_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate calibration field or landmark: {key}")
        result[key] = value
    return result


def _analyze(args: argparse.Namespace) -> None:
    from time import monotonic

    from .cli_progress import Progress

    # Draw the first bar before importing Torch and OpenCV: on a fresh install the first import
    # can take tens of seconds while the system checks the new native libraries.
    started = monotonic()
    bars = Progress() if args.show_progress else None
    if bars:
        bars.stage("loading_models", 0.0)
        bars.start_ticker()
    try:
        _run_analysis(args, bars, started)
    except BaseException:
        if bars:
            bars.abort()
        raise


def _run_analysis(args: argparse.Namespace, bars, started: float) -> None:
    from math import isfinite
    from time import monotonic

    from .analysis import AnalysisConfig, analyze
    from .cli_progress import summary
    from .court import calibrate, calibrate_landmarks
    from .court_visibility import line_agreement
    from .schema import CourtLandmarkFit, ScoreOptions
    from .video import open_video

    corners = None
    points = None
    landmark_fit = None
    corner_lines = args.corner_lines or "doubles"
    if args.calibration is not None:
        raw = json.loads(args.calibration.read_text(), object_pairs_hook=_unique_calibration_fields)
        if not isinstance(raw, dict) or ("corners_px" in raw) == ("points_px" in raw):
            raise ValueError("Calibration JSON requires exactly one of corners_px or points_px")
        corners = raw.get("corners_px")
        points = raw.get("points_px")
        if "points_px" in raw and not isinstance(points, dict):
            raise ValueError("points_px must be an object mapping landmark names to [x, y] pairs")
        if points is not None and "corner_lines" in raw:
            raise ValueError("corner_lines applies only to corners_px; named points identify their lines")
        if corners is not None and args.corner_lines is None:
            corner_lines = raw.get("corner_lines", "doubles")
    elif args.corners is not None:
        corners = list(zip(args.corners[::2], args.corners[1::2]))
    elif args.court_points is not None:
        points = _named_court_points(args.court_points)
    elif args.corner_lines is not None:
        raise ValueError("--corner-lines requires --corners or --calibration")
    if points is not None and args.corner_lines is not None:
        raise ValueError("--corner-lines applies only to manual corners")
    if corner_lines not in ("singles", "doubles"):
        raise ValueError("corner_lines must be singles or doubles")
    if points is None and (args.corners is not None or args.calibration is not None) and not isinstance(corners, list):
        raise ValueError("corners_px must be an array of four [x, y] pairs")
    if args.court_rms_px is not None and (corners is None or not isfinite(args.court_rms_px) or args.court_rms_px < 0):
        raise ValueError("--court-rms-px requires manual corners and a finite, nonnegative RMS")
    court = calibrate(corners, corner_lines, reprojection_rms_px=args.court_rms_px) if corners is not None else None
    if points is not None:
        with open_video(args.video, args.fps) as (_, frames):
            opening = next(frames, None)
        if opening is None:
            raise ValueError("Manual court points require a decoded opening frame")
        court = calibrate_landmarks(points, opening.shape[:2][::-1])
        agreement = line_agreement(court, opening)
        landmark_fit = CourtLandmarkFit(frame=0, landmarks_px=points,
                                       reprojection_rms_px=court.reprojection_rms_px,
                                       line_agreement=agreement.accepted, line_support=agreement.line_support)
    hands = {}
    for entry in args.player_hand:
        player, _, hand = entry.partition("=")
        if not player.isascii() or not player.isdecimal() or int(player) < 1 or hand not in ("right", "left"):
            raise ValueError("--player-hand requires a positive player ID and right or left")
        hands[int(player)] = hand
    model = analyze(AnalysisConfig(
        progress=bars.stage if bars else None, frame_progress=bars.frames if bars else None,
        video=args.video, out=args.out, weights=args.weights, device=args.device,
        court_weights=args.court_weights, event_weights=args.event_weights, ball_sigma=args.ball_sigma,
        court=court, landmark_fit=landmark_fit,
        court_kind=args.court_kind, line_uncertainty_m=args.line_uncertainty_m,
        fps_override=args.fps, overlay=args.overlay, recover_hits=args.recover_hits, track_players=not args.no_players,
        player_weights=args.player_weights, download_detector=args.download_detector,
        line_sigma_multiplier=args.line_k, rally_gap_s=args.rally_gap_s, placement_bins=tuple(args.placement_bins),
        default_hand=args.default_hand, player_hands=hands, trail_frames=args.trail_frames,
        score_options=ScoreOptions(no_ad=args.no_ad, sets_to_win=args.sets_to_win,
                                   initial_server_player_id=args.initial_server),
        **_inference_options(args),
    ))
    if bars:
        bars.close()
    if args.json:
        print(json.dumps({"analysis": str(args.out / "analysis.json"), "frames": model.video.frames,
                          "overlay": model.overlay, "warnings": model.warnings,
                          **({"court_points_rms_px": court.reprojection_rms_px} if points is not None else {})}))
    else:
        print(summary(model, args.out, monotonic() - started))


def _train(args: argparse.Namespace) -> None:
    from .dataset import GameSplit
    from .training import TrainingConfig, train

    train(TrainingConfig(
        data=args.data, out=args.out, split=GameSplit.load(args.split_config), epochs=args.epochs,
        batch=args.batch, device=args.device, max_steps=args.max_steps, resume=args.resume,
        seed=args.seed, workers=args.workers, base_channels=args.base_channels,
        learning_rate=args.learning_rate, checkpoint_every=args.checkpoint_every,
        arch=args.arch, input_size=tuple(args.input_size) if args.input_size else None,
        teacher=args.teacher, distill_weight=args.distill_weight,
    ))


def _model_info(_args: argparse.Namespace) -> None:
    from .tracknet import model_info

    print(json.dumps(model_info(), indent=2))


def _profile(args: argparse.Namespace) -> None:
    from .analysis import AnalysisConfig
    from .profiling import profile_analysis

    def checkpoint(explicit: Path | None, filename: str) -> Path | None:
        default = args.models_dir / filename
        return explicit if explicit is not None else default if default.is_file() else None

    if args.reference and args.ball_backend == "coreml":
        raise ValueError("--reference uses Torch FP32. Omit --reference to profile Core ML.")
    options = _inference_options(args)
    options.setdefault("ball_package", args.weights.with_suffix(".mlpackage") if args.weights else
                       args.models_dir / "tracknet.mlpackage")
    config = AnalysisConfig(
        video=args.video, out=args.out.parent, device=args.device,
        weights=checkpoint(args.weights, "tracknet.pt"),
        court_weights=checkpoint(args.court_weights, "court.pt"),
        event_weights=checkpoint(args.event_weights, "events.pt"),
        player_weights=args.player_weights,
        **options,
    )
    result = profile_analysis(config, args.out, reference=args.reference)
    print(f"{'Stage':<18} {'Backend':<12} {'Seconds':>9} {'Frames':>8} {'FPS':>9} {'Model frames':>13}")
    for stage, entry in result["stages"].items():
        backend = result["stage_backends"].get(stage, "-")
        fps = f"{entry['frames_per_s']:.2f}" if entry["frames_per_s"] is not None else "-"
        print(f"{stage:<18} {backend:<12} {entry['wall_time_s']:>9.3f} {entry['frames']:>8} {fps:>9} "
              f"{entry['inference_frames']:>13}")
    print(json.dumps({"profile": str(args.out), "device": result["device"],
                      "wall_time_s": result["wall_time_s"],
                      "processing_time_over_video_duration": result["processing_time_over_video_duration"]}))


def _export_coreml(args: argparse.Namespace) -> None:
    import torch

    from .coreml import export_coreml

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    precision = args.precision or ("float32" if args.model in ("players", "pose") else "float16")
    export_coreml(args.weights, args.out, kind=args.model, precision=precision)
    print(json.dumps({"mlpackage": str(args.out), "model": args.model, "precision": precision}))
    if args.compute_plan_out is not None:
        _report_compute_plan(args.out, args.compute_plan_out, args.coreml_compute_units)


def _report_compute_plan(package: Path, out: Path, compute_units: str) -> None:
    from .coreml import write_compute_plan

    plan = write_compute_plan(package, out, compute_units=compute_units)
    print(json.dumps({"compute_plan": str(out), "status": plan["status"], "reason": plan.get("reason")}))


def _compute_plan(args: argparse.Namespace) -> None:
    _report_compute_plan(args.package, args.compute_plan_out or args.package.with_suffix(".compute-plan.json"),
                         args.coreml_compute_units)


def _benchmark(args: argparse.Namespace) -> None:
    from .benchmark import benchmark
    from .dataset import GameSplit

    benchmark(
        args.data, args.weights, args.out, split=args.split,
        split_config=GameSplit.load(args.split_config) if args.split_config is not None else None,
        device_choice=args.device, batch=args.batch, max_clips=args.max_clips,
        bootstrap_replicates=args.bootstrap_replicates, seed=args.seed,
        ball_package=args.ball_package, coreml_compute_units=args.coreml_compute_units,
    )


def _court_audit(args: argparse.Namespace) -> None:
    from .court_dataset import run_audit
    from .dataset import GameSplit

    run_audit(args.data, args.out, GameSplit.load(args.split_config), samples=args.samples,
              partition=args.partition, max_clips=args.max_clips, sheets=not args.no_contact_sheets)
    print(args.out / "audit-summary.json")


def _line_command(args: argparse.Namespace) -> None:
    options = dict(device_choice=args.device, batch=args.batch, max_clips=args.max_clips)
    if args.command == "calibrate-uncertainty":
        from .uncertainty import calibrate_uncertainty

        calibrate_uncertainty(args.data, args.weights, args.out, bins=args.bins, **options)
    else:
        from .line_benchmark import benchmark_line_calls

        benchmark_line_calls(args.data, args.labels, args.out, weights=args.weights, sigma=args.sigma,
                             bootstrap_replicates=args.bootstrap_replicates, seed=args.seed, **options)
    print(args.out)


def _train_e1(args: argparse.Namespace) -> None:
    from .dataset import GameSplit
    from .e1_training import E1TrainingConfig, train_court, train_events

    court = args.command == "train-court"
    train = train_court if court else train_events
    train(E1TrainingConfig(
        data=args.data, out=args.out, split=GameSplit.load(args.split_config),
        epochs=args.epochs, batch=args.batch, device=args.device, max_steps=args.max_steps,
        resume=args.resume, workers=args.workers, seed=args.seed, base_channels=args.base_channels,
        learning_rate=args.learning_rate, checkpoint_every=args.checkpoint_every, labels=args.labels,
        frames_per_clip=getattr(args, "frames_per_clip", 24),
        trajectories_from=getattr(args, "trajectories_from", None),
        initialize_from=getattr(args, "initialize_from", None),
        peaks=getattr(args, "peaks", None),
    ))


def _benchmark_e1(args: argparse.Namespace) -> None:
    from .dataset import GameSplit
    from .e1_benchmarks import benchmark_court, benchmark_events

    options = dict(split=GameSplit.load(args.split_config), device_choice=args.device,
                   max_clips=args.max_clips, seed=args.seed)
    if args.command == "benchmark-court":
        benchmark_court(args.data, args.labels, args.weights, args.out,
                        frames_per_clip=args.frames_per_clip, bootstrap_replicates=args.bootstrap_replicates, **options)
    else:
        benchmark_events(args.data, args.weights, args.out, labels=args.labels,
                         trajectories_from=args.trajectories_from, player_weights=args.player_weights,
                         batch=args.batch, bootstrap_replicates=args.bootstrap_replicates,
                         player_clips_per_game=args.player_clips_per_game, **options)


def _match_command(args: argparse.Namespace) -> None:
    from .schema import Analysis

    analysis = Analysis.model_validate_json(args.analysis.read_bytes())
    if args.command == "highlights":
        from .highlights import export_highlights

        export_highlights(analysis, args.video, args.out, padding_s=args.padding_s, limit=args.limit)
        print(args.out / "manifest.json")
        return
    from .shot_benchmark import benchmark_shots, label_shots, read_labels

    if args.command == "label-shots":
        label_shots(args.video, analysis, args.out, dataset=args.dataset, split=args.split)
        return
    result = benchmark_shots(read_labels(args.labels), analysis, replicates=args.bootstrap_replicates, seed=args.seed)
    raw = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "shot-benchmark.json").write_text(raw, encoding="utf-8")
    print(raw, end="")


def _benchmarks_report(args: argparse.Namespace) -> None:
    from .benchmark_report import generate_report

    generate_report(args.runs, args.out)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a command and present common configuration errors cleanly."""
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {"analyze": _analyze, "profile": _profile, "export-coreml": _export_coreml,
                "model-info": _model_info, "coreml-compute-plan": _compute_plan,
                "train-tracknet": _train, "benchmark-tracknet": _benchmark,
                "calibrate-uncertainty": _line_command, "benchmark-line-calls": _line_command,
                "court-audit": _court_audit, "train-court": _train_e1, "train-events": _train_e1,
                "benchmark-court": _benchmark_e1, "benchmark-events": _benchmark_e1,
                "label-shots": _match_command, "benchmark-shots": _match_command,
                "highlights": _match_command, "benchmarks-report": _benchmarks_report}
    try:
        commands[args.command](args)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0
