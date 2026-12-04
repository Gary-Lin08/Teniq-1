"""Wall-clock instrumentation for the local analysis pipeline."""

import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, local
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .analysis import AnalysisConfig

STAGES = ("decode", "ball_tracking", "court", "players", "players_far", "pose", "events",
          "trajectory_3d", "overlay_render")
VideoReader = Callable[..., AbstractContextManager[tuple[float | None, Iterator[np.ndarray]]]]


@dataclass
class StageTime:
    seconds: float = 0.0
    frames: int = 0
    calls: int = 0
    inference_frames: int = 0
    inference_calls: int = 0


class StageTimings:
    """Exclude same-thread nesting and count model calls separately from processed frames."""

    def __init__(self, enabled: bool = True) -> None:
        self.stages = {stage: StageTime() for stage in STAGES}
        self.enabled = enabled
        self._thread = local()
        self._lock = Lock()
        self.backends: dict[str, str] = {}
        self.precisions: dict[str, str] = {}

    def measure(self, stage: str, frames: int = 0) -> AbstractContextManager[None]:
        return self._measure(stage, frames) if self.enabled else nullcontext()

    @contextmanager
    def _measure(self, stage: str, frames: int) -> Iterator[None]:
        start = perf_counter()
        paused = getattr(self._thread, "paused_seconds", None)
        if paused is None:
            paused = self._thread.paused_seconds = []
        paused.append(0.0)
        try:
            yield
        finally:
            duration = perf_counter() - start
            elapsed = duration - paused.pop()
            if paused:
                paused[-1] += duration
            with self._lock:
                entry = self.stages[stage]
                entry.seconds += elapsed
                entry.frames += frames
                entry.calls += 1

    def set_backend(self, stage: str, backend: str, *, precision: str | None = None) -> None:
        if self.enabled:
            self.backends[stage] = backend
            if precision is not None:
                self.precisions[stage] = precision

    def record_inference(self, stage: str, frames: int, *, processed: bool = False) -> None:
        """Count model frames. With processed, also count them as stage frames.

        Worker threads use processed=True inside a stage the caller already
        times, so concurrent work is not added to its wall time.
        """
        if self.enabled:
            with self._lock:
                entry = self.stages[stage]
                entry.inference_frames += frames
                entry.inference_calls += 1
                if processed:
                    entry.frames += frames
                    entry.calls += 1

    def video(self, reader: VideoReader, *args, **kwargs):
        return self._video(reader, *args, **kwargs) if self.enabled else reader(*args, **kwargs)

    @contextmanager
    def _video(self, reader: VideoReader, *args, **kwargs):
        def counted(frames):
            indices = kwargs.get("frame_indices")
            previous = -1
            ordinal = 0
            while True:
                with self.measure("decode"):
                    frame = next(frames, None)
                if frame is None:
                    break
                index = ordinal if indices is None else indices[ordinal]
                self.stages["decode"].frames += index - previous
                previous = index
                ordinal += 1
                yield frame

        stack = ExitStack()
        try:
            with self.measure("decode"):
                fps, frames = stack.enter_context(reader(*args, **kwargs))
            yield fps, counted(frames)
        finally:
            with self.measure("decode"):
                stack.close()

    def summary(self) -> dict:
        return {
            name: {
                "wall_time_s": entry.seconds,
                "frames": entry.frames,
                "frames_per_s": entry.frames / entry.seconds if entry.frames and entry.seconds else None,
                "timed_sections": entry.calls,
                "inference_frames": entry.inference_frames,
                "inference_calls": entry.inference_calls,
            }
            for name, entry in self.stages.items()
        }


NO_TIMINGS = StageTimings(enabled=False)


def _machine_model() -> tuple[str | None, str | None]:
    if sys.platform != "darwin":
        return None, None
    try:
        result = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.model"], capture_output=True,
                                text=True, check=True, timeout=5)
        return result.stdout.strip(), "sysctl hw.model"
    except (OSError, subprocess.SubprocessError):
        try:
            result = subprocess.run(["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                                    capture_output=True, text=True, check=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None, None
        for line in result.stdout.splitlines():
            if '"model" = <"' in line:
                return line.split('"')[3], "ioreg"
        return None, None


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def profile_analysis(config: "AnalysisConfig", out: Path, *, reference: bool = False) -> dict:
    """Write stage timings and process-lifetime peak RSS from a regular analysis run.

    Decode includes video reads for players, pose, and overlay.
    """
    from dataclasses import replace

    import torch

    from .analysis import analyze
    from .tracknet import resolve_device

    if out.resolve() == config.video.resolve():
        raise ValueError("The profile output path is the input video")
    device = resolve_device(config.device)
    machine_model, model_source = _machine_model()
    timing = StageTimings()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix="analysis-") as temporary:
        staging = Path(temporary)
        start = perf_counter()
        report = analyze(replace(config, out=staging, device=str(device), overlay=True,
                                 allow_missing_overlay=True), timings=timing, reference=reference)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        duration = report.video.duration_s
        result = {
            "schema_version": "tennis-engine.profile.v1",
            "video": str(config.video),
            "video_frames": report.video.frames,
            "video_duration_s": duration,
            "court_visibility": report.court_visibility.model_dump(mode="json") if report.court_visibility else None,
            "event_counts": {name: len(items) if items is not None else None
                             for name, items in (("shots", report.shots), ("bounces", report.bounces),
                                                 ("rallies", report.rallies))},
            "wall_time_s": elapsed,
            "frames_per_s": report.video.frames / elapsed,
            "processing_time_over_video_duration": elapsed / duration if duration else None,
            "peak_rss_bytes": _peak_rss_bytes(),
            "requested_device": config.device,
            "device": str(device),
            "requested_ball_backend": config.ball_backend or "auto",
            "stage_backends": timing.backends,
            "ball_compute_precision": timing.precisions.get("ball_tracking"),
            "coreml_compute_units": config.coreml_compute_units if timing.backends.get("ball_tracking") == "coreml" else None,
            "sampling": {
                "player_stride": 1 if reference else config.player_stride,
                "player_short_side": 0 if reference else config.player_short_side,
                "court_stride": 1 if reference else config.court_stride,
                "torch_ball_batch_size": 1 if reference else config.ball_batch_size,
            },
            "stage_devices": {
                "ball_tracking": ("coreml" if timing.backends.get("ball_tracking") == "coreml"
                                  else str(device) if report.ball_model else None),
                "court": str(device) if config.court_weights else "cpu",
                "players": "cpu" if report.player_detector else None,
                "pose": ("cpu" if device.type == "mps" else str(device)) if timing.stages["pose"].frames else None,
                "events": str(device) if report.ball_model and config.event_weights and config.event_weights.is_file() else "cpu",
            },
            "torch_version": torch.__version__,
            "machine_model": machine_model,
            "machine_model_source": model_source,
            "implementation": "reference" if reference else "optimized",
            "models": {
                "ball": report.ball_model.model_dump(mode="json") if report.ball_model else None,
                "court_weights": str(config.court_weights) if config.court_weights else None,
                "player_detector": report.player_detector,
                "event_weights": str(config.event_weights) if config.event_weights else None,
            },
            "stages": timing.summary(),
            "execution": "sequential" if reference or config.sequential else "concurrent",
            "stage_times_include_parallel_player_inference": (
                report.player_detector is not None and not (reference or config.sequential or config.download_detector)
            ),
            "warnings": report.warnings,
            "unavailable": {key: value.reason for key, value in report.unavailable.items()},
        }
        profile = staging / "profile.json"
        profile.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        profile.replace(out)
    return result
