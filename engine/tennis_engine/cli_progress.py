"""Terminal progress and summary for `teniq analyze`.

The analysis reports stages through `AnalysisConfig.progress` and frame counts through
`AnalysisConfig.frame_progress`. This module draws one live bar per stage on stderr, in the
style of tqdm, and closes each stage with its elapsed time. Stdout stays free for `--json`.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import TextIO

STAGES = {
    "loading_models": "Loading models",
    "analyzing_frames": "Ball & players",
    "calibrating_court": "Court",
    "events": "Hits & bounces",
    "overlay": "Overlay video",
    "saving_analysis": "Saving",
}
WIDTH = 28
REFRESH_S = .1
TICK_S = 1.0
SKIP_S = .5


def _clock(seconds: float) -> str:
    seconds = max(int(round(seconds)), 0)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


class Progress:
    """Draw stage bars. Call `stage` and `frames` from the analysis callbacks, then `close`."""

    def __init__(self, stream: TextIO | None = None, *, clock=time.monotonic) -> None:
        self.stream = stream or sys.stderr
        self.clock = clock
        self.start = clock()
        self.current: str | None = None
        self.stage_start = self.start
        # Time left is extrapolated from when measurable work began: the last report at 0%, or the
        # stage start. Setup time inside a stage (imports, model loading) would otherwise inflate it.
        self.work_start = self.start
        self.fraction = 0.0
        self.counts: tuple[int, int | None] | None = None
        self.last_draw = -1.0
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.ticker: threading.Thread | None = None

    def start_ticker(self, interval: float = TICK_S) -> None:
        """Redraw the live bar while a stage reports nothing, so its elapsed time keeps counting."""

        def tick() -> None:
            while not self.stop.wait(interval):
                with self.lock:
                    if self.current is not None and self.clock() - self.last_draw >= interval:
                        self._draw()

        self.ticker = threading.Thread(target=tick, name="teniq-progress", daemon=True)
        self.ticker.start()

    def stage(self, name: str, fraction: float) -> None:
        with self.lock:
            self._stage(name, fraction)

    def _stage(self, name: str, fraction: float) -> None:
        if name != self.current:
            self._finish_stage()
            self.current = name
            self.stage_start = self.work_start = self.clock()
            self.counts = None
        self.fraction = min(max(fraction, 0.0), 1.0)
        if self.fraction == 0:
            self.work_start = self.clock()
        self._draw()

    def frames(self, fraction: float, done: int, total: int | None) -> None:
        with self.lock:
            self._frames(fraction, done, total)

    def _frames(self, fraction: float, done: int, total: int | None) -> None:
        if self.current != "analyzing_frames" and fraction >= 1:
            # The frame loop reports its completion after later stages have started.
            return
        if self.current != "analyzing_frames":
            self._stage("analyzing_frames", fraction)
        self.fraction = min(max(fraction, 0.0), 1.0)
        self.counts = done, total
        self._draw()

    def close(self) -> float:
        self._stop_ticker()
        with self.lock:
            self._finish_stage()
        return self.clock() - self.start

    def abort(self) -> None:
        """Clear the live bar so an error message starts on a clean line."""
        self._stop_ticker()
        with self.lock:
            if self.current is not None:
                self.stream.write("\r\x1b[2K")
                self.stream.flush()
                self.current = None

    def _stop_ticker(self) -> None:
        self.stop.set()
        if self.ticker is not None:
            self.ticker.join()
            self.ticker = None

    def _label(self) -> str:
        return STAGES.get(self.current or "", (self.current or "").replace("_", " ").capitalize())

    def _line(self, final: bool = False) -> str:
        elapsed = self.clock() - self.stage_start
        fraction = 1.0 if final else self.fraction
        filled = round(WIDTH * fraction)
        bar = "█" * filled + "░" * (WIDTH - filled)
        parts = [f"{self._label():<15}", bar, f"{fraction * 100:3.0f}%"]
        if self.counts is not None:
            done, total = self.counts
            if final and total:
                done = total
            parts.append(f"{done}/{total} frames" if total else f"{done} frames")
            if elapsed > 0 and done:
                parts.append(f"{done / elapsed:5.1f} fps")
        if final:
            parts.append(f"done in {_clock(elapsed)}")
        elif fraction > .02 and (working := self.clock() - self.work_start) > 1:
            parts.append(f"{_clock(elapsed)} elapsed, {_clock(working * (1 - fraction) / fraction)} left")
        else:
            parts.append(f"{_clock(elapsed)} elapsed")
        return "  ".join(parts)

    def _draw(self) -> None:
        now = self.clock()
        if now - self.last_draw < REFRESH_S:
            return
        self.last_draw = now
        self.stream.write("\r\x1b[2K" + self._line())
        self.stream.flush()

    def _finish_stage(self) -> None:
        if self.current is None:
            return
        if self.fraction == 0 and self.counts is None and self.clock() - self.stage_start < SKIP_S:
            # A stage announced and immediately superseded did no visible work; drop its bar.
            self.stream.write("\r\x1b[2K")
        else:
            self.stream.write("\r\x1b[2K" + self._line(final=True) + "\n")
        self.stream.flush()
        self.current = None
        self.last_draw = -1.0


SHOT_TYPES = ("serve", "forehand", "backhand", "volley", "overhead")


def summary(model, out, elapsed: float) -> str:
    """Plain-language summary of an analysis for the terminal."""
    lines = [f"Analyzed {model.video.frames} frames in {_clock(elapsed)}."]
    court = model.court
    fit = getattr(model, "court_landmark_fit", None)
    if court is None:
        state = "not found"
    elif fit is not None:
        state = f"calibrated ({len(fit.landmarks_px)} marked points, fit RMS {fit.reprojection_rms_px:.1f} px)"
    else:
        state = f"calibrated ({court.source})"
    lines.append(f"  Court         {state}")
    if model.ball is not None:
        seen = sum(1 for obs in model.ball if obs.position_px is not None)
        lines.append(f"  Ball          seen in {seen} / {len(model.ball)} frames")
    else:
        lines.append("  Ball          unavailable (no --weights)")
    if model.players is not None:
        tracks = {player.track_id for frame in model.players for player in frame.players}
        lines.append(f"  Players       {len(tracks)} tracks")
    shots, bounces = model.shots or [], model.bounces or []
    speeds = sum(1 for shot in shots if shot.speed_kmh is not None)
    calls = sum(1 for bounce in bounces if bounce.line_call is not None)
    if model.ball is not None:
        lines.append(f"  Events        {len(shots)} hits, {len(bounces)} bounces, "
                     f"{calls} line calls, {speeds} shot speeds")
    types = [shot.classification.type for shot in shots if shot.classification is not None]
    if types:
        counts = [f"{types.count(kind)} {kind}" for kind in SHOT_TYPES if types.count(kind)]
        if types.count("unknown"):
            counts.append(f"{types.count('unknown')} undecided")
        lines.append(f"  Shot types    {', '.join(counts)}")
    lines.append(f"  Output        {out / 'analysis.json'}" + (f", {out / model.overlay}" if model.overlay else ""))
    lines += [f"  Note: {warning}" for warning in model.warnings]
    return "\n".join(lines)
