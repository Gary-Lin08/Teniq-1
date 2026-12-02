# Tennis AI — legacy iOS app (archived)

> Archived. The current product is the local engine + web app at the repository root. Paths below are relative to `legacy/ios-app/`.

Video analysis for tennis practice. The iOS app supports on-device ball tracking and shot recognition with locally bundled models. An offline Python pipeline turns match video into structured rallies, shots, bounces and scores, and a backend ingests the results.

<p align="center">
  <img src="screenshots/workflow-ui-camera-entry.png" width="24%" alt="Camera entry" />
  <img src="screenshots/workflow-ui-hard-theme.png" width="24%" alt="Hard-court theme" />
  <img src="screenshots/workflow-ui-clay-theme.png" width="24%" alt="Clay theme" />
  <img src="screenshots/workflow-ui-grass-theme.png" width="24%" alt="Grass theme" />
</p>

## Components

| Path | What it is |
|---|---|
| `Tennis AI/Tennis AI/` | SwiftUI app: video import, on-device inference, court calibration (homography), playback export, session comparison, telemetry |
| `Tennis AI/ai/backend/` | FastAPI + Supabase ingestion, telemetry and smoke-test scripts |
| `Tennis AI/ai/phase1/` | Offline pipeline for court detection, ball tracking, shot detection, rally splitting, score timeline and a data contract for export |
| `docs/` | Architecture overview and integration playbook |

## Web app and local deployment

Run the browser app on your machine with Docker Compose to upload, analyze and review match videos locally. [Web app setup](../../web/README.md) · [Engine and measurement definitions](../../engine/README.md)

## On-device pipeline

1. **Ball.** GridTrackNet processes up to 12 sampled windows of five consecutive frames. The app uses threshold-passing detections to infer bounces and can project them onto the calibrated court plane.
2. **Shots.** When the optional Core ML sequence classifier is bundled, the shot recognizer samples Apple Vision body poses to classify forehands, backhands and serves. The app uses trajectory heuristics if pose classification is unavailable or yields no shots.

## Models

The repository includes MoveNet (Apache-2.0, from TensorFlow Hub). The app's default loader requires a compatible model named `TrackNet`, `TrackNetTennis`, or `TennisTrackNet` in the app bundle. MoveNet alone cannot run the pipeline. The conversion commands below produce GridTrackNet and the optional shot classifier.

```bash
python "Tennis AI/ai/convert_movenet.py"            # MoveNet → MoveNetSinglePoseLightning.mlpackage (already included)
python "Tennis AI/ai/convert_tracknet.py"           # needs GridTrackNet weights from its upstream repo
python "Tennis AI/ai/convert_shot_recognition.py" --source-model /path/to/tennis_rnn.h5
```

Check each upstream project's license before redistributing the converted models. The offline player tracker expects a YOLO checkpoint in `Tennis AI/ai/phase1/player_tracking/models/` (Ultralytics weights are AGPL-3.0).

## Build

```bash
xcodebuild -project "Tennis AI/Tennis AI.xcodeproj" \
  -scheme "Tennis AI" \
  -destination "generic/platform=iOS Simulator" \
  build
```

## CI smoke test

The `ci` workflow can be triggered manually to check the minimal backend path. It reads `SMOKE_BASE_URL`, `SMOKE_ACTOR_KEY` and, optionally, `SMOKE_VIDEO_URL` from repository secrets; values entered manually override them. Without a video URL it runs `--skip-analysis-upload` and only checks health and telemetry. The run uploads a `smoke-summary` artifact.

## Responsibilities

- **iOS** (`ios.ondevice.v1`) handles on-device inference and syncs session summaries.
- **Python phase 1** produces structured analysis (rallies, shots, bounces, score).
- **Backend** handles ingestion, storage, monitoring and observability.

## Reported metrics

For new on-device sessions, tracking counts are threshold-passing detections on decoded TrackNet frames. The detection rate uses decoded frames as its denominator. Whole-video coverage divides decoded frames by the estimated video frame count. Bounce and shot counts reflect detected events in the analyzed footage, and zero is a valid result. Unavailable metrics display as “—”. TrackNet analysis fails when no output can be decoded. Older sessions can contain extrapolated frame counts and estimated bounce counts, which are excluded from detection totals and comparisons. Shot labels from trajectory heuristics have uncalibrated confidence scores.

## My role

I designed and built this project end to end: the SwiftUI app and on-device inference, court calibration, the offline Python pipeline and the backend. I used AI coding assistants (Claude Code, Codex and Cursor) throughout implementation. The problem framing, design decisions and debugging are my own work.

## Acknowledgements

MoveNet (Google, Apache-2.0) · GridTrackNet (V. Korpelshoek) · tennis_shot_recognition (A. Keller) · ByteTrack (Zhang et al.)
