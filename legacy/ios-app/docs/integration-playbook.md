# Tennis AI Integration Playbook

## 1. Goals

Use this playbook to verify the basic integration.

- The backend health check succeeds.
- A video upload creates an analysis job.
- The job reaches a terminal state.
- The session list and session details are available.
- The backend accepts telemetry events.

## 2. Prerequisites

- Start the backend (`ai/backend/app/main.py`).
- Set the required environment variables, including the Supabase settings.
- Make sure the API is reachable locally at `http://127.0.0.1:8000` by default.
- Prepare a video file to upload. A short clip is recommended.

## 3. Automated Smoke Test

Run the smoke test script from the repository.

- `ai/backend/smoke_api_check.py`

### 3.1 API Availability Without Upload

```bash
cd "/Users/kaijunlin/Desktop/Tennis AI Mar19/Tennis AI"
python ai/backend/smoke_api_check.py \
  --base-url "http://127.0.0.1:8000" \
  --actor-key "ios:smoke:player_001" \
  --skip-analysis-upload
```

### 3.2 End-to-End Smoke Test (Recommended)

```bash
cd "/Users/kaijunlin/Desktop/Tennis AI Mar19/Tennis AI"
python ai/backend/smoke_api_check.py \
  --base-url "http://127.0.0.1:8000" \
  --actor-key "ios:smoke:player_001" \
  --video-path "/absolute/path/to/test.mp4" \
  --strict-stage-order \
  --poll-timeout-sec 900 \
  --poll-interval-sec 2
```

### 3.3 Save Results for CI

```bash
cd "/Users/kaijunlin/Desktop/Tennis AI Mar19/Tennis AI"
python ai/backend/smoke_api_check.py \
  --base-url "http://127.0.0.1:8000" \
  --actor-key "ios:smoke:player_001" \
  --video-path "/absolute/path/to/test.mp4" \
  --summary-out "ai/backend/smoke_summary.json"
```

### 3.4 Strict Stage Order (Recommended in CI)

With `--strict-stage-order`, the script verifies that polled `stage` values advance in the expected order.

- `queued -> upload_received -> court_detection -> tracknet -> shot_association -> rally_segmentation -> score_timeline -> export_contract -> db_ingest -> asset_publish -> completed`

The script exits with an error if a stage is unknown or moves backward.

## 4. Expected Job Stages

After upload, `analysis_jobs` typically progresses through these stages.

- `queued`
- `upload_received`
- `court_detection`
- `tracknet`
- `shot_association`
- `rally_segmentation`
- `score_timeline`
- `export_contract`
- `db_ingest`
- `asset_publish`
- `completed` (final stage)

Allowed terminal states

- `completed`
- `partial_failed` (fallback produced usable results)
- `failed` (the smoke test fails)

## 5. Verification Checklist

- [ ] `GET /healthz` returns `status=ok`.
- [ ] `POST /telemetry/events` succeeds. The script sends one tap event by default.
- [ ] `POST /analysis/videos` returns `job_id`.
- [ ] Polling `GET /analysis/jobs/{job_id}` reaches a terminal state.
- [ ] If the terminal state is `completed/partial_failed`, `GET /sessions?actor_key=...` returns data.
- [ ] `GET /sessions/{session_ref}/detail?actor_key=...` returns rallies/shots/bounces/score_timeline.

## 6. Troubleshooting

- Upload fails immediately. Check that `video_path` is readable and `/analysis/videos` is reachable.
- Job stops progressing. Check that the background worker or `process_analysis_job` is running.
- Phase 1 stalls. Check Python dependencies, model and script paths, and timeout settings.
- The session appears in the list but its details fail to load. Check that `session_ref` and `actor_key` refer to the same session.
- Telemetry fails. Check the endpoint, request body, and backend logs.

## 7. Manual Integration Check in GitHub Actions

In the repository's `ci` workflow, select `Run workflow`.

- `base_url`: Backend URL. If omitted, uses `SMOKE_BASE_URL`.
- `actor_key`: Test identity. If omitted, uses `SMOKE_ACTOR_KEY`.
- `video_url`: Optional public video URL.
- `strict_stage_order`: Enable strict stage order checks.
- `poll_timeout_sec`: Polling timeout in seconds.

When the run finishes, download the `smoke-summary` artifact containing `smoke_summary.json`.

Recommended repository secrets

- `SMOKE_BASE_URL`
- `SMOKE_ACTOR_KEY`
- `SMOKE_VIDEO_URL` (optional)
