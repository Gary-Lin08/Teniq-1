# Tennis AI Architecture Overview for Developers

## 1. System Goals and Layers

Tennis AI currently uses two analysis tracks.

- `On-device iOS analysis` produces fast, user-facing summaries of trajectories, bounces, and shots.
- `Phase 1 structured analysis` runs on the server or offline and produces full rally, shot, bounce, and score data.
- `Backend + Supabase` coordinates jobs, stores and queries data, collects telemetry, and powers the operations dashboard.

## 2. Module Dependencies

```mermaid
flowchart LR
  subgraph App["App (`Tennis AI/Tennis AI/`)"]
    UI["`ContentView.swift` + `WorkflowView.swift`"]
    VM["`TennisAIViewModel` (orchestration)"]
    Analyzer["`OnDeviceVideoAnalyzer.swift`"]
    ModelLoader["`ModelRuntime.swift`"]
    Exporter["`VideoExportRenderer.swift`"]
    RemoteSvc["`RemoteAnalysisService.swift`"]
    LegacySync["`BackendSync.swift`"]
    Telemetry["`AppTelemetry.swift`"]
    Domain["`Models.swift`"]
  end

  subgraph Backend["FastAPI (`ai/backend/app/`)"]
    API["`main.py`"]
    Pipeline["`analysis_pipeline.py`"]
    Runner["`phase1_runner.py`"]
    Repo["`repository.py`"]
    Schemas["`models.py`"]
    Worker["`worker.py`"]
  end

  subgraph Phase1["Phase1 (`ai/phase1/`)"]
    Court["court detection"]
    Track["tracknet inference"]
    Shot["shot detection"]
    Player["player association"]
    Rally["rally segmentation"]
    Score["score timeline"]
    Contract["data contract export"]
  end

  subgraph DB["Supabase / PostgreSQL"]
    Sessions["sessions"]
    Rallies["rallies"]
    Shots["shots"]
    Bounces["bounces"]
    Jobs["analysis_jobs"]
    Assets["analysis_assets"]
    Events["app_events"]
    Overrides["session_overrides"]
    ModelVersions["model_versions"]
  end

  UI --> VM
  VM --> Analyzer
  Analyzer --> ModelLoader
  VM --> Exporter
  VM --> RemoteSvc
  VM --> LegacySync
  VM --> Telemetry
  VM --> Domain

  RemoteSvc --> API
  LegacySync --> API
  Telemetry --> API

  API --> Schemas
  API --> Repo
  API --> Pipeline
  Worker --> Pipeline
  Pipeline --> Runner
  Pipeline --> Repo

  Runner --> Court
  Runner --> Track
  Runner --> Shot
  Runner --> Player
  Runner --> Rally
  Runner --> Score
  Runner --> Contract

  Repo --> Sessions
  Repo --> Rallies
  Repo --> Shots
  Repo --> Bounces
  Repo --> Jobs
  Repo --> Assets
  Repo --> Events
  Repo --> Overrides
  Repo --> ModelVersions
```

## 3. End-to-End Request Flow

```mermaid
sequenceDiagram
  participant U as User
  participant App as App UI/VM
  participant OD as On-device Analyzer
  participant API as FastAPI
  participant Pipe as analysis_pipeline
  participant Run as phase1_runner
  participant P1 as Phase1 Scripts
  participant Repo as SupabaseRepository
  participant DB as Supabase

  U->>App: Upload or record a video
  App->>OD: Run on-device inference
  OD-->>App: Return local AnalysisSession summary

  alt Automatic remote analysis enabled
    App->>API: POST /analysis/videos (video + local_summary_json)
    API->>Repo: store_uploaded_video + create_analysis_job
    Repo->>DB: Write analysis_jobs
    API-->>App: Return job_id

    loop Poll job status
      App->>API: GET /analysis/jobs/{job_id}
      API->>Repo: get_analysis_job
      Repo->>DB: Read analysis_jobs
      API-->>App: state + stage
    end

    API->>Pipe: process_analysis_job(job_id)
    Pipe->>Run: run_phase1_pipeline
    Run->>P1: court -> tracknet -> shot -> player -> rally -> score -> contract

    alt Phase 1 succeeds
      Pipe->>Repo: ingest_analysis_payload(phase1.v1)
    else Phase 1 fails and fallback is enabled
      Pipe->>Pipe: Build a synthetic payload
      Pipe->>Repo: ingest_analysis_payload(phase1.v1 synthetic)
    end

    Repo->>DB: upsert sessions/rallies/shots/bounces
    Pipe->>Repo: upsert analysis_assets/model_versions
    Repo->>DB: update analysis_jobs -> completed/partial_failed

    App->>API: GET /sessions?actor_key=...
    API->>Repo: list_sessions_for_actor
    Repo->>DB: Read sessions
    API-->>App: Return structured session summaries

    App->>API: GET /sessions/{session_ref}/detail?actor_key=...
    API->>Repo: get_session_detail
    Repo->>DB: Read sessions+rallies+shots+bounces
    API-->>App: Return structured session details
  else On-device mode
    App-->>U: Show local summary, replay, and export
  end

  par Telemetry
    App->>API: POST /telemetry/events
    API->>Repo: ingest_telemetry_events
    Repo->>DB: Write app_events
  end
```

## 4. Core Contracts

- API routes
  - Current analysis: `/analysis/videos`, `/analysis/jobs`, `/sessions`, `/sessions/{ref}/detail`
  - Legacy upload: `/sessions/upload`
  - Telemetry: `/telemetry/events`
- Job state machine
  - `analysis_jobs.state`：`queued|uploading|analyzing|partial_failed|completed|failed`
  - Map each `analysis_jobs.stage` value to a corresponding app label.
- Data contracts
  - `phase1.v1` is the source of record for structured data.
  - `ios.ondevice.v1` syncs summaries and can have empty child tables.
  - The `sessions` upsert key is `(actor_key, external_session_id)` or `(user_id, external_session_id)`.
- Failure handling
  - Processing can continue if `player_tracking` fails.
  - If enabled, Phase 1 may fall back to synthetic data. Mark the job `partial_failed`.

## 5. Source of Truth

| Feature | Source of Record |
| --- | --- |
| Local replay, export, and training recommendations | On-device iOS session |
| Structured rallies, shots, bounces, and scores | Python Phase 1 export |
| Operational telemetry and dashboard | FastAPI + Supabase |
