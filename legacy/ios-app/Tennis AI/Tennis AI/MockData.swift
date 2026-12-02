//
//  MockData.swift
//  Tennis AI
//
//  Created by Codex on 2026/3/11.
//

import Combine
import Foundation
import SwiftUI

@MainActor
final class LegacyTennisAIViewModel: ObservableObject {
    @Published var sessions: [AnalysisSession]
    @Published var drills: [DrillRecommendation]
    @Published var jobs: [LocalAnalysisJob]
    @Published private(set) var modelStatus: OnDeviceModelStatus = .checking
    @Published private(set) var modelDiagnostics: LoadedModelDiagnostics?
    @Published private(set) var latestInferenceSummary: OnDeviceInferenceSummary?
    @Published private(set) var latestInferenceDate: Date?
    @Published private(set) var inferenceProfile: OnDeviceInferenceProfile = .balanced
    @Published var backendUploadEndpoint: String
    @Published var backendUploadUserID: String
    @Published var localAnalyticsUserID: String
    @Published private(set) var backendConfigMessage: String?
    @Published private(set) var cloudSyncStates: [UUID: CloudSyncState] = [:]
    @Published private(set) var telemetryUploadMessage: String?
    @Published private(set) var telemetryPendingEventsCount: Int = 0

    private let fileManager = FileManager.default
    private var runningTasks: [UUID: Task<Void, Never>] = [:]
    private var syncTasks: [UUID: Task<Void, Never>] = [:]
    private var loadedModel: LoadedOnDeviceModel?
    private let modelLoader: OnDeviceModelLoader
    private let backendUploader: BackendUploader
    private let remoteAnalysisService: RemoteAnalysisService
    private let telemetry: AppTelemetryManager
    private let defaults: UserDefaults
    private static let backendEndpointDefaultsKey = "backend_upload_endpoint"
    private static let backendUserIDDefaultsKey = "backend_upload_user_id"
    private static let localAnalyticsUserIDDefaultsKey = "local_analytics_user_id"
    private static let inferenceProfileDefaultsKey = "on_device_inference_profile"
    private static let demoModeVisibilityDefaultsKey = "demo_mode_visibility"
    private static let isoFormatter: ISO8601DateFormatter = {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter
    }()
    private var sessionsStoreURL: URL {
        Self.documentsDirectory.appendingPathComponent("analysis_sessions_local.json")
    }
    private var videoLibraryDirectory: URL {
        Self.documentsDirectory.appendingPathComponent("TrainingVideoLibrary", isDirectory: true)
    }

    static func backendConfigSavedMessage(summarySyncEnabled: Bool) -> String {
        if summarySyncEnabled {
            return "Backend settings saved. Telemetry and automatic remote analysis are enabled. The legacy user_id is kept for compatibility."
        }
        return "Settings saved. Telemetry and automatic remote analysis are enabled. The legacy user_id is blank."
    }

    init(
        sessions: [AnalysisSession]? = nil,
        drills: [DrillRecommendation]? = nil,
        jobs: [LocalAnalysisJob] = [],
        modelLoader: OnDeviceModelLoader? = nil,
        defaults: UserDefaults = .standard,
        backendUploader: BackendUploader? = nil,
        remoteAnalysisService: RemoteAnalysisService? = nil,
        telemetry: AppTelemetryManager? = nil
    ) {
        self.defaults = defaults
        self.backendUploader = backendUploader ?? BackendUploader()
        self.remoteAnalysisService = remoteAnalysisService ?? RemoteAnalysisService()
        self.telemetry = telemetry ?? .shared
        self.backendUploadEndpoint = defaults.string(forKey: Self.backendEndpointDefaultsKey) ?? ""
        self.backendUploadUserID = defaults.string(forKey: Self.backendUserIDDefaultsKey) ?? ""
        self.localAnalyticsUserID = defaults.string(forKey: Self.localAnalyticsUserIDDefaultsKey)
        ?? "local-\(UUID().uuidString.prefix(8).lowercased())"
        let demoMode = DemoModeVisibility(rawValue: defaults.string(forKey: Self.demoModeVisibilityDefaultsKey) ?? "") ?? .hidden
        let initialSessions = sessions ?? (demoMode == .visible ? MockData.sessions : [])
        let initialDrills = drills ?? MockData.drills
        let localSessions = Self.loadPersistedLocalSessions()
        self.sessions = Self.merge(base: initialSessions, with: localSessions).sorted { $0.eventDate > $1.eventDate }
        self.drills = initialDrills
        self.jobs = jobs.sorted { $0.createdAt > $1.createdAt }
        self.modelLoader = modelLoader ?? OnDeviceModelLoader()
        self.telemetry.configure(endpointRaw: self.backendUploadEndpoint, localUserIDRaw: self.localAnalyticsUserID)
        self.telemetryUploadMessage = self.telemetry.lastUploadMessage
        self.telemetryPendingEventsCount = self.telemetry.pendingEventsCount
        if
            let profileRaw = defaults.string(forKey: Self.inferenceProfileDefaultsKey),
            let savedProfile = OnDeviceInferenceProfile(rawValue: profileRaw) {
            self.inferenceProfile = savedProfile
        }
        loadOnDeviceModel()
        Task { [weak self] in
            await self?.refreshRemoteSessionsIfPossible()
        }
    }

    var latestSession: AnalysisSession? {
        sessions.first
    }

    var averageVisibleRate: Double? {
        let values = sessions.compactMap(\.ballVisibleRate)
        guard !values.isEmpty else { return nil }
        return values.reduce(0, +) / Double(values.count)
    }

    var averageCourtScore: Double? {
        let values = sessions.compactMap(\.trackingQualityScore)
        guard !values.isEmpty else { return nil }
        return values.reduce(0, +) / Double(values.count)
    }

    var totalTrackedFrames: Int? {
        let values = sessions.compactMap(\.measuredTrackedFrames)
        guard !values.isEmpty else { return nil }
        return values.reduce(0, +)
    }

    var processingCount: Int {
        jobs.filter { $0.state == .queued || $0.state == .running }.count
    }

    var completedCount: Int {
        sessions.count
    }

    var activeJobs: [LocalAnalysisJob] {
        jobs.filter { $0.state == .queued || $0.state == .running }
    }

    var finishedJobs: [LocalAnalysisJob] {
        jobs.filter { $0.state == .completed || $0.state == .failed }
    }

    var focusHint: String {
        trainingFeedbackPlan.issues.first ?? "Training data is stable. Continue reviewing trends across training phases."
    }

    var trendSnapshots: [TrainingTrendSnapshot] {
        [
            TrainingInsights.snapshot(
                title: "Last 7 Days",
                subtitle: "Short-term training trends",
                sessions: TrainingInsights.recentSessions(from: sessions, days: 7)
            ),
            TrainingInsights.snapshot(
                title: "Last 30 Days",
                subtitle: "Training trends by phase",
                sessions: TrainingInsights.recentSessions(from: sessions, days: 30)
            )
        ].filter(\.hasData)
    }

    var trainingFeedbackPlan: TrainingFeedbackPlan {
        let focusSessions = TrainingInsights.recentSessions(from: sessions, days: 30)
        return TrainingInsights.feedbackPlan(for: focusSessions.isEmpty ? sessions : focusSessions)
    }

    var defaultPhaseComparisonReport: TrainingPhaseComparisonReport? {
        TrainingInsights.phaseComparison(sessions: sessions)
    }

    func phaseComparisonReport(endingOn date: Date) -> TrainingPhaseComparisonReport? {
        TrainingInsights.phaseComparison(sessions: sessions, endingOn: date)
    }

    var backendConfigured: Bool {
        resolvedRemoteAnalysisConfig() != nil
    }

    var telemetryConfigured: Bool {
        AppTelemetryManager.normalizedEventsEndpoint(from: backendUploadEndpoint) != nil
    }

    func cloudSyncState(for jobID: UUID) -> CloudSyncState? {
        cloudSyncStates[jobID]
    }

    func handleScenePhase(_ phase: ScenePhase) {
        switch phase {
        case .active:
            telemetry.appDidBecomeActive()
            Task { [weak self] in
                await self?.refreshRemoteSessionsIfPossible()
            }
        case .background, .inactive:
            telemetry.appWillMoveToBackground()
        @unknown default:
            break
        }
        telemetryUploadMessage = telemetry.lastUploadMessage
        telemetryPendingEventsCount = telemetry.pendingEventsCount
    }

    func trackScreenAppear(_ screen: String) {
        telemetry.trackScreenView(screen: screen)
        telemetryUploadMessage = telemetry.lastUploadMessage
        telemetryPendingEventsCount = telemetry.pendingEventsCount
    }

    func trackScreenLeave(_ screen: String) {
        telemetry.trackScreenLeave(screen: screen)
        telemetryUploadMessage = telemetry.lastUploadMessage
        telemetryPendingEventsCount = telemetry.pendingEventsCount
    }

    func trackTap(screen: String, target: String, metadata: [String: String] = [:]) {
        telemetry.trackTap(screen: screen, target: target, metadata: metadata)
        telemetryUploadMessage = telemetry.lastUploadMessage
        telemetryPendingEventsCount = telemetry.pendingEventsCount
    }

    func updateInferenceProfile(_ profile: OnDeviceInferenceProfile) {
        guard inferenceProfile != profile else { return }
        inferenceProfile = profile
        defaults.set(profile.rawValue, forKey: Self.inferenceProfileDefaultsKey)
        backendConfigMessage = "Inference profile changed to \(profile.displayName)."
    }

    func saveBackendConfig() {
        let endpointRaw = backendUploadEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let userIDRaw = backendUploadUserID.trimmingCharacters(in: .whitespacesAndNewlines)
        let localUserRaw = localAnalyticsUserID.trimmingCharacters(in: .whitespacesAndNewlines)

        if endpointRaw.isEmpty && userIDRaw.isEmpty && localUserRaw.isEmpty {
            defaults.removeObject(forKey: Self.backendEndpointDefaultsKey)
            defaults.removeObject(forKey: Self.backendUserIDDefaultsKey)
            defaults.removeObject(forKey: Self.localAnalyticsUserIDDefaultsKey)
            telemetry.configure(endpointRaw: "", localUserIDRaw: "")
            telemetryUploadMessage = telemetry.lastUploadMessage
            telemetryPendingEventsCount = telemetry.pendingEventsCount
            backendConfigMessage = "Backend settings cleared."
            return
        }

        guard !endpointRaw.isEmpty else {
            backendConfigMessage = "Enter a backend URL."
            return
        }

        guard AppTelemetryManager.normalizedEventsEndpoint(from: endpointRaw) != nil else {
            backendConfigMessage = "Enter a valid backend URL."
            return
        }

        if !userIDRaw.isEmpty, UUID(uuidString: userIDRaw) == nil {
            backendConfigMessage = "The legacy user_id must be a valid UUID or blank. Telemetry and automatic remote analysis work without it."
            return
        }

        let normalizedLocalUser = localUserRaw.isEmpty ? "local-\(UUID().uuidString.prefix(8).lowercased())" : localUserRaw

        backendUploadEndpoint = endpointRaw
        backendUploadUserID = userIDRaw.lowercased()
        localAnalyticsUserID = normalizedLocalUser
        defaults.set(backendUploadEndpoint, forKey: Self.backendEndpointDefaultsKey)
        defaults.set(backendUploadUserID, forKey: Self.backendUserIDDefaultsKey)
        defaults.set(localAnalyticsUserID, forKey: Self.localAnalyticsUserIDDefaultsKey)

        telemetry.configure(endpointRaw: backendUploadEndpoint, localUserIDRaw: localAnalyticsUserID)
        telemetry.flush(force: true)
        telemetryUploadMessage = telemetry.lastUploadMessage
        telemetryPendingEventsCount = telemetry.pendingEventsCount

        backendConfigMessage = Self.backendConfigSavedMessage(
            summarySyncEnabled: !backendUploadUserID.isEmpty
        )
        uploadPendingCompletedJobs()
        Task { [weak self] in
            await self?.refreshRemoteSessionsIfPossible()
        }
    }

    func retryCloudUpload(jobID: UUID) {
        guard resolvedRemoteAnalysisConfig() != nil else {
            cloudSyncStates[jobID] = .failed(message: "Enter a backend URL to enable automatic remote analysis.")
            return
        }

        guard
            let job = job(id: jobID),
            job.state == .completed,
            let sessionID = job.resultSessionID,
            let resultSession = session(id: sessionID)
        else {
            cloudSyncStates[jobID] = .failed(message: "The job must finish before it can be uploaded.")
            return
        }

        scheduleCloudUpload(jobID: jobID, session: resultSession, force: true)
    }

    @discardableResult
    func enqueueVideo(url: URL, source: VideoInputSource = .upload) throws -> UUID {
        let persistedURL = try persistVideoToLibrary(from: url)
        let jobID = UUID()
        let job = LocalAnalysisJob(
            id: jobID,
            fileName: url.lastPathComponent,
            inputSource: source,
            videoLocalPath: persistedURL.path,
            createdAt: Date(),
            updatedAt: Date(),
            stage: .queued,
            state: .queued,
            progress: 0.03,
            resultSessionID: nil,
            errorMessage: nil,
            failureCategory: nil
        )

        jobs.insert(job, at: 0)

        if let blockedMessage = modelStatus.uploadBlockedMessage {
            updateJob(jobID: jobID) { job in
                job.state = .failed
                job.stage = .failed
                job.progress = 1.0
                job.errorMessage = blockedMessage
                job.failureCategory = .modelMissing
                job.updatedAt = Date()
            }
            return jobID
        }

        guard loadedModel != nil else {
            updateJob(jobID: jobID) { job in
                job.state = .failed
                job.stage = .failed
                job.progress = 1.0
                job.errorMessage = "The model shows as ready but is unavailable. Restart the app and try again."
                job.failureCategory = .modelMissing
                job.updatedAt = Date()
            }
            return jobID
        }

        startPipeline(jobID: jobID, sourceURL: persistedURL)
        return jobID
    }

    func job(id: UUID) -> LocalAnalysisJob? {
        jobs.first { $0.id == id }
    }

    func session(id: UUID) -> AnalysisSession? {
        sessions.first { $0.id == id }
    }

    func updateSessionCalibrationValidation(sessionID: UUID, validation: SessionCalibrationValidation?) {
        guard let index = sessions.firstIndex(where: { $0.id == sessionID }) else { return }
        withAnimation(.easeInOut(duration: 0.20)) {
            sessions[index].calibrationValidation = validation
        }
        savePersistedLocalSessions()
    }

    func updateSessionCourtCalibration(sessionID: UUID, calibration: SessionCourtCalibration?) {
        guard let index = sessions.firstIndex(where: { $0.id == sessionID }) else { return }
        withAnimation(.easeInOut(duration: 0.20)) {
            sessions[index].courtCalibration = calibration
            if calibration == nil {
                sessions[index].calibrationValidation = nil
            }
        }
        savePersistedLocalSessions()
    }

    func sessions(on date: Date) -> [AnalysisSession] {
        let calendar = Calendar.current
        return sessions
            .filter { calendar.isDate($0.eventDate, inSameDayAs: date) }
            .sorted { $0.eventDate > $1.eventDate }
    }

    private func startPipeline(jobID: UUID, sourceURL: URL) {
        let task = Task { [weak self] in
            guard let self else { return }
            await self.runPipeline(jobID: jobID, sourceURL: sourceURL)
        }
        runningTasks[jobID] = task
    }

    private func runPipeline(jobID: UUID, sourceURL: URL) async {
        await animate(jobID: jobID, stage: .extractingFrames, target: 0.24, duration: 0.9)

        guard let loadedModel else {
            finishJobAsFailed(jobID: jobID, category: .modelMissing, message: "The model is unavailable. Restart the app and try again.")
            return
        }

        let analyzer = OnDeviceVideoAnalyzer(profile: inferenceProfile)
        let inferenceSummary: OnDeviceInferenceSummary

        do {
            inferenceSummary = try await analyzer.analyze(videoURL: sourceURL, loadedModel: loadedModel) { ratio in
                updateJob(jobID: jobID) { job in
                    job.state = .running
                    job.stage = .trackingBall
                    job.progress = 0.24 + ratio * 0.46
                    job.updatedAt = Date()
                }
            }
        } catch let error as OnDeviceVideoAnalyzerError {
            finishJobAsFailed(
                jobID: jobID,
                category: error.failureCategory,
                message: "On-device inference failed. \(error.localizedDescription)"
            )
            return
        } catch {
            finishJobAsFailed(jobID: jobID, category: .inferenceFailed, message: "On-device inference failed. \(error.localizedDescription)")
            return
        }

        latestInferenceSummary = inferenceSummary
        latestInferenceDate = Date()

        let autoCalibration: AutoCourtCalibrationResult?
        updateJob(jobID: jobID) { job in
            job.state = .running
            job.stage = .detectingCourt
            job.progress = max(job.progress, 0.70)
            job.updatedAt = Date()
        }
        do {
            let calibrator = AutoCourtCalibrator()
            autoCalibration = try await calibrator.calibrate(
                videoURL: sourceURL,
                trackingQualityScore: inferenceSummary.trackingQualityScore
            ) { ratio in
                Task { @MainActor in
                    self.updateJob(jobID: jobID) { job in
                        job.state = .running
                        job.stage = .detectingCourt
                        job.progress = 0.70 + ratio * 0.18
                        job.updatedAt = Date()
                    }
                }
            }
        } catch is CancellationError {
            runningTasks[jobID] = nil
            return
        } catch {
            autoCalibration = nil
            updateJob(jobID: jobID) { job in
                job.state = .running
                job.stage = .detectingCourt
                job.progress = max(job.progress, 0.88)
                job.updatedAt = Date()
            }
        }
        await animate(jobID: jobID, stage: .generatingSummary, target: 0.98, duration: 0.6)

        guard let finishedJob = job(id: jobID) else { return }
        let newSession = buildSession(
            from: finishedJob,
            sourceURL: sourceURL,
            inferenceSummary: inferenceSummary,
            autoCalibration: autoCalibration
        )
        sessions.insert(newSession, at: 0)
        savePersistedLocalSessions()

        updateJob(jobID: jobID) { job in
            job.state = .completed
            job.stage = .completed
            job.progress = 1.0
            job.resultSessionID = newSession.id
            job.updatedAt = Date()
        }

        if resolvedRemoteAnalysisConfig() != nil {
            scheduleCloudUpload(jobID: jobID, session: newSession, force: false)
        }
        runningTasks[jobID] = nil
    }

    private func animate(jobID: UUID, stage: PipelineStage, target: Double, duration: Double) async {
        guard let current = job(id: jobID) else { return }
        let start = current.progress
        let steps = max(1, Int(duration / 0.08))

        updateJob(jobID: jobID) { job in
            job.state = .running
            job.stage = stage
            job.updatedAt = Date()
        }

        for step in 1...steps {
            if Task.isCancelled { return }
            try? await Task.sleep(nanoseconds: 80_000_000)
            let ratio = Double(step) / Double(steps)
            let progress = start + (target - start) * ratio
            updateJob(jobID: jobID) { job in
                job.progress = min(max(progress, 0), 1)
                job.stage = stage
                job.state = .running
                job.updatedAt = Date()
            }
        }
    }

    private func updateJob(jobID: UUID, update: (inout LocalAnalysisJob) -> Void) {
        guard let index = jobs.firstIndex(where: { $0.id == jobID }) else { return }
        withAnimation(.easeInOut(duration: 0.20)) {
            update(&jobs[index])
        }
    }

    private func finishJobAsFailed(jobID: UUID, category: JobFailureCategory, message: String) {
        updateJob(jobID: jobID) { job in
            job.state = .failed
            job.stage = .failed
            job.progress = 1.0
            job.errorMessage = message
            job.failureCategory = category
            job.updatedAt = Date()
        }
        runningTasks[jobID] = nil
    }

    private func persistVideoToLibrary(from sourceURL: URL) throws -> URL {
        try fileManager.createDirectory(
            at: videoLibraryDirectory,
            withIntermediateDirectories: true
        )

        if sourceURL.path.hasPrefix(videoLibraryDirectory.path) {
            return sourceURL
        }

        let extensionName = sourceURL.pathExtension.isEmpty ? "mov" : sourceURL.pathExtension
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        let fileName = "training_\(formatter.string(from: Date()))_\(UUID().uuidString.prefix(8)).\(extensionName)"
        let destinationURL = videoLibraryDirectory.appendingPathComponent(fileName)

        if fileManager.fileExists(atPath: destinationURL.path) {
            try fileManager.removeItem(at: destinationURL)
        }
        try fileManager.copyItem(at: sourceURL, to: destinationURL)
        return destinationURL
    }

    private func savePersistedLocalSessions() {
        let localSessions = sessions.filter { $0.localVideoPath != nil }
        do {
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            let data = try encoder.encode(localSessions)
            try data.write(to: sessionsStoreURL, options: .atomic)
        } catch {
            print("Failed to save local sessions: \(error.localizedDescription)")
        }
    }

    private static func loadPersistedLocalSessions() -> [AnalysisSession] {
        let storeURL = documentsDirectory.appendingPathComponent("analysis_sessions_local.json")
        guard let data = try? Data(contentsOf: storeURL) else { return [] }
        do {
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            return try decoder.decode([AnalysisSession].self, from: data)
        } catch {
            print("Failed to load local sessions: \(error.localizedDescription)")
            return []
        }
    }

    private static func merge(base: [AnalysisSession], with local: [AnalysisSession]) -> [AnalysisSession] {
        var merged = base
        let baseIDs = Set(base.map(\.id))
        for session in local where !baseIDs.contains(session.id) {
            merged.append(session)
        }
        return merged
    }

    private static var documentsDirectory: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        ?? FileManager.default.temporaryDirectory
    }

    private func buildSession(
        from job: LocalAnalysisJob,
        sourceURL: URL,
        inferenceSummary: OnDeviceInferenceSummary,
        autoCalibration: AutoCourtCalibrationResult?
    ) -> AnalysisSession {
        let visibleRate = inferenceSummary.ballVisibleRate
        let trackingQualityScore = inferenceSummary.trackingQualityScore
        let notePrefix: String

        if let visibleRate, visibleRate < 0.55 {
            notePrefix = "Video analyzed. Stabilize the camera and improve lighting to help track the ball during fast rallies."
        } else if let trackingQualityScore, trackingQualityScore < 0.85 {
            notePrefix = "Video analyzed. Recording and tracking quality are stable. Reduce camera shake for more accurate bounce mapping."
        } else if trackingQualityScore != nil {
            notePrefix = "Video analyzed. Detection quality is high enough to start targeted training."
        } else {
            notePrefix = "Video analyzed. The general-purpose model did not measure ball tracking quality."
        }

        let firstVisiblePoint = inferenceSummary.trackedPoints?.first
        let firstBouncePoint = inferenceSummary.bouncePoints?.first
        let firstAction = inferenceSummary.detectedActions?.first
        let coordinateSnippet: String
        if let firstVisiblePoint {
            coordinateSnippet = "First ball position (\(firstVisiblePoint.x), \(firstVisiblePoint.y))."
        } else {
            coordinateSnippet = "No stable ball position found."
        }
        let bounceSnippet: String
        if let firstBouncePoint {
            bounceSnippet = "First bounce (\(firstBouncePoint.x), \(firstBouncePoint.y))."
        } else {
            bounceSnippet = "No clear bounces detected."
        }
        let actionSnippet: String
        if let firstAction {
            actionSnippet = "First shot: \(firstAction.type.displayName) (confidence \(firstAction.confidence.formatted(.number.precision(.fractionLength(2)))))."
        } else {
            actionSnippet = "No clear shots detected."
        }
        let calibrationSnippet: String
        if let autoCalibration {
            calibrationSnippet = "Court calibrated automatically (quality \(Int((autoCalibration.calibration.qualityScore * 100).rounded()))%, valid detections in \(autoCalibration.validDetections) of \(autoCalibration.sampleCount) frames)."
        } else {
            calibrationSnippet = "Automatic court calibration did not finish. Bounce mapping uses estimated positions."
        }

        let note = "\(notePrefix) \(inferenceSummary.analysisNote) \(coordinateSnippet) \(bounceSnippet) \(actionSnippet) \(calibrationSnippet) Model \(inferenceSummary.modelName) sampled \(inferenceSummary.sampledFrameCount) frames and completed \(inferenceSummary.successfulPredictionCount) successful inference windows."

        return AnalysisSession(
            id: UUID(),
            videoTitle: job.fileName,
            sourceID: job.id.uuidString.lowercased(),
            actorKey: resolvedRemoteAnalysisConfig()?.actorKey,
            eventDate: Date(),
            trackedFrames: inferenceSummary.trackedFrames,
            totalFrames: inferenceSummary.totalFrames,
            ballVisibleRate: inferenceSummary.ballVisibleRate,
            trackingQualityScore: inferenceSummary.trackingQualityScore,
            estimatedBounceCount: inferenceSummary.estimatedBounceCount,
            processingStatus: .completed,
            inputSource: job.inputSource,
            localVideoPath: sourceURL.path,
            trajectoryPoints: inferenceSummary.trackedPoints,
            bouncePoints: inferenceSummary.bouncePoints,
            detectedActions: inferenceSummary.detectedActions,
            note: note,
            sessionOrigin: .localSummary,
            courtCalibration: autoCalibration?.calibration,
            qualityBreakdown: inferenceSummary.qualityBreakdown,
            trackingMetricsVersion: AnalysisSession.currentTrackingMetricsVersion,
            decodedFrameCount: inferenceSummary.decodedFrameCount
        )
    }

    private func loadOnDeviceModel() {
        do {
            let loaded = try modelLoader.loadFirstAvailableModel()
            loadedModel = loaded
            modelDiagnostics = LoadedModelDiagnostics.from(modelName: loaded.name, model: loaded.model)
            modelStatus = .ready(modelName: loaded.name)
        } catch let error as OnDeviceModelLoaderError {
            modelDiagnostics = nil
            switch error {
            case .noModelFound(let expectedNames):
                modelStatus = .missing(expectedNames: expectedNames)
            case .unexpectedModelsFound:
                modelStatus = .failed(message: error.localizedDescription)
            case .loadFailed(let modelName, let reason):
                modelStatus = .failed(message: "Could not load \(modelName). \(reason)")
            }
        } catch {
            modelDiagnostics = nil
            modelStatus = .failed(message: error.localizedDescription)
        }
    }

    private func resolvedBackendConfig() -> BackendUploadConfig? {
        BackendUploadConfig.build(
            endpointRaw: backendUploadEndpoint,
            userIDRaw: backendUploadUserID
        )
    }

    private func resolvedRemoteAnalysisConfig() -> RemoteAnalysisConfig? {
        RemoteAnalysisConfig.build(
            endpointRaw: backendUploadEndpoint,
            installID: telemetry.stableInstallID,
            localUserIDRaw: localAnalyticsUserID
        )
    }

    private func refreshRemoteSessionsIfPossible() async {
        guard let config = resolvedRemoteAnalysisConfig() else { return }
        do {
            async let remoteJobsTask = remoteAnalysisService.fetchJobs(config: config)
            async let remoteSessionsTask = remoteAnalysisService.fetchSessions(config: config)
            let (remoteJobs, remoteSessions) = try await (remoteJobsTask, remoteSessionsTask)

            mergeRemoteJobs(remoteJobs)
            mergeRemoteSessions(remoteSessions)

            let detailRefs = Array(
                Set(
                    remoteJobs
                        .filter { $0.state == .completed || $0.state == .partialFailed }
                        .compactMap { $0.remoteExternalSessionID ?? $0.localSessionID }
                )
            )

            for detailRef in detailRefs.prefix(12) {
                do {
                    let detail = try await remoteAnalysisService.fetchSessionDetail(
                        config: config,
                        sessionRef: detailRef
                    )
                    mergeRemoteStructuredSession(detail)
                } catch {
                    continue
                }
            }
        } catch {
            backendConfigMessage = backendConfigMessage ?? "Could not fetch remote sessions. \(error.localizedDescription)"
        }
    }

    private func uploadPendingCompletedJobs() {
        guard resolvedRemoteAnalysisConfig() != nil else { return }

        for job in jobs where job.state == .completed {
            guard let sessionID = job.resultSessionID, let resultSession = session(id: sessionID) else { continue }
            if case .uploading? = cloudSyncStates[job.id] {
                continue
            }
            if case .processing? = cloudSyncStates[job.id] {
                continue
            }
            if case .uploaded? = cloudSyncStates[job.id] { continue }
            scheduleCloudUpload(jobID: job.id, session: resultSession, force: false)
        }
    }

    private func scheduleCloudUpload(jobID: UUID, session: AnalysisSession, force: Bool) {
        if !force {
            if case .uploading? = cloudSyncStates[jobID] {
                return
            }
            if case .processing? = cloudSyncStates[jobID] {
                return
            }
            if case .uploaded? = cloudSyncStates[jobID] {
                return
            }
        }

        guard let config = resolvedRemoteAnalysisConfig() else {
            cloudSyncStates[jobID] = .pendingConfiguration
            return
        }

        cloudSyncStates[jobID] = .queued
        syncTasks[jobID]?.cancel()
        let task = Task { [weak self] in
            guard let self else { return }
            await self.uploadSessionToBackend(jobID: jobID, session: session, config: config)
        }
        syncTasks[jobID] = task
    }

    private func uploadSessionToBackend(
        jobID: UUID,
        session: AnalysisSession,
        config: RemoteAnalysisConfig
    ) async {
        cloudSyncStates[jobID] = .uploading
        guard let videoURL = session.localVideoURL else {
            cloudSyncStates[jobID] = .failed(message: "No local video available for remote analysis.")
            syncTasks[jobID] = nil
            return
        }

        do {
            let remoteJob = try await remoteAnalysisService.uploadVideo(
                config: config,
                localSessionID: session.sourceID,
                videoURL: videoURL,
                localSummary: session,
                manualCalibration: session.courtCalibration
            )
            if Task.isCancelled { return }

            cloudSyncStates[jobID] = .processing(stage: remoteJob.stage)
            let structuredSession = try await pollRemoteJobUntilCompleted(
                localJobID: jobID,
                remoteJobID: remoteJob.id,
                config: config
            )
            if Task.isCancelled { return }

            mergeRemoteStructuredSession(structuredSession)
            cloudSyncStates[jobID] = .uploaded(
                remoteSessionID: structuredSession.sourceID,
                uploadedAt: Date()
            )
        } catch {
            if Task.isCancelled { return }
            cloudSyncStates[jobID] = .failed(message: error.localizedDescription)
        }
        syncTasks[jobID] = nil
    }

    private func pollRemoteJobUntilCompleted(
        localJobID: UUID,
        remoteJobID: String,
        config: RemoteAnalysisConfig
    ) async throws -> AnalysisSession {
        for _ in 0..<45 {
            try Task.checkCancellation()
            try await Task.sleep(nanoseconds: 2_000_000_000)

            let remoteJob = try await remoteAnalysisService.fetchJob(config: config, jobID: remoteJobID)
            switch remoteJob.state {
            case .queued:
                cloudSyncStates[localJobID] = .queued
            case .uploading:
                cloudSyncStates[localJobID] = .uploading
            case .analyzing:
                cloudSyncStates[localJobID] = .processing(stage: remoteJob.stage)
            case .partialFailed, .completed:
                cloudSyncStates[localJobID] = .processing(stage: remoteJob.stage)
                let detailRef = remoteJob.remoteExternalSessionID ?? remoteJob.localSessionID
                return try await remoteAnalysisService.fetchSessionDetail(
                    config: config,
                    sessionRef: detailRef
                )
            case .failed:
                throw RemoteAnalysisServiceError.server(
                    statusCode: 500,
                    message: remoteJob.errorMessage ?? "Remote analysis failed."
                )
            }
        }

        throw RemoteAnalysisServiceError.server(statusCode: 504, message: "Remote analysis timed out. Try again later.")
    }

    private func mergeRemoteJobs(_ remoteJobs: [RemoteAnalysisJob]) {
        for remoteJob in remoteJobs {
            guard let localJobID = UUID(uuidString: remoteJob.localSessionID), job(id: localJobID) != nil else {
                continue
            }

            switch remoteJob.state {
            case .queued:
                cloudSyncStates[localJobID] = .queued
            case .uploading:
                cloudSyncStates[localJobID] = .uploading
            case .analyzing:
                cloudSyncStates[localJobID] = .processing(stage: remoteJob.stage)
            case .partialFailed, .completed:
                if let remoteSessionID = remoteJob.remoteExternalSessionID ?? remoteJob.remoteSessionID {
                    cloudSyncStates[localJobID] = .uploaded(
                        remoteSessionID: remoteSessionID,
                        uploadedAt: remoteJob.updatedAtUTC
                    )
                } else {
                    cloudSyncStates[localJobID] = .processing(stage: remoteJob.stage)
                }
            case .failed:
                cloudSyncStates[localJobID] = .failed(
                    message: remoteJob.errorMessage ?? "Remote analysis failed."
                )
            }
        }
    }

    private func mergeRemoteSessions(_ remoteSessions: [AnalysisSession]) {
        guard !remoteSessions.isEmpty else { return }
        for remoteSession in remoteSessions {
            if sessions.contains(where: { $0.sourceID == remoteSession.sourceID }) {
                continue
            }
            sessions.append(remoteSession)
        }
        sessions.sort { $0.eventDate > $1.eventDate }
        savePersistedLocalSessions()
    }

    private func mergeRemoteStructuredSession(_ remote: AnalysisSession) {
        if let index = sessions.firstIndex(where: { $0.sourceID == remote.sourceID }) {
            sessions[index] = sessions[index].mergingRemoteAnalysis(remote)
        } else {
            sessions.insert(remote, at: 0)
        }
        sessions.sort { $0.eventDate > $1.eventDate }
        savePersistedLocalSessions()
    }
}

enum MockData {
    static let sessions: [AnalysisSession] = [
        AnalysisSession(
            id: UUID(),
            videoTitle: "Australian Open Clip A",
            sourceID: "U6WhLVQQpPc_60s",
            eventDate: date(year: 2026, month: 3, day: 11),
            trackedFrames: 858,
            totalFrames: 1500,
            ballVisibleRate: 0.572,
            trackingQualityScore: 0.88,
            estimatedBounceCount: 24,
            processingStatus: .completed,
            inputSource: nil,
            localVideoPath: nil,
            trajectoryPoints: nil,
            bouncePoints: nil,
            detectedActions: nil,
            note: "The ball was generally trackable, especially near the baseline. Tracking briefly dropped during fast rallies at midcourt.",
            sessionOrigin: .demo,
            demoModeVisibility: .visible
        ),
        AnalysisSession(
            id: UUID(),
            videoTitle: "Australian Open Clip B",
            sourceID: "P-NHvA-LooM_60s",
            eventDate: date(year: 2026, month: 3, day: 10),
            trackedFrames: 721,
            totalFrames: 1501,
            ballVisibleRate: 0.4803,
            trackingQualityScore: 0.82,
            estimatedBounceCount: 19,
            processingStatus: .completed,
            inputSource: nil,
            localVideoPath: nil,
            trajectoryPoints: nil,
            bouncePoints: nil,
            detectedActions: nil,
            note: "Frequent zoom changes reduced ball visibility during serves and returns.",
            sessionOrigin: .demo,
            demoModeVisibility: .visible
        ),
        AnalysisSession(
            id: UUID(),
            videoTitle: "Australian Open Clip C",
            sourceID: "FfyI1wYYiIA_60s",
            eventDate: date(year: 2026, month: 3, day: 9),
            trackedFrames: 625,
            totalFrames: 1500,
            ballVisibleRate: 0.4167,
            trackingQualityScore: 0.79,
            estimatedBounceCount: 17,
            processingStatus: .completed,
            inputSource: nil,
            localVideoPath: nil,
            trajectoryPoints: nil,
            bouncePoints: nil,
            detectedActions: nil,
            note: "Tracking dropped frequently during fast rallies. Improve lighting and adjust the shutter speed.",
            sessionOrigin: .demo,
            demoModeVisibility: .visible
        )
    ]

    static let drills: [DrillRecommendation] = [
        DrillRecommendation(
            id: UUID(),
            title: "Eight-Target Baseline Rally",
            durationMinutes: 18,
            focusArea: "Bounce placement and shot consistency",
            reason: "Use a consistent contact point during fast midcourt rallies where ball tracking dropped."
        ),
        DrillRecommendation(
            id: UUID(),
            title: "Serve and First Shot",
            durationMinutes: 15,
            focusArea: "Serve, recover, and play the first shot",
            reason: "Tracking was less stable during serves. Practice timing and footwork after the serve."
        ),
        DrillRecommendation(
            id: UUID(),
            title: "Lateral Movement Endurance",
            durationMinutes: 20,
            focusArea: "Lateral movement and conditioning",
            reason: "Detection quality varied during sustained rallies, often as players changed speed or shifted their weight."
        )
    ]

    private static func date(year: Int, month: Int, day: Int) -> Date {
        var components = DateComponents()
        components.year = year
        components.month = month
        components.day = day
        components.calendar = Calendar(identifier: .gregorian)
        return components.date ?? Date()
    }
}
