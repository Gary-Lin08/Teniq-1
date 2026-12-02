// PersonDetector.swift
// Tennis AI
//
// Detects people using Apple's Vision VNDetectHumanRectanglesRequest
// Uses Neural Engine acceleration on iOS 14+ without an external model
//

import AVFoundation
import CoreGraphics
import Foundation
import Vision

// MARK: - Per-frame detection results

struct PersonDetection {
    let frameIndex: Int
    let tracks: [TrackedPerson]   // Persistent tracks from ByteTrack
}

// MARK: - PersonDetector

actor PersonDetector {

    private let tracker: ByteTracker
    private let detectionInterval = 3      // Run Vision every 3 frames to reduce compute.
    private var lastDetections: [(box: CGRect, score: Float)] = []

    init() {
        tracker = ByteTracker()
    }

    /// Analyzes a video segment and returns the tracks for each frame.
    /// - Parameters:
    ///   - videoURL: Video file.
    ///   - maxSeconds: Maximum number of seconds to analyze.
    ///   - onProgress: Progress callback in [0, 1].
    func detectPersons(
        in videoURL: URL,
        maxSeconds: Double = 60,
        onProgress: @Sendable (Double) -> Void = { _ in }
    ) async throws -> [PersonDetection] {

        let asset = AVURLAsset(url: videoURL)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = tracks.first else { return [] }

        let naturalSize = try await videoTrack.load(.naturalSize)
        let duration = try await asset.load(.duration)
        let fps = try await videoTrack.load(.nominalFrameRate)

        let segmentSec = min(CMTimeGetSeconds(duration), maxSeconds)
        let totalFrames = Int(segmentSec * Double(fps))

        let reader = try AVAssetReader(asset: asset)
        let range = CMTimeRange(start: .zero, duration: CMTime(seconds: segmentSec, preferredTimescale: 600))
        reader.timeRange = range

        let output = AVAssetReaderTrackOutput(
            track: videoTrack,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)]
        )
        reader.add(output)
        guard reader.startReading() else { return [] }

        var results: [PersonDetection] = []
        var frameIndex = 0

        while let sampleBuffer = output.copyNextSampleBuffer() {
            guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
                frameIndex += 1; continue
            }

            if Task.isCancelled { break }

            // Run full detection every detectionInterval frames.
            if frameIndex % detectionInterval == 0 {
                lastDetections = await runVisionDetection(pixelBuffer: pixelBuffer)
            }

            // Update ByteTrack every frame, using Kalman predictions between detections.
            let activeTracks = tracker.update(detections: lastDetections)
            results.append(PersonDetection(frameIndex: frameIndex, tracks: activeTracks))

            frameIndex += 1
            if frameIndex % 30 == 0 {
                onProgress(Double(frameIndex) / Double(Swift.max(totalFrames, 1)))
            }
        }

        reader.cancelReading()
        tracker.reset()
        return results
    }

    // MARK: - Vision detection on a background thread

    private func runVisionDetection(pixelBuffer: CVPixelBuffer) async -> [(box: CGRect, score: Float)] {
        await withCheckedContinuation { continuation in
            let request = VNDetectHumanRectanglesRequest { req, _ in
                guard let obs = req.results as? [VNHumanObservation] else {
                    continuation.resume(returning: []); return
                }
                let dets = obs.map { o in
                    (box: o.boundingBox, score: Float(o.confidence))
                }
                continuation.resume(returning: dets)
            }
            request.upperBodyOnly = false

            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
            try? handler.perform([request])
        }
    }
}

// MARK: - Lookup by frameIndex

extension [PersonDetection] {
    func tracks(at frameIndex: Int) -> [TrackedPerson] {
        // Look back up to 10 frames for the most recent detections.
        let start = Swift.max(0, frameIndex - 10)
        for fi in stride(from: frameIndex, through: start, by: -1) {
            if let d = first(where: { $0.frameIndex == fi }) { return d.tracks }
        }
        return []
    }
}
