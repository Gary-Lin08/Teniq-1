import AVFoundation
import CoreGraphics
import CoreML
import XCTest
@testable import Tennis_AI

@MainActor
final class OnDeviceVideoAnalyzerTests: XCTestCase {

    // MARK: - BounceThresholds

    func testBounceThresholdsAllProfilesHavePositivePeakFloor() {
        for profile in OnDeviceInferenceProfile.allCases {
            let analyzer = OnDeviceVideoAnalyzer(profile: profile)
            let t = analyzer.bounceThresholdsForTesting
            XCTAssertGreaterThan(t.peakFloor, 0, "peakFloor must be > 0 for profile \(profile.rawValue)")
            XCTAssertGreaterThan(t.peakDivisor, 0, "peakDivisor must be > 0 for profile \(profile.rawValue)")
            XCTAssertGreaterThan(t.velocityFloor, 0, "velocityFloor must be > 0 for profile \(profile.rawValue)")
            XCTAssertGreaterThan(t.velocityDivisor, 0, "velocityDivisor must be > 0 for profile \(profile.rawValue)")
            XCTAssertGreaterThan(t.reboundRatio, 0, "reboundRatio must be > 0 for profile \(profile.rawValue)")
            XCTAssertGreaterThan(t.maxWindowFrames, 0, "maxWindowFrames must be > 0 for profile \(profile.rawValue)")
            XCTAssertGreaterThan(t.dedupeFrameGap, 0, "dedupeFrameGap must be > 0 for profile \(profile.rawValue)")
            XCTAssertGreaterThan(t.confidenceBoostCap, 0, "confidenceBoostCap must be > 0 for profile \(profile.rawValue)")
        }
    }

    func testBounceThresholdsHighPrecisionIsStricterThanHighRecall() {
        let recall = OnDeviceVideoAnalyzer(profile: .highRecall).bounceThresholdsForTesting
        let precision = OnDeviceVideoAnalyzer(profile: .highPrecision).bounceThresholdsForTesting
        XCTAssertGreaterThan(precision.peakFloor, recall.peakFloor)
        XCTAssertGreaterThan(precision.velocityFloor, recall.velocityFloor)
        XCTAssertGreaterThan(precision.reboundRatio, recall.reboundRatio)
        XCTAssertGreaterThan(precision.dedupeFrameGap, recall.dedupeFrameGap)
    }

    // MARK: - ActionThresholds

    func testActionThresholdsAllProfilesHavePositiveValues() {
        for profile in OnDeviceInferenceProfile.allCases {
            let analyzer = OnDeviceVideoAnalyzer(profile: profile)
            let t = analyzer.actionThresholdsForTesting
            XCTAssertGreaterThan(t.motionFloor, 0, "motionFloor must be > 0 for \(profile.rawValue)")
            XCTAssertGreaterThan(t.motionScale, 0, "motionScale must be > 0 for \(profile.rawValue)")
            XCTAssertGreaterThan(t.speedGateRatio, 0, "speedGateRatio must be > 0 for \(profile.rawValue)")
            XCTAssertGreaterThan(t.dedupeFrameGap, 0, "dedupeFrameGap must be > 0 for \(profile.rawValue)")
        }
    }

    // MARK: - smoothTrajectory

    func testSmoothTrajectoryEmptyInputReturnsEmpty() {
        let analyzer = OnDeviceVideoAnalyzer()
        let result = analyzer.smoothTrajectoryForTesting(points: [], windowRadius: 2)
        XCTAssertTrue(result.isEmpty)
    }

    func testSmoothTrajectorySinglePointPassesThrough() {
        let analyzer = OnDeviceVideoAnalyzer()
        let point = InferencePoint(frameIndex: 0, x: 100, y: 200, confidence: 0.8, isVisible: true)
        let result = analyzer.smoothTrajectoryForTesting(points: [point], windowRadius: 2)
        XCTAssertEqual(result.count, 1)
        XCTAssertEqual(result[0].x, 100)
        XCTAssertEqual(result[0].y, 200)
    }

    func testSmoothTrajectoryPreservesCount() {
        let analyzer = OnDeviceVideoAnalyzer()
        let points = (0..<10).map {
            InferencePoint(frameIndex: $0, x: $0 * 10, y: $0 * 5, confidence: 0.75, isVisible: true)
        }
        let result = analyzer.smoothTrajectoryForTesting(points: points, windowRadius: 2)
        XCTAssertEqual(result.count, points.count)
    }

    func testSmoothTrajectoryConfidenceStaysInRange() {
        let analyzer = OnDeviceVideoAnalyzer()
        let points = (0..<8).map {
            InferencePoint(frameIndex: $0, x: $0 * 20, y: 100, confidence: 0.6, isVisible: true)
        }
        let result = analyzer.smoothTrajectoryForTesting(points: points, windowRadius: 2)
        for p in result {
            XCTAssertGreaterThanOrEqual(p.confidence, 0.0)
            XCTAssertLessThanOrEqual(p.confidence, 1.0)
        }
    }

    // MARK: - detectBouncePoints

    func testDetectBouncePointsEmptyInputReturnsEmpty() {
        let analyzer = OnDeviceVideoAnalyzer()
        let result = analyzer.detectBouncePointsForTesting(from: [], sourceHeight: 1080)
        XCTAssertTrue(result.isEmpty)
    }

    func testDetectBouncePointsTooFewPointsReturnsEmpty() {
        let analyzer = OnDeviceVideoAnalyzer()
        let points = (0..<4).map {
            InferencePoint(frameIndex: $0, x: 100, y: $0 * 10, confidence: 0.8, isVisible: true)
        }
        let result = analyzer.detectBouncePointsForTesting(from: points, sourceHeight: 1080)
        XCTAssertTrue(result.isEmpty)
    }

    func testDetectBouncePointsDetectsLocalYPeak() {
        // Simulate a ball that drops, bounces, then rises.
        // y increases downward → bounce is local y-maximum.
        let analyzer = OnDeviceVideoAnalyzer(profile: .highRecall)
        let ys = [100, 200, 350, 500, 600, 500, 350, 200, 100]
        let points = ys.enumerated().map { i, y in
            InferencePoint(frameIndex: i, x: 400, y: y, confidence: 0.9, isVisible: true)
        }
        let result = analyzer.detectBouncePointsForTesting(from: points, sourceHeight: 1080)
        XCTAssertGreaterThan(result.count, 0, "Expected at least one bounce detected")
        // The peak should be near the centre frame (index 4, y=600)
        let peakBounce = result.max(by: { $0.y < $1.y })
        XCTAssertNotNil(peakBounce)
        XCTAssertGreaterThanOrEqual(peakBounce!.y, 500)
    }

    func testDetectBouncePointsNoFalsePositiveForLinearDrop() {
        // Ball only falls — no velocity flip, should produce 0 bounces.
        let analyzer = OnDeviceVideoAnalyzer(profile: .balanced)
        let ys = [50, 100, 200, 350, 500, 700, 900]
        let points = ys.enumerated().map { i, y in
            InferencePoint(frameIndex: i, x: 400, y: y, confidence: 0.8, isVisible: true)
        }
        let result = analyzer.detectBouncePointsForTesting(from: points, sourceHeight: 1080)
        XCTAssertEqual(result.count, 0, "Monotonically falling ball should have 0 bounces")
    }

    func testTrackNetFailsWhenNoOutputDecodes() async throws {
        let invalid = try MLDictionaryFeatureProvider(dictionary: ["output": MLFeatureValue(int64: 0)])
        let nonFinite = try heatmaps(rows: [1, 1, 1, 1, 1], confidence: .nan)
        do {
            _ = try await analyzeTrackNet(predictions: [.success(invalid), .success(nonFinite)])
            XCTFail("Expected failure when no output could be decoded")
        } catch OnDeviceVideoAnalyzerError.inferenceFailed {
            // No inference summary was produced.
        }
    }

    func testTrackNetFailsWhenEveryPredictionThrows() async throws {
        do {
            _ = try await analyzeTrackNet(predictions: [.failure(URLError(.cannotDecodeContentData))])
            XCTFail("Expected failure when all predictions failed")
        } catch OnDeviceVideoAnalyzerError.inferenceFailed {
            // No inference summary was produced.
        }
    }

    func testTrackNetBelowThresholdTrajectoryReportsMeasuredZero() async throws {
        let summary = try await analyzeTrackNet(predictions: bouncePredictions(confidence: 0.2))

        XCTAssertEqual(summary.decodedFrameCount, 10)
        XCTAssertEqual(summary.trackedFrames, 0)
        XCTAssertEqual(summary.ballVisibleRate, 0)
        XCTAssertEqual(summary.trackedPoints?.count, 0)
        XCTAssertEqual(summary.bouncePoints?.count, 0)
        XCTAssertEqual(summary.estimatedBounceCount, 0)
        XCTAssertEqual(summary.detectedActions?.count, 0)
    }

    func testTrackNetReportsMeasuredDetectionsUsingDecodedFrames() async throws {
        var predictions = try bouncePredictions(confidence: 0.9)
        predictions.append(.failure(URLError(.cannotDecodeContentData)))
        let summary = try await analyzeTrackNet(predictions: predictions)

        XCTAssertEqual(summary.sampledFrameCount, 15)
        XCTAssertEqual(summary.decodedFrameCount, 10)
        XCTAssertEqual(summary.successfulPredictionCount, 2)
        XCTAssertEqual(summary.trackedFrames, 10)
        XCTAssertEqual(summary.ballVisibleRate, 1)
        XCTAssertEqual(summary.trackedPoints?.count, 10)
        XCTAssertEqual(summary.estimatedBounceCount, 1)
        XCTAssertEqual(summary.bouncePoints?.count, 1)
    }

    func testGenericOutputReportsTrackingMetricsAsUnavailable() {
        let summary = OnDeviceVideoAnalyzer().genericInferenceSummaryForTesting()

        XCTAssertNil(summary.trackedFrames)
        XCTAssertNil(summary.decodedFrameCount)
        XCTAssertNil(summary.ballVisibleRate)
        XCTAssertNil(summary.trackingQualityScore)
        XCTAssertNil(summary.qualityBreakdown)
        XCTAssertNil(summary.estimatedBounceCount)
        XCTAssertNil(summary.trackedPoints)
        XCTAssertNil(summary.bouncePoints)
        XCTAssertNil(summary.detectedActions)
    }

    func testSmoothTrajectoryTwoPointsReturnsTwoUnchanged() {
        // Two points: count < 3, should pass through as-is.
        let analyzer = OnDeviceVideoAnalyzer()
        let points = [
            InferencePoint(frameIndex: 0, x: 10, y: 20, confidence: 0.7, isVisible: true),
            InferencePoint(frameIndex: 1, x: 30, y: 40, confidence: 0.7, isVisible: true),
        ]
        let result = analyzer.smoothTrajectoryForTesting(points: points, windowRadius: 2)
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result[0].x, 10)
        XCTAssertEqual(result[1].x, 30)
    }

    // MARK: - BounceThresholds ordering

    func testBounceThresholdsMaxWindowFramesDecreaseFromRecallToPrecision() {
        let recall    = OnDeviceVideoAnalyzer(profile: .highRecall).bounceThresholdsForTesting
        let precision = OnDeviceVideoAnalyzer(profile: .highPrecision).bounceThresholdsForTesting
        XCTAssertGreaterThan(recall.maxWindowFrames, precision.maxWindowFrames,
                             "highRecall should allow wider temporal windows than highPrecision")
    }

    // MARK: - ActionThresholds ordering

    func testActionThresholdsHighPrecisionHasHigherMotionFloor() {
        let recall    = OnDeviceVideoAnalyzer(profile: .highRecall).actionThresholdsForTesting
        let precision = OnDeviceVideoAnalyzer(profile: .highPrecision).actionThresholdsForTesting
        XCTAssertGreaterThan(precision.motionFloor, recall.motionFloor,
                             "highPrecision should require more motion to trigger an action")
    }

    private func analyzeTrackNet(
        predictions: [Result<MLDictionaryFeatureProvider, Error>]
    ) async throws -> OnDeviceInferenceSummary {
        let asset = AVMutableComposition()
        let track = try XCTUnwrap(asset.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid))
        let context = try XCTUnwrap(CGContext(
            data: nil, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ))
        let frame = try XCTUnwrap(context.makeImage())
        let windows = Array(repeating: Array(repeating: frame, count: 5), count: predictions.count)
        var outputs = predictions.makeIterator()
        return try await OnDeviceVideoAnalyzer().analyzeTrackNet(
            asset: asset, videoTrack: track, windowedFrames: windows, modelName: "Test heatmaps"
        ) { _ in
            try XCTUnwrap(outputs.next()).get()
        }
    }

    private func bouncePredictions(confidence: Double) throws -> [Result<MLDictionaryFeatureProvider, Error>] {
        let incoming = try heatmaps(rows: [1, 1, 4, 10, 20], confidence: confidence)
        let outgoing = try heatmaps(rows: [28, 20, 10, 4, 1], confidence: confidence)
        return [.success(incoming), .success(outgoing)]
    }

    private func heatmaps(rows: [Int], confidence: Double) throws -> MLDictionaryFeatureProvider {
        let size = 32
        let array = try MLMultiArray(shape: [rows.count, size, size].map(NSNumber.init(value:)), dataType: .float32)
        let background = NSNumber(value: confidence.isFinite ? 0 : confidence)
        for index in 0..<array.count {
            array[index] = background
        }
        for (frame, row) in rows.enumerated() {
            array[(frame * size + row) * size + size / 2] = NSNumber(value: confidence)
        }
        return try MLDictionaryFeatureProvider(dictionary: ["output": MLFeatureValue(multiArray: array)])
    }
}
