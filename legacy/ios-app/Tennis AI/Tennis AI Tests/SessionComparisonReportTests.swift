import XCTest
@testable import Tennis_AI

@MainActor
final class SessionComparisonReportTests: XCTestCase {
    func testBuildComputesMetricRowsAndWinner() throws {
        let left = makeSession(
            title: "left",
            visibleRate: 1,
            trackingQualityScore: 0.83,
            trackedFrames: 60,
            totalFrames: 3_000,
            bounceCount: 18,
            actions: [
                action(frame: 10, type: .forehand),
                action(frame: 20, type: .serve)
            ]
        )
        let right = makeSession(
            title: "right",
            visibleRate: 0.5,
            trackingQualityScore: 0.79,
            trackedFrames: 30,
            totalFrames: 3_000,
            bounceCount: 14,
            actions: [
                action(frame: 11, type: .forehand)
            ]
        )

        let report = SessionComparisonReport.build(left: left, right: right)
        let trackMetric = try XCTUnwrap(report.metrics.first(where: { $0.id == "track_ratio" }))
        XCTAssertEqual(trackMetric.betterSide, .left)
        XCTAssertEqual(trackMetric.leftValueText, 1.0.formatted(.percent.precision(.fractionLength(1))))
        XCTAssertEqual(trackMetric.rightValueText, 0.5.formatted(.percent.precision(.fractionLength(1))))

        let coverage = try XCTUnwrap(report.metrics.first(where: { $0.id == "video_decoding_coverage" }))
        XCTAssertEqual(coverage.leftValueText, 0.02.formatted(.percent.precision(.fractionLength(1))))
        XCTAssertEqual(coverage.rightValueText, coverage.leftValueText)
        XCTAssertEqual(coverage.betterSide, .neutral)
    }

    func testLegacyEstimatesAreExcludedFromDetectionComparisons() throws {
        let legacy = makeSession(
            title: "legacy", visibleRate: 0.5, trackingQualityScore: 0.8,
            trackedFrames: 1_500, totalFrames: 3_000, bounceCount: 1, actions: nil,
            isLegacy: true
        )
        let measured = makeSession(
            title: "measured", visibleRate: 0, trackingQualityScore: 0,
            trackedFrames: 0, totalFrames: 3_000, bounceCount: 0, actions: []
        )
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        let restoredLegacy = try decoder.decode(AnalysisSession.self, from: encoder.encode(legacy))
        let restoredMeasured = try decoder.decode(AnalysisSession.self, from: encoder.encode(measured))

        XCTAssertEqual(restoredLegacy.trackedFrames, 1_500)
        XCTAssertNil(restoredLegacy.measuredTrackedFrames)
        XCTAssertEqual(restoredMeasured.measuredTrackedFrames, 0)
        XCTAssertEqual(restoredMeasured.decodedFrameCount, 60)
        let report = SessionComparisonReport.build(left: restoredLegacy, right: restoredMeasured)
        let trackMetric = try XCTUnwrap(report.metrics.first(where: { $0.id == "track_ratio" }))
        let bounceMetric = try XCTUnwrap(report.metrics.first(where: { $0.id == "bounce_count" }))
        XCTAssertEqual(trackMetric.leftValueText, "—")
        XCTAssertEqual(trackMetric.rightValueText, 0.0.formatted(.percent.precision(.fractionLength(1))))
        XCTAssertEqual(bounceMetric.leftValueText, "—")
        XCTAssertEqual(bounceMetric.rightValueText, "0")
    }

    func testBuildPreservesUnavailableActionCounts() throws {
        let left = makeSession(
            title: "left",
            visibleRate: 0.66,
            trackingQualityScore: 0.82,
            trackedFrames: 40,
            totalFrames: 180,
            bounceCount: 9,
            actions: nil
        )
        let right = makeSession(
            title: "right",
            visibleRate: 0.65,
            trackingQualityScore: 0.81,
            trackedFrames: 39,
            totalFrames: 180,
            bounceCount: 8,
            actions: [action(frame: 8, type: .backhand)]
        )

        let report = SessionComparisonReport.build(left: left, right: right)
        let forehandMetric = try XCTUnwrap(report.metrics.first(where: { $0.id == "forehand_count" }))
        let backhandMetric = try XCTUnwrap(report.metrics.first(where: { $0.id == "backhand_count" }))

        XCTAssertEqual(forehandMetric.leftValueText, "—")
        XCTAssertEqual(forehandMetric.rightValueText, "0")
        XCTAssertEqual(backhandMetric.leftValueText, "—")
        XCTAssertEqual(backhandMetric.rightValueText, "1")
    }

    func testBuildGeneratesRecommendationWhenQualityGapIsLarge() {
        let left = makeSession(
            title: "left",
            visibleRate: 0.80,
            trackingQualityScore: 0.90,
            trackedFrames: 48,
            totalFrames: 240,
            bounceCount: 16,
            actions: [action(frame: 5, type: .forehand), action(frame: 15, type: .forehand)]
        )
        let right = makeSession(
            title: "right",
            visibleRate: 0.60,
            trackingQualityScore: 0.72,
            trackedFrames: 36,
            totalFrames: 240,
            bounceCount: 10,
            actions: [action(frame: 7, type: .serve)]
        )

        let report = SessionComparisonReport.build(left: left, right: right)
        XCTAssertTrue(report.recommendations.contains(where: { $0.contains("ball visibility") }))
        XCTAssertTrue(report.recommendations.contains(where: { $0.contains("tracking quality") }))
    }

    private func makeSession(
        title: String,
        visibleRate: Double,
        trackingQualityScore: Double,
        trackedFrames: Int,
        totalFrames: Int,
        bounceCount: Int,
        actions: [DetectedAction]?,
        isLegacy: Bool = false
    ) -> AnalysisSession {
        AnalysisSession(
            id: UUID(),
            videoTitle: title,
            sourceID: "source-\(title)",
            eventDate: Date(),
            trackedFrames: trackedFrames,
            totalFrames: totalFrames,
            ballVisibleRate: visibleRate,
            trackingQualityScore: trackingQualityScore,
            estimatedBounceCount: bounceCount,
            processingStatus: .completed,
            inputSource: .upload,
            localVideoPath: nil,
            trajectoryPoints: nil,
            bouncePoints: nil,
            detectedActions: actions,
            note: "",
            trackingMetricsVersion: isLegacy ? nil : AnalysisSession.currentTrackingMetricsVersion,
            decodedFrameCount: isLegacy ? nil : 60
        )
    }

    private func action(frame: Int, type: ActionType) -> DetectedAction {
        DetectedAction(frameIndex: frame, x: 100, y: 100, confidence: 0.8, type: type)
    }
}
