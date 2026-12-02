// ByteTrack.swift
// Tennis AI
//
// Lightweight ByteTrack implementation with IoU matching and a simple Kalman filter
// Tracks player bounding boxes across frames
//

import CoreGraphics
import Foundation

// MARK: - Data structures

struct TrackedPerson: Identifiable {
    let trackID: Int
    var box: CGRect          // Normalized coordinates [0, 1]
    var score: Float
    var age: Int             // Consecutive frames detected
    var missedFrames: Int    // Consecutive frames missed
    var kalman: KalmanBox

    var id: Int { trackID }
    var center: CGPoint { CGPoint(x: box.midX, y: box.midY) }
}

// MARK: - Kalman filter (constant velocity, state = [cx, cy, w, h, vx, vy, vw, vh])

struct KalmanBox {
    // State vector [cx, cy, w, h, vx, vy, vw, vh]
    var x: [Double]
    // Diagonal covariance stored as a vector
    var P: [Double]

    static let Q: [Double] = [1e-2, 1e-2, 1e-4, 1e-4, 1e-1, 1e-1, 1e-3, 1e-3]
    static let R: [Double] = [1e-1, 1e-1, 1e-1, 1e-1]

    init(box: CGRect) {
        let cx = Double(box.midX)
        let cy = Double(box.midY)
        let w  = Double(box.width)
        let h  = Double(box.height)
        x = [cx, cy, w, h, 0, 0, 0, 0]
        P = [10, 10, 10, 10, 1e4, 1e4, 1e2, 1e2]
    }

    // Prediction step (dt = 1 frame)
    mutating func predict() {
        x[0] += x[4]; x[1] += x[5]; x[2] += x[6]; x[3] += x[7]
        for i in 0..<8 { P[i] += KalmanBox.Q[i] }
    }

    // Update step (observation = [cx, cy, w, h])
    mutating func update(box: CGRect) {
        let z = [Double(box.midX), Double(box.midY), Double(box.width), Double(box.height)]
        for i in 0..<4 {
            let K = P[i] / (P[i] + KalmanBox.R[i])
            x[i] = x[i] + K * (z[i] - x[i])
            P[i] = (1 - K) * P[i]
        }
    }

    var predictedBox: CGRect {
        CGRect(
            x: x[0] - x[2] / 2,
            y: x[1] - x[3] / 2,
            width: max(x[2], 0.01),
            height: max(x[3], 0.01)
        )
    }
}

// MARK: - ByteTracker

final class ByteTracker {
    private var tracks: [TrackedPerson] = []
    private var nextID = 1
    private let maxMissedFrames = 30   // Remove tracks that miss more than this many frames
    private let highThreshold: Float = 0.5
    private let lowThreshold: Float  = 0.1
    private let iouThreshold: Double = 0.3

    /// Call for each frame with its detections to get all active tracks.
    @discardableResult
    func update(detections: [(box: CGRect, score: Float)]) -> [TrackedPerson] {
        // 1. Predict with the Kalman filter.
        for i in tracks.indices { tracks[i].kalman.predict() }

        // 2. Split detections into high- and low-confidence groups.
        let high = detections.filter { $0.score >= highThreshold }
        let low  = detections.filter { $0.score >= lowThreshold && $0.score < highThreshold }

        // 3. Match high-confidence detections to existing tracks.
        var unmatched: [TrackedPerson] = []
        var usedDets = Set<Int>()
        var matchedTrackIDs = Set<Int>()

        let costs = costMatrix(tracks: tracks, dets: high)
        let assignment = hungarianMin(costs: costs, rows: tracks.count, cols: high.count)

        for (ti, di) in assignment {
            guard iou(tracks[ti].kalman.predictedBox, high[di].box) >= iouThreshold else {
                unmatched.append(tracks[ti]); continue
            }
            tracks[ti].kalman.update(box: high[di].box)
            tracks[ti].box = tracks[ti].kalman.predictedBox
            tracks[ti].score = high[di].score
            tracks[ti].age += 1
            tracks[ti].missedFrames = 0
            matchedTrackIDs.insert(tracks[ti].trackID)
            usedDets.insert(di)
        }
        for i in tracks.indices where !matchedTrackIDs.contains(tracks[i].trackID) {
            unmatched.append(tracks[i])
        }

        // 4. Match low-confidence detections to remaining tracks.
        let costs2 = costMatrix(tracks: unmatched, dets: low)
        let assignment2 = hungarianMin(costs: costs2, rows: unmatched.count, cols: low.count)
        var matchedUnmatched = Set<Int>()

        for (ti, di) in assignment2 {
            guard iou(unmatched[ti].kalman.predictedBox, low[di].box) >= iouThreshold else { continue }
            let origIdx = tracks.firstIndex(where: { $0.trackID == unmatched[ti].trackID })!
            tracks[origIdx].kalman.update(box: low[di].box)
            tracks[origIdx].box = tracks[origIdx].kalman.predictedBox
            tracks[origIdx].score = low[di].score
            tracks[origIdx].age += 1
            tracks[origIdx].missedFrames = 0
            matchedTrackIDs.insert(tracks[origIdx].trackID)
            matchedUnmatched.insert(ti)
        }

        // 5. Increment missedFrames for unmatched tracks.
        for i in tracks.indices where !matchedTrackIDs.contains(tracks[i].trackID) {
            tracks[i].missedFrames += 1
            tracks[i].box = tracks[i].kalman.predictedBox
        }

        // 6. Start tracks for unmatched detections.
        let allUsedHigh = Set((0..<high.count).filter { di in
            assignment.contains(where: { $0.1 == di })
        })
        for di in 0..<high.count where !allUsedHigh.contains(di) {
            let det = high[di]
            let kalman = KalmanBox(box: det.box)
            tracks.append(TrackedPerson(
                trackID: nextID, box: det.box, score: det.score,
                age: 1, missedFrames: 0, kalman: kalman
            ))
            nextID += 1
        }

        // 7. Remove expired tracks.
        tracks.removeAll { $0.missedFrames > maxMissedFrames }

        return tracks.filter { $0.missedFrames == 0 }
    }

    func reset() { tracks = []; nextID = 1 }

    // MARK: - Helpers

    private func iou(_ a: CGRect, _ b: CGRect) -> Double {
        let inter = a.intersection(b)
        guard !inter.isNull else { return 0 }
        let interArea = Double(inter.width * inter.height)
        let unionArea = Double(a.width * a.height + b.width * b.height) - interArea
        return unionArea > 0 ? interArea / unionArea : 0
    }

    private func costMatrix(tracks: [TrackedPerson], dets: [(box: CGRect, score: Float)]) -> [[Double]] {
        tracks.map { t in dets.map { d in 1.0 - iou(t.kalman.predictedBox, d.box) } }
    }

    /// Greedy approximation of the Hungarian algorithm for real-time matching.
    private func hungarianMin(costs: [[Double]], rows: Int, cols: Int) -> [(Int, Int)] {
        guard rows > 0, cols > 0 else { return [] }
        var result: [(Int, Int)] = []
        var usedCols = Set<Int>()
        // Match greedily by lowest cost.
        var flat: [(Double, Int, Int)] = []
        for r in 0..<rows {
            for c in 0..<cols { flat.append((costs[r][c], r, c)) }
        }
        flat.sort { $0.0 < $1.0 }
        var usedRows = Set<Int>()
        for (cost, r, c) in flat {
            if cost >= 1.0 { break }
            if usedRows.contains(r) || usedCols.contains(c) { continue }
            result.append((r, c))
            usedRows.insert(r); usedCols.insert(c)
        }
        return result
    }
}
