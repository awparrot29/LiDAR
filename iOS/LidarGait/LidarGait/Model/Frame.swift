import Foundation
import simd

/// One timestamped frame of per-joint 3D positions, as written to
/// joints.csv. Produced by PoseExtractor (M2), consumed by FrameWriter (M3)
/// and AngleCalculator/Detrender (M5).
struct Frame: Codable {
    let timestamp: TimeInterval
    let positions: [Joint: SIMD3<Float>]
}
