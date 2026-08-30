import Foundation
import simd

/// One frame of per-joint 3D positions, in the web app's coordinate
/// convention: metres, camera-relative, +x right, +y down, +z forward
/// (i.e. z is the LiDAR depth reading). See SessionProcessor for where the
/// conversion out of Vision's axes happens.
struct PoseFrame {
    let index: Int
    let timestamp: TimeInterval
    var positions: [Joint: SIMD3<Float>]

    subscript(joint: Joint) -> SIMD3<Float>? { positions[joint] }
}

/// Everything the charts and 3D playback read, produced once by
/// SessionProcessor and cached on disk as the session's CSVs.
struct GaitSeries {
    /// Per-joint XYZ over time. Every array has `frameCount` entries.
    var positions: [Joint: [SIMD3<Float>]]
    /// Per-vertex angle over time, in degrees, NaN where undefined.
    var angles: [Joint: [Float]]
    /// Per-joint detrended z, degree-2 polynomial removed.
    var detrendedZ: [Joint: [Float]]
    var frameCount: Int
    var frameRate: Double

    /// Seconds for frame `i`, matching the web app's `index / 60`.
    func time(_ i: Int) -> Double { Double(i) / frameRate }

    static let empty = GaitSeries(positions: [:], angles: [:], detrendedZ: [:],
                                  frameCount: 0, frameRate: 60)
}
