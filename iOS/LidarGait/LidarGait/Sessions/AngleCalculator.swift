import Foundation
import simd

/// Direct port of the web app's calculateangle.py.
///
/// Two details are load-bearing for cross-checking against the existing
/// pipeline and must not be "improved":
///   * the result is in **degrees**, because that is what the web app writes
///     into `<joint> angle.csv`;
///   * degenerate input returns `.nan`, never 0 and never nil. Three
///     collinear joints have no meaningful angle, and a silent 0 reads
///     downstream as "fully bent", which is wrong. The web app landed on this
///     rule after a bug hunt — `np.nan` keeps the column numeric and
///     parseable where `None` would not.
enum AngleCalculator {

    /// Angle at `vertex` between vertex→a and vertex→c, in degrees.
    static func degrees(a: SIMD3<Float>, vertex: SIMD3<Float>, c: SIMD3<Float>) -> Float {
        radians(a: a, vertex: vertex, c: c) * 180 / .pi
    }

    /// Angle at `vertex` between vertex→a and vertex→c, in radians.
    static func radians(a: SIMD3<Float>, vertex: SIMD3<Float>, c: SIMD3<Float>) -> Float {
        let ba = a - vertex
        let bc = c - vertex
        let normBA = simd_length(ba)
        let normBC = simd_length(bc)

        guard normBA > 0, normBC > 0, normBA.isFinite, normBC.isFinite else { return .nan }

        let cosine = simd_dot(ba, bc) / (normBA * normBC)
        guard cosine.isFinite else { return .nan }

        return acos(Swift.min(Swift.max(cosine, -1), 1))
    }

    /// Angle time-series for one AngleJoint over a whole session.
    /// Frames where any of the three joints is missing yield `.nan`, which
    /// keeps every series the same length as the frame count.
    static func series(_ spec: AngleJoint, positions: [Joint: [SIMD3<Float>]], frameCount: Int) -> [Float] {
        guard let vertex = positions[spec.vertex],
              let a = positions[spec.a],
              let c = positions[spec.c] else {
            return Array(repeating: .nan, count: frameCount)
        }
        return (0..<frameCount).map { i in
            guard i < vertex.count, i < a.count, i < c.count else { return .nan }
            return degrees(a: a[i], vertex: vertex[i], c: c[i])
        }
    }
}
