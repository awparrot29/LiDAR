import Foundation
import simd

/// Direct port of the web app's calculateangle.py: the angle at `vertex`
/// formed by rays to `a` and `c`, via acos-of-dot-product.
///
/// NaN discipline (per handoff doc §6, after a bug hunt on the web app
/// side): degenerate/collinear inputs return `.nan`, never `0` or `nil`.
/// Downstream charting (M5) and CSV export must preserve NaN rather than
/// coercing it — a silent 0 reads as "joint fully bent," which is wrong.
enum AngleCalculator {
    /// Angle in radians at `vertex`, between vertex→a and vertex→c.
    static func angle(a: SIMD3<Float>, vertex: SIMD3<Float>, c: SIMD3<Float>) -> Float {
        let v1 = a - vertex
        let v2 = c - vertex
        let denom = simd_length(v1) * simd_length(v2)
        guard denom > 0 else { return .nan }

        let cosTheta = simd_dot(v1, v2) / denom
        guard cosTheta.isFinite else { return .nan }

        return acos(Swift.min(Swift.max(cosTheta, -1), 1))
    }
}
