import Foundation

/// Port of detrend.py: fit a degree-2 polynomial to a per-joint z
/// time-series and subtract it, so the slow drift of the participant walking
/// toward or away from the camera comes out and the gait-cycle oscillation
/// is what's left.
///
/// The Python side uses `np.polyfit(x, y, 2)` on x = frame index / 60. This
/// solves the same least-squares problem via normal equations on a 3x3
/// system, which is exact for degree 2 and avoids linking LAPACK.
///
/// One deliberate difference from the reference: non-finite samples are
/// excluded from the fit rather than poisoning it. numpy would return all-NaN
/// coefficients if a single y were NaN; on-device we genuinely do drop frames
/// when the subject leaves the frame, and one dropped ankle shouldn't
/// invalidate a whole walk. Positions that were NaN stay NaN in the output.
enum Detrender {

    static let degree = 2

    /// Returns `y - trend`, same length as `y`.
    static func detrend(_ y: [Float], frameRate: Double = 60) -> [Float] {
        guard y.count > degree else { return y }
        let x = (0..<y.count).map { Double($0) / frameRate }

        guard let coeffs = polyfit2(x: x, y: y) else {
            return Array(repeating: .nan, count: y.count)
        }

        return zip(x, y).map { xi, yi in
            guard yi.isFinite else { return .nan }
            let trend = coeffs.0 * xi * xi + coeffs.1 * xi + coeffs.2
            return yi - Float(trend)
        }
    }

    /// Least-squares quadratic fit. Returns (a, b, c) for a*x^2 + b*x + c.
    ///
    /// x is centred on its mean before fitting and the coefficients are
    /// shifted back afterwards. Uncentred, x^4 terms over a 60-second walk
    /// span ~7 orders of magnitude and the normal-equations matrix becomes
    /// badly conditioned.
    static func polyfit2(x: [Double], y: [Float]) -> (Double, Double, Double)? {
        let samples = zip(x, y).filter { $0.1.isFinite }.map { ($0.0, Double($0.1)) }
        guard samples.count > degree else { return nil }

        let xBar = samples.reduce(0) { $0 + $1.0 } / Double(samples.count)

        // Moments of the centred x, up to the 4th needed by a quadratic fit.
        var s = [Double](repeating: 0, count: 5)
        var t = [Double](repeating: 0, count: 3)
        for (xi, yi) in samples {
            let u = xi - xBar
            var p = 1.0
            for k in 0...4 {
                s[k] += p
                if k <= 2 { t[k] += p * yi }
                p *= u
            }
        }

        // Normal equations for [c', b', a'] in a'*u^2 + b'*u + c'.
        let m = [
            [s[0], s[1], s[2]],
            [s[1], s[2], s[3]],
            [s[2], s[3], s[4]],
        ]
        guard let sol = solve3x3(m, t) else { return nil }
        let (cP, bP, aP) = (sol[0], sol[1], sol[2])

        // Undo the centring: a'(x-x̄)² + b'(x-x̄) + c'
        let a = aP
        let b = bP - 2 * aP * xBar
        let c = cP - bP * xBar + aP * xBar * xBar
        return (a, b, c)
    }

    /// Gaussian elimination with partial pivoting.
    private static func solve3x3(_ m: [[Double]], _ rhs: [Double]) -> [Double]? {
        var a = m
        var b = rhs

        for col in 0..<3 {
            var pivot = col
            for row in (col + 1)..<3 where abs(a[row][col]) > abs(a[pivot][col]) {
                pivot = row
            }
            guard abs(a[pivot][col]) > 1e-12 else { return nil }
            if pivot != col {
                a.swapAt(pivot, col)
                b.swapAt(pivot, col)
            }
            for row in (col + 1)..<3 {
                let f = a[row][col] / a[col][col]
                guard f != 0 else { continue }
                for k in col..<3 { a[row][k] -= f * a[col][k] }
                b[row] -= f * b[col]
            }
        }

        var out = [Double](repeating: 0, count: 3)
        for row in stride(from: 2, through: 0, by: -1) {
            var acc = b[row]
            for k in (row + 1)..<3 { acc -= a[row][k] * out[k] }
            out[row] = acc / a[row][row]
        }
        return out.allSatisfy(\.isFinite) ? out : nil
    }
}
