import Foundation

/// Port of detrend.py: fit a degree-2 polynomial to a per-joint Z
/// time-series and subtract the fitted curve, removing slow drift (e.g.
/// the participant walking toward/away from the camera) so gait-cycle
/// oscillation is visible.
///
/// TODO (M5 — Angle + detrend math + Swift Charts): implement the
/// least-squares polynomial fit via Accelerate's vDSP/LAPACK
/// (`vDSP` has no built-in polyfit; build the Vandermonde matrix and solve
/// with `dgels`/`la_solve`).
enum Detrender {
    // Intentionally unimplemented until M5.
}
