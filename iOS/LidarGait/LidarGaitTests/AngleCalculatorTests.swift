import XCTest
@testable import LidarGait

/// Pure-math unit tests for AngleCalculator, Simulator-runnable, no ARKit
/// needed. TODO (M5): add a LidarGaitTests target to the Xcode project and
/// wire this file in, then check known input/output pairs against the web
/// app's calculateangle.py for parity.
final class AngleCalculatorTests: XCTestCase {
    func testRightAngle() {
        let a = SIMD3<Float>(1, 0, 0)
        let vertex = SIMD3<Float>(0, 0, 0)
        let c = SIMD3<Float>(0, 1, 0)
        XCTAssertEqual(AngleCalculator.angle(a: a, vertex: vertex, c: c), .pi / 2, accuracy: 1e-5)
    }

    func testDegenerateReturnsNaN() {
        let point = SIMD3<Float>(1, 1, 1)
        XCTAssertTrue(AngleCalculator.angle(a: point, vertex: point, c: point).isNaN)
    }
}
