import Foundation
import Vision
import ARKit
import CoreVideo

/// Wraps `VNDetectHumanBodyPose3DRequest`, replacing the web app's
/// pipelandmark.py (MediaPipe 2D pose + manual depth lookup).
///
/// Used in two modes:
///
///   * **Live, throttled (~10 fps)** during capture, purely to draw the
///     on-screen skeleton so the user can see tracking is working. These
///     results are *never saved as data*.
///   * **Post-hoc, full rate** by SessionProcessor once recording stops,
///     replaying the saved bundle. That pass produces the CSVs.
///
/// The split is deliberate and overrides BUILD_PLAN.md's per-frame-append
/// design: at 60 fps the phone is already encoding H.264 and writing depth,
/// and a dropped frame mid-walk is unrecoverable where a slow post-process
/// is only inconvenient.
@available(iOS 17.0, *)
final class PoseExtractor {

    struct Observation {
        /// Normalized image position per joint, origin top-left, y down.
        var imagePoints: [Joint: CGPoint]
        /// Vision's own camera-relative 3D estimate, in metres.
        var visionCameraRelative: [Joint: SIMD3<Float>]
        /// The detector's own confidence in this observation.
        var confidence: Float
    }

    private let request = VNDetectHumanBodyPose3DRequest()

    /// Runs the request against one pixel buffer. Synchronous; call it off
    /// the main thread.
    ///
    /// Takes the *highest-confidence* observation rather than the first.
    /// Vision returns every body it thinks it sees, and when it hallucinates
    /// one in the background the real subject is usually still in the list —
    /// `.first` was a coin flip between them.
    func detect(pixelBuffer: CVPixelBuffer,
                orientation: CGImagePropertyOrientation) throws -> Observation? {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: orientation,
                                            options: [:])
        try handler.perform([request])

        guard let observation = request.results?.max(by: { $0.confidence < $1.confidence })
        else { return nil }

        var imagePoints: [Joint: CGPoint] = [:]
        var cameraRelative: [Joint: SIMD3<Float>] = [:]

        for joint in Joint.allCases {
            if let point = try? observation.pointInImage(joint.visionName) {
                // Vision normalizes with the origin bottom-left; UI and the
                // depth maps both index from the top-left.
                imagePoints[joint] = CGPoint(x: point.location.x, y: 1 - point.location.y)
            }
            if let transform = try? observation.cameraRelativePosition(joint.visionName) {
                let t = transform.columns.3
                cameraRelative[joint] = SIMD3<Float>(t.x, t.y, t.z)
            }
        }

        guard !imagePoints.isEmpty else { return nil }
        return Observation(imagePoints: imagePoints,
                           visionCameraRelative: cameraRelative,
                           confidence: observation.confidence)
    }

    /// ARKit's `capturedImage` is always in the sensor's native landscape
    /// orientation, so Vision needs to be told how the device is being held
    /// or it looks for an upright body in a sideways image and finds nothing.
    ///
    /// This is the same class of bug the web app already paid for once (see
    /// its "Handle landscape recordings" commit) — worth re-checking on
    /// device rather than trusting the table.
    static func orientation(for interfaceOrientation: UIInterfaceOrientation) -> CGImagePropertyOrientation {
        switch interfaceOrientation {
        case .portrait:           return .right
        case .portraitUpsideDown: return .left
        case .landscapeLeft:      return .down
        case .landscapeRight:     return .up
        default:                  return .right
        }
    }

    /// Turns 2D landmarks into metres using a measured depth grid.
    ///
    /// Shared by the live overlay and the post-hoc pass so the skeleton on
    /// screen is validated against exactly the same numbers that end up in
    /// the CSVs — otherwise the preview would happily show a background
    /// detection that processing later throws away.
    static func fuse(imagePoints: [Joint: CGPoint],
                     depth: [UInt16],
                     confidence: [UInt8]?,
                     geometry: FrameGeometry,
                     depthScale: Float) -> [Joint: SIMD3<Float>] {
        var out: [Joint: SIMD3<Float>] = [:]
        for (joint, point) in imagePoints {
            let px = Int((Double(point.x) * Double(geometry.width)).rounded())
            let py = Int((Double(point.y) * Double(geometry.height)).rounded())
            let cx = Swift.min(Swift.max(px, 0), geometry.width - 1)
            let cy = Swift.min(Swift.max(py, 0), geometry.height - 1)
            let index = geometry.sourceIndex(x: cx, y: cy)

            guard index < depth.count else { continue }
            if let confidence, index < confidence.count, confidence[index] == 0 { continue }
            let mm = depth[index]
            guard mm > 0 else { continue }

            let z = Float(mm) / 1000 * depthScale
            out[joint] = SIMD3<Float>((Float(cx) - geometry.cx) * z / geometry.fx,
                                      (Float(cy) - geometry.cy) * z / geometry.fy,
                                      z)
        }
        return out
    }

    /// Tests each landmark against the captured empty scene.
    static func foreground(imagePoints: [Joint: CGPoint],
                           depth: [UInt16],
                           geometry: FrameGeometry,
                           background: BackgroundModel) -> [Joint: Bool] {
        var out: [Joint: Bool] = [:]
        for (joint, point) in imagePoints {
            let px = Int((Double(point.x) * Double(geometry.width)).rounded())
            let py = Int((Double(point.y) * Double(geometry.height)).rounded())
            let cx = Swift.min(Swift.max(px, 0), geometry.width - 1)
            let cy = Swift.min(Swift.max(py, 0), geometry.height - 1)
            let index = geometry.sourceIndex(x: cx, y: cy)
            guard index < depth.count else { continue }
            out[joint] = background.isForeground(index: index, depthMM: depth[index])
        }
        return out
    }
}

/// Throttled live pose for the record screen's skeleton overlay.
///
/// Holds at most one frame's data at a time: if a detection is still running
/// when the next frame arrives, that frame is skipped. Retaining ARKit's
/// buffers without a cap starves its pool and stalls the session.
@available(iOS 17.0, *)
final class LivePoseTracker {

    struct Result {
        var points: [Joint: CGPoint]
        var rejection: PoseValidator.Rejection?
    }

    private let extractor = PoseExtractor()
    private let queue = DispatchQueue(label: "com.awparrot29.LidarGait.livepose", qos: .userInitiated)
    private var isBusy = false
    private var lastRun: TimeInterval = 0
    private var previousCentre: SIMD3<Float>?

    /// Preview only — ~10 fps is plenty to confirm tracking is working, and
    /// leaves the frame budget to the encoder and depth writer.
    var targetInterval: TimeInterval = 0.1
    var validator = PoseValidator()
    /// Set once the empty scene has been captured; nil means the size and
    /// distance checks are working alone.
    var background: BackgroundModel?

    func track(pixelBuffer: CVPixelBuffer,
               depth: [UInt16],
               geometry: FrameGeometry,
               depthScale: Float,
               timestamp: TimeInterval,
               orientation: CGImagePropertyOrientation,
               completion: @escaping (Result) -> Void) {
        guard !isBusy, timestamp - lastRun >= targetInterval else { return }
        isBusy = true
        lastRun = timestamp

        queue.async { [weak self] in
            guard let self else { return }
            defer { self.isBusy = false }

            guard let observation = (try? self.extractor.detect(pixelBuffer: pixelBuffer,
                                                                orientation: orientation)) ?? nil else {
                self.previousCentre = nil
                completion(Result(points: [:], rejection: nil))
                return
            }

            let metric = PoseExtractor.fuse(imagePoints: observation.imagePoints,
                                            depth: depth, confidence: nil,
                                            geometry: geometry, depthScale: depthScale)

            let foreground = self.background.map {
                PoseExtractor.foreground(imagePoints: observation.imagePoints,
                                         depth: depth, geometry: geometry, background: $0)
            }

            if let rejection = self.validator.reject(positions: metric,
                                                     confidence: observation.confidence,
                                                     previousCentre: self.previousCentre,
                                                     foreground: foreground) {
                // Don't clear previousCentre on a rejection: the real subject
                // is probably still where they were, and forgetting them lets
                // the next background flicker through unchallenged.
                completion(Result(points: [:], rejection: rejection))
                return
            }

            self.previousCentre = self.validator.centre(of: metric)
            completion(Result(points: observation.imagePoints, rejection: nil))
        }
    }

    func reset() { previousCentre = nil }
}
