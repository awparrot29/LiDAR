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
/// is only inconvenient. Keeping the raw capture also means every session
/// can be re-run when Apple ships a better pose model.
@available(iOS 17.0, *)
final class PoseExtractor {

    /// A single frame's worth of pose, in whatever space the caller asked for.
    struct Observation {
        /// Normalized image position per joint, origin top-left, y down.
        var imagePoints: [Joint: CGPoint]
        /// Vision's own camera-relative 3D estimate, in metres.
        var visionCameraRelative: [Joint: SIMD3<Float>]
    }

    private let request = VNDetectHumanBodyPose3DRequest()

    /// Runs the request against one pixel buffer. Synchronous; call it off
    /// the main thread.
    func detect(pixelBuffer: CVPixelBuffer,
                orientation: CGImagePropertyOrientation) throws -> Observation? {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: orientation,
                                            options: [:])
        try handler.perform([request])

        guard let observation = request.results?.first else { return nil }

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
        return Observation(imagePoints: imagePoints, visionCameraRelative: cameraRelative)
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
}

/// Throttled live pose for the record screen's skeleton overlay.
///
/// Holds at most one pixel buffer at a time: if a detection is still running
/// when the next frame arrives, that frame is skipped. Retaining ARKit's
/// buffers without a cap starves its pool and stalls the session.
@available(iOS 17.0, *)
final class LivePoseTracker {

    private let extractor = PoseExtractor()
    private let queue = DispatchQueue(label: "com.awparrot29.LidarGait.livepose", qos: .userInitiated)
    private var isBusy = false
    private var lastRun: TimeInterval = 0

    /// Preview only — ~10 fps is plenty to confirm tracking is working, and
    /// leaves the frame budget to the encoder and depth writer.
    var targetInterval: TimeInterval = 0.1

    func track(pixelBuffer: CVPixelBuffer,
               timestamp: TimeInterval,
               orientation: CGImagePropertyOrientation,
               completion: @escaping ([Joint: CGPoint]) -> Void) {
        guard !isBusy, timestamp - lastRun >= targetInterval else { return }
        isBusy = true
        lastRun = timestamp

        queue.async { [weak self] in
            guard let self else { return }
            defer { self.isBusy = false }
            let points = (try? self.extractor.detect(pixelBuffer: pixelBuffer,
                                                     orientation: orientation))??.imagePoints
            completion(points ?? [:])
        }
    }
}
