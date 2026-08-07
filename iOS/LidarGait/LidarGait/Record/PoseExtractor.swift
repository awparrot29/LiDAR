import Foundation
import Vision

/// Wraps VNDetectHumanBodyPose3DRequest to produce per-frame Joint
/// positions. Replaces the web app's pipelandmark.py (MediaPipe 2D pose +
/// manual depth lookup) — Apple fuses LiDAR depth into the 3D pose estimate
/// directly, more accurately than we can do post-hoc.
///
/// TODO (M2 — Vision 3D pose overlay): run the request per ARFrame, map its
/// joint names onto `Joint`, and publish results for RecordView's skeleton
/// overlay.
final class PoseExtractor {
    // Intentionally unimplemented until M2.
}
