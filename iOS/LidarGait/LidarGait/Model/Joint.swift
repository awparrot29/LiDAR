import Foundation

/// The 12 joints tracked for gait analysis, matching the web app's
/// pipelandmark.py joint set (CSV/format compatibility with the existing
/// Azure Flask pipeline). Mapped onto
/// `VNHumanBodyPose3DObservation.JointName` in PoseExtractor.swift (M2).
enum Joint: String, CaseIterable, Codable, Hashable {
    case leftShoulder, rightShoulder
    case leftElbow, rightElbow
    case leftWrist, rightWrist
    case leftHip, rightHip
    case leftKnee, rightKnee
    case leftAnkle, rightAnkle

    /// Bone pairs for skeleton-overlay (M2) / playback (M6) line drawing.
    static let bones: [(Joint, Joint)] = [
        (.leftShoulder, .rightShoulder),
        (.leftShoulder, .leftElbow), (.leftElbow, .leftWrist),
        (.rightShoulder, .rightElbow), (.rightElbow, .rightWrist),
        (.leftHip, .rightHip),
        (.leftShoulder, .leftHip), (.rightShoulder, .rightHip),
        (.leftHip, .leftKnee), (.leftKnee, .leftAnkle),
        (.rightHip, .rightKnee), (.rightKnee, .rightAnkle),
    ]
}
