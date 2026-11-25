import Foundation
import Vision

/// The 12 joints tracked for gait analysis, matching the web app's
/// pipelandmark.py joint set. The `csvName` values are the contract with the
/// existing Azure Flask pipeline — they become the CSV filenames, so they
/// keep the web app's lowercase-with-spaces spelling exactly.
enum Joint: String, CaseIterable, Codable, Hashable {
    case leftShoulder, rightShoulder
    case leftElbow, rightElbow
    case leftWrist, rightWrist
    case leftHip, rightHip
    case leftKnee, rightKnee
    case leftAnkle, rightAnkle

    /// The MDS-UPDRS item this app records: 3.10 Gait. The web app prefixes
    /// every output file with the test it was run for (csvout.py, 2026-10-04).
    static let testID = "3.10"

    /// Output CSV stem, spelled by the web app's csvout.stem rules:
    /// `3.10_left_knee`. Test prefix, underscores instead of spaces.
    var fileStem: String { Joint.stem(csvName) }

    static func stem(_ name: String) -> String {
        "\(testID)_" + name.replacingOccurrences(of: " ", with: "_")
    }

    /// The joint's name as the web app spells it, and the filename stem the
    /// web app used before 2026-10-04 (`left knee.csv`). Still used inside
    /// joints.csv and to read sessions processed before the switch.
    /// Don't "tidy" these into camelCase — downstream Python matches on them.
    var csvName: String {
        switch self {
        case .leftShoulder:  return "left shoulder"
        case .rightShoulder: return "right shoulder"
        case .leftElbow:     return "left elbow"
        case .rightElbow:    return "right elbow"
        case .leftWrist:     return "left wrist"
        case .rightWrist:    return "right wrist"
        case .leftHip:       return "left hip"
        case .rightHip:      return "right hip"
        case .leftKnee:      return "left knee"
        case .rightKnee:     return "right knee"
        case .leftAnkle:     return "left ankle"
        case .rightAnkle:    return "right ankle"
        }
    }

    /// Vision's 3D body-pose joint name. This is the replacement for
    /// pipelandmark.py's MediaPipe landmark indices.
    @available(iOS 17.0, *)
    var visionName: VNHumanBodyPose3DObservation.JointName {
        switch self {
        case .leftShoulder:  return .leftShoulder
        case .rightShoulder: return .rightShoulder
        case .leftElbow:     return .leftElbow
        case .rightElbow:    return .rightElbow
        case .leftWrist:     return .leftWrist
        case .rightWrist:    return .rightWrist
        case .leftHip:       return .leftHip
        case .rightHip:      return .rightHip
        case .leftKnee:      return .leftKnee
        case .rightKnee:     return .rightKnee
        case .leftAnkle:     return .leftAnkle
        case .rightAnkle:    return .rightAnkle
        }
    }

    /// Bone pairs for the live overlay and SceneKit playback.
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

/// The six angles the web app charts, as (vertex, a, c) triples.
///
/// Mirrors calculateangle.py's `landmark_map` exactly, including the order,
/// so `<vertex.csvName> angle.csv` lines up file-for-file with the existing
/// pipeline's output.
struct AngleJoint: Identifiable, Hashable {
    let vertex: Joint
    let a: Joint
    let c: Joint

    var id: Joint { vertex }
    /// Pre-2026-10-04 name, `left knee angle` — read-back of old sessions only.
    var csvName: String { "\(vertex.csvName) angle" }
    /// Matches the web app's csvout.write_angle: `3.10_left_knee_angle`.
    var fileStem: String { Joint.stem(csvName) }
    var displayName: String { vertex.csvName.capitalized }

    static let all: [AngleJoint] = [
        AngleJoint(vertex: .leftElbow,  a: .leftShoulder,  c: .leftWrist),
        AngleJoint(vertex: .rightElbow, a: .rightShoulder, c: .rightWrist),
        AngleJoint(vertex: .leftHip,    a: .leftShoulder,  c: .leftKnee),
        AngleJoint(vertex: .rightHip,   a: .rightShoulder, c: .rightKnee),
        AngleJoint(vertex: .leftKnee,   a: .leftHip,       c: .leftAnkle),
        AngleJoint(vertex: .rightKnee,  a: .rightHip,      c: .rightAnkle),
    ]
}
