import Foundation
import Vision
import AVFoundation
import CoreML
import CoreImage
import simd

/// A landmark one of the converted keypoint models (RTMW, SpinePose) finds:
/// the web app's name for it, and its index in the model's outputs.
protocol ModelJoint: Hashable {
    var csvName: String { get }
    var modelIndex: Int { get }
}
extension ModelJoint {
    func fileStem(_ test: MDSTest) -> String { Joint.stem(csvName, test) }
}

/// The foot tests' landmarks, named as the web app's foot profiles
/// (motion-analysis/profiles.py FOOT_LANDMARKS / TOE_TAP_LANDMARKS), with
/// their COCO-WholeBody index in the RTMW model's 133 outputs.
enum FootJoint: String, CaseIterable, ModelJoint {
    case leftShoulder, rightShoulder, leftElbow, rightElbow, leftWrist, rightWrist
    case leftHip, rightHip, leftKnee, rightKnee, leftAnkle, rightAnkle
    case leftBigToe, leftSmallToe, leftHeel, rightBigToe, rightSmallToe, rightHeel

    var cocoIndex: Int {
        switch self {
        case .leftShoulder: return 5
        case .rightShoulder: return 6
        case .leftElbow: return 7
        case .rightElbow: return 8
        case .leftWrist: return 9
        case .rightWrist: return 10
        case .leftHip: return 11
        case .rightHip: return 12
        case .leftKnee: return 13
        case .rightKnee: return 14
        case .leftAnkle: return 15
        case .rightAnkle: return 16
        case .leftBigToe: return 17
        case .leftSmallToe: return 18
        case .leftHeel: return 19
        case .rightBigToe: return 20
        case .rightSmallToe: return 21
        case .rightHeel: return 22
        }
    }

    /// The web app's name, which becomes the file name (csvout.stem).
    var csvName: String {
        switch self {
        case .leftShoulder: return "left shoulder"
        case .rightShoulder: return "right shoulder"
        case .leftElbow: return "left elbow"
        case .rightElbow: return "right elbow"
        case .leftWrist: return "left wrist"
        case .rightWrist: return "right wrist"
        case .leftHip: return "left hip"
        case .rightHip: return "right hip"
        case .leftKnee: return "left knee"
        case .rightKnee: return "right knee"
        case .leftAnkle: return "left ankle"
        case .rightAnkle: return "right ankle"
        case .leftBigToe: return "left big toe"
        case .leftSmallToe: return "left small toe"
        case .leftHeel: return "left heel"
        case .rightBigToe: return "right big toe"
        case .rightSmallToe: return "right small toe"
        case .rightHeel: return "right heel"
        }
    }

    var modelIndex: Int { cocoIndex }
}

/// The posture test's landmarks (profiles.py SPINE_LANDMARKS), with their
/// index in SpinePose's 37 outputs: hip (19) is the hip midpoint, spine 01
/// (lumbar) to spine 05 (upper thoracic) run up the back.
enum SpineJoint: String, CaseIterable, ModelJoint {
    case leftShoulder, rightShoulder, leftHip, rightHip, leftKnee, rightKnee
    case hip, spine01, spine02, spine03, spine04, spine05, neck, head

    var modelIndex: Int {
        switch self {
        case .leftShoulder: return 5
        case .rightShoulder: return 6
        case .leftHip: return 11
        case .rightHip: return 12
        case .leftKnee: return 13
        case .rightKnee: return 14
        case .hip: return 19
        case .spine01: return 26
        case .spine02: return 27
        case .spine03: return 28
        case .spine04: return 29
        case .spine05: return 30
        case .neck: return 18
        case .head: return 17
        }
    }

    var csvName: String {
        switch self {
        case .leftShoulder: return "left shoulder"
        case .rightShoulder: return "right shoulder"
        case .leftHip: return "left hip"
        case .rightHip: return "right hip"
        case .leftKnee: return "left knee"
        case .rightKnee: return "right knee"
        case .hip: return "hip"
        case .spine01: return "spine 01"
        case .spine02: return "spine 02"
        case .spine03: return "spine 03"
        case .spine04: return "spine 04"
        case .spine05: return "spine 05"
        case .neck: return "neck"
        case .head: return "head"
        }
    }
}

/// An angle at `vertex` between the bones to `a` and `c`, named as the web
/// app names it ("left ankle dorsiflexion" -> "left ankle dorsiflexion angle").
struct KeypointAngle<J: ModelJoint> {
    let name: String, vertex: J, a: J, c: J
    var csvName: String { "\(name) angle" }
    func fileStem(_ test: MDSTest) -> String { Joint.stem(csvName, test) }
}

typealias FootAngle = KeypointAngle<FootJoint>
typealias FootProfile = KeypointProfile<FootJoint>
typealias SpineProfile = KeypointProfile<SpineJoint>

/// Which converted model a profile runs.
enum KeypointModel {
    case rtmw, spinePose

    /// The compiled model's name in the app bundle (iOS/LidarGait/Models/).
    var resourceName: String { self == .rtmw ? "RTMWWholeBody" : "SpinePose" }
    /// For the Mac runner and tests: an environment variable with its path.
    var environmentKey: String { self == .rtmw ? "LIDARGAIT_RTMW_MODEL" : "LIDARGAIT_SPINEPOSE_MODEL" }
    var displayName: String { self == .rtmw ? "foot-point" : "spine-point" }
}

/// What differs between the keypoint-model tests, as the web app's
/// profiles: which landmarks, bones and angles, the depth-extent limit, and
/// which model finds them.
struct KeypointProfile<J: ModelJoint> {
    let joints: [J]
    let bones: [(J, J)]
    let angles: [KeypointAngle<J>]
    let maxDepthExtent: Float
    let model: KeypointModel
    /// Prefix of the diagnosis files (foot_landmarks2d.csv, foot_boxes.csv).
    let diagnosisPrefix: String
    /// The points the web app graphs against time (profiles.py *_TRACES).
    var traces: [J] = []
    /// Where the figure is centred when following the subject.
    var centre: [J] = []
    /// Points that touch the floor. The empty-room scan can't be used on
    /// them: it calls anything within 12 cm of the scanned surface
    /// background, and bare toes seen from 1.5 m are about 8 cm in front of
    /// the floor behind them.
    var onFloor: Set<J> = []
    /// Lowest score that counts.
    var minimumScore: Float = 0.3
    /// Frames between looks for the person, and how many frames either side
    /// the steady box is the median of: long for someone seated or standing,
    /// short for someone walking.
    var detectEvery = 10
    var boxWindow = 120
}

/// 3.13 posture (profiles.py SPINE): the spine chain with the hips, knees
/// and shoulders for context; the angle at each level, 180 = upright.
extension KeypointProfile where J == SpineJoint {
    static var spine: SpineProfile {
        SpineProfile(
            joints: SpineJoint.allCases,
            bones: [(.leftShoulder, .rightShoulder), (.leftHip, .rightHip),
                    (.leftShoulder, .leftHip), (.rightShoulder, .rightHip),
                    (.leftHip, .leftKnee), (.rightHip, .rightKnee),
                    (.hip, .leftHip), (.hip, .rightHip),
                    (.spine05, .leftShoulder), (.spine05, .rightShoulder),
                    (.hip, .spine01), (.spine01, .spine02), (.spine02, .spine03),
                    (.spine03, .spine04), (.spine04, .spine05), (.spine05, .neck), (.neck, .head)],
            angles: [
                KeypointAngle(name: "cervical", vertex: .neck, a: .head, c: .spine05),
                KeypointAngle(name: "upper thoracic", vertex: .spine05, a: .neck, c: .spine04),
                KeypointAngle(name: "mid thoracic", vertex: .spine04, a: .spine05, c: .spine03),
                KeypointAngle(name: "lower thoracic", vertex: .spine03, a: .spine04, c: .spine02),
                KeypointAngle(name: "thoracolumbar", vertex: .spine02, a: .spine03, c: .spine01),
                KeypointAngle(name: "lumbar", vertex: .spine01, a: .spine02, c: .hip),
            ],
            maxDepthExtent: 1.5, model: .spinePose, diagnosisPrefix: "spine",
            traces: [.head, .neck, .spine03, .hip], centre: [.hip])
    }
}

/// 3.7 (toe tapping: knees down only, 0.8 m depth extent) and 3.8 (leg
/// agility: the whole body for context, 1.5 m), as the web app's TOE_TAP and
/// FOOT profiles.
extension KeypointProfile where J == FootJoint {
    static var feet: [(FootJoint, FootJoint)] { [
        (.leftHeel, .leftAnkle), (.leftAnkle, .leftBigToe), (.leftAnkle, .leftSmallToe), (.leftBigToe, .leftSmallToe),
        (.rightHeel, .rightAnkle), (.rightAnkle, .rightBigToe), (.rightAnkle, .rightSmallToe), (.rightBigToe, .rightSmallToe),
    ] }
    /// Points that rest on the floor (see KeypointProfile.onFloor).
    static var soles: Set<FootJoint> {
        [.leftBigToe, .leftSmallToe, .leftHeel, .rightBigToe, .rightSmallToe, .rightHeel]
    }
    static var dorsiflexion: [FootAngle] { [
        FootAngle(name: "left ankle dorsiflexion", vertex: .leftAnkle, a: .leftKnee, c: .leftBigToe),
        FootAngle(name: "right ankle dorsiflexion", vertex: .rightAnkle, a: .rightKnee, c: .rightBigToe),
    ] }

    static var toeTap: FootProfile { FootProfile(
        joints: [.leftKnee, .rightKnee, .leftAnkle, .rightAnkle,
                 .leftBigToe, .leftSmallToe, .leftHeel, .rightBigToe, .rightSmallToe, .rightHeel],
        bones: [(.leftKnee, .leftAnkle), (.rightKnee, .rightAnkle)] + feet,
        angles: dorsiflexion,
        maxDepthExtent: 0.8, model: .rtmw, diagnosisPrefix: "foot",
        traces: [.leftBigToe, .rightBigToe, .leftHeel, .rightHeel], centre: [.leftAnkle, .rightAnkle],
        onFloor: soles) }

    static var foot: FootProfile { FootProfile(
        joints: FootJoint.allCases,
        bones: [(.leftShoulder, .rightShoulder), (.leftHip, .rightHip),
                (.leftShoulder, .leftHip), (.rightShoulder, .rightHip),
                (.leftShoulder, .leftElbow), (.leftElbow, .leftWrist),
                (.rightShoulder, .rightElbow), (.rightElbow, .rightWrist),
                (.leftHip, .leftKnee), (.leftKnee, .leftAnkle),
                (.rightHip, .rightKnee), (.rightKnee, .rightAnkle)] + feet,
        angles: [
            FootAngle(name: "left elbow", vertex: .leftElbow, a: .leftShoulder, c: .leftWrist),
            FootAngle(name: "right elbow", vertex: .rightElbow, a: .rightShoulder, c: .rightWrist),
            FootAngle(name: "left hip", vertex: .leftHip, a: .leftShoulder, c: .leftKnee),
            FootAngle(name: "right hip", vertex: .rightHip, a: .rightShoulder, c: .rightKnee),
            FootAngle(name: "left knee", vertex: .leftKnee, a: .leftHip, c: .leftAnkle),
            FootAngle(name: "right knee", vertex: .rightKnee, a: .rightHip, c: .rightAnkle),
        ] + dorsiflexion,
        maxDepthExtent: 1.5, model: .rtmw, diagnosisPrefix: "foot",
        traces: [.leftKnee, .rightKnee, .leftBigToe, .rightBigToe, .leftHeel, .rightHeel], centre: [.leftHip, .rightHip],
        onFloor: soles) }

    /// Where the body tests' 12 joints are looked for (SessionProcessor does
    /// the measuring). Score: joints in the picture scored 0.65 and up, ones
    /// cropped out of it 0.48-0.6 (2026-12-30_10-59-38 cropped four ways).
    static var body: FootProfile { FootProfile(
        joints: FootJoint.allCases.filter { !soles.contains($0) },
        bones: [], angles: [], maxDepthExtent: 1.5, model: .rtmw, diagnosisPrefix: "body",
        minimumScore: 0.6, detectEvery: 5, boxWindow: 20) }

    static func forTest(_ test: MDSTest) -> FootProfile? {
        guard case .foot(let toeTap) = test.kind else { return nil }
        return toeTap ? .toeTap : .foot
    }
}

/// A converted RTMPose-style keypoint model: RTMW whole-body for the foot
/// tests (rtmlib Wholebody 'balanced': rtmw-dw-x-l, 256x192) or SpinePose
/// large for posture, as the web app runs them. Converted to Core ML by
/// iOS/tools/models/build_models.sh; not in git (size, and SpinePose's
/// non-commercial licence), so a build without them still works and those
/// tests say the model isn't installed.
@available(iOS 17.0, *)
final class WholeBodyPose {
    static let inputWidth = 192, inputHeight = 256

    /// In the app bundle, or (Mac runner, tests) where its environment variable points.
    static func modelURL(_ kind: KeypointModel) -> URL? {
        if let path = ProcessInfo.processInfo.environment[kind.environmentKey],
           FileManager.default.fileExists(atPath: path) { return URL(fileURLWithPath: path) }
        return Bundle.main.url(forResource: kind.resourceName, withExtension: "mlmodelc")
    }
    static func isInstalled(_ kind: KeypointModel) -> Bool { modelURL(kind) != nil }

    private let model: MLModel
    private let input: MLMultiArray

    init(model kind: KeypointModel) throws {
        guard let url = Self.modelURL(kind) else { throw SessionProcessor.ProcessError.modelMissing(kind.displayName) }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        model = try MLModel(contentsOf: url, configuration: config)
        input = try MLMultiArray(shape: [1, 3, NSNumber(value: Self.inputHeight), NSNumber(value: Self.inputWidth)],
                                 dataType: .float32)
    }

    struct Keypoint { var x: Float; var y: Float; var score: Float }

    /// rtmlib's RTMPose on one person box: the box grown 1.25x and widened
    /// or heightened to the model's 3:4, the crop sampled bilinearly as
    /// cv2.warpAffine does (outside the picture is black), raw RGB 0-255
    /// (the model normalises inside), and the 133 keypoints back in picture
    /// pixels with rtmlib's score, 0.5 * (peak x + peak y).
    func keypoints(in image: RGBAImage, box: CGRect) throws -> [Keypoint] {
        let w = Float(Self.inputWidth), h = Float(Self.inputHeight)
        let cx = Float(box.midX), cy = Float(box.midY)
        var sw = Float(box.width) * 1.25, sh = Float(box.height) * 1.25
        if sw > sh * w / h { sh = sw * h / w } else { sw = sh * w / h }
        let s = sw / w   // picture pixels per crop pixel

        let plane = Self.inputWidth * Self.inputHeight
        let out = input.dataPointer.assumingMemoryBound(to: Float.self)
        image.pixels.withUnsafeBufferPointer { px in
            for y in 0..<Self.inputHeight {
                let sy = (Float(y) - h / 2) * s + cy
                let y0 = Int(sy.rounded(.down)), fy = sy - Float(y0)
                for x in 0..<Self.inputWidth {
                    let sx = (Float(x) - w / 2) * s + cx
                    let x0 = Int(sx.rounded(.down)), fx = sx - Float(x0)
                    var r: Float = 0, g: Float = 0, b: Float = 0
                    @inline(__always) func add(_ xx: Int, _ yy: Int, _ wgt: Float) {
                        guard wgt > 0, xx >= 0, xx < image.width, yy >= 0, yy < image.height else { return }
                        let k = (yy * image.width + xx) * 4
                        r += Float(px[k]) * wgt; g += Float(px[k + 1]) * wgt; b += Float(px[k + 2]) * wgt
                    }
                    add(x0, y0, (1 - fx) * (1 - fy)); add(x0 + 1, y0, fx * (1 - fy))
                    add(x0, y0 + 1, (1 - fx) * fy);   add(x0 + 1, y0 + 1, fx * fy)
                    let o = y * Self.inputWidth + x
                    out[o] = r; out[plane + o] = g; out[2 * plane + o] = b
                }
            }
        }
        let result = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["pixels": input]))
        guard let k = result.featureValue(for: "keypoints")?.multiArrayValue else { return [] }
        var points: [Keypoint] = []
        points.reserveCapacity(133)
        for j in 0..<k.shape[1].intValue {
            let kx = k[[0, NSNumber(value: j), 0]].floatValue
            let ky = k[[0, NSNumber(value: j), 1]].floatValue
            let score = k[[0, NSNumber(value: j), 2]].floatValue
            // The finer position within the model's step (convert_rtmw.py);
            // models converted before 2026-12-30 don't have it.
            let fine = k.shape[2].intValue >= 5
            let dx = fine ? k[[0, NSNumber(value: j), 3]].floatValue : 0
            let dy = fine ? k[[0, NSNumber(value: j), 4]].floatValue : 0
            points.append(Keypoint(x: (kx + dx - w / 2) * s + cx, y: (ky + dy - h / 2) * s + cy, score: score))
        }
        return points
    }

    /// rtmlib's pose_to_bbox: the keypoints' box grown 1.25x about its centre.
    static func box(around points: [Keypoint]) -> CGRect? {
        guard let minX = points.map(\.x).min(), let maxX = points.map(\.x).max(),
              let minY = points.map(\.y).min(), let maxY = points.map(\.y).max(),
              maxX > minX, maxY > minY else { return nil }
        let cx = (minX + maxX) / 2, cy = (minY + maxY) / 2
        let w = (maxX - minX) * 1.25, h = (maxY - minY) * 1.25
        return CGRect(x: CGFloat(cx - w / 2), y: CGFloat(cy - h / 2), width: CGFloat(w), height: CGFloat(h))
    }
}

/// The person's box over time, from boxes measured every few frames: the
/// median of those within `window` frames, in a straight line in between.
///
/// The keypoints shift with the box they are looked for in. Re-drawing it
/// every 10 frames, as rtmlib does, put a jump in the toe track every 10
/// frames, and one bad box threw the toe 67 pixels (6 cm) for a frame
/// (toe-tapping recording 2026-12-28_11-06-43). Tapping, tremor and the
/// other tests are measured from exactly that movement.
struct SteadyBox {
    private let frames: [Int]
    private let boxes: [CGRect]

    init(_ measured: [(frame: Int, box: CGRect)], window: Int) {
        frames = measured.map(\.frame)
        boxes = measured.map { m in
            let near = measured.filter { abs($0.frame - m.frame) <= window }.map(\.box)
            func median(_ v: (CGRect) -> CGFloat) -> CGFloat {
                let s = near.map(v).sorted(), k = s.count / 2
                return s.count % 2 == 1 ? s[k] : (s[k - 1] + s[k]) / 2
            }
            return CGRect(x: median(\.minX), y: median(\.minY), width: median(\.width), height: median(\.height))
        }
    }

    /// nil before the person first appears; held after the last measurement.
    func box(at frame: Int) -> CGRect? {
        guard let first = frames.first, frame >= first else { return nil }
        guard let next = frames.firstIndex(where: { $0 > frame }) else { return boxes.last }
        let a = boxes[next - 1], b = boxes[next]
        let t = CGFloat(frame - frames[next - 1]) / CGFloat(frames[next] - frames[next - 1])
        return CGRect(x: a.minX + (b.minX - a.minX) * t, y: a.minY + (b.minY - a.minY) * t,
                      width: a.width + (b.width - a.width) * t, height: a.height + (b.height - a.height) * t)
    }
}

/// An upright video frame as RGBA bytes, origin top-left.
struct RGBAImage {
    var pixels: [UInt8]
    var width: Int
    var height: Int

    static let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

    /// The frame turned the way it will be analysed, rendered without colour
    /// management so the values are the video's own.
    init(buffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) {
        let image = CIImage(cvPixelBuffer: buffer).oriented(orientation)
        let extent = image.extent.integral
        width = Int(extent.width); height = Int(extent.height)
        pixels = [UInt8](repeating: 0, count: width * height * 4)
        let moved = image.transformed(by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY))
        pixels.withUnsafeMutableBytes { raw in
            Self.context.render(moved, toBitmap: raw.baseAddress!, rowBytes: width * 4,
                                bounds: CGRect(x: 0, y: 0, width: width, height: height),
                                format: .RGBA8, colorSpace: nil)
        }
    }
}

/// The keypoint-model tests' pipeline (3.7 toe tapping, 3.8 leg agility,
/// 3.13 posture), after the web app's TOE_TAP, FOOT and SPINE profiles:
///
/// - the person found by Apple's body detector every 10th frame, and one
///   steady box made from those (see SteadyBox). The web app finds the person
///   with YOLOX and re-draws the box every 10 frames (rtmlib's PoseTracker);
/// - keypoints from RTMW or SpinePose on the full-resolution frame (the web app shrinks
///   the frame to the depth map's 256x192 first, so its feet are a few
///   pixels across);
/// - a keypoint counts with a score above 0.3 (the web app keeps them all;
///   the app drops what it can't trust instead of smoothing, as for hands);
/// - depth = the minimum valid reading in a 5x5 patch (extract.py);
/// - background rejection against the empty-room scan when there is one
///   (the web app learns the background from the recording itself);
/// - the profile's depth-extent limit (0.8 m for 3.7, 1.5 m otherwise);
/// - no smoothing; a missing joint is written as nan.
@available(iOS 17.0, *)
final class KeypointProcessor<J: ModelJoint> {
    let profile: KeypointProfile<J>
    init(profile: KeypointProfile<J>) { self.profile = profile }

    /// A point within this share of the picture's edge is a guess: asked for a
    /// joint that is out of view, the model answers with the nearest edge.
    static var edge: Float { 0.015 }

    private(set) var resolvedFrameCount = 0
    private(set) var gapSampleCount = 0
    private(set) var droppedForExtent = 0
    private(set) var droppedAsBackground = 0
    private(set) var framesWithoutPerson = 0
    private(set) var confidenceUsable: Double?
    private(set) var mapping: DepthMapping = .rotate90CW

    typealias Progress = KeypointProgress

    func process(session: Session, manifest: SessionManifest,
                 onProgress: @escaping (Progress) -> Void) async throws {
        let test = manifest.test
        let profile = self.profile
        let range = manifest.processedRange
        mapping = RecordingRotation.mapping(manifest.rotation)
        let geometry = FrameGeometry(manifest: manifest).with(mapping: mapping)
        let orientation = RecordingRotation.orientation(manifest.rotation)
        let background = manifest.hasBackground && manifest.backgroundCameraDrift < 0.10
            ? BackgroundModel.read(from: session.backgroundURL,
                                   width: manifest.depthWidth, height: manifest.depthHeight,
                                   cameraTransform: matrix_identity_float4x4,
                                   frameCount: manifest.backgroundFrameCount)
            : nil

        // 1. Keypoints over the kept part of the video.
        let found = try await detect(session: session, frameCount: manifest.frameCount, range: range,
                                     orientation: orientation, profile: profile, onProgress: onProgress)

        // 2. Depth, background, extent.
        onProgress(.measuring)
        let depths = try DepthReader(session: session, manifest: manifest)
        var positions: [J: [SIMD3<Float>]] = [:]
        profile.joints.forEach { positions[$0] = [] }
        var usablePixels = 0, measuredPixels = 0

        for i in 0..<manifest.frameCount {
            let frame = try depths.frame(at: i)
            guard range.contains(i) else { continue }
            if let frame, frame.confidenceMeasured {
                for k in 0..<frame.depth.count where frame.depth[k] > 0 && frame.confidence[k] > 0 {
                    usablePixels += 1
                }
                measuredPixels += frame.depth.count
            }

            var measured: [J: SIMD3<Float>] = [:]
            if let points = found[safe: i] ?? nil, let frame {
                var zs: [J: Float] = [:]
                for (joint, point) in points {
                    guard let z = HandProcessor.minimumDepth(at: point, frame: frame, geometry: geometry) else { continue }
                    if let background, !profile.onFloor.contains(joint) {
                        let (px, py) = geometry.pixel(for: point)
                        let index = geometry.sourceIndex(x: px, y: py)
                        if !background.isForeground(index: index, depthMM: UInt16(Swift.min(z * 1000, 65535))) {
                            droppedAsBackground += 1
                            continue
                        }
                    }
                    zs[joint] = z * manifest.depthScale
                }
                if zs.count >= 3 {
                    let median = zs.values.sorted()[zs.count / 2]
                    for (joint, z) in zs {
                        if abs(z - median) > profile.maxDepthExtent { droppedForExtent += 1; continue }
                        measured[joint] = geometry.unproject(points[joint]!, z: z)
                    }
                }
            } else {
                framesWithoutPerson += 1
            }
            if measured.count * 2 >= profile.joints.count { resolvedFrameCount += 1 }
            for joint in profile.joints {
                if let p = measured[joint] {
                    positions[joint]!.append(p)
                } else {
                    positions[joint]!.append(SIMD3<Float>(repeating: .nan))
                    gapSampleCount += 1
                }
            }
        }
        confidenceUsable = measuredPixels > 0 ? Double(usablePixels) / Double(measuredPixels) : nil

        // 3. Files, in the web app's format.
        try writeCSVs(session: session, profile: profile, positions: positions,
                      frameRate: manifest.frameRate, test: test)
        try writeLandmarks2D(session: session, profile: profile, points: found)

        try? FileManager.default.removeItem(at: session.depthBinURL)
        try? FileManager.default.removeItem(at: session.confidenceBinURL)
    }

    func record(into manifest: inout SessionManifest) {
        manifest.processedAt = Date()
        manifest.resolvedFrames = resolvedFrameCount
        manifest.resolvedFramesCounted = nil
        manifest.gapSamples = gapSampleCount
        manifest.prunedJoints = droppedForExtent
        manifest.impossibleSamples = 0
        manifest.relocatedSamples = 0
        manifest.prunedJointsByName = [:]
        var reasons: [String: Int] = [:]
        if framesWithoutPerson > 0 { reasons["no person found"] = framesWithoutPerson }
        if droppedAsBackground > 0 { reasons["points on the background"] = droppedAsBackground }
        manifest.rejectionSummary = reasons
        manifest.confidenceUsable = confidenceUsable
        manifest.captureWarning = SessionProcessor.captureWarning(confidenceUsable: confidenceUsable)
        manifest.depthMapping = mapping
        manifest.depthMappingUsedFallback = false
    }

    // MARK: - Keypoints

    /// Per frame, the profile's confident keypoints, normalised 0-1 with
    /// the origin top-left of the upright picture (as the hand path), plus
    /// their scores for the diagnosis file.
    private(set) var scores: [Int: [J: Float]] = [:]
    /// The person box each frame's keypoints were found in (picture pixels).
    private(set) var boxes: [Int: CGRect] = [:]

    func detect(session: Session, frameCount: Int, range: Range<Int>,
                        orientation: CGImagePropertyOrientation, profile: KeypointProfile<J>,
                        onProgress: @escaping (Progress) -> Void) async throws -> [[J: CGPoint]?] {
        let model = try WholeBodyPose(model: profile.model)
        // 1. The person's box, measured on every 10th frame.
        let bodyRequest = VNDetectHumanBodyPoseRequest()
        var measured: [(frame: Int, box: CGRect)] = []
        _ = try await forEachFrame(session: session) { i, buffer in
            guard range.contains(i), (i - range.lowerBound) % profile.detectEvery == 0 else { return }
            let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: orientation, options: [:])
            try? handler.perform([bodyRequest])
            let image = RGBAImage(buffer: buffer, orientation: orientation)
            guard let person = Self.personBox(bodyRequest.results ?? [], width: image.width, height: image.height),
                  let box = WholeBodyPose.box(around: try model.keypoints(in: image, box: person)) else { return }
            measured.append((i, box))
        }
        let steady = SteadyBox(measured, window: profile.boxWindow)

        // 2. Keypoints on every frame, in the steady box.
        var results: [[J: CGPoint]?] = []
        results.reserveCapacity(frameCount)
        _ = try await forEachFrame(session: session) { i, buffer in
            defer { if results.count % 10 == 0 { onProgress(.pose(frame: results.count, of: frameCount)) } }
            // Nobody found means nothing measured. rtmlib looks at the
            // whole picture instead; tried 2026-12-28 and rejected: on a
            // close-up of one lower leg (Stray Scanner 2841127df6) it put
            // both feet on the one foot and lost the tapping toe, and it
            // found feet in an empty room.
            guard range.contains(i), let box = steady.box(at: i) else { results.append(nil); return }
            let image = RGBAImage(buffer: buffer, orientation: orientation)
            boxes[i] = box
            let keypoints = try model.keypoints(in: image, box: box)
            var points: [J: CGPoint] = [:], frameScores: [J: Float] = [:]
            for joint in profile.joints {
                let k = keypoints[joint.modelIndex]
                frameScores[joint] = k.score
                let u = k.x / Float(image.width), v = k.y / Float(image.height)
                guard k.score > profile.minimumScore,
                      u > Self.edge, v > Self.edge, u < 1 - Self.edge, v < 1 - Self.edge else { continue }
                points[joint] = CGPoint(x: CGFloat(k.x) / CGFloat(image.width),
                                        y: CGFloat(k.y) / CGFloat(image.height))
            }
            scores[i] = frameScores
            results.append(points.isEmpty ? nil : points)
        }
        return results
    }

    /// Runs `body` on each video frame in order; returns how many there were.
    private func forEachFrame(session: Session, _ body: (Int, CVPixelBuffer) throws -> Void) async throws -> Int {
        let asset = AVURLAsset(url: session.rgbURL)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw SessionProcessor.ProcessError.noVideoTrack
        }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings:
            [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        reader.startReading()
        var i = 0
        while let sample = output.copyNextSampleBuffer() {
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            try autoreleasepool { try body(i, buffer) }
            i += 1
        }
        if reader.status == .failed, let error = reader.error { throw error }
        return i
    }

    /// The largest person Apple's body detector finds, as the box around
    /// their points grown 1.25x (pose_to_bbox), in picture pixels.
    static func personBox(_ bodies: [VNHumanBodyPoseObservation], width: Int, height: Int) -> CGRect? {
        var best: CGRect?
        for body in bodies {
            guard let points = try? body.recognizedPoints(.all) else { continue }
            let kept = points.values.filter { $0.confidence > 0.1 }.map {
                WholeBodyPose.Keypoint(x: Float($0.location.x) * Float(width),
                                       y: Float(1 - $0.location.y) * Float(height), score: $0.confidence)
            }
            guard kept.count >= 4, let rect = WholeBodyPose.box(around: kept) else { continue }
            if best == nil || rect.width * rect.height > best!.width * best!.height { best = rect }
        }
        return best
    }

    // MARK: - Output

    private func writeCSVs(session: Session, profile: KeypointProfile<J>, positions: [J: [SIMD3<Float>]],
                           frameRate: Double, test: MDSTest) throws {
        let dir = session.dataDir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fps = frameRate > 0 ? frameRate : 60
        func time(_ i: Int) -> String { String(format: "%.5f", Double(i) / fps) }
        func fmt(_ v: Float) -> String { v.isFinite ? String(format: "%.6f", v) : "nan" }

        for joint in profile.joints {
            let rows = positions[joint]!.enumerated().map { i, p in "\(time(i)),\(fmt(p.x)),\(fmt(p.y)),\(fmt(p.z))" }
            try (["time_s,x_m,y_m,z_m"] + rows).joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(joint.fileStem(test)).csv"), atomically: true, encoding: .utf8)
        }
        let n = positions[profile.joints[0]]!.count
        for spec in profile.angles {
            let rows = (0..<n).map { i -> String in
                let a = positions[spec.a]![i], v = positions[spec.vertex]![i], c = positions[spec.c]![i]
                let ok = [a, v, c].allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
                return "\(time(i)),\(fmt(ok ? AngleCalculator.degrees(a: a, vertex: v, c: c) : .nan))"
            }
            try (["time_s,angle_deg"] + rows).joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(spec.fileStem(test)).csv"), atomically: true, encoding: .utf8)
        }
    }

    /// The 2D keypoints and their scores, for diagnosis.
    private func writeLandmarks2D(session: Session, profile: KeypointProfile<J>, points: [[J: CGPoint]?]) throws {
        var rows = ["frame,joint,nx,ny,score"]
        for (i, found) in points.enumerated() {
            guard let found else { continue }
            for joint in profile.joints {
                if let p = found[joint] {
                    rows.append(String(format: "%d,%@,%.6f,%.6f,%.3f", i, joint.csvName, p.x, p.y, scores[i]?[joint] ?? 0))
                }
            }
        }
        try rows.joined(separator: "\n").write(to: session.url.appendingPathComponent("\(profile.diagnosisPrefix)_landmarks2d.csv"),
                                                atomically: true, encoding: .utf8)
        let boxRows = ["frame,x,y,width,height"] + boxes.keys.sorted().map { i in
            let b = boxes[i]!
            return String(format: "%d,%.2f,%.2f,%.2f,%.2f", i, b.minX, b.minY, b.width, b.height)
        }
        try boxRows.joined(separator: "\n").write(to: session.url.appendingPathComponent("\(profile.diagnosisPrefix)_boxes.csv"),
                                                   atomically: true, encoding: .utf8)
    }
}

enum KeypointProgress { case pose(frame: Int, of: Int), measuring }

/// The keypoint-model pipeline for a test, whichever profile and model it
/// uses (the processor is generic over its joints).
@available(iOS 17.0, *)
struct KeypointTest {
    let model: KeypointModel
    let process: (Session, SessionManifest, @escaping (KeypointProgress) -> Void) async throws -> Void
    let record: (inout SessionManifest) -> Void
    /// The figure, read back from a processed recording's CSVs.
    let figure: (Session) -> FigureSeries?

    init?(test: MDSTest) {
        switch test.kind {
        case .foot(let toeTap): self.init(profile: toeTap ? FootProfile.toeTap : FootProfile.foot)
        case .spine:            self.init(profile: SpineProfile.spine)
        default:                return nil
        }
    }

    private init<J: ModelJoint>(profile: KeypointProfile<J>) {
        let processor = KeypointProcessor(profile: profile)
        model = profile.model
        process = { try await processor.process(session: $0, manifest: $1, onProgress: $2) }
        record = { processor.record(into: &$0) }
        figure = { session in
            KeypointSeries.load(session: session, frameRate: session.frameRate, profile: profile)
                .map(FigureSeries.init(keypoints:))
        }
    }

    /// False when the test's model isn't in this build.
    static func isAvailable(_ test: MDSTest) -> Bool {
        guard let t = KeypointTest(test: test) else { return test.isOnPhone }
        return WholeBodyPose.isInstalled(t.model)
    }
}

/// A processed keypoint-model recording read back from its CSVs, for the figure.
struct KeypointSeries<J: ModelJoint> {
    var profile: KeypointProfile<J>
    var positions: [J: [SIMD3<Float>]]
    var frameCount: Int
    var frameRate: Double

    static func load(session: Session, frameRate: Double, profile: KeypointProfile<J>) -> KeypointSeries? {
        var positions: [J: [SIMD3<Float>]] = [:]
        var count = 0
        for joint in profile.joints {
            let url = session.dataDir.appendingPathComponent("\(joint.fileStem(session.test)).csv")
            guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
            let rows = text.split(separator: "\n").dropFirst().map { line -> SIMD3<Float> in
                let f = line.split(separator: ",", omittingEmptySubsequences: false).dropFirst().map { Float($0) ?? .nan }
                return f.count >= 3 ? SIMD3<Float>(f[0], f[1], f[2]) : SIMD3<Float>(repeating: .nan)
            }
            positions[joint] = rows
            count = Swift.max(count, rows.count)
        }
        return count > 0 ? KeypointSeries(profile: profile, positions: positions, frameCount: count, frameRate: frameRate) : nil
    }
}

/// Any test's measured points, ready for the stick figure and the charts:
/// the gait test's 12 joints, the hand tests' 21, or a keypoint profile's.
/// Indices into `names` / `positions` tie bones, angles and traces together.
struct FigureSeries {
    /// The web app's name of each point ("left knee", "index tip").
    var names: [String]
    /// One array per point, a position per frame (camera metres, +y down).
    var positions: [[SIMD3<Float>]]
    var bones: [(Int, Int)]
    /// Points drawn a little larger (fingertips, toes).
    var tips: Set<Int>
    /// "Follow subject" centres the figure on the mean of these points, and
    /// camera-axes mode draws their path (the hips for a body).
    var centre: [Int]
    var centreName: String
    /// How far away the camera sits when following the subject.
    var followDistance: Float
    var pointRadius: Float
    /// Follow subject: a floor this far below the centre, or none.
    var floorBelowCentre: Float?
    /// Each angle the web app writes, over time (degrees, NaN where undefined).
    var angles: [(name: String, values: [Float])]
    /// The points whose distance from the camera the web app graphs
    /// (profiles.py *_TRACES).
    var traces: [Int]
    var frameCount: Int
    var frameRate: Double

    func time(_ i: Int) -> Double { Double(i) / max(frameRate, 1) }

    static func usable(_ p: SIMD3<Float>) -> Bool { p.x.isFinite && p.y.isFinite && p.z.isFinite && p.z > 0 }

    /// The first frame with any measured point.
    /// Prefers the first frame where the followed point(s) are measured.
    var firstMeasuredFrame: Int? {
        let centred = centre.compactMap { positions[$0].firstIndex(where: Self.usable) }
        if !centred.isEmpty, centred.count == centre.count { return centred.max() }
        return positions.compactMap { $0.firstIndex(where: Self.usable) }.min()
    }

    /// Frames with at least one measured point.
    var trackedFrames: Int {
        (0..<frameCount).filter { i in positions.contains { $0.indices.contains(i) && Self.usable($0[i]) } }.count
    }

    /// The angle at `v` between the bones to `a` and `c`, as the CSVs hold it.
    static func angles(_ positions: [[SIMD3<Float>]], a: Int, v: Int, c: Int, count: Int) -> [Float] {
        (0..<count).map { i in
            guard positions[a].indices.contains(i), positions[v].indices.contains(i), positions[c].indices.contains(i)
            else { return .nan }
            let pa = positions[a][i], pv = positions[v][i], pc = positions[c][i]
            guard usable(pa), usable(pv), usable(pc) else { return .nan }
            return AngleCalculator.degrees(a: pa, vertex: pv, c: pc)
        }
    }

    init(gait: GaitSeries) {
        let joints = Joint.allCases
        let index = { (j: Joint) in joints.firstIndex(of: j)! }
        names = joints.map(\.csvName)
        positions = joints.map { gait.positions[$0] ?? [] }
        bones = Joint.bones.map { (index($0.0), index($0.1)) }
        tips = []
        centre = [index(.leftHip), index(.rightHip)]
        centreName = "hips"
        followDistance = 3.2; pointRadius = 0.035; floorBelowCentre = 1.0
        angles = AngleJoint.all.map { ($0.vertex.csvName, gait.angles[$0.vertex] ?? []) }
        traces = [.leftKnee, .rightKnee, .leftWrist, .rightWrist].map(index)   // TORSO_TRACES
        frameCount = gait.frameCount; frameRate = gait.frameRate
    }

    init(hand: HandSeries) {
        let joints = HandJoint.allCases
        let index = { (j: HandJoint) in joints.firstIndex(of: j)! }
        names = joints.map(\.csvName)
        positions = joints.map { hand.positions[$0] ?? [] }
        bones = HandJoint.bones.map { (index($0.0), index($0.1)) }
        tips = Set(joints.indices.filter { joints[$0].csvName.hasSuffix("tip") })
        centre = [index(.wrist)]
        centreName = "wrist"
        followDistance = 0.4; pointRadius = 0.005; floorBelowCentre = nil
        frameCount = hand.frameCount; frameRate = hand.frameRate
        let p = positions, n = frameCount
        angles = HandAngle.all.map { ($0.vertex.csvName, Self.angles(p, a: index($0.a), v: index($0.vertex), c: index($0.c), count: n)) }
        traces = [.wrist, .thumbTip, .indexTip, .middleTip, .ringTip, .pinkyTip].map(index)   // HAND_TRACES
    }

    init<J: ModelJoint>(keypoints series: KeypointSeries<J>) {
        let profile = series.profile, joints = profile.joints
        let index = { (j: J) in joints.firstIndex(of: j) }
        names = joints.map(\.csvName)
        positions = joints.map { series.positions[$0] ?? [] }
        bones = profile.bones.compactMap { b in index(b.0).flatMap { i in index(b.1).map { (i, $0) } } }
        tips = Set(joints.indices.filter { joints[$0].csvName.hasSuffix("toe") || joints[$0].csvName == "head" })
        centre = profile.centre.compactMap(index)
        let lowerLegOnly = profile.maxDepthExtent < 1   // toe tapping: knees down
        centreName = lowerLegOnly ? "ankles" : profile.model == .spinePose ? "hip" : "hips"
        followDistance = lowerLegOnly ? 1.1 : 3.2
        pointRadius = lowerLegOnly ? 0.015 : 0.035
        floorBelowCentre = lowerLegOnly ? nil : 1.0
        frameCount = series.frameCount; frameRate = series.frameRate
        let p = positions, n = frameCount
        angles = profile.angles.compactMap { spec in
            guard let a = index(spec.a), let v = index(spec.vertex), let c = index(spec.c) else { return nil }
            return (spec.name, Self.angles(p, a: a, v: v, c: c, count: n))
        }
        traces = profile.traces.compactMap(index)
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
