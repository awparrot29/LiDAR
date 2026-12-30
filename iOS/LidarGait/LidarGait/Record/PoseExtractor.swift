import Foundation
import Vision
import ARKit
import CoreVideo
import AVFoundation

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
    /// Apple's 2D body detector, which reads the joints off the image. The 3D
    /// request's points are a fitted body model projected back onto the
    /// image: they sat just outside the legs (depth then read the floor
    /// behind) and flipped between a facing and a side-on body every few
    /// frames, which made the stick figure tremble. The 3D request is kept
    /// for Vision's own distance estimate (hints, geometry check).
    private let request2D = VNDetectHumanBodyPoseRequest()

    static let jointNames2D: [Joint: VNHumanBodyPoseObservation.JointName] = [
        .leftShoulder: .leftShoulder, .rightShoulder: .rightShoulder,
        .leftElbow: .leftElbow, .rightElbow: .rightElbow,
        .leftWrist: .leftWrist, .rightWrist: .rightWrist,
        .leftHip: .leftHip, .rightHip: .rightHip,
        .leftKnee: .leftKnee, .rightKnee: .rightKnee,
        .leftAnkle: .leftAnkle, .rightAnkle: .rightAnkle]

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
        try handler.perform([request, request2D])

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

        // Image points from the 2D detector, joint by joint (the 3D model's
        // point stays where the 2D detector isn't confident). With more than
        // one person in view, use the 2D body that lines up with the 3D one,
        // so two people's joints are never mixed into one skeleton.
        if let body2D = Self.matching2DBody(request2D.results ?? [], to: imagePoints),
           let points = try? body2D.recognizedPoints(.all) {
            for (joint, name) in Self.jointNames2D {
                if let p = points[name], p.confidence > 0.1 {
                    imagePoints[joint] = CGPoint(x: p.location.x, y: 1 - p.location.y)
                }
            }
        }

        // A joint out of the picture has no depth: what would be read there is
        // whatever stands at the picture's edge.
        imagePoints = imagePoints.filter { (0.0...1.0).contains($0.value.x) && (0.0...1.0).contains($0.value.y) }
        guard !imagePoints.isEmpty else { return nil }
        return Observation(imagePoints: imagePoints,
                           visionCameraRelative: cameraRelative,
                           confidence: observation.confidence)
    }

    /// The 2D body nearest the 3D observation's points (median distance over
    /// shared joints). No distance cut-off: the 3D points are the unreliable
    /// ones, and a 0.2 cut-off rejected the 2D body in exactly the frames where
    /// the 3D model had flipped, putting the trembling back (worst-5% tremble
    /// 21.0 vs 17.6 mm on 2026-11-25_14-21-09). With one person it is simply
    /// that person; with several it picks the one the 3D request tracked.
    static func matching2DBody(_ bodies: [VNHumanBodyPoseObservation],
                               to points3D: [Joint: CGPoint]) -> VNHumanBodyPoseObservation? {
        var best: (body: VNHumanBodyPoseObservation, distance: CGFloat)?
        for body in bodies {
            guard let points = try? body.recognizedPoints(.all) else { continue }
            var distances: [CGFloat] = []
            for (joint, name) in jointNames2D {
                guard let p = points[name], p.confidence > 0.1, let q = points3D[joint] else { continue }
                distances.append(hypot(p.location.x - q.x, (1 - p.location.y) - q.y))
            }
            guard !distances.isEmpty else { continue }
            let median = distances.sorted()[distances.count / 2]
            if best == nil || median < best!.distance { best = (body, median) }
        }
        return best?.body
    }

    /// The same frames with RTMW's points. Vision's 3D estimate stays: it
    /// checks how the depth lines up. Where RTMW found nobody, nothing is
    /// measured.
    static func replacing(_ observations: [Observation?], with found: [[FootJoint: CGPoint]?]) -> [Observation?] {
        let joints = Dictionary(uniqueKeysWithValues: Joint.allCases.map { ($0.csvName, $0) })
        return found.enumerated().map { i, points in
            guard let points else { return nil }
            var image: [Joint: CGPoint] = [:]
            for (joint, p) in points { if let j = joints[joint.csvName] { image[j] = p } }
            guard !image.isEmpty else { return nil }
            let old = i < observations.count ? observations[i] : nil
            return Observation(imagePoints: image, visionCameraRelative: old?.visionCameraRelative ?? [:], confidence: 1)
        }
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
    /// - Parameter hints: expected depth per joint — the last accepted value,
    ///   or Vision's own estimate. Used to pick the right side of a depth edge
    ///   when the landmark sits on the subject's silhouette.
    static func fuse(imagePoints: [Joint: CGPoint],
                     depth: [UInt16],
                     confidence: [UInt8]?,
                     geometry: FrameGeometry,
                     depthScale: Float,
                     hints: [Joint: Float]? = nil,
                     background: BackgroundModel? = nil,
                     relocatedCount: UnsafeMutablePointer<Int>? = nil) -> [Joint: SIMD3<Float>] {
        var out: [Joint: SIMD3<Float>] = [:]
        for (joint, point) in imagePoints {
            var relocated = false
            guard let metres = geometry.depth(at: point, in: depth, confidence: confidence,
                                              preferring: hints?[joint],
                                              background: background,
                                              relocated: &relocated)
            else { continue }
            if relocated { relocatedCount?.pointee += 1 }
            // x and y stay on Vision's landmark even when the depth had to be
            // read a pixel or two away: the relocation exists to find a valid
            // distance, not to second-guess where the joint is.
            out[joint] = geometry.unproject(point, z: metres * depthScale)
        }
        return out
    }

    /// Fuses, then re-checks every joint against the body it belongs to.
    ///
    /// A human occupies a limited slab of depth. When a joint's sampled depth
    /// disagrees with the rest of its own skeleton by more than an arm's
    /// reach, the sample is on some other surface — and it is nearly always a
    /// *nearer* one, because the sampler's last resort is "nearest cluster"
    /// and because a passing limb or the subject's own hand can cut in front
    /// of the landmark. In one recording the outliers ran 35 toward the
    /// camera against 21 away, up to 1.56 m.
    ///
    /// The body's own median depth is the right anchor: it needs no external
    /// estimate, it is robust to a few bad joints, and it moves with the
    /// subject. Offending joints are re-sampled with that anchor as the hint
    /// — which usually recovers the correct cluster — and only dropped if
    /// they still disagree.
    static func fuseAnchored(imagePoints: [Joint: CGPoint],
                             depth: [UInt16],
                             confidence: [UInt8]?,
                             geometry: FrameGeometry,
                             depthScale: Float,
                             hints: [Joint: Float],
                             background: BackgroundModel? = nil,
                             relocatedCount: UnsafeMutablePointer<Int>? = nil) -> (positions: [Joint: SIMD3<Float>], bodyDepth: Float?) {

        var positions = fuse(imagePoints: imagePoints, depth: depth, confidence: confidence,
                             geometry: geometry, depthScale: depthScale, hints: hints,
                             background: background, relocatedCount: relocatedCount)

        let depths = positions.values.map(\.z).filter { $0 > 0 }.sorted()
        guard depths.count >= 4 else { return (positions, nil) }
        let bodyDepth = depths[depths.count / 2]

        // Generous: a swinging leg puts the knee well in front of the hips and
        // a reaching arm further still. This is here to catch a metre, not to
        // flatten real gait.
        let resampleBeyond: Float = 0.6
        let dropBeyond: Float = 0.9

        for (joint, position) in positions where abs(position.z - bodyDepth) > resampleBeyond {
            guard let point = imagePoints[joint] else { continue }

            if let metres = geometry.depth(at: point, in: depth, confidence: confidence,
                                           preferring: bodyDepth / depthScale) {
                let z = metres * depthScale
                if abs(z - bodyDepth) <= dropBeyond {
                    positions[joint] = geometry.unproject(point, z: z)
                    continue
                }
            }
            // Nothing on this landmark belongs to this body. Leaving it out
            // carries the previous value forward, which is honest; writing a
            // metre-wrong position is not.
            positions[joint] = nil
        }

        return (positions, bodyDepth)
    }

    /// Tests each landmark against the captured empty scene.
    static func foreground(imagePoints: [Joint: CGPoint],
                           depth: [UInt16],
                           geometry: FrameGeometry,
                           background: BackgroundModel) -> [Joint: Bool] {
        var out: [Joint: Bool] = [:]
        for (joint, point) in imagePoints {
            let (px, py) = geometry.pixel(for: point)
            let index = geometry.sourceIndex(x: px, y: py)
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
        /// Joints whose image point lies inside the frame (of 12). Fewer
        /// means part of the body is out of view.
        var jointsInView = 0
        /// Median distance of the measured joints, metres; nil when none.
        var distance: Float?
    }

    /// Joints inside the frame, with a small margin: a point on the very
    /// edge is usually one the detector is guessing.
    static func jointsInView(_ points: [Joint: CGPoint]) -> Int {
        points.values.filter { (0.01...0.99).contains($0.x) && (0.01...0.99).contains($0.y) }.count
    }

    private let extractor = PoseExtractor()
    private let queue = DispatchQueue(label: "com.awparrot29.LidarGait.livepose", qos: .userInitiated)
    private var isBusy = false
    private var lastRun: TimeInterval = 0
    private var previousCentre: SIMD3<Float>?
    private var previousCentreTime = Date()

    /// Preview only — ~10 fps is plenty to confirm tracking is working, and
    /// leaves the frame budget to the encoder and depth writer.
    var targetInterval: TimeInterval = 0.1
    var validator = PoseValidator()
    /// Set once the empty scene has been captured; nil means the size and
    /// distance checks are working alone.
    var background: BackgroundModel?

    /// Whether a detection is due. Checked by the caller *before* it copies
    /// the depth map: that copy is a full pass over the buffer and doing it
    /// on every frame only to discard five out of six was costing real
    /// capture frame rate.
    func isDue(at timestamp: TimeInterval) -> Bool {
        !isBusy && timestamp - lastRun >= targetInterval
    }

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

            // The overlay gets the same edge-aware sampling as the saved
            // data, unhinted like it, and steers by the same empty-scene
            // reference, so the preview shows what will be measured.
            let metric = PoseExtractor.fuseAnchored(imagePoints: observation.imagePoints,
                                                    depth: depth, confidence: nil,
                                                    geometry: geometry, depthScale: depthScale,
                                                    hints: [:],
                                                    background: self.background).positions

            let foreground = self.background.map {
                PoseExtractor.foreground(imagePoints: observation.imagePoints,
                                         depth: depth, geometry: geometry, background: $0)
            }

            let pruned = self.validator.prune(metric).kept
            let inView = Self.jointsInView(observation.imagePoints)
            let zs = metric.values.map(\.z).filter { $0 > 0 && $0.isFinite }.sorted()
            let distance = zs.isEmpty ? nil : zs[zs.count / 2]

            if let rejection = self.validator.reject(positions: pruned,
                                                     confidence: observation.confidence,
                                                     previousCentre: self.previousCentre,
                                                     secondsSincePrevious: Float(Date().timeIntervalSince(self.previousCentreTime)),
                                                     foreground: foreground) {
                // Don't clear previousCentre on a rejection: the real subject
                // is probably still where they were, and forgetting them lets
                // the next background flicker through unchallenged. The
                // allowance grows with time instead, so it can't lock them out.
                completion(Result(points: [:], rejection: rejection, jointsInView: inView, distance: distance))
                return
            }

            self.previousCentre = self.validator.centre(of: pruned)
            self.previousCentreTime = Date()
            // Only draw the joints that survived, so the overlay shows what
            // is actually being measured.
            let drawn = observation.imagePoints.filter { pruned[$0.key] != nil }
            completion(Result(points: drawn, rejection: nil, jointsInView: inView, distance: distance))
        }
    }

    func reset() { previousCentre = nil }
}

/// Works out how a recording needs turning for the person to stand upright.
///
/// Recordings are often made with the phone on its side, and the body
/// detector only works on an upright person (2026-11-26_11-57-09, filmed
/// sideways and not rotated: 210 of 311 frames tracked; rotated: 311). The
/// sensor-orientation data in recordings before 2026-11-26 can't tell (their imu.csv holds the
/// camera's facing direction, not gravity), so this looks at the pictures:
/// for a handful of frames it runs the 2D body detector in each of the four
/// orientations and counts a frame for an orientation only when it finds a
/// body standing upright in it (neck above hips above feet). The detector
/// sometimes finds a sideways body too; it never finds one standing upright
/// in the wrong orientation.
@available(iOS 17.0, *)
enum RotationDetector {
    struct Result {
        /// Extra clockwise quarter turns, as RecordingRotation uses them.
        var turns: Int
        /// Frames with an upright body, per orientation (turns -> count).
        var uprightFrames: [Int: Int]
        var framesChecked: Int
        /// From the phone's tilt, because no upright body was in view.
        var fromTilt = false
    }

    /// The pictures first; when they show no upright person, the phone's
    /// tilt. A hand or foot close-up never shows one, and without this a
    /// recording made sideways was analysed as if upright (Stray Scanner
    /// 42ff40d907: hand found in 25 of 320 frames; turned: 319).
    static func detect(session: Session) async -> Result? {
        if let seen = await detect(videoURL: session.rgbURL) { return seen }
        guard let imu = try? String(contentsOf: session.imuURL, encoding: .utf8),
              let turns = DeviceGravity.quarterTurns(imuCSV: imu) else { return nil }
        return Result(turns: turns, uprightFrames: [:], framesChecked: 0, fromTilt: true)
    }

    /// - Parameter window: seconds of the video to sample (e.g. the crop);
    ///   the whole video when nil. Returns nil when no orientation shows an
    ///   upright body clearly more often than the others.
    static func detect(videoURL: URL, window: ClosedRange<Double>? = nil,
                       samples: Int = 10) async -> Result? {
        let asset = AVURLAsset(url: videoURL)
        guard let duration = try? await asset.load(.duration).seconds, duration > 0 else { return nil }
        let generator = AVAssetImageGenerator(asset: asset)
        // The raw sensor frames, exactly as the pose pass reads them.
        generator.appliesPreferredTrackTransform = false
        generator.requestedTimeToleranceBefore = CMTime(value: 1, timescale: 10)
        generator.requestedTimeToleranceAfter = CMTime(value: 1, timescale: 10)
        generator.maximumSize = CGSize(width: 960, height: 960)

        let span = window ?? 0...duration
        let lo = span.lowerBound + (span.upperBound - span.lowerBound) * 0.1
        let hi = span.lowerBound + (span.upperBound - span.lowerBound) * 0.9
        var upright: [Int: Int] = [0: 0, 1: 0, 2: 0, 3: 0]
        var checked = 0

        for k in 0..<samples {
            let t = samples == 1 ? (lo + hi) / 2 : lo + (hi - lo) * Double(k) / Double(samples - 1)
            guard let image = try? await generator.image(at: CMTime(seconds: t, preferredTimescale: 600)).image
            else { continue }
            checked += 1
            for turns in 0..<4 where isUpright(in: image, orientation: RecordingRotation.orientation(turns)) {
                upright[turns, default: 0] += 1
            }
        }

        let ranked = upright.sorted { $0.value > $1.value }
        guard checked > 0, let best = ranked.first, best.value >= Swift.max(2, checked / 3),
              best.value >= 2 * (ranked.dropFirst().first?.value ?? 0) else { return nil }
        return Result(turns: best.key, uprightFrames: upright, framesChecked: checked)
    }

    /// Whether the most confident body in this orientation stands upright:
    /// in Vision's normalized coordinates (origin bottom-left, y up), neck
    /// above the hips' root above the feet (ankles, or knees if no ankle).
    static func isUpright(in image: CGImage, orientation: CGImagePropertyOrientation) -> Bool {
        let request = VNDetectHumanBodyPoseRequest()
        let handler = VNImageRequestHandler(cgImage: image, orientation: orientation, options: [:])
        guard (try? handler.perform([request])) != nil,
              let body = request.results?.max(by: { $0.confidence < $1.confidence }),
              let points = try? body.recognizedPoints(.all) else { return false }
        func y(_ names: [VNHumanBodyPoseObservation.JointName]) -> CGFloat? {
            let ys = names.compactMap { points[$0] }.filter { $0.confidence > 0.3 }.map(\.location.y)
            return ys.isEmpty ? nil : ys.reduce(0, +) / CGFloat(ys.count)
        }
        guard let neck = y([.neck]), let root = y([.root]),
              let feet = y([.leftAnkle, .rightAnkle]) ?? y([.leftKnee, .rightKnee]) else { return false }
        return neck > root + 0.03 && root > feet + 0.03
    }
}
