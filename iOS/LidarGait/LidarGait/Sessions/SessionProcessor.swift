import Foundation
import AVFoundation
import Vision
import simd

/// The post-hoc pass: replays a recorded bundle at full rate, runs Vision 3D
/// pose on every frame, fuses each landmark with the LiDAR depth stored for
/// that frame, and writes the 18 CSVs the web app produces.
///
/// **Why fuse with our own depth instead of just taking Vision's 3D output?**
/// Vision's `cameraRelativePosition` is a good estimate, but the whole point
/// of this project is the LiDAR. Looking the landmark's depth up in the
/// measured depth map is exactly what pipelandmark.py does, which means the
/// CSVs land in the same coordinate convention and units as the existing
/// pipeline and can be compared frame-for-frame. Vision's own 3D estimate is
/// written alongside as `vision_joints.csv` so the two can be diffed — that
/// comparison is the point of keeping both.
@available(iOS 17.0, *)
final class SessionProcessor {

    enum Progress {
        case pose(frame: Int, of: Int)
        case resolvingGeometry
        case writing
        case done
    }

    private let extractor = PoseExtractor()

    /// Configurable so the record screen and the post-hoc pass agree; see
    /// PoseValidator for why this gates on size and distance, not motion.
    var validator = PoseValidator()

    /// Frames whose detection was thrown out as background, with the reason.
    /// Surfaced after processing so a bad recording is diagnosable.
    private(set) var rejections: [(frame: Int, reason: PoseValidator.Rejection)] = []
    private(set) var rejectedFrameCount = 0
    /// Which depth rotation was measured for the session, and how well it fit.
    private(set) var geometryOutcome: GeometryResolver.Outcome?
    private(set) var resolvedFrameCount = 0
    /// Individual joint samples dropped for implying impossible motion.
    private(set) var impossibleSamples = 0
    /// Joint-frames with no measurement, written as NaN rather than filled in.
    private(set) var gapSampleCount = 0
    /// Individual joints dropped as not belonging to the body, rather than
    /// the whole frame being thrown away for them.
    /// Samples whose pixel was moved onto the subject because the predicted
    /// one was on the room. Provenance matters: these are still measured, but
    /// measured a pixel or two from where the model pointed.
    private(set) var relocatedSamples = 0
    private(set) var prunedJointCount = 0
    private(set) var prunedJointsByName: [String: Int] = [:]
    private var unsteadyJoints: [String]?
    /// Capture check: share of depth pixels the sensor marked usable
    /// (depth > 0 and confidence > 0) across the recording. Nil when the
    /// recording has no confidence data to judge by.
    private(set) var confidenceUsable: Double?

    /// The web app's experience (iPhone hand recordings, Aug 2026): 2 of 3
    /// came out with confidence 100% zero and depth 2.4-3.7x too far, and
    /// looked perfect on screen because the skeleton comes from the camera
    /// image. Below this share of usable depth, warn instead of trusting it.
    /// Healthy walks measure well above it (see iOS/tools/tests).
    static let minimumConfidenceUsable = 0.25

    static func captureWarning(confidenceUsable: Double?) -> String? {
        guard let usable = confidenceUsable, usable < minimumConfidenceUsable else { return nil }
        return String(format: "Only %.0f%% of the depth readings were usable (the sensor marked the rest "
                      + "as unreliable). The video can look fine while the distances are wrong. "
                      + "Record this test again: check nothing covers the camera and LiDAR, and give "
                      + "the camera a few seconds before recording.", usable * 100)
    }

    /// Writes this run's results and diagnostics into the session manifest,
    /// the same way for the phone (RecordView) and the Mac runner.
    func record(into manifest: inout SessionManifest) {
        manifest.processedAt = Date()
        manifest.resolvedFrames = resolvedFrameCount
        manifest.resolvedFramesCounted = nil
        manifest.rejectionSummary = rejectionSummary
        manifest.impossibleSamples = impossibleSamples
        manifest.gapSamples = gapSampleCount
        manifest.prunedJoints = prunedJointCount
        manifest.relocatedSamples = relocatedSamples
        manifest.prunedJointsByName = prunedJointsByName
        manifest.unsteadyJoints = unsteadyJoints
        manifest.confidenceUsable = confidenceUsable
        manifest.captureWarning = Self.captureWarning(confidenceUsable: confidenceUsable)
        if let outcome = geometryOutcome {
            manifest.depthMapping = outcome.mapping
            manifest.depthMappingCorrelation = outcome.correlation
            manifest.depthMappingPlausibility = outcome.plausibility
            manifest.depthMappingUsedFallback = outcome.usedFallback
        }
    }

    /// Rejection reasons by kind, most common first. Persisted with the
    /// session so an empty recording explains itself instead of just looking
    /// broken.
    var rejectionSummary: [String: Int] {
        var counts: [String: Int] = [:]
        for entry in rejections {
            let kind: String
            switch entry.reason {
            case .lowConfidence:        kind = "low confidence"
            case .tooFar:               kind = "beyond subject range"
            case .tooClose:             kind = "too close"
            case .notHumanSized:        kind = "not human-sized"
            case .implausibleShoulders: kind = "implausible shoulders"
            case .bodyTooDeep:          kind = "body too deep"
            case .teleported:           kind = "jumped position"
            case .tooFewJoints:         kind = "too few joints"
            case .background:           kind = "background"
            }
            counts[kind, default: 0] += 1
        }
        return counts
    }

    /// Samples across the *whole* recording and tries every rotation.
    ///
    /// This used to take the first 60 frames with a detection, which is the
    /// worst window there is: the subject walks *toward* the camera, so the
    /// start of a recording is where they are furthest away. On one recording
    /// the walk began 8.8 m out, past the LiDAR's usable range, so every
    /// candidate scored 0% plausible, the resolver fell back to the default,
    /// the geometry was wrong for that recording, and 4 frames out of 575
    /// survived. Striding the whole recording costs nothing extra — depth.bin
    /// is read sequentially either way — and guarantees the sample spans the
    /// range the subject actually walked.
    private func resolveGeometry(session: Session, manifest: SessionManifest,
                                 observations: [PoseExtractor.Observation?],
                                 base: FrameGeometry) throws -> GeometryResolver.Outcome {
        let reader = try DepthReader(session: session, manifest: manifest)
        var trials: [(points: [Joint: CGPoint], visionZ: [Joint: Float], depth: [UInt16], confidence: [UInt8]?)] = []

        let wanted = 90
        let detectedCount = observations.filter { $0?.imagePoints.isEmpty == false }.count
        let stride = Swift.max(1, detectedCount / wanted)
        var seen = 0

        for i in 0..<observations.count {
            // depth.bin is sequential, so every frame is read whether or not
            // it is sampled.
            guard let frame = try reader.frame(at: i) else { break }
            guard let observation = observations[i], !observation.imagePoints.isEmpty else { continue }

            let index = seen
            seen += 1
            guard index % stride == 0, trials.count < wanted else { continue }

            var visionZ: [Joint: Float] = [:]
            for (joint, position) in observation.visionCameraRelative where position.z.isFinite {
                visionZ[joint] = position.z
            }
            guard !visionZ.isEmpty else { continue }
            trials.append((observation.imagePoints, visionZ, frame.depth, frame.confidence))
        }

        return GeometryResolver.resolve(trials: trials, base: base,
                                        preferred: RecordingRotation.mapping(manifest.rotation))
    }

    /// Runs the whole pipeline for one session. Long-running; call from a
    /// background task.
    func process(session: Session,
                 manifest: SessionManifest,
                 onProgress: @escaping (Progress) -> Void) async throws -> GaitSeries {

        // The edit screen's rotation decides how frames are stood up: what
        // Vision is told, and the depth alignment the resolver starts from.
        var geometry = FrameGeometry(manifest: manifest)
            .with(mapping: RecordingRotation.mapping(manifest.rotation))
        let orientation = RecordingRotation.orientation(manifest.rotation)

        // The empty-scene reference recorded just before this walk. Nil when
        // the user skipped that stage, in which case the size and distance
        // checks work alone.
        let background = manifest.hasBackground
            ? BackgroundModel.read(from: session.backgroundURL,
                                   width: manifest.depthWidth, height: manifest.depthHeight,
                                   cameraTransform: matrix_identity_float4x4,
                                   frameCount: manifest.backgroundFrameCount)
            : nil

        // The crop chosen on the crop screen (the whole recording if none).
        // Frames outside it are skipped by the pose pass and left out of
        // every output file, which then reads as if recording began at the
        // crop: time_s starts at 0 at trimStart.
        let range = manifest.processedRange

        // 1. Pose over the recorded video.
        var observations = try await detectPose(session: session,
                                                frameCount: manifest.frameCount,
                                                range: range,
                                                orientation: orientation,
                                                onProgress: onProgress)

        // 1b. The joints themselves from RTMW when it is in the app: with part
        // of the body out of the picture its points moved 5-15 mm where
        // Apple's detector moved 30-70, and it says when a joint isn't there.
        if WholeBodyPose.isInstalled(.rtmw) {
            let finder = KeypointProcessor(profile: FootProfile.body)
            let found = try await finder.detect(session: session, frameCount: manifest.frameCount, range: range,
                                                orientation: orientation, profile: finder.profile) {
                if case .pose(let frame, let total) = $0 { onProgress(.pose(frame: frame, of: total)) }
            }
            observations = PoseExtractor.replacing(observations, with: found)
            // Joints out of view are left out rather than guessed, so a
            // cropped body has fewer; the size checks still apply to it.
            validator.minJoints = 5
        }

        // 2. Work out how the depth buffer actually lines up with Vision's
        // landmarks. Measured, not assumed: the reasoned-out rotation was
        // wrong and sampled depth from the wrong pixel entirely.
        onProgress(.resolvingGeometry)
        let outcome = try resolveGeometry(session: session, manifest: manifest,
                                          observations: observations, base: geometry)
        geometry = geometry.with(mapping: outcome.mapping)
        geometryOutcome = outcome

        // 3. Fuse each landmark with the depth measured for its frame.
        onProgress(.writing)
        let depths = try DepthReader(session: session, manifest: manifest)
        var positions: [Joint: [SIMD3<Float>]] = [:]
        var visionPositions: [Joint: [SIMD3<Float>]] = [:]
        for joint in Joint.allCases {
            positions[joint] = []
            visionPositions[joint] = []
        }

        // Carried forward when a landmark is missing or its depth is
        // untrusted, matching pipelandmark.py's "fall back to previous"
        // behaviour rather than punching a hole in the series.
        var lastGood: [Joint: SIMD3<Float>] = [:]
        var previousCentre: SIMD3<Float>?
        var previousCentreFrame = 0
        var rejected = 0
        var usablePixels = 0
        var measuredPixels = 0
        var resolvedFrames = 0
        var gapSamples = 0
        var prunedJoints: [Joint: Int] = [:]
        var relocated = 0

        // The empty-scene reference only describes the room from where the
        // phone stood. If it moved, steering samples by it would be worse
        // than not steering at all.
        let usableBackground = manifest.backgroundCameraDrift < 0.10 ? background : nil
        var motionGate = MotionGate()
        let dt = Float(1.0 / Swift.max(manifest.frameRate, 1))

        for i in 0..<observations.count {
            // Read every frame (depth.bin is sequential), keep only the crop.
            let frame = try depths.frame(at: i)
            guard range.contains(i) else { continue }
            if let frame, frame.confidenceMeasured {
                for k in 0..<frame.depth.count where frame.depth[k] > 0 && frame.confidence[k] > 0 {
                    usablePixels += 1
                }
                measuredPixels += frame.depth.count
            }

            // Fuse the whole skeleton first, then judge it as a unit. A
            // background false positive has to be rejected wholesale — half
            // a poster and half a patient would be worse than either.
            var candidate: [Joint: SIMD3<Float>] = [:]
            if let observation = observations[i], let frame {
                // No depth hint: each joint takes the nearest well-supported
                // surface in its patch, because a limb is in front of the room.
                // Hinting by the last accepted depth (seeded from Vision's
                // absolute z, which ran 1.4 m long on the sample walk) locked
                // joints onto the floor behind them and kept them there:
                // the right ankle on example/sample_session.zip was >0.3 m off
                // the web app in 115 frames, 24 without hints, with no change
                // to the knee jitter the hint was originally added for.
                // fuseAnchored's body-depth re-check and MotionGate still
                // catch a sample that leaves the body.
                let fused = PoseExtractor.fuseAnchored(imagePoints: observation.imagePoints,
                                                       depth: frame.depth,
                                                       confidence: frame.confidence,
                                                       geometry: geometry,
                                                       depthScale: manifest.depthScale,
                                                       hints: [:],
                                                       background: usableBackground,
                                                       relocatedCount: &relocated)
                candidate = fused.positions

                // Drop samples that would require impossible motion. Not
                // smoothed — an impossible value is removed, a possible one
                // is kept exactly as measured.
                candidate = motionGate.filter(candidate, frame: i, dt: dt, bodyDepth: fused.bodyDepth)

                // Drop the joints that don't belong to this body before
                // judging the frame, so one bad shoulder no longer costs the
                // knees and ankles in the same frame.
                let pruned = validator.prune(candidate)
                candidate = pruned.kept
                for (joint, reason) in pruned.dropped {
                    prunedJoints[joint, default: 0] += 1
                    _ = reason
                }

                let foreground = background.map {
                    PoseExtractor.foreground(imagePoints: observation.imagePoints,
                                             depth: frame.depth, geometry: geometry, background: $0)
                }

                if let reason = validator.reject(positions: candidate,
                                                 confidence: observation.confidence,
                                                 previousCentre: previousCentre,
                                                 secondsSincePrevious: Float(i - previousCentreFrame) * dt,
                                                 foreground: foreground) {
                    rejections.append((frame: i, reason: reason))
                    rejected += 1
                    candidate = [:]
                } else {
                    previousCentre = validator.centre(of: candidate)
                    previousCentreFrame = i
                    resolvedFrames += 1
                }
            }

            for joint in Joint.allCases {
                // No measurement means NaN, not the previous frame's value.
                //
                // Carrying forward is what produced the "teleport toward the
                // camera": the skeleton froze on a stale position while the
                // subject kept walking closer, then snapped forward when
                // tracking resumed. All four large jumps in one recording came
                // directly after a frozen run of 2-8 frames, and three of the
                // four were toward the camera purely because that is the way
                // the subject was walking. The jump was never a bad sample —
                // it was several frames of real motion compressed into one,
                // and the frozen frames before it were fabricated data.
                let value = candidate[joint] ?? SIMD3<Float>(repeating: .nan)
                if candidate[joint] != nil { lastGood[joint] = value } else { gapSamples += 1 }
                positions[joint]?.append(value)
                visionPositions[joint]?.append(
                    observations[i]?.visionCameraRelative[joint] ?? SIMD3<Float>(repeating: .nan)
                )
            }
        }

        rejectedFrameCount = rejected
        resolvedFrameCount = resolvedFrames
        confidenceUsable = measuredPixels > 0 ? Double(usablePixels) / Double(measuredPixels) : nil
        impossibleSamples = motionGate.rejectedSamples
        gapSampleCount = gapSamples
        relocatedSamples = relocated
        prunedJointCount = prunedJoints.values.reduce(0, +)
        prunedJointsByName = Dictionary(uniqueKeysWithValues:
            prunedJoints.map { ($0.key.csvName, $0.value) })
        let frameCount = range.count
        if manifest.test == .restTremor {
            unsteadyJoints = Joint.allCases.filter { (Unsteady.flickerMM(positions[$0] ?? []) ?? 0) > Unsteady.limit }.map(\.csvName)
        }

        // 3. Angles and detrended z.
        var angles: [Joint: [Float]] = [:]
        for spec in AngleJoint.all {
            angles[spec.vertex] = AngleCalculator.series(spec, positions: positions, frameCount: frameCount)
        }
        var detrended: [Joint: [Float]] = [:]
        for joint in Joint.allCases {
            let z = positions[joint]?.map(\.z) ?? []
            detrended[joint] = Detrender.detrend(z, frameRate: manifest.frameRate)
        }

        // 4. Write CSVs.
        try writeCSVs(session: session, positions: positions, angles: angles,
                      visionPositions: visionPositions, frameRate: manifest.frameRate,
                      test: manifest.test)
        try writeLandmarks2D(session: session, observations: observations)

        // The raw capture buffers have served their purpose; the PNGs remain
        // as the archive.
        try? FileManager.default.removeItem(at: session.depthBinURL)
        try? FileManager.default.removeItem(at: session.confidenceBinURL)

        onProgress(.done)
        return GaitSeries(positions: positions, angles: angles, detrendedZ: detrended,
                          frameCount: frameCount, frameRate: manifest.frameRate)
    }

    // MARK: - Pose pass

    private func detectPose(session: Session, frameCount: Int, range: Range<Int>,
                            orientation: CGImagePropertyOrientation,
                            onProgress: @escaping (Progress) -> Void) async throws -> [PoseExtractor.Observation?] {
        let asset = AVURLAsset(url: session.rgbURL)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw ProcessError.noVideoTrack
        }

        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String:
                                Int(kCVPixelFormatType_32BGRA)]
        )
        output.alwaysCopiesSampleData = false
        reader.add(output)
        reader.startReading()

        var results: [PoseExtractor.Observation?] = []
        results.reserveCapacity(frameCount)

        while let sample = output.copyNextSampleBuffer() {
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            // The recording is portrait-locked, so the stored frames need the
            // same 90-degree stand-up the web app applies. Depth is rotated
            // to match in FrameGeometry.
            guard range.contains(results.count) else {
                results.append(nil)   // outside the crop: not worth a pose pass
                continue
            }
            let observation = try? extractor.detect(pixelBuffer: buffer, orientation: orientation)
            results.append(observation ?? nil)
            if results.count % 10 == 0 {
                onProgress(.pose(frame: results.count, of: frameCount))
            }
        }

        if reader.status == .failed, let error = reader.error { throw error }
        return results
    }

    // MARK: - CSV output

    /// Writes the same 18 files the web app writes, in the web app's current
    /// format (motion-analysis/csvout.py, 2026-10-04), into `<session>/data/`:
    ///
    /// * names carry the test: `3.10_left_knee.csv`, `3.9_left_knee_angle.csv`
    /// * a header row with units, and `time_s` leading every file:
    ///   `time_s,x_m,y_m,z_m` / `time_s,angle_deg`
    /// * time is frame index / frame rate, `%.5f`, as csvout.write does
    ///
    /// Readers therefore need `skiprows=1, usecols=(1, 2, 3)`, exactly as for
    /// the web app's own output. Missing measurements stay `nan`.
    /// Internal rather than private so iOS/tools/tests can round-trip it.
    func writeCSVs(session: Session,
                           positions: [Joint: [SIMD3<Float>]],
                           angles: [Joint: [Float]],
                           visionPositions: [Joint: [SIMD3<Float>]],
                           frameRate: Double,
                           test: MDSTest) throws {
        let dir = session.dataDir
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let fps = frameRate > 0 ? frameRate : 60
        func time(_ i: Int) -> String { String(format: "%.5f", Double(i) / fps) }

        for joint in Joint.allCases {
            let rows = (positions[joint] ?? []).enumerated().map { i, p in
                "\(time(i)),\(fmt(p.x)),\(fmt(p.y)),\(fmt(p.z))"
            }
            try (["time_s,x_m,y_m,z_m"] + rows).joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(joint.fileStem(test)).csv"),
                       atomically: true, encoding: .utf8)
            // Reprocessing an old session: one copy per joint, not two formats side by side.
            try? fm.removeItem(at: dir.appendingPathComponent("\(joint.csvName).csv"))
        }

        for spec in AngleJoint.all {
            let rows = (angles[spec.vertex] ?? []).enumerated().map { i, v in
                "\(time(i)),\(fmt(v))"
            }
            try (["time_s,angle_deg"] + rows).joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(spec.fileStem(test)).csv"),
                       atomically: true, encoding: .utf8)
            try? fm.removeItem(at: dir.appendingPathComponent("\(spec.csvName).csv"))
        }

        // Our own additions, ignored by the Python pipeline.
        let jointRows = ["frame,joint,x,y,z"] + Joint.allCases.flatMap { joint in
            (positions[joint] ?? []).enumerated().map { i, p in
                "\(i),\(joint.csvName),\(fmt(p.x)),\(fmt(p.y)),\(fmt(p.z))"
            }
        }
        try jointRows.joined(separator: "\n")
            .write(to: session.jointsURL, atomically: true, encoding: .utf8)

        let visionRows = ["frame,joint,x,y,z"] + Joint.allCases.flatMap { joint in
            (visionPositions[joint] ?? []).enumerated().map { i, p in
                "\(i),\(joint.csvName),\(fmt(p.x)),\(fmt(p.y)),\(fmt(p.z))"
            }
        }
        try visionRows.joined(separator: "\n")
            .write(to: session.url.appendingPathComponent("vision_joints.csv"),
                   atomically: true, encoding: .utf8)
    }

    /// Vision's normalized 2D landmarks, exactly as returned, before any
    /// geometry is applied.
    ///
    /// Small, and the one thing that was missing when the "nothing was
    /// captured" recording had to be diagnosed: without it the 2D points had
    /// to be reverse-engineered out of the fused coordinates, which only
    /// worked for the frames that had already succeeded. With it, every
    /// candidate rotation can be re-tested offline against any recording.
    private func writeLandmarks2D(session: Session,
                                  observations: [PoseExtractor.Observation?]) throws {
        var rows = ["frame,joint,nx,ny,confidence"]
        for (i, observation) in observations.enumerated() {
            guard let observation else { continue }
            for (joint, point) in observation.imagePoints {
                rows.append(String(format: "%d,%@,%.6f,%.6f,%.4f",
                                   i, joint.csvName, point.x, point.y, observation.confidence))
            }
        }
        try rows.joined(separator: "\n")
            .write(to: session.url.appendingPathComponent("landmarks2d.csv"),
                   atomically: true, encoding: .utf8)
    }

    /// NaN must survive into the CSV as the literal `nan` numpy parses, not
    /// as an empty cell or a zero.
    private func fmt(_ v: Float) -> String {
        v.isFinite ? String(format: "%.6f", v) : "nan"
    }

    enum ProcessError: LocalizedError {
        case noVideoTrack
        case depthUnavailable
        case noManifest
        case alreadyProcessing
        case notOnPhone(String)
        case modelMissing(String)

        var errorDescription: String? {
            switch self {
            case .noVideoTrack:      return "The recording has no video track."
            case .depthUnavailable:  return "The raw depth data for this recording is no longer on the phone, so it can't be processed again."
            case .noManifest:        return "The recording's session.json is missing or unreadable."
            case .alreadyProcessing: return "Another recording is being processed. Try again when it finishes."
            case .notOnPhone(let why): return "This test can't be measured on the phone yet: it \(why)."
            case .modelMissing(let name): return "The \(name) model isn't in this build of the app. Run iOS/tools/models/build_models.sh on the Mac, then build again."
            }
        }
    }
}

/// Streams depth and confidence back out of the raw capture buffers.
@available(iOS 17.0, *)
final class DepthReader {

    struct FrameData {
        let depth: [UInt16]
        let confidence: [UInt8]
        /// False when there was no confidence data and every pixel was
        /// assumed trusted; the capture check must not count those.
        var confidenceMeasured = true

        /// Depth in metres at an upright-frame pixel, or nil when the LiDAR
        /// didn't trust that sample. pipelandmark.py's rule: confidence > 0.
        func depth(x: Int, y: Int, geometry: FrameGeometry) -> Float? {
            let i = geometry.sourceIndex(x: x, y: y)
            guard i < depth.count else { return nil }
            if i < confidence.count && confidence[i] == 0 { return nil }
            let mm = depth[i]
            guard mm > 0 else { return nil }
            return Float(mm) / 1000
        }
    }

    private let depthHandle: FileHandle?
    private let confidenceHandle: FileHandle?
    private let pixels: Int

    init(session: Session, manifest: SessionManifest) throws {
        pixels = manifest.depthWidth * manifest.depthHeight
        depthHandle = try? FileHandle(forReadingFrom: session.depthBinURL)
        confidenceHandle = try? FileHandle(forReadingFrom: session.confidenceBinURL)
    }

    deinit {
        try? depthHandle?.close()
        try? confidenceHandle?.close()
    }

    /// Frames are read strictly in order, which is how the processor walks
    /// them; `at:` is for clarity at the call site.
    func frame(at index: Int) throws -> FrameData? {
        guard let depthHandle else { return nil }
        guard let dData = try depthHandle.read(upToCount: pixels * MemoryLayout<UInt16>.size),
              dData.count == pixels * MemoryLayout<UInt16>.size else { return nil }

        let depth = dData.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        var confidence = [UInt8](repeating: 2, count: pixels)
        var measured = false
        if let cData = try confidenceHandle?.read(upToCount: pixels), cData.count == pixels {
            confidence = [UInt8](cData)
            measured = true
        }
        return FrameData(depth: depth, confidence: confidence, confidenceMeasured: measured)
    }
}

/// Reads a processed session's CSVs back off disk.
///
/// The CSVs are the source of truth rather than an in-memory cache: a
/// session recorded weeks ago opens exactly the way a fresh one does, and
/// anything that can read the files (the Flask app, a notebook on the Mac)
/// sees the same numbers the charts do.
extension GaitSeries {

    static func load(session: Session, frameRate: Double) -> GaitSeries? {
        var positions: [Joint: [SIMD3<Float>]] = [:]
        var frameCount = 0

        for joint in Joint.allCases {
            guard let rows = readColumns(session, stem: joint.fileStem(session.test), legacy: joint.csvName)
            else { return nil }
            positions[joint] = rows.map { c in
                SIMD3<Float>(c.count > 0 ? c[0] : .nan,
                             c.count > 1 ? c[1] : .nan,
                             c.count > 2 ? c[2] : .nan)
            }
            frameCount = Swift.max(frameCount, rows.count)
        }

        var angles: [Joint: [Float]] = [:]
        for spec in AngleJoint.all {
            let rows = readColumns(session, stem: spec.fileStem(session.test), legacy: spec.csvName) ?? []
            angles[spec.vertex] = rows.map { $0.first ?? .nan }
        }

        var detrended: [Joint: [Float]] = [:]
        for joint in Joint.allCases {
            detrended[joint] = Detrender.detrend(positions[joint]?.map(\.z) ?? [], frameRate: frameRate)
        }

        guard frameCount > 0 else { return nil }
        return GaitSeries(positions: positions, angles: angles, detrendedZ: detrended,
                          frameCount: frameCount, frameRate: frameRate)
    }

    /// The value columns of one output CSV, one array per row, in either format:
    /// current (`3.10_left_knee.csv`, header, `time_s` first, which is dropped)
    /// or pre-2026-10-04 (`left knee.csv`, no header, values only), so sessions
    /// recorded before the switch still open without reprocessing.
    private static func readColumns(_ session: Session, stem: String,
                                    legacy: String) -> [[Float]]? {
        let dir = session.dataDir
        let text: String
        var current = true
        if let t = try? String(contentsOf: dir.appendingPathComponent("\(stem).csv"), encoding: .utf8) {
            text = t
        } else if let t = try? String(contentsOf: dir.appendingPathComponent("\(legacy).csv"), encoding: .utf8) {
            text = t
            current = false
        } else {
            return nil
        }
        var lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        if lines.last?.isEmpty == true { lines.removeLast() }
        if current, let first = lines.first, first.hasPrefix("time_s") { lines.removeFirst() }
        return lines.map { line in
            let parts = line.split(separator: ",", omittingEmptySubsequences: false)
            return parts.dropFirst(current ? 1 : 0).map { Float($0) ?? .nan }
        }
    }
}
