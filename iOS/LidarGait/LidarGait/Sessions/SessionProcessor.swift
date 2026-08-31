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

        return GeometryResolver.resolve(trials: trials, base: base)
    }

    /// Runs the whole pipeline for one session. Long-running; call from a
    /// background task.
    func process(session: Session,
                 manifest: SessionManifest,
                 onProgress: @escaping (Progress) -> Void) async throws -> GaitSeries {

        var geometry = FrameGeometry(manifest: manifest)

        // The empty-scene reference recorded just before this walk. Nil when
        // the user skipped that stage, in which case the size and distance
        // checks work alone.
        let background = manifest.hasBackground
            ? BackgroundModel.read(from: session.backgroundURL,
                                   width: manifest.depthWidth, height: manifest.depthHeight,
                                   cameraTransform: matrix_identity_float4x4,
                                   frameCount: manifest.backgroundFrameCount)
            : nil

        // 1. Pose over the recorded video.
        let observations = try await detectPose(session: session,
                                                frameCount: manifest.frameCount,
                                                onProgress: onProgress)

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
        var rejected = 0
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
            let frame = try depths.frame(at: i)

            // Fuse the whole skeleton first, then judge it as a unit. A
            // background false positive has to be rejected wholesale — half
            // a poster and half a patient would be worse than either.
            var candidate: [Joint: SIMD3<Float>] = [:]
            if let observation = observations[i], let frame {
                // Expected depth per joint: what it measured last, falling
                // back to Vision's own estimate. This is what lets the sampler
                // stay on the limb instead of flipping to the floor behind it.
                // The gate's own memory, not the last frame-accepted pose:
                // tying the hint to frame acceptance is what deadlocked it.
                var hints = motionGate.depthHints
                for joint in Joint.allCases where hints[joint] == nil {
                    if let vision = observation.visionCameraRelative[joint],
                       vision.z.isFinite, vision.z != 0 {
                        hints[joint] = abs(vision.z)
                    }
                }

                let fused = PoseExtractor.fuseAnchored(imagePoints: observation.imagePoints,
                                                       depth: frame.depth,
                                                       confidence: frame.confidence,
                                                       geometry: geometry,
                                                       depthScale: manifest.depthScale,
                                                       hints: hints,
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
                                                 foreground: foreground) {
                    rejections.append((frame: i, reason: reason))
                    rejected += 1
                    candidate = [:]
                } else {
                    previousCentre = validator.centre(of: candidate)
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
        impossibleSamples = motionGate.rejectedSamples
        gapSampleCount = gapSamples
        relocatedSamples = relocated
        prunedJointCount = prunedJoints.values.reduce(0, +)
        prunedJointsByName = Dictionary(uniqueKeysWithValues:
            prunedJoints.map { ($0.key.csvName, $0.value) })
        let frameCount = observations.count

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
                      visionPositions: visionPositions)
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

    private func detectPose(session: Session, frameCount: Int,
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
            let observation = try? extractor.detect(pixelBuffer: buffer, orientation: .right)
            results.append(observation ?? nil)
            if results.count % 10 == 0 {
                onProgress(.pose(frame: results.count, of: frameCount))
            }
        }

        if reader.status == .failed, let error = reader.error { throw error }
        return results
    }

    // MARK: - CSV output

    /// Writes the same 18 files the web app writes, with the same names, into
    /// `<session>/data/`. Values are `%s`-style plain decimals so numpy and
    /// pandas read them back unchanged.
    private func writeCSVs(session: Session,
                           positions: [Joint: [SIMD3<Float>]],
                           angles: [Joint: [Float]],
                           visionPositions: [Joint: [SIMD3<Float>]]) throws {
        let dir = session.dataDir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        for joint in Joint.allCases {
            let rows = (positions[joint] ?? []).map { p in
                "\(fmt(p.x)),\(fmt(p.y)),\(fmt(p.z))"
            }
            try rows.joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(joint.csvName).csv"),
                       atomically: true, encoding: .utf8)
        }

        for spec in AngleJoint.all {
            let rows = (angles[spec.vertex] ?? []).map { fmt($0) }
            try rows.joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(spec.csvName).csv"),
                       atomically: true, encoding: .utf8)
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

    enum ProcessError: Error {
        case noVideoTrack
        case depthUnavailable
    }
}

/// Streams depth and confidence back out of the raw capture buffers.
@available(iOS 17.0, *)
final class DepthReader {

    struct FrameData {
        let depth: [UInt16]
        let confidence: [UInt8]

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
        if let cData = try confidenceHandle?.read(upToCount: pixels), cData.count == pixels {
            confidence = [UInt8](cData)
        }
        return FrameData(depth: depth, confidence: confidence)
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
            let url = session.dataDir.appendingPathComponent("\(joint.csvName).csv")
            guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
            let rows = text.split(separator: "\n").map { line -> SIMD3<Float> in
                let parts = line.split(separator: ",", omittingEmptySubsequences: false)
                guard parts.count >= 3 else { return SIMD3<Float>(repeating: .nan) }
                return SIMD3<Float>(Float(parts[0]) ?? .nan,
                                    Float(parts[1]) ?? .nan,
                                    Float(parts[2]) ?? .nan)
            }
            positions[joint] = rows
            frameCount = Swift.max(frameCount, rows.count)
        }

        var angles: [Joint: [Float]] = [:]
        for spec in AngleJoint.all {
            let url = session.dataDir.appendingPathComponent("\(spec.csvName).csv")
            let text = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
            angles[spec.vertex] = text.split(separator: "\n").map { Float($0) ?? .nan }
        }

        var detrended: [Joint: [Float]] = [:]
        for joint in Joint.allCases {
            detrended[joint] = Detrender.detrend(positions[joint]?.map(\.z) ?? [], frameRate: frameRate)
        }

        guard frameCount > 0 else { return nil }
        return GaitSeries(positions: positions, angles: angles, detrendedZ: detrended,
                          frameCount: frameCount, frameRate: frameRate)
    }
}
