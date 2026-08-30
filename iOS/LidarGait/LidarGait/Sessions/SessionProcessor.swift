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

    /// Runs the whole pipeline for one session. Long-running; call from a
    /// background task.
    func process(session: Session,
                 manifest: SessionManifest,
                 onProgress: @escaping (Progress) -> Void) async throws -> GaitSeries {

        let geometry = FrameGeometry(manifest: manifest)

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

        // 2. Fuse each landmark with the depth measured for its frame.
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

        for i in 0..<observations.count {
            let frame = try depths.frame(at: i)

            // Fuse the whole skeleton first, then judge it as a unit. A
            // background false positive has to be rejected wholesale — half
            // a poster and half a patient would be worse than either.
            var candidate: [Joint: SIMD3<Float>] = [:]
            if let observation = observations[i], let frame {
                candidate = PoseExtractor.fuse(imagePoints: observation.imagePoints,
                                               depth: frame.depth,
                                               confidence: frame.confidence,
                                               geometry: geometry,
                                               depthScale: manifest.depthScale)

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
                }
            }

            for joint in Joint.allCases {
                let value = candidate[joint] ?? lastGood[joint] ?? SIMD3<Float>(repeating: 0)
                if candidate[joint] != nil { lastGood[joint] = value }
                positions[joint]?.append(value)
                visionPositions[joint]?.append(
                    observations[i]?.visionCameraRelative[joint] ?? SIMD3<Float>(repeating: .nan)
                )
            }
        }

        rejectedFrameCount = rejected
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

/// The frame the analysis works in, after standing a portrait recording up.
///
/// Mirrors sessiongeom.py exactly, including the axis swap the 90-degree
/// rotation forces on the camera matrix. If these two ever disagree, the
/// CSVs stop being comparable — which is the whole point of the bundle
/// format.
struct FrameGeometry {
    let width: Int
    let height: Int
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let rotate: Bool
    let depthWidth: Int
    let depthHeight: Int

    init(manifest: SessionManifest) {
        self.init(fx: manifest.fx, fy: manifest.fy, cx: manifest.cx, cy: manifest.cy,
                  rgbWidth: manifest.rgbWidth,
                  depthWidth: manifest.depthWidth, depthHeight: manifest.depthHeight)
    }

    /// Intrinsics come in at native RGB scale; both axes shrink by the same
    /// factor down to the depth resolution (1920->256 and 1440->192 are both
    /// 1/7.5). Shared by the live overlay and the post-hoc pass so that what
    /// the user sees on screen is measured the same way as what gets saved.
    init(fx nfx: Float, fy nfy: Float, cx ncx: Float, cy ncy: Float,
         rgbWidth: Int, depthWidth dw: Int, depthHeight dh: Int) {
        let scale = Float(dw) / Float(rgbWidth)
        let sfx = nfx * scale
        let sfy = nfy * scale
        let scx = ncx * scale
        let scy = ncy * scale

        depthWidth = dw
        depthHeight = dh

        // Portrait: ROTATE_90_CLOCKWISE maps (u, v) -> (H - 1 - v, u), so the
        // axes swap and the principal point moves with them.
        rotate = true
        width = dh
        height = dw
        fx = sfy
        fy = sfx
        cx = Float(dh - 1) - scy
        cy = scx
    }

    /// Unprojects a normalized upright-frame landmark to metres, given the
    /// depth measured at that pixel. This is pipelandmark.py's
    /// `x = (u - cx) * z / fx` in Swift.
    func unproject(normalized point: CGPoint, depth z: Float) -> (SIMD3<Float>, Int, Int) {
        let px = Int((Double(point.x) * Double(width)).rounded())
        let py = Int((Double(point.y) * Double(height)).rounded())
        let cxi = Swift.min(Swift.max(px, 0), width - 1)
        let cyi = Swift.min(Swift.max(py, 0), height - 1)
        return (SIMD3<Float>((Float(cxi) - cx) * z / fx,
                             (Float(cyi) - cy) * z / fy,
                             z), cxi, cyi)
    }

    /// Maps a pixel in the upright analysis frame back to the index it
    /// occupies in the natively-landscape depth buffer.
    func sourceIndex(x: Int, y: Int) -> Int {
        guard rotate else { return y * depthWidth + x }
        // Invert (u, v) -> (H - 1 - v, u): u = y', v = H - 1 - x'
        let u = y
        let v = depthHeight - 1 - x
        return Swift.min(Swift.max(v, 0), depthHeight - 1) * depthWidth
             + Swift.min(Swift.max(u, 0), depthWidth - 1)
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
