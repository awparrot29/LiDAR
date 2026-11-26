import Foundation
import Vision
import AVFoundation
import simd

/// The 21 hand landmarks, named and ordered as the web app's hand profile
/// (motion-analysis/profiles.py HAND_LANDMARKS, MediaPipe Hands' order).
/// Apple's hand-pose request finds the same 21 points.
enum HandJoint: String, CaseIterable, Hashable {
    case wrist
    case thumbCMC, thumbMCP, thumbIP, thumbTip
    case indexMCP, indexPIP, indexDIP, indexTip
    case middleMCP, middlePIP, middleDIP, middleTip
    case ringMCP, ringPIP, ringDIP, ringTip
    case pinkyMCP, pinkyPIP, pinkyDIP, pinkyTip

    /// The web app's name, which becomes the file name (csvout.stem).
    var csvName: String {
        switch self {
        case .wrist: return "wrist"
        case .thumbCMC: return "thumb CMC"
        case .thumbMCP: return "thumb MCP"
        case .thumbIP: return "thumb IP"
        case .thumbTip: return "thumb tip"
        case .indexMCP: return "index MCP"
        case .indexPIP: return "index PIP"
        case .indexDIP: return "index DIP"
        case .indexTip: return "index tip"
        case .middleMCP: return "middle MCP"
        case .middlePIP: return "middle PIP"
        case .middleDIP: return "middle DIP"
        case .middleTip: return "middle tip"
        case .ringMCP: return "ring MCP"
        case .ringPIP: return "ring PIP"
        case .ringDIP: return "ring DIP"
        case .ringTip: return "ring tip"
        case .pinkyMCP: return "pinky MCP"
        case .pinkyPIP: return "pinky PIP"
        case .pinkyDIP: return "pinky DIP"
        case .pinkyTip: return "pinky tip"
        }
    }

    /// Apple's name for the same point. Apple calls the thumb's middle joint
    /// "MP"; MediaPipe and the web app call it "MCP".
    var visionName: VNHumanHandPoseObservation.JointName {
        switch self {
        case .wrist: return .wrist
        case .thumbCMC: return .thumbCMC
        case .thumbMCP: return .thumbMP
        case .thumbIP: return .thumbIP
        case .thumbTip: return .thumbTip
        case .indexMCP: return .indexMCP
        case .indexPIP: return .indexPIP
        case .indexDIP: return .indexDIP
        case .indexTip: return .indexTip
        case .middleMCP: return .middleMCP
        case .middlePIP: return .middlePIP
        case .middleDIP: return .middleDIP
        case .middleTip: return .middleTip
        case .ringMCP: return .ringMCP
        case .ringPIP: return .ringPIP
        case .ringDIP: return .ringDIP
        case .ringTip: return .ringTip
        case .pinkyMCP: return .littleMCP
        case .pinkyPIP: return .littlePIP
        case .pinkyDIP: return .littleDIP
        case .pinkyTip: return .littleTip
        }
    }

    func fileStem(_ test: MDSTest) -> String { Joint.stem(csvName, test) }

    /// HAND_BONES, for drawing.
    static let bones: [(HandJoint, HandJoint)] = [
        (.wrist, .thumbCMC), (.thumbCMC, .thumbMCP), (.thumbMCP, .thumbIP), (.thumbIP, .thumbTip),
        (.wrist, .indexMCP), (.indexMCP, .indexPIP), (.indexPIP, .indexDIP), (.indexDIP, .indexTip),
        (.indexMCP, .middleMCP), (.middleMCP, .middlePIP), (.middlePIP, .middleDIP), (.middleDIP, .middleTip),
        (.middleMCP, .ringMCP), (.ringMCP, .ringPIP), (.ringPIP, .ringDIP), (.ringDIP, .ringTip),
        (.ringMCP, .pinkyMCP), (.wrist, .pinkyMCP),
        (.pinkyMCP, .pinkyPIP), (.pinkyPIP, .pinkyDIP), (.pinkyDIP, .pinkyTip),
    ]
}

/// HAND_ANGLES: three flexion angles per finger, measured at `vertex`
/// between the bones to `a` and `c`; 180 degrees is straight.
struct HandAngle {
    let vertex: HandJoint, a: HandJoint, c: HandJoint
    /// "index PIP angle", as csvout.write_angle names it.
    var csvName: String { "\(vertex.csvName) angle" }
    func fileStem(_ test: MDSTest) -> String { Joint.stem(csvName, test) }

    static let all: [HandAngle] = [
        HandAngle(vertex: .thumbCMC, a: .wrist, c: .thumbMCP),
        HandAngle(vertex: .thumbMCP, a: .thumbCMC, c: .thumbIP),
        HandAngle(vertex: .thumbIP, a: .thumbMCP, c: .thumbTip),
        HandAngle(vertex: .indexMCP, a: .wrist, c: .indexPIP),
        HandAngle(vertex: .indexPIP, a: .indexMCP, c: .indexDIP),
        HandAngle(vertex: .indexDIP, a: .indexPIP, c: .indexTip),
        HandAngle(vertex: .middleMCP, a: .wrist, c: .middlePIP),
        HandAngle(vertex: .middlePIP, a: .middleMCP, c: .middleDIP),
        HandAngle(vertex: .middleDIP, a: .middlePIP, c: .middleTip),
        HandAngle(vertex: .ringMCP, a: .wrist, c: .ringPIP),
        HandAngle(vertex: .ringPIP, a: .ringMCP, c: .ringDIP),
        HandAngle(vertex: .ringDIP, a: .ringPIP, c: .ringTip),
        HandAngle(vertex: .pinkyMCP, a: .wrist, c: .pinkyPIP),
        HandAngle(vertex: .pinkyPIP, a: .pinkyMCP, c: .pinkyDIP),
        HandAngle(vertex: .pinkyDIP, a: .pinkyPIP, c: .pinkyTip),
    ]
}

/// The hand tests' pipeline (3.4-3.6, 3.15, 3.16), after the web app's hand
/// profile:
///
/// - joints from Apple's hand-pose request, the hand on the test's side
///   (a = right, b = left), else the most confident hand;
/// - depth = the minimum valid reading in a 5x5 patch (confidence > 0): the
///   background is always farther than the hand (extract.py);
/// - **no background rejection** for hands: a hand held still is learned as
///   background and rejected (profiles.py measured 40.9% of samples lost);
/// - a 25 cm depth-extent limit instead: a hand is ~20 cm across, so a joint
///   more than 25 cm in depth from the hand's median is the wall behind a
///   fingertip and is dropped;
/// - no smoothing (the app's rule: tremor is the signal); a missing joint is
///   written as nan, never filled in.
@available(iOS 17.0, *)
final class HandProcessor {
    static let maxDepthExtent: Float = 0.25
    static let minimumJointConfidence: Float = 0.3
    /// A frame counts as tracked with at least this many of the 21 measured.
    static let minimumJoints = 12

    private(set) var resolvedFrameCount = 0
    private(set) var gapSampleCount = 0
    private(set) var droppedForExtent = 0
    private(set) var framesWithoutHand = 0
    private(set) var confidenceUsable: Double?
    private(set) var mapping: DepthMapping = .rotate90CW

    enum Progress { case pose(frame: Int, of: Int), measuring }

    func process(session: Session, manifest: SessionManifest,
                 onProgress: @escaping (Progress) -> Void) async throws {
        let test = manifest.test
        guard case .hand(let right) = test.kind else { return }
        let range = manifest.processedRange
        mapping = RecordingRotation.mapping(manifest.rotation)
        let geometry = FrameGeometry(manifest: manifest).with(mapping: mapping)
        let orientation = RecordingRotation.orientation(manifest.rotation)

        // 1. Hand pose over the kept part of the video.
        let points = try await detectHands(session: session, frameCount: manifest.frameCount,
                                           range: range, orientation: orientation,
                                           right: right, onProgress: onProgress)

        // 2. Depth for each landmark, then the extent check.
        onProgress(.measuring)
        let depths = try DepthReader(session: session, manifest: manifest)
        var positions: [HandJoint: [SIMD3<Float>]] = [:]
        HandJoint.allCases.forEach { positions[$0] = [] }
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

            var measured: [HandJoint: SIMD3<Float>] = [:]
            if let found = points[safe: i] ?? nil, let frame {
                var zs: [HandJoint: Float] = [:]
                for (joint, point) in found {
                    if let z = Self.minimumDepth(at: point, frame: frame, geometry: geometry) {
                        zs[joint] = z * manifest.depthScale
                    }
                }
                if zs.count >= 3 {
                    let median = zs.values.sorted()[zs.count / 2]
                    for (joint, z) in zs {
                        if abs(z - median) > Self.maxDepthExtent { droppedForExtent += 1; continue }
                        measured[joint] = geometry.unproject(found[joint]!, z: z)
                    }
                }
            } else {
                framesWithoutHand += 1
            }
            if measured.count >= Self.minimumJoints { resolvedFrameCount += 1 }
            for joint in HandJoint.allCases {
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
        try writeCSVs(session: session, positions: positions, frameRate: manifest.frameRate, test: test)
        try writeLandmarks2D(session: session, points: points)

        try? FileManager.default.removeItem(at: session.depthBinURL)
        try? FileManager.default.removeItem(at: session.confidenceBinURL)
    }

    /// Results and diagnostics into the manifest, as SessionProcessor.record does.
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
        if framesWithoutHand > 0 { reasons["no hand found"] = framesWithoutHand }
        manifest.rejectionSummary = reasons
        manifest.confidenceUsable = confidenceUsable
        manifest.captureWarning = SessionProcessor.captureWarning(confidenceUsable: confidenceUsable)
        manifest.depthMapping = mapping
        manifest.depthMappingUsedFallback = false
    }

    /// The minimum valid depth (metres) in the 5x5 patch around a landmark,
    /// counting only pixels with depth > 0 and confidence > 0 (extract.py).
    static func minimumDepth(at point: CGPoint, frame: DepthReader.FrameData,
                             geometry: FrameGeometry) -> Float? {
        let (px, py) = geometry.pixel(for: point)
        var best: UInt16 = .max
        for dy in -2...2 {
            for dx in -2...2 {
                let x = px + dx, y = py + dy
                guard x >= 0, x < geometry.width, y >= 0, y < geometry.height else { continue }
                let i = geometry.sourceIndex(x: x, y: y)
                guard i < frame.depth.count, frame.depth[i] > 0 else { continue }
                if i < frame.confidence.count, frame.confidence[i] == 0 { continue }
                best = Swift.min(best, frame.depth[i])
            }
        }
        return best == .max ? nil : Float(best) / 1000
    }

    // MARK: - Hand pose

    private func detectHands(session: Session, frameCount: Int, range: Range<Int>,
                             orientation: CGImagePropertyOrientation, right: Bool,
                             onProgress: @escaping (Progress) -> Void) async throws -> [[HandJoint: CGPoint]?] {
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

        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        var results: [[HandJoint: CGPoint]?] = []
        results.reserveCapacity(frameCount)
        while let sample = output.copyNextSampleBuffer() {
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            guard range.contains(results.count) else { results.append(nil); continue }
            let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: orientation, options: [:])
            try? handler.perform([request])
            results.append(Self.pick(request.results ?? [], right: right))
            if results.count % 10 == 0 { onProgress(.pose(frame: results.count, of: frameCount)) }
        }
        if reader.status == .failed, let error = reader.error { throw error }
        return results
    }

    /// The hand on the test's side if there is one, else the most confident;
    /// its confident points, origin top-left (Vision's is bottom-left).
    static func pick(_ hands: [VNHumanHandPoseObservation], right: Bool) -> [HandJoint: CGPoint]? {
        let side: VNChirality = right ? .right : .left
        guard let hand = hands.filter({ $0.chirality == side }).max(by: { $0.confidence < $1.confidence })
                ?? hands.max(by: { $0.confidence < $1.confidence }),
              let points = try? hand.recognizedPoints(.all) else { return nil }
        var out: [HandJoint: CGPoint] = [:]
        for joint in HandJoint.allCases {
            if let p = points[joint.visionName], p.confidence > minimumJointConfidence {
                out[joint] = CGPoint(x: p.location.x, y: 1 - p.location.y)
            }
        }
        return out.isEmpty ? nil : out
    }

    // MARK: - Output

    private func writeCSVs(session: Session, positions: [HandJoint: [SIMD3<Float>]],
                           frameRate: Double, test: MDSTest) throws {
        let dir = session.dataDir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fps = frameRate > 0 ? frameRate : 60
        func time(_ i: Int) -> String { String(format: "%.5f", Double(i) / fps) }
        func fmt(_ v: Float) -> String { v.isFinite ? String(format: "%.6f", v) : "nan" }

        for joint in HandJoint.allCases {
            let rows = positions[joint]!.enumerated().map { i, p in "\(time(i)),\(fmt(p.x)),\(fmt(p.y)),\(fmt(p.z))" }
            try (["time_s,x_m,y_m,z_m"] + rows).joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(joint.fileStem(test)).csv"), atomically: true, encoding: .utf8)
        }
        let n = positions[.wrist]!.count
        for spec in HandAngle.all {
            let rows = (0..<n).map { i -> String in
                let a = positions[spec.a]![i], v = positions[spec.vertex]![i], c = positions[spec.c]![i]
                let ok = [a, v, c].allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
                return "\(time(i)),\(fmt(ok ? AngleCalculator.degrees(a: a, vertex: v, c: c) : .nan))"
            }
            try (["time_s,angle_deg"] + rows).joined(separator: "\n")
                .write(to: dir.appendingPathComponent("\(spec.fileStem(test)).csv"), atomically: true, encoding: .utf8)
        }
    }

    /// The raw 2D landmarks, for diagnosis (as landmarks2d.csv is for bodies).
    private func writeLandmarks2D(session: Session, points: [[HandJoint: CGPoint]?]) throws {
        var rows = ["frame,joint,nx,ny"]
        for (i, found) in points.enumerated() {
            guard let found else { continue }
            for joint in HandJoint.allCases {
                if let p = found[joint] { rows.append(String(format: "%d,%@,%.6f,%.6f", i, joint.csvName, p.x, p.y)) }
            }
        }
        try rows.joined(separator: "\n").write(to: session.url.appendingPathComponent("hand_landmarks2d.csv"),
                                                atomically: true, encoding: .utf8)
    }
}

/// A processed hand recording read back from its CSVs, for the hand figure.
struct HandSeries {
    var positions: [HandJoint: [SIMD3<Float>]]
    var frameCount: Int
    var frameRate: Double

    static func load(session: Session, frameRate: Double) -> HandSeries? {
        var positions: [HandJoint: [SIMD3<Float>]] = [:]
        var count = 0
        for joint in HandJoint.allCases {
            let url = session.dataDir.appendingPathComponent("\(joint.fileStem(session.test)).csv")
            guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
            let rows = text.split(separator: "\n").dropFirst().map { line -> SIMD3<Float> in
                let f = line.split(separator: ",", omittingEmptySubsequences: false).dropFirst().map { Float($0) ?? .nan }
                return f.count >= 3 ? SIMD3<Float>(f[0], f[1], f[2]) : SIMD3<Float>(repeating: .nan)
            }
            positions[joint] = rows
            count = Swift.max(count, rows.count)
        }
        return count > 0 ? HandSeries(positions: positions, frameCount: count, frameRate: frameRate) : nil
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
