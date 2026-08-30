import ARKit
import SwiftUI
import Combine

/// Owns the ARKit session: LiDAR configuration, the live skeleton preview,
/// the recording pump, and the depth readout the calibration screen uses.
///
/// Delegate callbacks run on a dedicated serial queue rather than the main
/// thread — at 60 fps this path copies a depth map and feeds the H.264
/// encoder, and doing that on the main thread makes the UI stutter and
/// ARKit drop frames. Everything published back to SwiftUI hops to main.
@available(iOS 17.0, *)
final class ARSessionCoordinator: NSObject, ObservableObject, ARSessionDelegate {

    let session = ARSession()

    @Published var isLiDARAvailable = true
    @Published var depthMin: Float = .nan
    @Published var depthMax: Float = .nan
    @Published var depthMean: Float = .nan
    @Published var centreDepth: Float = .nan
    @Published var frameCount: Int = 0
    @Published var depthThumbnail: UIImage?

    /// Live skeleton, normalized to the upright preview frame. Preview only —
    /// never written to disk. The saved joints come from the post-hoc pass.
    @Published var livePose: [Joint: CGPoint] = [:]
    @Published var isTrackingBody = false

    @Published private(set) var isRecording = false
    @Published private(set) var recordedFrames = 0
    @Published private(set) var elapsed: TimeInterval = 0

    /// Set from the calibration screen; carried into the session manifest and
    /// applied to every depth reading during processing.
    var depthScale: Float = 1.0

    private let delegateQueue = DispatchQueue(label: "com.awparrot29.LidarGait.arsession")
    private let poseTracker = LivePoseTracker()

    private var writer: FrameWriter?
    private var sessionURL: URL?
    private var recordingStart: TimeInterval?
    private var lastHUDUpdate: TimeInterval = 0

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = delegateQueue
    }

    func start() {
        let config = ARWorldTrackingConfiguration()

        guard ARWorldTrackingConfiguration.supportsFrameSemantics([.sceneDepth, .smoothedSceneDepth]) else {
            // No LiDAR on this device. The app has nothing useful to offer
            // without it — there is no degraded mode worth shipping.
            DispatchQueue.main.async { self.isLiDARAvailable = false }
            return
        }
        DispatchQueue.main.async { self.isLiDARAvailable = true }
        config.frameSemantics = [.sceneDepth, .smoothedSceneDepth]

        // Prefer the highest frame rate the device offers: gait cycles are
        // fast and temporal resolution is what the analysis is short of.
        if let format = ARWorldTrackingConfiguration.supportedVideoFormats
            .max(by: { $0.framesPerSecond < $1.framesPerSecond }) {
            config.videoFormat = format
        }

        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func stop() {
        session.pause()
    }

    // MARK: - Recording

    func startRecording() {
        guard !isRecording, let frame = session.currentFrame else { return }

        let url = SessionStore.newSessionURL()
        let rgbSize = CGSize(width: CVPixelBufferGetWidth(frame.capturedImage),
                             height: CVPixelBufferGetHeight(frame.capturedImage))
        guard let depth = frame.smoothedSceneDepth ?? frame.sceneDepth else { return }

        let config = FrameWriter.Config(
            url: url,
            rgbSize: rgbSize,
            depthWidth: CVPixelBufferGetWidth(depth.depthMap),
            depthHeight: CVPixelBufferGetHeight(depth.depthMap),
            intrinsics: frame.camera.intrinsics
        )

        do {
            writer = try FrameWriter(config: config)
            sessionURL = url
            recordingStart = frame.timestamp
            recordedFrames = 0
            elapsed = 0
            isRecording = true
        } catch {
            print("Failed to start recording: \(error)")
        }
    }

    /// Stops capture and returns the finished session, ready for the
    /// post-hoc pose pass.
    ///
    /// The writer is detached on the delegate queue before anything else
    /// touches it. Clearing a flag on the main thread wouldn't be enough:
    /// a frame callback already past the check would go on appending into
    /// an asset writer that is being finalized, and depth.bin would end up
    /// one frame longer than the count in the manifest — which silently
    /// misaligns every depth lookup after it.
    func stopRecording() async -> Session? {
        guard isRecording, let url = sessionURL else { return nil }
        isRecording = false

        var detached: FrameWriter?
        delegateQueue.sync {
            detached = self.writer
            self.writer = nil
        }
        guard let writer = detached else { return nil }

        do {
            var manifest = try await writer.finalize()
            manifest.depthScale = depthScale
            manifest.startedAt = Date().addingTimeInterval(-manifest.duration)
            try SessionStore.write(manifest, to: url)
            self.writer = nil
            self.sessionURL = nil
            return SessionStore.session(at: url)
        } catch {
            print("Failed to finalize recording: \(error)")
            self.writer = nil
            self.sessionURL = nil
            return nil
        }
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth else { return }

        // Recording first: it is the only part of this callback that must
        // not miss a frame.
        if let writer {
            writer.append(frame: frame)
            let count = writer.frameCount
            let since = frame.timestamp - (recordingStart ?? frame.timestamp)
            DispatchQueue.main.async {
                self.recordedFrames = count
                self.elapsed = since
            }
        }

        // Live skeleton for the overlay, throttled inside the tracker.
        let orientation = PoseExtractor.orientation(for: .portrait)
        poseTracker.track(pixelBuffer: frame.capturedImage,
                          timestamp: frame.timestamp,
                          orientation: orientation) { [weak self] points in
            DispatchQueue.main.async {
                self?.livePose = points
                self?.isTrackingBody = !points.isEmpty
            }
        }

        // HUD stats are cosmetic; ~10 Hz is plenty and the full-map scan is
        // too expensive to run every frame while recording.
        guard frame.timestamp - lastHUDUpdate >= 0.1 else { return }
        lastHUDUpdate = frame.timestamp

        let stats = Self.depthStatistics(depthData.depthMap)
        let centre = Self.centreDepth(depthData.depthMap)
        let thumbnail = Self.colorize(depthData.depthMap, min: stats.min, max: stats.max)

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.depthMin = stats.min
            self.depthMax = stats.max
            self.depthMean = stats.mean
            self.centreDepth = centre
            self.frameCount += 1
            if let thumbnail { self.depthThumbnail = thumbnail }
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        print("ARSession failed: \(error.localizedDescription)")
    }

    // MARK: - Depth math

    /// Median depth over a small patch at the centre of the frame. The
    /// calibration screen compares this against a known tape-measured
    /// distance; a median rather than a mean so one stray sample off an
    /// edge doesn't drag the reading.
    private static func centreDepth(_ depthMap: CVPixelBuffer, patch: Int = 9) -> Float {
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        guard let base = CVPixelBufferGetBaseAddress(depthMap) else { return .nan }

        var samples: [Float] = []
        let half = patch / 2
        for y in (height / 2 - half)...(height / 2 + half) {
            guard y >= 0, y < height else { continue }
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for x in (width / 2 - half)...(width / 2 + half) {
                guard x >= 0, x < width else { continue }
                let v = row[x]
                if v.isFinite, v > 0 { samples.append(v) }
            }
        }
        guard !samples.isEmpty else { return .nan }
        samples.sort()
        return samples[samples.count / 2]
    }

    private static func depthStatistics(_ depthMap: CVPixelBuffer) -> (min: Float, max: Float, mean: Float) {
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        guard let base = CVPixelBufferGetBaseAddress(depthMap) else { return (.nan, .nan, .nan) }

        var minV: Float = .greatestFiniteMagnitude
        var maxV: Float = -.greatestFiniteMagnitude
        var sum: Double = 0
        var count = 0

        for y in 0..<height {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for x in 0..<width {
                let v = row[x]
                guard v.isFinite, v > 0 else { continue }
                minV = Swift.min(minV, v)
                maxV = Swift.max(maxV, v)
                sum += Double(v)
                count += 1
            }
        }

        guard count > 0 else { return (.nan, .nan, .nan) }
        return (minV, maxV, Float(sum / Double(count)))
    }

    /// Colorized depth thumbnail for the HUD: blue = near, red = far.
    private static func colorize(_ depthMap: CVPixelBuffer, min: Float, max: Float) -> UIImage? {
        guard min.isFinite, max.isFinite, max > min else { return nil }
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        guard let base = CVPixelBufferGetBaseAddress(depthMap) else { return nil }

        guard let context = CGContext(
            data: nil, width: width, height: height,
            bitsPerComponent: 8, bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ), let buffer = context.data else { return nil }

        let pixels = buffer.bindMemory(to: UInt8.self, capacity: width * height * 4)
        let range = max - min

        for y in 0..<height {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for x in 0..<width {
                let v = row[x]
                let t: Float = (v.isFinite && v > 0) ? Swift.min(Swift.max((v - min) / range, 0), 1) : 0
                let (r, g, b) = jet(t)
                let i = (y * width + x) * 4
                pixels[i] = r; pixels[i + 1] = g; pixels[i + 2] = b; pixels[i + 3] = 255
            }
        }

        return context.makeImage().map(UIImage.init(cgImage:))
    }

    private static func jet(_ t: Float) -> (UInt8, UInt8, UInt8) {
        let r = Swift.min(Swift.max(1.5 - abs(4 * t - 3), 0), 1)
        let g = Swift.min(Swift.max(1.5 - abs(4 * t - 2), 0), 1)
        let b = Swift.min(Swift.max(1.5 - abs(4 * t - 1), 0), 1)
        return (UInt8(r * 255), UInt8(g * 255), UInt8(b * 255))
    }
}
