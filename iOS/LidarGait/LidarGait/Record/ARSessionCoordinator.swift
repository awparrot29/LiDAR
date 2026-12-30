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
    /// Why the last detection was discarded as background, if it was. Shown
    /// in the HUD so a bad camera placement is obvious while setting up.
    @Published var poseRejection: PoseValidator.Rejection?

    /// Empty-scene capture: the stage that runs before the subject steps in.
    enum BackgroundState: Equatable {
        case none
        case capturing(progress: Double)
        case ready(frames: Int, meanDistance: Float)

        var isCapturing: Bool { if case .capturing = self { return true }; return false }
        var isReady: Bool { if case .ready = self { return true }; return false }
    }
    @Published var backgroundState: BackgroundState = .none
    /// How far the phone has drifted from where the background was captured.
    /// The reference stops being meaningful if the camera moves.
    @Published var cameraDrift: Float = 0

    @Published private(set) var isRecording = false
    @Published private(set) var recordedFrames = 0
    @Published private(set) var elapsed: TimeInterval = 0

    /// Set from the calibration screen; carried into the session manifest and
    /// applied to every depth reading during processing.
    var depthScale: Float = 1.0

    /// How far away a detection may be before it is treated as background.
    var maxSubjectDistance: Float = 5.0 {
        didSet { poseTracker.validator.maxDistance = maxSubjectDistance }
    }

    /// Rotation lining the depth buffer up with Vision's landmarks. Seeded
    /// from whatever the last processed session measured, so the live overlay
    /// benefits from the same answer the post-hoc pass worked out.
    var depthMapping: DepthMapping = .rotate90CW

    private let delegateQueue = DispatchQueue(label: "com.awparrot29.LidarGait.arsession")
    private let poseTracker = LivePoseTracker()

    private var writer: FrameWriter?
    private var sessionURL: URL?
    private var recordingStart: TimeInterval?
    /// Live-preview checks made while recording, saved as live_quality.csv
    /// for the crop screen's suggestion. Main thread only.
    private var liveQuality: [LiveQualitySample] = []
    private var lastHUDUpdate: TimeInterval = 0
    /// Reused depth scratch for the live overlay, sized on the first frame.
    private var liveDepth: [UInt16] = []
    private var backgroundAccumulator: BackgroundAccumulator?
    private var background: BackgroundModel? {
        didSet { poseTracker.background = background }
    }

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

    // MARK: - Background

    /// Starts sampling the empty scene. The subject must be out of frame:
    /// anything standing here becomes part of the reference and would then be
    /// subtracted away during the walk.
    func captureBackground() {
        guard let frame = session.currentFrame,
              let depth = frame.smoothedSceneDepth ?? frame.sceneDepth else { return }
        let width = CVPixelBufferGetWidth(depth.depthMap)
        let height = CVPixelBufferGetHeight(depth.depthMap)
        background = nil
        cameraDrift = 0
        backgroundAccumulator = BackgroundAccumulator(width: width, height: height)
        backgroundState = .capturing(progress: 0)
    }

    func clearBackground() {
        backgroundAccumulator = nil
        background = nil
        cameraDrift = 0
        backgroundState = .none
    }

    // MARK: - Torch (self-timer countdown)

    /// Switches the rear torch, which faces the person being recorded while
    /// the screen faces away: LiDAR exists only on the back, so the screen's
    /// countdown is invisible from the walking spot. Goes through ARKit's own
    /// capture device, since ARKit owns the camera while the session runs.
    /// Returns false when the device won't allow it; the spoken countdown
    /// still works then.
    @discardableResult
    func setTorch(_ on: Bool, brightness: Float = 1) -> Bool {
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera,
              device.hasTorch, device.isTorchAvailable else { return false }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            if on {
                try device.setTorchModeOn(level: Swift.min(brightness, AVCaptureDevice.maxAvailableTorchLevel))
            } else {
                device.torchMode = .off
            }
            return true
        } catch {
            return false
        }
    }

    // MARK: - Recording

    func startRecording() {
        // Start with the torch off: it changes the scene's lighting.
        setTorch(false)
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
            intrinsics: frame.camera.intrinsics,
            background: background
        )

        do {
            writer = try FrameWriter(config: config)
            sessionURL = url
            recordingStart = frame.timestamp
            liveQuality = []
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
    /// The MDS-UPDRS test being recorded, chosen on the record screen;
    /// saved into the recording's session.json when it stops.
    var testID: String?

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
            manifest.backgroundCameraDrift = cameraDrift
            manifest.startedAt = Date().addingTimeInterval(-manifest.duration)
            manifest.testID = testID
            try SessionStore.write(manifest, to: url)
            // Not fatal if it fails: the crop screen just has no suggestion.
            try? LiveQualitySample.write(liveQuality, to: url)
            self.writer = nil
            self.sessionURL = nil
            return SessionStore.session(at: url)
        } catch {
            print("Failed to finalize recording: \(error)")
            // Unusable, and invisible in the list: don't let it fill the phone.
            try? FileManager.default.removeItem(at: url)
            self.writer = nil
            self.sessionURL = nil
            return nil
        }
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth else { return }

        // Size the scratch buffer on the first frame that carries depth.
        if liveDepth.count != CVPixelBufferGetWidth(depthData.depthMap)
                            * CVPixelBufferGetHeight(depthData.depthMap) {
            liveDepth = [UInt16](repeating: 0,
                                 count: CVPixelBufferGetWidth(depthData.depthMap)
                                      * CVPixelBufferGetHeight(depthData.depthMap))
        }

        // Empty-scene capture runs before anything else and before recording
        // is possible, so it never competes with the encoder for the frame.
        if let accumulator = backgroundAccumulator {
            copyDepthMillimetres(depthData.depthMap, into: &liveDepth)
            accumulator.add(liveDepth)

            if accumulator.isComplete {
                let model = accumulator.build(cameraTransform: frame.camera.transform)
                backgroundAccumulator = nil
                let mean = model.map(Self.meanDistance) ?? .nan
                DispatchQueue.main.async {
                    self.background = model
                    self.backgroundState = model == nil
                        ? .none
                        : .ready(frames: model!.frameCount, meanDistance: mean)
                }
            } else {
                let progress = accumulator.progress
                DispatchQueue.main.async { self.backgroundState = .capturing(progress: progress) }
            }
            return
        }

        // The reference only describes the room from where the phone stood.
        // Surfacing the drift lets the user put it back, or know not to trust
        // the subtraction.
        if let background {
            let drift = background.displacement(from: frame.camera.transform)
            if abs(drift - cameraDrift) > 0.01 {
                DispatchQueue.main.async { self.cameraDrift = drift }
            }
        }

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

        // Live skeleton for the overlay, throttled inside the tracker. The
        // preview runs through the same depth fusion and the same background
        // rejection as the post-hoc pass, so what the user sees on screen is
        // what will survive into the CSVs.
        if poseTracker.isDue(at: frame.timestamp) {
            // Which recorded frame this check describes (the one just
            // appended), so the crop suggestion lines up with the recording.
            let recordedIndex = writer.map { $0.frameCount - 1 }
            copyDepthMillimetres(depthData.depthMap, into: &liveDepth)
            let geometry = FrameGeometry(fx: frame.camera.intrinsics[0][0],
                                         fy: frame.camera.intrinsics[1][1],
                                         cx: frame.camera.intrinsics[2][0],
                                         cy: frame.camera.intrinsics[2][1],
                                         rgbWidth: CVPixelBufferGetWidth(frame.capturedImage),
                                         depthWidth: CVPixelBufferGetWidth(depthData.depthMap),
                                         depthHeight: CVPixelBufferGetHeight(depthData.depthMap),
                                         mapping: depthMapping)

            poseTracker.track(pixelBuffer: frame.capturedImage,
                              depth: liveDepth,
                              geometry: geometry,
                              depthScale: depthScale,
                              timestamp: frame.timestamp,
                              orientation: PoseExtractor.orientation(for: .portrait)) { [weak self] result in
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.livePose = result.points
                    self.isTrackingBody = !result.points.isEmpty
                    self.poseRejection = result.rejection
                    if self.isRecording, let recordedIndex, recordedIndex >= 0 {
                        let status: LiveQualitySample.Status
                        switch result.rejection {
                        case nil where !result.points.isEmpty: status = .ok
                        case nil:                              status = .noBody
                        case .tooClose?:                       status = .tooClose
                        default:                               status = .rejected
                        }
                        self.liveQuality.append(LiveQualitySample(frame: recordedIndex,
                                                                  jointsInView: result.jointsInView,
                                                                  distance: result.distance,
                                                                  status: status))
                    }
                }
            }
        }

        // HUD stats are cosmetic; ~10 Hz is plenty and the full-map scan is
        // too expensive to run every frame while recording.
        guard frame.timestamp - lastHUDUpdate >= 0.1 else { return }
        lastHUDUpdate = frame.timestamp

        // While recording, the frame budget belongs to the encoder. The
        // colorized thumbnail allocates a full RGBA bitmap and is decoration.
        let stats = Self.depthStatistics(depthData.depthMap)
        let centre = Self.centreDepth(depthData.depthMap)
        let thumbnail = isRecording
            ? nil
            : Self.colorize(depthData.depthMap, min: stats.min, max: stats.max)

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

    /// Mean of the measured reference distances, for the "background ready"
    /// readout. Unmeasured pixels are skipped rather than counted as zero.
    private static func meanDistance(_ model: BackgroundModel) -> Float {
        var sum: Double = 0
        var count = 0
        for mm in model.reference where mm > 0 {
            sum += Double(mm)
            count += 1
        }
        return count > 0 ? Float(sum / Double(count)) / 1000 : .nan
    }

    // MARK: - Depth math

    /// Float32 metres -> UInt16 millimetres, the same conversion FrameWriter
    /// applies, so the live overlay and the recording agree to the millimetre.
    private func copyDepthMillimetres(_ pixelBuffer: CVPixelBuffer, into out: inout [UInt16]) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard out.count >= width * height else { return }

        for y in 0..<height {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for x in 0..<width {
                let metres = row[x]
                let mm = (metres.isFinite && metres > 0) ? metres * 1000 : 0
                out[y * width + x] = UInt16(Swift.min(Swift.max(mm, 0), 65535))
            }
        }
    }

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
