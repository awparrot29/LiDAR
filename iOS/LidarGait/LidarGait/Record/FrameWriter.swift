import Foundation
import ARKit
import AVFoundation
import CoreVideo
import ImageIO
import UniformTypeIdentifiers

/// Writes a Stray-Scanner-compatible session bundle.
///
/// Capture-time work is kept deliberately cheap: rgb frames go straight into
/// the hardware H.264 encoder, and depth/confidence are appended to flat
/// binary files. The expensive conversion to per-frame PNGs happens in
/// `finalize()` after the user hits Stop. Encoding PNGs at 60 fps during a
/// walk would drop frames, and a dropped frame mid-walk is unrecoverable
/// where a slow post-process is merely inconvenient.
///
/// Two ARKit rules this file exists to respect:
///   * **Never retain `ARFrame`.** ARKit holds a small pool in flight and
///     holding frames stalls the session. Everything needed is copied out
///     inside the delegate callback and the frame is released.
///   * **rgb and depth indices must stay in lockstep.** The Python pipeline
///     pairs `depth/NNNNNN.png` with the Nth video frame by position. If the
///     encoder isn't ready we drop the *whole* frame, depth included, rather
///     than letting the two sequences drift apart.
final class FrameWriter {

    struct Config {
        let url: URL
        let rgbSize: CGSize
        let depthWidth: Int
        let depthHeight: Int
        let intrinsics: simd_float3x3
        /// Empty-scene reference captured before this recording, if any.
        let background: BackgroundModel?
    }

    private let config: Config
    private let queue = DispatchQueue(label: "com.awparrot29.LidarGait.writer", qos: .userInitiated)

    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?

    private var depthHandle: FileHandle?
    private var confidenceHandle: FileHandle?
    /// Stray Scanner's header, so the web app reads the file the same way.
    private var imuRows: [String] = ["timestamp, a_x, a_y, a_z"]

    private(set) var frameCount = 0
    private(set) var droppedFrames = 0
    private var firstTimestamp: TimeInterval?
    private var lastTimestamp: TimeInterval?

    /// Scratch buffer reused every frame so the capture path does no
    /// per-frame heap allocation.
    private var depthScratch: [UInt16]
    private var confidenceScratch: [UInt8]

    init(config: Config) throws {
        self.config = config
        self.depthScratch = [UInt16](repeating: 0, count: config.depthWidth * config.depthHeight)
        self.confidenceScratch = [UInt8](repeating: 0, count: config.depthWidth * config.depthHeight)

        let fm = FileManager.default
        try fm.createDirectory(at: config.url, withIntermediateDirectories: true)

        try startVideoWriter()

        let depthBin = config.url.appendingPathComponent("depth.bin")
        let confBin = config.url.appendingPathComponent("confidence.bin")
        fm.createFile(atPath: depthBin.path, contents: nil)
        fm.createFile(atPath: confBin.path, contents: nil)
        depthHandle = try FileHandle(forWritingTo: depthBin)
        confidenceHandle = try FileHandle(forWritingTo: confBin)

        try writeCameraMatrix()
        try config.background?.write(to: config.url.appendingPathComponent("background.bin"))
    }

    // MARK: - Capture path

    /// Called from the ARSession delegate. Copies what it needs and returns;
    /// the ARFrame is not retained past this call.
    func append(frame: ARFrame) {
        guard let depth = frame.smoothedSceneDepth ?? frame.sceneDepth,
              let adaptor, let videoInput, writer?.status == .writing else { return }

        // Encoder backpressure: skip the whole frame so rgb and depth stay
        // index-aligned. Losing a frame is fine; losing alignment is not.
        guard videoInput.isReadyForMoreMediaData else {
            droppedFrames += 1
            return
        }

        if firstTimestamp == nil {
            firstTimestamp = frame.timestamp
        }
        let elapsed = frame.timestamp - (firstTimestamp ?? frame.timestamp)
        let time = CMTime(seconds: elapsed, preferredTimescale: 1_000_000)

        guard adaptor.append(frame.capturedImage, withPresentationTime: time) else {
            droppedFrames += 1
            return
        }

        copyDepth(depth.depthMap, into: &depthScratch)
        if let confidenceMap = depth.confidenceMap {
            copyConfidence(confidenceMap, into: &confidenceScratch)
        } else {
            // No confidence map: mark every pixel usable. pipelandmark.py
            // treats confidence > 0 as trustworthy.
            for i in confidenceScratch.indices { confidenceScratch[i] = 2 }
        }

        // Gravity in the phone's own frame, in m/s², as Stray Scanner's
        // accelerometer column reads at rest (about -9.8 on y when held
        // upright in portrait). The web app's sessiongeom.py decides portrait
        // vs landscape from which in-plane axis carries it.
        //
        // Until 2026-11-26 this wrote camera.transform.columns.2, the
        // direction the camera faces: no roll in it, so the web app read every
        // iPhone recording as landscape.
        //
        // ARKit's camera axes on the phone (ARCamera.transform docs): x from
        // the top toward the bottom (= phone -y), z out of the screen
        // (= phone +z), y = phone +x. Gravity in camera axes is
        // -(c0.y, c1.y, c2.y) for camera axes c0...c2 in the gravity-aligned
        // world; re-expressed in the phone's axes that is (-c1.y, c0.y, -c2.y).
        let a = DeviceGravity.accelerometer(cameraTransform: frame.camera.transform)
        let imuRow = String(format: "%.6f, %.6f, %.6f, %.6f", frame.timestamp, a.x, a.y, a.z)

        let depthBytes = depthScratch.withUnsafeBufferPointer { Data(buffer: $0) }
        let confBytes = confidenceScratch.withUnsafeBufferPointer { Data(buffer: $0) }

        frameCount += 1
        lastTimestamp = frame.timestamp

        queue.async { [weak self] in
            guard let self else { return }
            try? self.depthHandle?.write(contentsOf: depthBytes)
            try? self.confidenceHandle?.write(contentsOf: confBytes)
            self.imuRows.append(imuRow)
        }
    }

    /// ARKit hands depth as Float32 metres. Stray Scanner's PNGs are 16-bit
    /// millimetres, which is why M1's "depth reads ~0.3 against a laptop at
    /// 0.3 m" mattered — it confirmed the unit and therefore this x1000.
    private func copyDepth(_ pixelBuffer: CVPixelBuffer, into out: inout [UInt16]) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)

        for y in 0..<Swift.min(height, config.depthHeight) {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for x in 0..<Swift.min(width, config.depthWidth) {
                let metres = row[x]
                let mm = (metres.isFinite && metres > 0) ? metres * 1000 : 0
                out[y * config.depthWidth + x] = UInt16(Swift.min(Swift.max(mm, 0), 65535))
            }
        }
    }

    private func copyConfidence(_ pixelBuffer: CVPixelBuffer, into out: inout [UInt8]) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)

        for y in 0..<Swift.min(height, config.depthHeight) {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt8.self)
            for x in 0..<Swift.min(width, config.depthWidth) {
                out[y * config.depthWidth + x] = row[x]
            }
        }
    }

    // MARK: - Setup

    private func startVideoWriter() throws {
        let writer = try AVAssetWriter(outputURL: config.url.appendingPathComponent("rgb.mp4"),
                                       fileType: .mp4)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: Int(config.rgbSize.width),
            AVVideoHeightKey: Int(config.rgbSize.height),
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true

        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String:
                    Int(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
                kCVPixelBufferWidthKey as String: Int(config.rgbSize.width),
                kCVPixelBufferHeightKey as String: Int(config.rgbSize.height),
            ]
        )

        guard writer.canAdd(input) else { throw WriterError.cannotAddVideoInput }
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)

        self.writer = writer
        self.videoInput = input
        self.adaptor = adaptor
    }

    /// 3x3 intrinsics for the *native* RGB frame, one matrix for the whole
    /// session. sessiongeom.py reads it with `np.loadtxt` and indexes
    /// `[0,0]`, `[0,2]`, `[1,2]`, then rescales to the depth resolution
    /// itself — so this must be at RGB scale, not depth scale.
    private func writeCameraMatrix() throws {
        let k = config.intrinsics
        let rows = (0..<3).map { r in
            (0..<3).map { c in String(format: "%.6f", k[c][r]) }.joined(separator: ",")
        }
        try rows.joined(separator: "\n").write(to: config.url.appendingPathComponent("camera_matrix.csv"),
                                               atomically: true, encoding: .utf8)
    }

    // MARK: - Finalize

    /// Closes the video file, flushes the flat buffers, then expands them
    /// into the per-frame PNGs the Python pipeline expects.
    func finalize() async throws -> SessionManifest {
        videoInput?.markAsFinished()
        await writer?.finishWriting()
        // A video that didn't close properly can't be opened again.
        guard frameCount > 0, let writer, writer.status == .completed else { throw WriterError.videoNotSaved }

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            queue.async { [weak self] in
                guard let self else { return cont.resume() }
                do {
                    try self.depthHandle?.close()
                    try self.confidenceHandle?.close()
                    try self.imuRows.joined(separator: "\n")
                        .write(to: self.config.url.appendingPathComponent("imu.csv"),
                               atomically: true, encoding: .utf8)
                    cont.resume()
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }

        try expandDepthPNGs()

        let duration = (lastTimestamp ?? 0) - (firstTimestamp ?? 0)
        let rate = duration > 0 ? Double(frameCount) / duration : 60
        let k = config.intrinsics

        return SessionManifest(
            id: config.url.lastPathComponent,
            startedAt: Date(),
            duration: duration,
            frameCount: frameCount,
            frameRate: rate,
            depthWidth: config.depthWidth,
            depthHeight: config.depthHeight,
            rgbWidth: Int(config.rgbSize.width),
            rgbHeight: Int(config.rgbSize.height),
            fx: k[0][0], fy: k[1][1], cx: k[2][0], cy: k[2][1],
            processedAt: nil,
            depthScale: 1.0,
            hasBackground: config.background != nil,
            backgroundFrameCount: config.background?.frameCount ?? 0,
            droppedFrames: droppedFrames
        )
    }

    /// depth.bin / confidence.bin -> depth/NNNNNN.png + confidence/NNNNNN.png.
    /// Streams a frame at a time so a long walk doesn't hold the whole
    /// capture in memory.
    private func expandDepthPNGs() throws {
        let fm = FileManager.default
        let depthDir = config.url.appendingPathComponent("depth")
        let confDir = config.url.appendingPathComponent("confidence")
        try fm.createDirectory(at: depthDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: confDir, withIntermediateDirectories: true)

        let pixels = config.depthWidth * config.depthHeight
        let depthFrameBytes = pixels * MemoryLayout<UInt16>.size

        let depthIn = try FileHandle(forReadingFrom: config.url.appendingPathComponent("depth.bin"))
        let confIn = try FileHandle(forReadingFrom: config.url.appendingPathComponent("confidence.bin"))
        defer { try? depthIn.close(); try? confIn.close() }

        for i in 0..<frameCount {
            let name = String(format: "%06d.png", i)

            guard let dData = try depthIn.read(upToCount: depthFrameBytes), dData.count == depthFrameBytes
            else { break }
            try PNG.writeGray16(dData, width: config.depthWidth, height: config.depthHeight,
                                to: depthDir.appendingPathComponent(name))

            if let cData = try confIn.read(upToCount: pixels), cData.count == pixels {
                try PNG.writeGray8(cData, width: config.depthWidth, height: config.depthHeight,
                                   to: confDir.appendingPathComponent(name))
            }
        }

        // depth.bin/confidence.bin stay for now: SessionProcessor reads its
        // depth straight out of them rather than decoding the PNGs back, and
        // deletes them once the CSVs are written. The PNGs are the archive
        // format; the bins are just the fast path into our own pipeline.
    }

    enum WriterError: Error {
        case cannotAddVideoInput
        case pngEncodeFailed
        case videoNotSaved
    }
}

/// Minimal PNG encoders. 16-bit grayscale is what Stray Scanner writes for
/// depth and what `cv2.imread(..., IMREAD_UNCHANGED)` expects to get back.
enum PNG {

    static func writeGray16(_ data: Data, width: Int, height: Int, to url: URL) throws {
        // PNG stores 16-bit samples big-endian; ARKit gave us host order.
        var swapped = Data(count: data.count)
        data.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            swapped.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                let s = src.bindMemory(to: UInt16.self)
                let d = dst.bindMemory(to: UInt16.self)
                for i in 0..<s.count { d[i] = s[i].bigEndian }
            }
        }

        try write(swapped, width: width, height: height,
                  bitsPerComponent: 16, bitsPerPixel: 16,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
                      .union(.byteOrder16Big),
                  to: url)
    }

    static func writeGray8(_ data: Data, width: Int, height: Int, to url: URL) throws {
        try write(data, width: width, height: height,
                  bitsPerComponent: 8, bitsPerPixel: 8,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                  to: url)
    }

    private static func write(_ data: Data, width: Int, height: Int,
                              bitsPerComponent: Int, bitsPerPixel: Int,
                              bitmapInfo: CGBitmapInfo, to url: URL) throws {
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(width: width, height: height,
                                  bitsPerComponent: bitsPerComponent,
                                  bitsPerPixel: bitsPerPixel,
                                  bytesPerRow: width * (bitsPerPixel / 8),
                                  space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: bitmapInfo,
                                  provider: provider, decode: nil,
                                  shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { throw FrameWriter.WriterError.pngEncodeFailed }

        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw FrameWriter.WriterError.pngEncodeFailed }
    }
}
