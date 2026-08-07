import ARKit
import SwiftUI
import Combine

/// Owns the ARKit session, turns on LiDAR scene-depth capture, and publishes
/// per-frame depth statistics + a colorized depth thumbnail for the HUD.
///
/// M1 scope only: prove LiDAR is streaming on the device. No pose extraction,
/// no recording yet — see PoseExtractor.swift (M2) and FrameWriter.swift (M3).
final class ARSessionCoordinator: NSObject, ObservableObject, ARSessionDelegate {

    let session = ARSession()

    @Published var isLiDARAvailable = true
    @Published var depthMin: Float = .nan
    @Published var depthMax: Float = .nan
    @Published var depthMean: Float = .nan
    @Published var frameCount: Int = 0
    @Published var depthThumbnail: UIImage?

    override init() {
        super.init()
        session.delegate = self
    }

    func start() {
        let config = ARWorldTrackingConfiguration()

        guard ARWorldTrackingConfiguration.supportsFrameSemantics([.sceneDepth, .smoothedSceneDepth]) else {
            // No LiDAR on this device. Per the handoff doc: if this fails on
            // Alex's phone, the whole plan needs rethinking before writing
            // any more code.
            isLiDARAvailable = false
            return
        }
        isLiDARAvailable = true
        config.frameSemantics = [.sceneDepth, .smoothedSceneDepth]

        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            config.sceneReconstruction = .mesh
        }

        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func stop() {
        session.pause()
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth else { return }
        let stats = Self.depthStatistics(depthData.depthMap)
        let thumbnail = Self.colorize(depthData.depthMap, min: stats.min, max: stats.max)

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.depthMin = stats.min
            self.depthMax = stats.max
            self.depthMean = stats.mean
            self.frameCount += 1
            if let thumbnail {
                self.depthThumbnail = thumbnail
            }
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        print("ARSession failed: \(error.localizedDescription)")
    }

    // MARK: - Depth math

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

    /// Renders the depth map as a small colorized (jet-style) thumbnail:
    /// blue = near, red = far. Uses a CGContext-owned buffer so the
    /// resulting CGImage doesn't outlive memory we manage ourselves.
    private static func colorize(_ depthMap: CVPixelBuffer, min: Float, max: Float) -> UIImage? {
        guard min.isFinite, max.isFinite, max > min else { return nil }
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        guard let base = CVPixelBufferGetBaseAddress(depthMap) else { return nil }

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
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
                pixels[i] = r
                pixels[i + 1] = g
                pixels[i + 2] = b
                pixels[i + 3] = 255
            }
        }

        return context.makeImage().map(UIImage.init(cgImage:))
    }

    /// Cheap jet-style colormap: blue (near) → green → red (far).
    private static func jet(_ t: Float) -> (UInt8, UInt8, UInt8) {
        let r = Swift.min(Swift.max(1.5 - abs(4 * t - 3), 0), 1)
        let g = Swift.min(Swift.max(1.5 - abs(4 * t - 2), 0), 1)
        let b = Swift.min(Swift.max(1.5 - abs(4 * t - 1), 0), 1)
        return (UInt8(r * 255), UInt8(g * 255), UInt8(b * 255))
    }
}
