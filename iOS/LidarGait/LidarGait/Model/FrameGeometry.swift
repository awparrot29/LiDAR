import Foundation
import simd
import CoreGraphics

/// How the natively-landscape depth buffer has to be turned to line up with
/// the upright frame Vision reports landmarks in.
///
/// This used to be hardcoded to one 90-degree rotation, reasoned out from
/// Apple's orientation documentation. It was wrong, and the failure was
/// quiet: landmark depths were sampled from the wrong pixel, so 83% of
/// lookups hit an invalid pixel and the survivors carried a depth unrelated
/// to the joint (correlation with Vision's own estimate: 0.12). Downstream
/// that showed up as a stick figure frozen for seconds at a time.
///
/// It is now measured per session rather than assumed — see GeometryResolver.
enum DepthMapping: String, Codable, CaseIterable {
    case rotate90CW
    case rotate90CCW
    case identity
    case rotate180

    /// True when the rotation swaps the buffer's width and height.
    var swapsAxes: Bool { self == .rotate90CW || self == .rotate90CCW }

    /// Upright-frame pixel -> (column, row) in the native depth buffer.
    func source(x: Int, y: Int, nativeWidth w: Int, nativeHeight h: Int) -> (Int, Int) {
        switch self {
        case .rotate90CW:  return (y, h - 1 - x)
        case .rotate90CCW: return (w - 1 - y, x)
        case .identity:    return (x, y)
        case .rotate180:   return (w - 1 - x, h - 1 - y)
        }
    }
}

/// The frame the analysis works in, after standing a portrait recording up.
///
/// Mirrors sessiongeom.py, including the axis swap a 90-degree rotation
/// forces on the camera matrix. If these two disagree the CSVs stop being
/// comparable, which is the whole point of the bundle format.
struct FrameGeometry {
    let width: Int
    let height: Int
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let mapping: DepthMapping
    let depthWidth: Int
    let depthHeight: Int

    /// Unscaled intrinsics as the camera reported them, kept so a different
    /// rotation can be derived without the caller re-supplying them.
    private let native: (fx: Float, fy: Float, cx: Float, cy: Float, rgbWidth: Int)

    init(manifest: SessionManifest) {
        self.init(fx: manifest.fx, fy: manifest.fy, cx: manifest.cx, cy: manifest.cy,
                  rgbWidth: manifest.rgbWidth,
                  depthWidth: manifest.depthWidth, depthHeight: manifest.depthHeight,
                  mapping: manifest.depthMapping)
    }

    /// Intrinsics come in at native RGB scale; both axes shrink by the same
    /// factor down to the depth resolution (1920->256 and 1440->192 are both
    /// 1/7.5). Shared by the live overlay and the post-hoc pass so that what
    /// the user sees on screen is measured the same way as what gets saved.
    init(fx nfx: Float, fy nfy: Float, cx ncx: Float, cy ncy: Float,
         rgbWidth: Int, depthWidth dw: Int, depthHeight dh: Int,
         mapping: DepthMapping) {
        let scale = Float(dw) / Float(rgbWidth)
        let sfx = nfx * scale, sfy = nfy * scale
        let scx = ncx * scale, scy = ncy * scale

        depthWidth = dw
        depthHeight = dh
        self.mapping = mapping
        native = (nfx, nfy, ncx, ncy, rgbWidth)

        if mapping.swapsAxes {
            width = dh
            height = dw
            fx = sfy
            fy = sfx
            // ROTATE_90_CLOCKWISE maps (u, v) -> (H - 1 - v, u): the axes swap
            // and the principal point moves with them.
            cx = mapping == .rotate90CW ? Float(dh - 1) - scy : scy
            cy = mapping == .rotate90CW ? scx : Float(dw - 1) - scx
        } else {
            width = dw
            height = dh
            fx = sfx
            fy = sfy
            cx = mapping == .identity ? scx : Float(dw - 1) - scx
            cy = mapping == .identity ? scy : Float(dh - 1) - scy
        }
    }

    /// Same camera, different rotation — for the resolver's trials.
    func with(mapping: DepthMapping) -> FrameGeometry {
        FrameGeometry(fx: native.fx, fy: native.fy, cx: native.cx, cy: native.cy,
                      rgbWidth: native.rgbWidth,
                      depthWidth: depthWidth, depthHeight: depthHeight,
                      mapping: mapping)
    }

    /// Flat index into the native depth buffer for an upright-frame pixel.
    func sourceIndex(x: Int, y: Int) -> Int {
        let (u, v) = mapping.source(x: x, y: y, nativeWidth: depthWidth, nativeHeight: depthHeight)
        return Swift.min(Swift.max(v, 0), depthHeight - 1) * depthWidth
             + Swift.min(Swift.max(u, 0), depthWidth - 1)
    }

    /// Upright-frame pixel for a normalized landmark.
    func pixel(for point: CGPoint) -> (x: Int, y: Int) {
        let px = Int((Double(point.x) * Double(width)).rounded())
        let py = Int((Double(point.y) * Double(height)).rounded())
        return (Swift.min(Swift.max(px, 0), width - 1),
                Swift.min(Swift.max(py, 0), height - 1))
    }

    /// Median depth in metres over a small patch around the landmark.
    ///
    /// Single-pixel sampling was throwing away most frames: a landmark that
    /// lands one pixel off the body edge reads the wall behind it or an
    /// invalid zero, and Vision's landmarks are routinely that close to the
    /// silhouette. A patch median tolerates that without smearing the
    /// subject into the background the way a mean would.
    func depth(at point: CGPoint, in depth: [UInt16], confidence: [UInt8]?,
               patch: Int = 2) -> Float? {
        let (px, py) = pixel(for: point)
        var samples: [UInt16] = []
        samples.reserveCapacity((patch * 2 + 1) * (patch * 2 + 1))

        for dy in -patch...patch {
            for dx in -patch...patch {
                let x = px + dx, y = py + dy
                guard x >= 0, x < width, y >= 0, y < height else { continue }
                let i = sourceIndex(x: x, y: y)
                guard i < depth.count, depth[i] > 0 else { continue }
                // Low-confidence LiDAR samples are skipped when there is
                // anything better in the patch, but a patch that is entirely
                // low-confidence still yields a value — dropping the joint
                // outright is what produced the frozen skeleton.
                if let confidence, i < confidence.count, confidence[i] == 0 { continue }
                samples.append(depth[i])
            }
        }

        if samples.isEmpty {
            for dy in -patch...patch {
                for dx in -patch...patch {
                    let x = px + dx, y = py + dy
                    guard x >= 0, x < width, y >= 0, y < height else { continue }
                    let i = sourceIndex(x: x, y: y)
                    guard i < depth.count, depth[i] > 0 else { continue }
                    samples.append(depth[i])
                }
            }
        }
        guard !samples.isEmpty else { return nil }

        samples.sort()
        return Float(samples[samples.count / 2]) / 1000
    }
}

/// Works out which rotation actually lines the depth buffer up with Vision's
/// landmarks, by trying all four and keeping the one that agrees best with
/// Vision's own depth estimate.
///
/// Vision's `cameraRelativePosition` is not metrically trustworthy without
/// LiDAR — it assumes a 1.8 m subject — but it tracks *relative* distance
/// well, and that is all a correlation needs. The correct mapping shows a
/// strong correlation; the wrong ones look like noise. On the recording that
/// exposed this bug the wrong mapping scored 0.12.
enum GeometryResolver {

    struct Outcome {
        var mapping: DepthMapping
        var correlation: Float
        var samples: Int
        /// Below this the answer isn't trustworthy and the caller should say so
        /// rather than quietly proceeding.
        var isConfident: Bool { correlation > 0.5 && samples >= 40 }
    }

    /// - Parameter trials: (landmark, Vision's z, depth frame) triples.
    static func resolve(trials: [(points: [Joint: CGPoint], visionZ: [Joint: Float], depth: [UInt16], confidence: [UInt8]?)],
                        base: FrameGeometry) -> Outcome {
        var best = Outcome(mapping: base.mapping, correlation: -2, samples: 0)

        for candidate in DepthMapping.allCases {
            let geometry = base.with(mapping: candidate)
            var xs: [Float] = []
            var ys: [Float] = []

            for trial in trials {
                for (joint, point) in trial.points {
                    guard let visionZ = trial.visionZ[joint], visionZ.isFinite, visionZ != 0,
                          let measured = geometry.depth(at: point, in: trial.depth,
                                                        confidence: trial.confidence)
                    else { continue }
                    xs.append(abs(visionZ))
                    ys.append(measured)
                }
            }

            let r = correlation(xs, ys)
            if r > best.correlation {
                best = Outcome(mapping: candidate, correlation: r, samples: xs.count)
            }
        }
        return best
    }

    static func correlation(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, a.count > 2 else { return -2 }
        let n = Float(a.count)
        let ma = a.reduce(0, +) / n
        let mb = b.reduce(0, +) / n
        var cov: Float = 0, va: Float = 0, vb: Float = 0
        for i in 0..<a.count {
            let da = a[i] - ma, db = b[i] - mb
            cov += da * db; va += da * da; vb += db * db
        }
        guard va > 0, vb > 0 else { return -2 }
        return cov / (va.squareRoot() * vb.squareRoot())
    }
}
