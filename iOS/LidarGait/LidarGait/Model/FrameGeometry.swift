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

    /// Camera-frame metres for a normalized landmark at depth `z`, from its
    /// exact position. Not from `pixel(for:)`: that rounds to the depth grid,
    /// 192 px across, so 1 px is 6-14 mm at walking distances, and Vision's
    /// half-pixel-per-frame drift became a stop-start staircase of full-pixel
    /// steps. That rounding was most of the stick figure's fine trembling
    /// (sideways tremble 8.9 -> 5.0 mm median on 2026-11-25_14-21-09).
    /// Depth is still *sampled* on the grid; only x and y keep their precision.
    func unproject(_ point: CGPoint, z: Float) -> SIMD3<Float> {
        let px = Float(point.x) * Float(width)
        let py = Float(point.y) * Float(height)
        return SIMD3<Float>((px - cx) * z / fx, (py - cy) * z / fy, z)
    }

    /// Upright-frame pixel for a normalized landmark.
    func pixel(for point: CGPoint) -> (x: Int, y: Int) {
        let px = Int((Double(point.x) * Double(width)).rounded())
        let py = Int((Double(point.y) * Double(height)).rounded())
        return (Swift.min(Swift.max(px, 0), width - 1),
                Swift.min(Swift.max(py, 0), height - 1))
    }

    /// Depth in metres at a landmark, in millimetres of gap that separates a
    /// limb from what is behind it.
    static let clusterGapMM = 100

    /// Median depth in metres over a small patch around the landmark,
    /// resolved against depth edges.
    ///
    /// A plain patch median was the cause of the left knee jumping half a
    /// metre between consecutive frames. Vision puts that landmark right on
    /// the silhouette, so the patch straddles the leg *and* the floor behind
    /// it — two populations 300-500 mm apart. Whichever one held the majority
    /// flipped on sub-pixel jitter, and the median flipped with it. In one
    /// recording the left knee's 95th-percentile frame-to-frame movement was
    /// 0.52 m against the right knee's 0.08, and 99% of each jump was pure
    /// depth while the 2D landmark moved half a pixel.
    ///
    /// So the samples are split into clusters at depth discontinuities and
    /// one cluster is chosen, rather than averaging across the edge:
    ///   * with a `hint` (the joint's last accepted depth, or Vision's own
    ///     estimate) the cluster nearest that expectation wins;
    ///   * without one, the nearest cluster with real support wins, because a
    ///     limb is in front of the room, not behind it.
    func depth(at point: CGPoint, in depth: [UInt16], confidence: [UInt8]?,
               patch: Int = 2, preferring hint: Float? = nil,
               background: BackgroundModel? = nil,
               relocated: inout Bool) -> Float? {
        // The pixel the point lies in, and where in it (from its centre).
        let ux = Float(point.x) * Float(width) - 0.5, uy = Float(point.y) * Float(height) - 0.5
        var px = Swift.min(Swift.max(Int(ux.rounded()), 0), width - 1)
        var py = Swift.min(Swift.max(Int(uy.rounded()), 0), height - 1)
        var fx = Swift.min(Swift.max(ux - Float(px), -0.5), 0.5), fy = Swift.min(Swift.max(uy - Float(py), -0.5), 0.5)

        // If the predicted pixel is on the room rather than on the subject,
        // go and find the subject. The empty-scene capture tells us exactly
        // which pixels are room, so this is a measurement, not a guess.
        if let background, !isForeground(x: px, y: py, depth: depth, background: background),
           let better = nearestForeground(x: px, y: py, depth: depth, background: background) {
            px = better.x
            py = better.y
            fx = 0; fy = 0
            relocated = true
        }

        func gather(requireConfidence: Bool) -> [Sample] {
            var out: [Sample] = []
            out.reserveCapacity((patch * 2 + 1) * (patch * 2 + 1))
            for dy in -patch...patch {
                for dx in -patch...patch {
                    let x = px + dx, y = py + dy
                    guard x >= 0, x < width, y >= 0, y < height else { continue }
                    let i = sourceIndex(x: x, y: y)
                    guard i < depth.count, depth[i] > 0 else { continue }
                    if requireConfidence, let confidence, i < confidence.count,
                       confidence[i] == 0 { continue }
                    out.append(Sample(dx: Float(dx), dy: Float(dy), mm: depth[i]))
                }
            }
            return out
        }

        // Prefer confident samples, but a wholly low-confidence patch still
        // yields a value: dropping the joint is what froze the skeleton.
        var samples = gather(requireConfidence: true)
        if samples.isEmpty { samples = gather(requireConfidence: false) }
        guard !samples.isEmpty else { return nil }

        samples.sort { $0.mm < $1.mm }

        // Split at gaps: consecutive sorted samples further apart than the
        // threshold belong to different surfaces.
        var clusters: [[Sample]] = []
        var current: [Sample] = [samples[0]]
        for value in samples.dropFirst() {
            if Int(value.mm) - Int(current[current.count - 1].mm) > Self.clusterGapMM {
                clusters.append(current)
                current = [value]
            } else {
                current.append(value)
            }
        }
        clusters.append(current)

        // Ignore clusters too small to be a surface rather than a stray sample.
        let minimumSupport = Swift.max(2, samples.count / 5)
        let supported = clusters.filter { $0.count >= minimumSupport }
        let candidates = supported.isEmpty ? clusters : supported

        func median(_ values: [Sample]) -> Float { Float(values[values.count / 2].mm) }

        let chosen: [Sample]
        if let hint, hint > 0 {
            let hintMM = hint * 1000
            chosen = candidates.min {
                abs(median($0) - hintMM) < abs(median($1) - hintMM)
            } ?? candidates[0]
        } else {
            // Sorted ascending, so the first cluster is the nearest surface.
            chosen = candidates[0]
        }
        return Self.surface(chosen, x: fx, y: fy) / 1000
    }

    /// One depth reading near a landmark, by its offset in pixels.
    struct Sample { var dx: Float; var dy: Float; var mm: UInt16 }

    /// The depth (mm) of the flat surface through the samples, at the
    /// landmark's exact position. A sleeve or trouser leg slopes 60 mm across
    /// the patch, so the median jumped by up to 35 mm when the landmark moved
    /// half a pixel: a still elbow seemed to tremble by 5 mm
    /// (2026-12-30_10-59-38). Across neighbouring pixels of one frame only;
    /// nothing is averaged over time, so real tremor is untouched.
    /// - Parameter sorted: one cluster's samples, nearest first.
    static func surface(_ sorted: [Sample], x: Float, y: Float) -> Float {
        // Within 80 mm of the near side: past that is another surface that
        // happens to join up with this one.
        let near = Int(sorted[Swift.min(sorted.count - 1, sorted.count / 10)].mm)
        let kept = sorted.filter { Int($0.mm) <= near + 80 }
        guard kept.count >= 3, let lo = kept.first?.mm, let hi = kept.last?.mm else { return Float(sorted[sorted.count / 2].mm) }
        var m = simd_float3x3(0), v = SIMD3<Float>(repeating: 0)
        for s in kept {
            let p = SIMD3<Float>(1, s.dx - x, s.dy - y)
            let w = exp(-(p.y * p.y + p.z * p.z) / 8)
            m += simd_float3x3(columns: (p * (w * p.x), p * (w * p.y), p * (w * p.z)))
            v += p * (w * Float(Int(s.mm) - near))
        }
        m[1][1] += 0.3; m[2][2] += 0.3   // a level surface when the slope can't be told
        return Swift.min(Swift.max((m.inverse * v).x + Float(near), Float(lo)), Float(hi))
    }


    /// Convenience for callers that don't care whether the sample moved.
    func depth(at point: CGPoint, in depth: [UInt16], confidence: [UInt8]?,
               patch: Int = 2, preferring hint: Float? = nil,
               background: BackgroundModel? = nil) -> Float? {
        var ignored = false
        return self.depth(at: point, in: depth, confidence: confidence, patch: patch,
                          preferring: hint, background: background, relocated: &ignored)
    }

    func isForeground(x: Int, y: Int, depth: [UInt16], background: BackgroundModel) -> Bool {
        let i = sourceIndex(x: x, y: y)
        guard i < depth.count else { return false }
        return background.isForeground(index: i, depthMM: depth[i])
    }

    /// Nearest pixel standing in front of the captured empty scene, searched
    /// in rings outward.
    ///
    /// Three pixels is the limit on purpose: at this resolution a limb is only
    /// about nine pixels wide, so searching further starts finding a
    /// *different* body part rather than the one that was asked for.
    func nearestForeground(x: Int, y: Int, depth: [UInt16], background: BackgroundModel,
                           maxRadius: Int = 3) -> (x: Int, y: Int)? {
        for r in 1...maxRadius {
            var best: (dist: Float, x: Int, y: Int)?
            for dy in -r...r {
                for dx in -r...r where Swift.max(abs(dx), abs(dy)) == r {
                    let nx = x + dx, ny = y + dy
                    guard nx >= 0, nx < width, ny >= 0, ny < height else { continue }
                    guard isForeground(x: nx, y: ny, depth: depth, background: background) else { continue }
                    let dist = Float(dx * dx + dy * dy).squareRoot()
                    if best == nil || dist < best!.dist { best = (dist, nx, ny) }
                }
            }
            if let best { return (best.x, best.y) }
        }
        return nil
    }

}

/// Works out which rotation lines the depth buffer up with Vision's
/// landmarks, by trying every candidate and keeping the one that produces a
/// physically plausible human.
///
/// **Scored primarily on anthropometry, not correlation.** The first version
/// scored only on correlation with Vision's own depth estimate. On synthetic
/// data that separated the candidates perfectly (r=0.998); on real recordings
/// it collapsed to 0.19-0.35 for every candidate, and with nothing to stop it
/// the resolver picked `identity` on a 0.19 score. `identity` is badly wrong
/// for a portrait recording — measured torso 1.16 m against a real 0.67 —
/// so every joint sampled depth from the wrong pixel, the validator threw out
/// all 902 frames, and the recording came out completely empty with no
/// warning. Torso length separates the candidates cleanly where correlation
/// does not, and more importantly it has an absolute floor: a candidate that
/// implies a two-metre torso is wrong no matter how it scores relative to the
/// others.
enum GeometryResolver {

    /// The portrait default. The iPhone build is orientation-locked, so the
    /// correct rotation is a property of ARKit and Vision rather than of any
    /// one recording, and this is the one that measured best on real data
    /// (15/15 plausible frames, torso 0.67 m).
    ///
    /// **This is the default, not merely a fallback.** Plausibility turned out
    /// to filter well but discriminate poorly: on real recordings three of the
    /// four rotations all produced human-sized torsos and only `identity` was
    /// clearly excluded. Letting the resolver choose freely between near-ties
    /// is what allowed one recording to pick `identity` on a 0.19 score and
    /// come out completely empty, and what made two recordings minutes apart
    /// disagree. So the default stands unless a candidate beats it by a clear
    /// margin — the resolver has a veto, not a free hand.
    static let fallback: DepthMapping = .rotate90CW

    /// How much more plausible a candidate must be to displace the default.
    static let displacementMargin: Float = 0.2

    struct Outcome {
        var mapping: DepthMapping
        /// Fraction of sampled frames whose torso came out human-sized.
        var plausibility: Float
        var medianTorso: Float
        var correlation: Float
        var samples: Int
        var usedFallback: Bool

        var isConfident: Bool { plausibility >= 0.7 && samples >= 20 && !usedFallback }

        var summary: String {
            usedFallback
                ? String(format: "no candidate fit (best %.0f%%); fell back to %@",
                         plausibility * 100, GeometryResolver.fallback.rawValue)
                : String(format: "%@ — %.0f%% plausible, torso %.2f m",
                         mapping.rawValue, plausibility * 100, medianTorso)
        }
    }

    /// Human shoulder-centre to hip-centre. Wide on purpose: this is here to
    /// exclude a 1.2 m "torso", not to police body shape.
    static let torsoRange: ClosedRange<Float> = 0.25...0.95

    /// - Parameter preferred: the default the resolver holds unless clearly
    ///   beaten: portrait (`fallback`), or what the edit screen's rotation implies.
    static func resolve(trials: [(points: [Joint: CGPoint], visionZ: [Joint: Float], depth: [UInt16], confidence: [UInt8]?)],
                        base: FrameGeometry,
                        preferred: DepthMapping = fallback) -> Outcome {
        let fallback = preferred
        var scored: [Outcome] = []

        for candidate in DepthMapping.allCases {
            let geometry = base.with(mapping: candidate)
            var torsos: [Float] = []
            var visionZs: [Float] = []
            var measured: [Float] = []

            for trial in trials {
                var positions: [Joint: SIMD3<Float>] = [:]
                for (joint, point) in trial.points {
                    // Hint with Vision's own estimate. Without it the sampler
                    // falls back to "nearest cluster", and each joint snaps to
                    // whatever surface happens to be closest in its own patch
                    // — independently, so the skeleton stops being one body
                    // and the torso measurement becomes meaningless. That
                    // made every candidate score 0% plausible on a recording
                    // where nothing was actually wrong with the depth.
                    guard let z = geometry.depth(at: point, in: trial.depth,
                                                 confidence: trial.confidence,
                                                 preferring: trial.visionZ[joint].map(abs))
                    else { continue }
                    let (px, py) = geometry.pixel(for: point)
                    positions[joint] = SIMD3<Float>((Float(px) - geometry.cx) * z / geometry.fx,
                                                    (Float(py) - geometry.cy) * z / geometry.fy,
                                                    z)
                    if let vz = trial.visionZ[joint], vz.isFinite, vz != 0 {
                        visionZs.append(abs(vz))
                        measured.append(z)
                    }
                }

                guard let ls = positions[.leftShoulder], let rs = positions[.rightShoulder],
                      let lh = positions[.leftHip], let rh = positions[.rightHip] else { continue }
                torsos.append(simd_length((ls + rs) / 2 - (lh + rh) / 2))
            }

            guard !torsos.isEmpty else { continue }
            let plausible = Float(torsos.filter { torsoRange.contains($0) }.count) / Float(torsos.count)
            let sorted = torsos.sorted()
            let outcome = Outcome(mapping: candidate,
                                  plausibility: plausible,
                                  medianTorso: sorted[sorted.count / 2],
                                  correlation: correlation(visionZs, measured),
                                  samples: torsos.count,
                                  usedFallback: false)

            scored.append(outcome)
        }

        guard !scored.isEmpty else {
            return Outcome(mapping: fallback, plausibility: 0, medianTorso: .nan,
                           correlation: -2, samples: 0, usedFallback: true)
        }

        let defaultOutcome = scored.first { $0.mapping == fallback }
        let challenger = scored.max { a, b in
            a.plausibility == b.plausibility ? a.correlation < b.correlation
                                             : a.plausibility < b.plausibility
        }

        // The default holds unless something is clearly better. Two ways it
        // can lose: it is itself implausible, or a challenger beats it by more
        // than the margin.
        if let d = defaultOutcome, d.plausibility >= 0.5, d.samples >= 20 {
            if let c = challenger, c.mapping != fallback,
               c.plausibility > d.plausibility + displacementMargin {
                return c
            }
            return d
        }

        if let c = challenger, c.plausibility >= 0.7, c.samples >= 20 {
            return c
        }

        // Nothing is trustworthy. Use the default and say so loudly rather
        // than silently emitting an empty recording.
        return Outcome(mapping: fallback,
                       plausibility: defaultOutcome?.plausibility ?? challenger?.plausibility ?? 0,
                       medianTorso: defaultOutcome?.medianTorso ?? .nan,
                       correlation: defaultOutcome?.correlation ?? -2,
                       samples: defaultOutcome?.samples ?? 0,
                       usedFallback: true)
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
