import SwiftUI
import SceneKit
import Combine
import simd

/// Points and bones to play back: the hand tests' 21 joints, or the foot
/// tests' knees, ankles, toes and heels.
struct FigureSeries {
    /// One array per point, a position per frame (camera metres, +y down).
    var positions: [[SIMD3<Float>]]
    var bones: [(Int, Int)]
    /// Points drawn a little larger (fingertips, toes).
    var tips: Set<Int>
    /// Hands: follow this point (the wrist), so the fingers' own movement
    /// shows. Nil: a fixed centre (the median of all points), so movement
    /// relative to the room shows.
    var follow: Int?
    var cameraDistance: Float
    var pointRadius: Float
    var caption: String
    var frameCount: Int
    var frameRate: Double

    init(hand: HandSeries) {
        let joints = HandJoint.allCases
        positions = joints.map { hand.positions[$0] ?? [] }
        bones = HandJoint.bones.map { (joints.firstIndex(of: $0.0)!, joints.firstIndex(of: $0.1)!) }
        tips = Set(joints.indices.filter { joints[$0].csvName.hasSuffix("tip") })
        follow = joints.firstIndex(of: .wrist)
        cameraDistance = 0.4; pointRadius = 0.005
        caption = "hand, centred on the wrist"
        frameCount = hand.frameCount; frameRate = hand.frameRate
    }

    init(foot: FootSeries) {
        let joints = foot.profile.joints
        positions = joints.map { foot.positions[$0] ?? [] }
        bones = foot.profile.bones.compactMap { b in
            guard let i = joints.firstIndex(of: b.0), let j = joints.firstIndex(of: b.1) else { return nil }
            return (i, j)
        }
        tips = Set(joints.indices.filter { joints[$0].csvName.hasSuffix("toe") })
        follow = nil
        let lowerLegOnly = !joints.contains(.leftHip)
        cameraDistance = lowerLegOnly ? 1.1 : 2.6
        pointRadius = lowerLegOnly ? 0.012 : 0.02
        caption = lowerLegOnly ? "lower legs and feet, as seen from the camera" : "body and feet, as seen from the camera"
        frameCount = foot.frameCount; frameRate = foot.frameRate
    }
}

/// The hand and foot tests' figure, played back over the recording; drag
/// to orbit.
@available(iOS 17.0, *)
struct FigurePlaybackView: View {
    let series: FigureSeries

    @State private var frame: Double = 0
    @State private var isPlaying = false
    @State private var scene = FigureScene()
    @State private var cancellable: Cancellable?

    var body: some View {
        VStack(spacing: 0) {
            SceneView(scene: scene.scene, pointOfView: scene.cameraNode,
                      options: [.allowsCameraControl, .autoenablesDefaultLighting])
                .overlay(alignment: .topTrailing) {
                    Text(series.caption)
                        .font(.caption2).foregroundStyle(.white.opacity(0.7)).padding(6)
                }
                .overlay {
                    if !scene.hasPoints(at: Int(frame), series: series) {
                        Text("Nothing measured yet at this frame")
                            .font(.callout).foregroundStyle(.white.opacity(0.7))
                    }
                }
            VStack(spacing: 10) {
                HStack {
                    Button { isPlaying ? stop() : play() } label: {
                        Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                            .font(.title2).frame(width: 44, height: 44)
                    }
                    Slider(value: $frame, in: 0...Double(max(series.frameCount - 1, 1)))
                    Text(String(format: "%.2fs", frame / max(series.frameRate, 1)))
                        .font(.caption.monospacedDigit()).frame(width: 56, alignment: .trailing)
                }
                Text("Bright: measured this frame. Dim: last measurement, held.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
            .padding()
            .background(.thinMaterial)
        }
        .onAppear {
            scene.build(series)
            // Start where something was first measured, not on an empty frame.
            frame = Double(scene.firstMeasuredFrame(series) ?? 0)
            scene.show(frame: Int(frame), series: series)
        }
        .onChange(of: frame) { _, new in scene.show(frame: Int(new), series: series) }
        .onDisappear { stop() }
    }

    private func play() {
        isPlaying = true
        cancellable = Timer.publish(every: 1.0 / 30, on: .main, in: .common).autoconnect().sink { _ in
            let next = frame + series.frameRate / 30
            frame = next >= Double(series.frameCount - 1) ? 0 : next
        }
    }

    private func stop() {
        isPlaying = false
        cancellable?.cancel()
        cancellable = nil
    }
}

@available(iOS 17.0, *)
final class FigureScene {
    let scene = SCNScene()
    let cameraNode = SCNNode()
    private var points: [SCNNode] = []
    private var bones: [SCNNode] = []
    private var centre = SIMD3<Float>(repeating: 0)

    init() {
        scene.background.contents = UIColor(white: 0.08, alpha: 1)
        let camera = SCNCamera()
        camera.zNear = 0.005
        camera.zFar = 20
        cameraNode.camera = camera
        scene.rootNode.addChildNode(cameraNode)
    }

    func build(_ series: FigureSeries) {
        guard points.isEmpty else { return }
        let d = series.cameraDistance
        // A little to the side and above, looking at the centre.
        cameraNode.simdPosition = SIMD3<Float>(0.2 * d, 0.3 * d, 0.95 * d)
        cameraNode.simdLook(at: SIMD3<Float>(0, series.follow == nil ? 0 : 0.15 * d, 0),
                            up: SIMD3<Float>(0, 1, 0), localFront: SIMD3<Float>(0, 0, -1))
        if series.follow == nil {
            // Fixed centre: the median of every measured point.
            var xs: [Float] = [], ys: [Float] = [], zs: [Float] = []
            for arr in series.positions { for p in arr where Self.ok(p) { xs.append(p.x); ys.append(p.y); zs.append(p.z) } }
            func median(_ v: [Float]) -> Float { v.isEmpty ? 0 : v.sorted()[v.count / 2] }
            centre = SIMD3<Float>(median(xs), median(ys), median(zs))
        }
        for k in series.positions.indices {
            let r = series.tips.contains(k) ? series.pointRadius * 1.3 : series.pointRadius
            let node = SCNNode(geometry: SCNSphere(radius: CGFloat(r)))
            node.geometry?.firstMaterial?.diffuse.contents = UIColor.white
            node.isHidden = true
            scene.rootNode.addChildNode(node)
            points.append(node)
        }
        for _ in series.bones {
            let node = SCNNode(geometry: SCNCylinder(radius: CGFloat(series.pointRadius / 2), height: 1))
            node.geometry?.firstMaterial?.diffuse.contents = UIColor.systemOrange
            node.isHidden = true   // until placed: a unit cylinder at the origin is a 1 m bar
            scene.rootNode.addChildNode(node)
            bones.append(node)
        }
    }

    /// Camera convention in the CSVs (+y down, +z away) flipped into
    /// SceneKit's (+y up, looking down -z), relative to the centre.
    func show(frame: Int, series: FigureSeries) {
        let i = Swift.min(Swift.max(frame, 0), series.frameCount - 1)
        var origin = centre
        if let f = series.follow {
            guard i >= 0, let (p, _) = value(f, i, series) else {
                points.forEach { $0.isHidden = true }
                bones.forEach { $0.isHidden = true }
                return
            }
            origin = p
        }
        var placed: [Int: SIMD3<Float>] = [:], fresh: [Int: Bool] = [:]
        for k in series.positions.indices {
            guard i >= 0, let (p, isFresh) = value(k, i, series) else { points[k].isHidden = true; continue }
            let q = p - origin
            let s = SIMD3<Float>(q.x, -q.y, -q.z)
            placed[k] = s; fresh[k] = isFresh
            points[k].isHidden = false
            points[k].simdPosition = s
            points[k].opacity = isFresh ? 1 : 0.3
        }
        for (n, bone) in series.bones.enumerated() {
            guard let a = placed[bone.0], let b = placed[bone.1] else { bones[n].isHidden = true; continue }
            let d = b - a, length = simd_length(d)
            guard length > 0.0001 else { bones[n].isHidden = true; continue }
            bones[n].isHidden = false
            bones[n].opacity = (fresh[bone.0] == true && fresh[bone.1] == true) ? 1 : 0.3
            (bones[n].geometry as? SCNCylinder)?.height = CGFloat(length)
            bones[n].simdPosition = (a + b) / 2
            bones[n].simdOrientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: d / length)
        }
    }

    func hasPoints(at frame: Int, series: FigureSeries) -> Bool {
        let i = Swift.min(Swift.max(frame, 0), series.frameCount - 1)
        guard i >= 0 else { return false }
        if let f = series.follow { return value(f, i, series) != nil }
        return series.positions.indices.contains { value($0, i, series) != nil }
    }

    func firstMeasuredFrame(_ series: FigureSeries) -> Int? {
        if let f = series.follow { return series.positions[f].firstIndex(where: Self.ok) }
        return series.positions.compactMap { $0.firstIndex(where: Self.ok) }.min()
    }

    private static func ok(_ v: SIMD3<Float>) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite && v.z > 0 }

    /// The measurement for this frame, else the last one before it (held,
    /// drawn dim), as the body figure does.
    private func value(_ k: Int, _ i: Int, _ series: FigureSeries) -> (SIMD3<Float>, Bool)? {
        let arr = series.positions[k]
        var j = Swift.min(i, arr.count - 1)
        if j >= 0, Self.ok(arr[j]) { return (arr[j], true) }
        while j > 0 { j -= 1; if Self.ok(arr[j]) { return (arr[j], false) } }
        return nil
    }
}
