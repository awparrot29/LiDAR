import SwiftUI
import SceneKit
import Combine
import simd

/// The stick figure: a SceneKit scene of joint spheres and bone cylinders,
/// driven by a playhead over the session's frames. Any test's points: the
/// gait test's 12 joints, a hand's 21, the feet or the spine.
///
/// This is the native equivalent of the web app's visualize.py skeleton
/// movie, except it is interactive — scrub, orbit with a finger, and follow
/// the walker or watch them cross the scene.
@available(iOS 17.0, *)
struct SkeletonPlaybackView: View {
    let session: Session
    let series: FigureSeries

    @State private var frame: Double = 0
    @State private var isPlaying = false
    @AppStorage("skeletonReference") private var reference: Reference = .followSubject
    @State private var viewAngle: ViewAngle = .threeQuarter
    @State private var scene = SkeletonScene()

    /// The two camera angles the web app's skeleton movie rendered side by
    /// side (skeleton3d.py: elev 12, azim -70, plus a +90 side panel). Same
    /// numbers here so a session looks like what Alex is used to reading.
    enum ViewAngle: String, CaseIterable, Identifiable {
        case threeQuarter = "3/4"
        case side = "Side"
        case front = "Front"
        /// From just behind and above the phone, looking where it looked:
        /// left and right match the video. The other angles look back at the
        /// phone from the walker's side, which mirrors them.
        case camera = "Camera"

        var id: String { rawValue }
        var elevation: Float { self == .camera ? 20 * .pi / 180 : 12 * .pi / 180 }
        var azimuth: Float {
            switch self {
            case .threeQuarter: return -70 * .pi / 180
            case .side:         return  20 * .pi / 180   // -70 + 90
            case .front:        return -90 * .pi / 180
            case .camera:       return  90 * .pi / 180
            }
        }
    }

    /// What the figure is drawn relative to.
    enum Reference: String, CaseIterable, Identifiable {
        /// Centred on the hips (wrist, ankles): shows the body's own movement.
        case followSubject = "Follow subject"
        /// Fixed axes with the phone's camera at the origin: shows the body
        /// moving through the room, measured from the camera.
        case cameraAxes = "Camera axes"
        var id: String { rawValue }
    }

    private var followSubject: Bool { reference == .followSubject }

    private var timer: Timer.TimerPublisher { Timer.publish(every: 1.0 / 30, on: .main, in: .common) }
    @State private var cancellable: Cancellable?

    var body: some View {
        VStack(spacing: 0) {
            SceneView(scene: scene.scene,
                      pointOfView: scene.cameraNode,
                      options: [.allowsCameraControl, .autoenablesDefaultLighting])
                .background(Color(white: 0.08))
                .overlay(alignment: .topTrailing) {
                    Text(viewAngle.rawValue + " view")
                        .font(.caption2)
                        .foregroundStyle(.white.opacity(0.7))
                        .padding(6)
                }
                .overlay(alignment: .bottomLeading) {
                    if reference == .cameraAxes { axesKey }
                }

            controls
        }
        .onAppear {
            scene.build(series: series)
            scene.setReference(reference)
            // Start where something was first measured, not on an empty frame
            // (a hand test often begins before the hand is in view).
            frame = Double(series.firstMeasuredFrame ?? 0)
            scene.show(frame: Int(frame), series: series, follow: followSubject)
            scene.point(at: viewAngle)
        }
        .onChange(of: viewAngle) { _, angle in scene.point(at: angle) }
        .onChange(of: reference) { _, new in
            scene.setReference(new)
            scene.show(frame: Int(frame), series: series, follow: followSubject)
            scene.point(at: viewAngle)
        }
        .onChange(of: frame) { _, new in
            scene.show(frame: Int(new), series: series, follow: followSubject)
        }
        .onDisappear { stop() }
    }

    private var controls: some View {
        VStack(spacing: 10) {
            HStack {
                Button {
                    isPlaying ? stop() : play()
                } label: {
                    Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                        .font(.title2)
                        .frame(width: 44, height: 44)
                }

                Slider(value: $frame, in: 0...Double(max(series.frameCount - 1, 1)))

                Text(String(format: "%.2fs", series.time(Int(frame))))
                    .font(.caption.monospacedDigit())
                    .frame(width: 56, alignment: .trailing)
            }

            Picker("View", selection: $viewAngle) {
                ForEach(ViewAngle.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)

            Picker("Reference", selection: $reference) {
                ForEach(Reference.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
        }
        .padding()
        .background(.thinMaterial)
    }

    /// What the box shows, worded as the web app's skeleton movie words it.
    private var axesKey: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Measured from the phone's camera, metres").fontWeight(.semibold)
            HStack(spacing: 4) { Circle().fill(.yellow.opacity(0.7)).frame(width: 7, height: 7); Text("path of the \(series.centreName)") }
        }
        .font(.caption2)
        .foregroundStyle(.white.opacity(0.85))
        .padding(6)
        .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 6))
        .padding(6)
    }

    private func play() {
        isPlaying = true
        cancellable = timer.autoconnect().sink { _ in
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

/// Holds the SceneKit graph and repositions it per frame.
///
/// Nodes are built once and moved, never rebuilt — recreating twelve spheres
/// and twelve cylinders at 30 fps churns enough to show up as stutter on the
/// scrubber.
@available(iOS 17.0, *)
final class SkeletonScene {
    let scene = SCNScene()
    let cameraNode = SCNNode()

    private var jointNodes: [SCNNode] = []
    private var boneNodes: [SCNNode] = []
    private let root = SCNNode()
    private let floorNode = SCNNode()
    /// Camera-axes mode: axes, ticks, labels, camera marker and hip trail.
    private let axesNode = SCNNode()
    private var reference: SkeletonPlaybackView.Reference = .followSubject
    /// Scene-space box around the whole walk and the camera, for framing.
    private var boundsMin = SIMD3<Float>(-1, -1, -4)
    private var boundsMax = SIMD3<Float>(1, 1, 0)
    private var followDistance: Float = 3.2
    private var hasFloor = true

    init() {
        let camera = SCNCamera()
        camera.zNear = 0.001
        camera.zFar = 100
        cameraNode.camera = camera
        cameraNode.position = SCNVector3(0, 0.2, 3.2)
        scene.rootNode.addChildNode(cameraNode)
        scene.rootNode.addChildNode(root)
        // Dark in both modes: the floor used to provide it, and camera-axes
        // mode hides the floor.
        scene.background.contents = UIColor(white: 0.08, alpha: 1)

        // A floor gives the figure somewhere to stand; without it the depth
        // of the scene is very hard to read while orbiting.
        let floor = SCNFloor()
        floor.reflectivity = 0
        floor.firstMaterial?.diffuse.contents = UIColor(white: 0.15, alpha: 1)
        floorNode.geometry = floor
        floorNode.position = SCNVector3(0, -1.0, 0)
        scene.rootNode.addChildNode(floorNode)
        axesNode.isHidden = true
        scene.rootNode.addChildNode(axesNode)
    }

    /// Follow subject: hips at the origin, the decorative floor. Camera axes:
    /// raw camera coordinates against fixed axes (the floor is hidden: the
    /// phone is usually tilted, so a level floor would be a guess).
    func setReference(_ new: SkeletonPlaybackView.Reference) {
        reference = new
        axesNode.isHidden = new != .cameraAxes
        floorNode.isHidden = new == .cameraAxes || !hasFloor
    }

    /// Orbits the camera to a named angle. Dragging still works afterwards —
    /// this sets a starting point rather than locking the view.
    func point(at angle: SkeletonPlaybackView.ViewAngle) {
        // Follow subject orbits the hips at a fixed distance; camera axes
        // frames the whole walk and the camera, so nothing leaves the view.
        let target: SIMD3<Float>
        let radius: Float
        if reference == .cameraAxes {
            target = (boundsMin + boundsMax) / 2
            let size = boundsMax - boundsMin
            let extent = Swift.max(size.x, size.y, size.z)
            radius = extent * 1.4 + Swift.min(1.0, extent * 0.4)
        } else {
            target = .zero
            radius = followDistance
        }
        let e = angle.elevation, a = angle.azimuth
        cameraNode.simdPosition = target + SIMD3<Float>(radius * cos(e) * cos(a),
                                                        radius * sin(e) + radius / 16,
                                                        radius * cos(e) * sin(a))
        cameraNode.simdLook(at: target,
                            up: SIMD3<Float>(0, 1, 0),
                            localFront: SIMD3<Float>(0, 0, -1))
    }

    func build(series: FigureSeries) {
        jointNodes.forEach { $0.removeFromParentNode() }
        boneNodes.forEach { $0.removeFromParentNode() }
        jointNodes.removeAll()
        boneNodes.removeAll()
        followDistance = series.followDistance
        hasFloor = series.floorBelowCentre != nil
        floorNode.position = SCNVector3(0, -(series.floorBelowCentre ?? 1), 0)
        floorNode.isHidden = reference == .cameraAxes || !hasFloor

        for k in series.positions.indices {
            let r = series.tips.contains(k) ? series.pointRadius * 1.3 : series.pointRadius
            let sphere = SCNSphere(radius: CGFloat(r))
            sphere.firstMaterial?.diffuse.contents = UIColor.white
            let node = SCNNode(geometry: sphere)
            node.isHidden = true
            root.addChildNode(node)
            jointNodes.append(node)
        }

        for _ in series.bones {
            let cylinder = SCNCylinder(radius: CGFloat(series.pointRadius * 0.4), height: 1)
            cylinder.firstMaterial?.diffuse.contents = UIColor.cyan
            let node = SCNNode(geometry: cylinder)
            node.isHidden = true   // until placed: a unit cylinder at the origin is a 1 m bar
            root.addChildNode(node)
            boneNodes.append(node)
        }
        buildAxes(series: series)
    }

    // MARK: - Camera axes

    /// Axes like the web app's skeleton movie (skeleton3d.py): a box fitted to
    /// the walk, with equal scale on every axis, "X from camera", "Depth from
    /// camera" and "Height rel. camera" in metres along three edges, about
    /// five ticks each, and faint grid lines on the floor and back walls. No
    /// camera marker and no axes through the phone, as there. Plus the path of
    /// the hips (wrist, ankles) over the whole recording, so the movement reads
    /// against the room. Labels, lines and margins scale with the box, so a
    /// hand gets centimetre ticks and a walk metres.
    private func buildAxes(series: FigureSeries) {
        axesNode.childNodes.forEach { $0.removeFromParentNode() }

        // Scene-space bounds of every measured joint (scene = x, -y, -z).
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var trail: [SIMD3<Float>] = []
        for i in 0..<series.frameCount {
            for arr in series.positions {
                guard let p = arr[safe: i], FigureSeries.usable(p) else { continue }
                let q = SIMD3<Float>(p.x, -p.y, -p.z)
                lo = simd_min(lo, q); hi = simd_max(hi, q)
            }
            let c = series.centre.compactMap { series.positions[$0][safe: i] }.filter(FigureSeries.usable)
            if !c.isEmpty, c.count == series.centre.count {
                let m = c.reduce(SIMD3<Float>(repeating: 0), +) / Float(c.count)
                trail.append(SIMD3<Float>(m.x, -m.y, -m.z))
            }
        }
        guard lo.x <= hi.x else { return }
        // Everything below is sized for a walk's few metres; scale it down
        // for a smaller subject (a hand is ~0.25 m).
        let size = hi - lo
        let s = Swift.min(1, Swift.max(0.05, Swift.max(size.x, size.y, size.z) / 3))
        let cs = CGFloat(s)
        // A little room around the movement, as matplotlib leaves.
        lo -= 0.15 * s; hi += 0.15 * s
        boundsMin = lo; boundsMax = hi

        let edgeColor = UIColor(white: 0.75, alpha: 1)
        let gridColor = UIColor(white: 0.45, alpha: 0.5)
        func line(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ color: UIColor, _ radius: CGFloat) {
            let node = SCNNode(geometry: SCNCylinder(radius: radius, height: 1))
            node.geometry?.firstMaterial?.diffuse.contents = color
            node.geometry?.firstMaterial?.lightingModel = .constant
            axesNode.addChildNode(node)
            place(node, from: a, to: b)
        }
        func text(_ string: String, at p: SIMD3<Float>, size: CGFloat, color: UIColor = .white) {
            let t = SCNText(string: string, extrusionDepth: 0)
            t.font = .systemFont(ofSize: 1, weight: .medium)
            t.flatness = 0.05
            t.firstMaterial?.diffuse.contents = color
            t.firstMaterial?.lightingModel = .constant
            let node = SCNNode(geometry: t)
            // Centre the text on its anchor.
            let (mn, mx) = node.boundingBox
            node.pivot = SCNMatrix4MakeTranslation((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, 0)
            node.scale = SCNVector3(size, size, size)
            node.simdPosition = p
            node.constraints = [SCNBillboardConstraint()]   // always faces the viewer
            axesNode.addChildNode(node)
        }
        /// About five evenly spaced, round tick values across a range.
        func ticks(_ a: Float, _ b: Float) -> [Float] {
            let raw = (b - a) / 5
            let step = [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5].map(Float.init).first { $0 >= raw } ?? 10
            var v = (a / step).rounded(.up) * step, out: [Float] = []
            while v <= b + 0.0001 { out.append(v); v += step }
            return out
        }
        // Two decimals once the ticks are centimetres apart.
        let fine = s < 0.2
        func number(_ v: Float) -> String {
            fine ? String(format: abs(v) < 0.005 ? "0" : "%.2f", v) : String(format: abs(v) < 0.05 ? "0" : "%.1f", v)
        }

        // The box: twelve edges.
        let c = [lo, hi]
        for a in 0..<2 { for b in 0..<2 {
            line([c[0].x, c[a].y, c[b].z], [c[1].x, c[a].y, c[b].z], edgeColor, 0.004 * cs)
            line([c[a].x, c[0].y, c[b].z], [c[a].x, c[1].y, c[b].z], edgeColor, 0.004 * cs)
            line([c[a].x, c[b].y, c[0].z], [c[a].x, c[b].y, c[1].z], edgeColor, 0.004 * cs)
        } }

        let xs = ticks(lo.x, hi.x), ys = ticks(lo.y, hi.y), zs = ticks(lo.z, hi.z)
        // Grid on the floor (y = lo), the far wall (z = lo) and the left wall (x = lo).
        let g = 0.002 * cs
        for x in xs { line([x, lo.y, lo.z], [x, lo.y, hi.z], gridColor, g); line([x, lo.y, lo.z], [x, hi.y, lo.z], gridColor, g) }
        for z in zs { line([lo.x, lo.y, z], [hi.x, lo.y, z], gridColor, g); line([lo.x, lo.y, z], [lo.x, hi.y, z], gridColor, g) }
        for y in ys { line([lo.x, y, lo.z], [hi.x, y, lo.z], gridColor, g); line([lo.x, y, lo.z], [lo.x, y, hi.z], gridColor, g) }

        // Tick labels and titles along three edges of the floor and a corner.
        let tickSize = 0.11 * cs, titleSize = 0.13 * cs
        for x in xs { text(number(x), at: [x, lo.y - 0.12 * s, hi.z + 0.08 * s], size: tickSize) }
        text("X from camera (m)", at: [(lo.x + hi.x) / 2, lo.y - 0.32 * s, hi.z + 0.15 * s], size: titleSize)
        // Depth is shown as a positive distance in front of the camera.
        for z in zs { text(number(-z), at: [hi.x + 0.12 * s, lo.y - 0.1 * s, z], size: tickSize) }
        text("Depth from camera (m)", at: [hi.x + 0.75 * s, lo.y - 0.35 * s, (lo.z + hi.z) / 2], size: titleSize)
        for y in ys { text(number(y), at: [lo.x - 0.14 * s, y, hi.z], size: tickSize) }
        text("Height rel. camera (m)", at: [lo.x - 0.2 * s, hi.y + 0.18 * s, hi.z], size: titleSize)

        // Where the hips (wrist, ankles) went.
        if trail.count >= 2 {
            let source = SCNGeometrySource(vertices: trail.map { SCNVector3($0.x, $0.y, $0.z) })
            var indices: [Int32] = []
            for k in 1..<trail.count { indices += [Int32(k - 1), Int32(k)] }
            let element = SCNGeometryElement(indices: indices, primitiveType: .line)
            let path = SCNGeometry(sources: [source], elements: [element])
            path.firstMaterial?.diffuse.contents = UIColor.systemYellow.withAlphaComponent(0.7)
            path.firstMaterial?.lightingModel = .constant
            axesNode.addChildNode(SCNNode(geometry: path))
        }
    }

    /// Moves every node to its position for `frame`.
    ///
    /// The CSVs use the camera convention (+y down, +z away). SceneKit is
    /// +y up and looks down -z, so both axes flip — otherwise the figure
    /// hangs upside-down behind the camera.
    func show(frame: Int, series: FigureSeries, follow: Bool) {
        guard series.frameCount > 0 else { return }
        let i = Swift.min(Swift.max(frame, 0), series.frameCount - 1)

        var offset = SIMD3<Float>(repeating: 0)
        if follow {
            // The followed point(s); when they aren't measured yet, the
            // middle of whatever is, so the figure never ends up off screen.
            var c = series.centre.compactMap { value($0, i, series)?.0 }
            if c.count != series.centre.count { c = series.positions.indices.compactMap { value($0, i, series)?.0 } }
            if !c.isEmpty { offset = c.reduce(SIMD3<Float>(repeating: 0), +) / Float(c.count) }
        }

        var placed: [Int: SIMD3<Float>] = [:]
        var fresh: [Int: Bool] = [:]
        for k in series.positions.indices {
            guard let (raw, isFresh) = value(k, i, series) else {
                jointNodes[k].isHidden = true
                continue
            }
            let p = raw - offset
            let scenePoint = SIMD3<Float>(p.x, -p.y, -p.z)
            placed[k] = scenePoint
            fresh[k] = isFresh
            jointNodes[k].isHidden = false
            jointNodes[k].simdPosition = scenePoint
            jointNodes[k].opacity = isFresh ? 1.0 : 0.3
        }

        for (index, bone) in series.bones.enumerated() {
            let node = boneNodes[index]
            guard let a = placed[bone.0], let b = placed[bone.1] else {
                node.isHidden = true
                continue
            }
            node.isHidden = false
            node.opacity = (fresh[bone.0] == true && fresh[bone.1] == true) ? 1.0 : 0.3
            place(node, from: a, to: b)
        }
    }

    /// Most recent real measurement at or before `i`, and whether it is the
    /// one for this frame. Gaps are NaN in the data; rather than making a limb
    /// vanish, the last known position is held and drawn dimmed, so a stale
    /// joint is visibly stale instead of silently pretending to be measured.
    private func value(_ k: Int, _ i: Int, _ series: FigureSeries) -> (SIMD3<Float>, Bool)? {
        let arr = series.positions[k]
        guard i < arr.count else { return nil }
        func usable(_ v: SIMD3<Float>) -> Bool {
            v.x.isFinite && v.y.isFinite && v.z.isFinite && v.z != 0
        }
        if usable(arr[i]) { return (arr[i], true) }
        var k = i - 1
        while k >= 0 {
            if usable(arr[k]) { return (arr[k], false) }
            k -= 1
        }
        return nil
    }

    /// Stretches and rotates a unit cylinder to span a→b. SCNCylinder is
    /// built along +y, so the rotation is whatever takes +y to the bone.
    private func place(_ node: SCNNode, from a: SIMD3<Float>, to b: SIMD3<Float>) {
        let delta = b - a
        let length = simd_length(delta)
        guard length > 0.0001 else { node.isHidden = true; return }

        (node.geometry as? SCNCylinder)?.height = CGFloat(length)
        node.simdPosition = (a + b) / 2
        node.simdOrientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: delta / length)
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
