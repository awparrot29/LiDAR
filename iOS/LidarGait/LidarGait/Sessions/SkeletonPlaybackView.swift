import SwiftUI
import SceneKit
import Combine
import simd

/// The stick figure: a SceneKit scene of joint spheres and bone cylinders,
/// driven by a playhead over the session's frames.
///
/// This is the native equivalent of the web app's visualize.py skeleton
/// movie, except it is interactive — scrub, orbit with a finger, and follow
/// the walker or watch them cross the scene.
@available(iOS 17.0, *)
struct SkeletonPlaybackView: View {
    let session: Session
    let series: GaitSeries

    @State private var frame: Double = 0
    @State private var isPlaying = false
    @State private var followSubject = true
    @State private var viewAngle: ViewAngle = .threeQuarter
    @State private var scene = SkeletonScene()

    /// The two camera angles the web app's skeleton movie rendered side by
    /// side (skeleton3d.py: elev 12, azim -70, plus a +90 side panel). Same
    /// numbers here so a session looks like what Alex is used to reading.
    enum ViewAngle: String, CaseIterable, Identifiable {
        case threeQuarter = "3/4"
        case side = "Side"
        case front = "Front"

        var id: String { rawValue }
        var elevation: Float { 12 * .pi / 180 }
        var azimuth: Float {
            switch self {
            case .threeQuarter: return -70 * .pi / 180
            case .side:         return  20 * .pi / 180   // -70 + 90
            case .front:        return -90 * .pi / 180
            }
        }
    }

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

            controls
        }
        .onAppear {
            scene.build(series: series)
            scene.show(frame: 0, series: series, follow: followSubject)
            scene.point(at: viewAngle)
        }
        .onChange(of: viewAngle) { _, angle in scene.point(at: angle) }
        .onChange(of: frame) { _, new in
            scene.show(frame: Int(new), series: series, follow: followSubject)
        }
        .onChange(of: followSubject) { _, follow in
            scene.show(frame: Int(frame), series: series, follow: follow)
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

            Toggle("Follow subject", isOn: $followSubject)
                .font(.caption)
        }
        .padding()
        .background(.thinMaterial)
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

    private var jointNodes: [Joint: SCNNode] = [:]
    private var boneNodes: [SCNNode] = []
    private let root = SCNNode()

    init() {
        let camera = SCNCamera()
        camera.zNear = 0.01
        camera.zFar = 100
        cameraNode.camera = camera
        cameraNode.position = SCNVector3(0, 0.2, 3.2)
        scene.rootNode.addChildNode(cameraNode)
        scene.rootNode.addChildNode(root)

        // A floor gives the figure somewhere to stand; without it the depth
        // of the scene is very hard to read while orbiting.
        let floor = SCNFloor()
        floor.reflectivity = 0
        floor.firstMaterial?.diffuse.contents = UIColor(white: 0.15, alpha: 1)
        let floorNode = SCNNode(geometry: floor)
        floorNode.position = SCNVector3(0, -1.0, 0)
        scene.rootNode.addChildNode(floorNode)
    }

    /// Orbits the camera to a named angle. Dragging still works afterwards —
    /// this sets a starting point rather than locking the view.
    func point(at angle: SkeletonPlaybackView.ViewAngle) {
        let radius: Float = 3.2
        let e = angle.elevation, a = angle.azimuth
        cameraNode.simdPosition = SIMD3<Float>(radius * cos(e) * cos(a),
                                               radius * sin(e) + 0.2,
                                               radius * cos(e) * sin(a))
        cameraNode.simdLook(at: SIMD3<Float>(0, 0, 0),
                            up: SIMD3<Float>(0, 1, 0),
                            localFront: SIMD3<Float>(0, 0, -1))
    }

    func build(series: GaitSeries) {
        jointNodes.values.forEach { $0.removeFromParentNode() }
        boneNodes.forEach { $0.removeFromParentNode() }
        jointNodes.removeAll()
        boneNodes.removeAll()

        for joint in Joint.allCases {
            let sphere = SCNSphere(radius: 0.035)
            sphere.firstMaterial?.diffuse.contents = UIColor.white
            let node = SCNNode(geometry: sphere)
            root.addChildNode(node)
            jointNodes[joint] = node
        }

        for _ in Joint.bones {
            let cylinder = SCNCylinder(radius: 0.014, height: 1)
            cylinder.firstMaterial?.diffuse.contents = UIColor.cyan
            let node = SCNNode(geometry: cylinder)
            root.addChildNode(node)
            boneNodes.append(node)
        }
    }

    /// Moves every node to its position for `frame`.
    ///
    /// The CSVs use the camera convention (+y down, +z away). SceneKit is
    /// +y up and looks down -z, so both axes flip — otherwise the figure
    /// hangs upside-down behind the camera.
    func show(frame: Int, series: GaitSeries, follow: Bool) {
        guard series.frameCount > 0 else { return }
        let i = Swift.min(Swift.max(frame, 0), series.frameCount - 1)

        var offset = SIMD3<Float>(repeating: 0)
        if follow, let lh = value(.leftHip, i, series), let rh = value(.rightHip, i, series) {
            offset = (lh.0 + rh.0) / 2
        }

        var placed: [Joint: SIMD3<Float>] = [:]
        var fresh: [Joint: Bool] = [:]
        for joint in Joint.allCases {
            guard let (raw, isFresh) = value(joint, i, series) else {
                jointNodes[joint]?.isHidden = true
                continue
            }
            let p = raw - offset
            let scenePoint = SIMD3<Float>(p.x, -p.y, -p.z)
            placed[joint] = scenePoint
            fresh[joint] = isFresh
            jointNodes[joint]?.isHidden = false
            jointNodes[joint]?.simdPosition = scenePoint
            jointNodes[joint]?.opacity = isFresh ? 1.0 : 0.3
        }

        for (index, bone) in Joint.bones.enumerated() {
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
    private func value(_ joint: Joint, _ i: Int, _ series: GaitSeries) -> (SIMD3<Float>, Bool)? {
        guard let arr = series.positions[joint], i < arr.count else { return nil }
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
