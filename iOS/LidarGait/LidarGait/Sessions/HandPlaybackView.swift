import SwiftUI
import SceneKit
import Combine
import simd

/// The hand tests' figure: 21 joints and the web app's hand bones
/// (profiles.py HAND_BONES), played back over the recording. Centred on the
/// wrist so the fingers' own movement is what shows; drag to orbit.
@available(iOS 17.0, *)
struct HandPlaybackView: View {
    let series: HandSeries

    @State private var frame: Double = 0
    @State private var isPlaying = false
    @State private var scene = HandScene()
    @State private var cancellable: Cancellable?

    var body: some View {
        VStack(spacing: 0) {
            SceneView(scene: scene.scene, pointOfView: scene.cameraNode,
                      options: [.allowsCameraControl, .autoenablesDefaultLighting])
                .overlay(alignment: .topTrailing) {
                    Text("hand, centred on the wrist")
                        .font(.caption2).foregroundStyle(.white.opacity(0.7)).padding(6)
                }
                .overlay {
                    if !scene.hasHand(at: Int(frame), series: series) {
                        Text("No hand in this frame")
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
            scene.build()
            // Start where the hand first appears, not on an empty frame.
            frame = Double(scene.firstFrameWithHand(series) ?? 0)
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
final class HandScene {
    let scene = SCNScene()
    let cameraNode = SCNNode()
    private var joints: [HandJoint: SCNNode] = [:]
    private var bones: [SCNNode] = []

    init() {
        scene.background.contents = UIColor(white: 0.08, alpha: 1)
        let camera = SCNCamera()
        camera.zNear = 0.005
        camera.zFar = 10
        cameraNode.camera = camera
        // A hand is ~20 cm: sit 40 cm away, a little above, looking at the wrist.
        cameraNode.simdPosition = SIMD3<Float>(0.08, 0.12, 0.38)
        cameraNode.simdLook(at: SIMD3<Float>(0, 0.06, 0), up: SIMD3<Float>(0, 1, 0), localFront: SIMD3<Float>(0, 0, -1))
        scene.rootNode.addChildNode(cameraNode)
    }

    func build() {
        guard joints.isEmpty else { return }
        for joint in HandJoint.allCases {
            let node = SCNNode(geometry: SCNSphere(radius: joint.csvName.hasSuffix("tip") ? 0.0065 : 0.005))
            node.geometry?.firstMaterial?.diffuse.contents = UIColor.white
            node.isHidden = true
            scene.rootNode.addChildNode(node)
            joints[joint] = node
        }
        for _ in HandJoint.bones {
            let node = SCNNode(geometry: SCNCylinder(radius: 0.0025, height: 1))
            node.geometry?.firstMaterial?.diffuse.contents = UIColor.systemOrange
            node.isHidden = true   // until placed: a unit cylinder at the origin is a 1 m bar
            scene.rootNode.addChildNode(node)
            bones.append(node)
        }
    }

    /// Camera convention in the CSVs (+y down, +z away) flipped into
    /// SceneKit's (+y up, looking down -z), relative to the wrist.
    func show(frame: Int, series: HandSeries) {
        let i = Swift.min(Swift.max(frame, 0), series.frameCount - 1)
        guard i >= 0, let (wrist, _) = value(.wrist, i, series) else {
            joints.values.forEach { $0.isHidden = true }
            bones.forEach { $0.isHidden = true }
            return
        }
        var placed: [HandJoint: SIMD3<Float>] = [:], fresh: [HandJoint: Bool] = [:]
        for joint in HandJoint.allCases {
            guard let (p, isFresh) = value(joint, i, series) else { joints[joint]?.isHidden = true; continue }
            let q = p - wrist
            let s = SIMD3<Float>(q.x, -q.y, -q.z)
            placed[joint] = s; fresh[joint] = isFresh
            joints[joint]?.isHidden = false
            joints[joint]?.simdPosition = s
            joints[joint]?.opacity = isFresh ? 1 : 0.3
        }
        for (k, bone) in HandJoint.bones.enumerated() {
            guard let a = placed[bone.0], let b = placed[bone.1] else { bones[k].isHidden = true; continue }
            let d = b - a, length = simd_length(d)
            guard length > 0.0001 else { bones[k].isHidden = true; continue }
            bones[k].isHidden = false
            bones[k].opacity = (fresh[bone.0] == true && fresh[bone.1] == true) ? 1 : 0.3
            (bones[k].geometry as? SCNCylinder)?.height = CGFloat(length)
            bones[k].simdPosition = (a + b) / 2
            bones[k].simdOrientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: d / length)
        }
    }

    func hasHand(at frame: Int, series: HandSeries) -> Bool {
        let i = Swift.min(Swift.max(frame, 0), series.frameCount - 1)
        return i >= 0 && value(.wrist, i, series) != nil
    }

    func firstFrameWithHand(_ series: HandSeries) -> Int? {
        series.positions[.wrist]?.firstIndex { $0.x.isFinite && $0.z > 0 }
    }

    /// The measurement for this frame, else the last one before it (held,
    /// drawn dim), as the body figure does.
    private func value(_ joint: HandJoint, _ i: Int, _ series: HandSeries) -> (SIMD3<Float>, Bool)? {
        guard let arr = series.positions[joint] else { return nil }
        func ok(_ v: SIMD3<Float>) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite && v.z > 0 }
        var k = Swift.min(i, arr.count - 1)
        if k >= 0, ok(arr[k]) { return (arr[k], true) }
        while k > 0 { k -= 1; if ok(arr[k]) { return (arr[k], false) } }
        return nil
    }
}
