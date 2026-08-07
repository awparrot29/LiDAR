import SwiftUI
import ARKit

/// M1: full-screen camera preview + colorized depth overlay + HUD stats.
/// Proves the LiDAR feed is live. Skeleton overlay (M2) and the record/stop
/// button + session bundle write (M3) land later.
struct RecordView: View {
    @StateObject private var coordinator = ARSessionCoordinator()

    var body: some View {
        ZStack {
            ARPreviewView(session: coordinator.session)
                .ignoresSafeArea()

            VStack {
                HStack {
                    hud
                    Spacer()
                }
                Spacer()
                HStack {
                    Spacer()
                    depthCorner
                }
            }
            .padding()
        }
        .onAppear { coordinator.start() }
        .onDisappear { coordinator.stop() }
    }

    private var hud: some View {
        VStack(alignment: .leading, spacing: 6) {
            if coordinator.isLiDARAvailable {
                Label("LiDAR OK", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
            } else {
                Label("No LiDAR on this device", systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
            }
            Text("frame \(coordinator.frameCount)")
            Text(String(
                format: "depth min/max/mean: %.2f / %.2f / %.2f m",
                coordinator.depthMin, coordinator.depthMax, coordinator.depthMean
            ))
            .font(.system(.caption, design: .monospaced))
        }
        .padding(10)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 8))
        .foregroundStyle(.white)
    }

    @ViewBuilder
    private var depthCorner: some View {
        if let thumbnail = coordinator.depthThumbnail {
            Image(uiImage: thumbnail)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .frame(width: 140, height: 105)
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(.white.opacity(0.6)))
        }
    }
}

/// Bridges ARKit's camera-preview scene view into SwiftUI. Session
/// configuration + depth stats live in ARSessionCoordinator; this view just
/// displays the camera feed backed by that session.
struct ARPreviewView: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = true
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}
