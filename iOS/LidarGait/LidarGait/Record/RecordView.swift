import SwiftUI
import ARKit

/// The capture screen: live camera, live stick figure, record button, and the
/// post-hoc processing that turns a finished recording into CSVs.
@available(iOS 17.0, *)
struct RecordView: View {
    @EnvironmentObject private var store: SessionStore
    @StateObject private var coordinator = ARSessionCoordinator()

    @State private var processing: ProcessingState = .idle
    @State private var showCalibration = false
    @AppStorage("depthScale") private var depthScale: Double = 1.0
    @AppStorage("maxSubjectDistance") private var maxSubjectDistance: Double = 5.0
    @AppStorage("depthMapping") private var depthMappingRaw: String = DepthMapping.rotate90CW.rawValue
    /// MDS-UPDRS item for the next recording; remembered between launches.
    @AppStorage("testID") private var testID: String = MDSTest.gait.rawValue
    @State private var captureWarning: String?

    private var selectedTest: MDSTest { MDSTest(rawValue: testID) ?? .gait }

    enum ProcessingState: Equatable {
        case idle
        case running(String)
        case failed(String)

        var isRunning: Bool { if case .running = self { return true }; return false }
    }

    var body: some View {
        ZStack {
            ARPreviewView(session: coordinator.session)
                .ignoresSafeArea()

            SkeletonOverlay(points: coordinator.livePose)
                .ignoresSafeArea()
                .allowsHitTesting(false)

            VStack {
                HStack(alignment: .top) {
                    hud
                    Spacer()
                    if let thumbnail = coordinator.depthThumbnail {
                        Image(uiImage: thumbnail)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: 96, height: 72)
                            .clipShape(RoundedRectangle(cornerRadius: 6))
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(.white.opacity(0.6)))
                    }
                }
                Spacer()
                testPicker
                controls
            }
            .padding()

            if coordinator.backgroundState.isCapturing {
                stageBanner("Hold still — capturing the empty scene.\nMake sure nobody is in frame.")
            } else if !coordinator.backgroundState.isReady && !coordinator.isRecording {
                stageBanner("Step 1: aim at the empty scene and tap the dashed square.\nStep 2: have the subject step in, then record.")
            }

            if case .running(let message) = processing {
                processingOverlay(message)
            }
        }
        .onAppear {
            coordinator.depthScale = Float(depthScale)
            coordinator.maxSubjectDistance = Float(maxSubjectDistance)
            coordinator.depthMapping = DepthMapping(rawValue: depthMappingRaw) ?? .rotate90CW
            coordinator.start()
        }
        .onDisappear { coordinator.stop() }
        .onChange(of: depthScale) { _, new in coordinator.depthScale = Float(new) }
        .onChange(of: maxSubjectDistance) { _, new in coordinator.maxSubjectDistance = Float(new) }
        .alert("Check this recording", isPresented: Binding(
            get: { captureWarning != nil },
            set: { if !$0 { captureWarning = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(captureWarning ?? "")
        }
        .sheet(isPresented: $showCalibration) {
            CalibrationView(coordinator: coordinator,
                            depthScale: $depthScale,
                            maxSubjectDistance: $maxSubjectDistance)
        }
    }

    // MARK: - Pieces

    private var hud: some View {
        VStack(alignment: .leading, spacing: 6) {
            if coordinator.isLiDARAvailable {
                Label("LiDAR OK", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
            } else {
                Label("No LiDAR on this device", systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
            }

            if coordinator.isTrackingBody {
                Label("Body tracked", systemImage: "figure.walk")
                    .foregroundStyle(.green)
            } else if let rejection = coordinator.poseRejection {
                // Naming the reason turns "it isn't working" into something
                // fixable while the person is still standing there.
                Label("Ignored: \(rejection.hudDescription)", systemImage: "eye.slash")
                    .foregroundStyle(.orange)
            } else {
                Label("No body in frame", systemImage: "figure.walk.motion")
                    .foregroundStyle(.yellow)
            }

            if coordinator.isRecording {
                Text(String(format: "REC  %.1fs  ·  %d frames",
                            coordinator.elapsed, coordinator.recordedFrames))
                    .foregroundStyle(.red)
                    .fontWeight(.semibold)
            }

            Text(String(format: "depth %.2f / %.2f / %.2f m",
                        coordinator.depthMin, coordinator.depthMax, coordinator.depthMean))
                .font(.system(.caption, design: .monospaced))

            switch coordinator.backgroundState {
            case .none:
                Label("No background captured", systemImage: "square.dashed")
                    .foregroundStyle(.secondary)
            case .capturing(let progress):
                Label(String(format: "Capturing background %.0f%%", progress * 100),
                      systemImage: "square.dashed.inset.filled")
                    .foregroundStyle(.cyan)
            case .ready(let frames, let mean):
                Label(String(format: "Background: %d frames, %.1f m", frames, mean),
                      systemImage: "checkmark.square.fill")
                    .foregroundStyle(.green)
            }

            // The reference only describes the room from where the phone
            // stood. Say so early rather than letting it quietly degrade.
            if coordinator.backgroundState.isReady, coordinator.cameraDrift > 0.10 {
                Label(String(format: "Camera moved %.0f cm — recapture background",
                             coordinator.cameraDrift * 100),
                      systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
            }

            if depthScale != 1.0 {
                Text(String(format: "calibrated x%.4f", depthScale))
                    .font(.system(.caption2, design: .monospaced))
                    .foregroundStyle(.cyan)
            }
        }
        .padding(10)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 8))
        .foregroundStyle(.white)
        .font(.caption)
    }

    /// Which MDS-UPDRS item is being recorded. All four use the same
    /// whole-body pipeline; the choice names the output files and the session.
    private var testPicker: some View {
        Menu {
            Picker("MDS-UPDRS test", selection: $testID) {
                ForEach(MDSTest.allCases) { test in
                    Text(test.label).tag(test.rawValue)
                }
            }
        } label: {
            Label(selectedTest.label, systemImage: "list.bullet.clipboard")
                .font(.callout.weight(.medium))
                .foregroundStyle(.white)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.black.opacity(0.55), in: Capsule())
        }
        .disabled(coordinator.isRecording || processing.isRunning)
        .opacity(coordinator.isRecording ? 0.4 : 1)
        .padding(.bottom, 8)
    }

    private var controls: some View {
        HStack {
            Button {
                showCalibration = true
            } label: {
                Image(systemName: "ruler")
                    .font(.title2)
                    .foregroundStyle(.white)
                    .frame(width: 52, height: 52)
                    .background(.black.opacity(0.55), in: Circle())
            }
            .disabled(coordinator.isRecording || processing.isRunning)
            .opacity(coordinator.isRecording ? 0.3 : 1)

            Spacer()

            Button(action: toggleRecording) {
                ZStack {
                    Circle().stroke(.white, lineWidth: 4).frame(width: 76, height: 76)
                    RoundedRectangle(cornerRadius: coordinator.isRecording ? 6 : 30)
                        .fill(.red)
                        .frame(width: coordinator.isRecording ? 32 : 62,
                               height: coordinator.isRecording ? 32 : 62)
                }
            }
            .disabled(!coordinator.isLiDARAvailable || processing.isRunning)
            .animation(.easeInOut(duration: 0.2), value: coordinator.isRecording)

            Spacer()

            Button {
                coordinator.backgroundState.isReady
                    ? coordinator.clearBackground()
                    : coordinator.captureBackground()
            } label: {
                Image(systemName: coordinator.backgroundState.isReady
                      ? "square.dashed.inset.filled" : "square.dashed")
                    .font(.title2)
                    .foregroundStyle(coordinator.backgroundState.isReady ? .green : .white)
                    .frame(width: 52, height: 52)
                    .background(.black.opacity(0.55), in: Circle())
            }
            .disabled(coordinator.isRecording || processing.isRunning
                      || coordinator.backgroundState.isCapturing)
            .opacity(coordinator.isRecording ? 0.3 : 1)
        }
    }

    /// Walks the user through capture-then-record without adding a modal
    /// step: recording still works with no background, it is just less able
    /// to tell a subject from the room.
    private func stageBanner(_ text: String) -> some View {
        VStack {
            Spacer()
            Text(text)
                .font(.caption)
                .multilineTextAlignment(.center)
                .foregroundStyle(.white)
                .padding(10)
                .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 8))
                .padding(.bottom, 110)
        }
        .allowsHitTesting(false)
    }

    private func processingOverlay(_ message: String) -> some View {
        ZStack {
            Color.black.opacity(0.75).ignoresSafeArea()
            VStack(spacing: 14) {
                ProgressView().controlSize(.large).tint(.white)
                Text(message)
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.white)
                Text("Extracting joints from the recording.\nKeep the app open.")
                    .font(.caption)
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.white.opacity(0.7))
            }
        }
    }

    // MARK: - Actions

    private func toggleRecording() {
        if coordinator.isRecording {
            Task { await finishRecording() }
        } else {
            coordinator.startRecording()
        }
    }

    /// Stop, then run the post-hoc pose pass. This is where the CSVs get
    /// written — nothing analytical happens during the walk itself.
    private func finishRecording() async {
        processing = .running("Finishing recording…")
        guard let session = await coordinator.stopRecording() else {
            processing = .failed("Recording failed")
            return
        }
        guard var manifest = SessionStore.manifest(at: session.url) else {
            processing = .failed("No manifest")
            return
        }
        // Which MDS-UPDRS item this was. Saved before processing so the CSVs
        // are named for it (3.9_left_knee.csv), as the web app names them.
        manifest.testID = selectedTest.rawValue

        do {
            let processor = SessionProcessor()
            _ = try await processor.process(session: session, manifest: manifest) { progress in
                Task { @MainActor in
                    switch progress {
                    case .pose(let frame, let total):
                        processing = .running("Detecting joints  \(frame)/\(total)")
                    case .resolvingGeometry:
                        processing = .running("Aligning depth…")
                    case .writing:
                        processing = .running("Writing CSVs…")
                    case .done:
                        break
                    }
                }
            }
            var updated = manifest
            processor.record(into: &updated)
            // Only adopt a measurement we actually believe for the live
            // overlay; a fallback guess shouldn't become sticky.
            if let outcome = processor.geometryOutcome, outcome.isConfident {
                depthMappingRaw = outcome.mapping.rawValue
                coordinator.depthMapping = outcome.mapping
            }
            try SessionStore.write(updated, to: session.url)
            // A recording with no usable depth looks perfect on screen: the
            // skeleton comes from the camera image. Say so now, while the
            // subject is still there to record again.
            captureWarning = updated.captureWarning
        } catch {
            processing = .failed(error.localizedDescription)
        }

        store.reload()
        processing = .idle
    }
}

/// Draws the live stick figure over the camera preview.
///
/// Points arrive normalized to the upright camera frame. The preview is
/// aspect-filled, so the same crop has to be applied here or the skeleton
/// sits offset from the person — most visibly at the ankles.
struct SkeletonOverlay: View {
    let points: [Joint: CGPoint]

    /// Upright aspect of ARKit's capture (1920x1440 landscape stood up).
    private let sourceAspect: CGFloat = 1440.0 / 1920.0

    var body: some View {
        GeometryReader { geo in
            let map = { (p: CGPoint) in project(p, in: geo.size) }

            ZStack {
                Path { path in
                    for (a, b) in Joint.bones {
                        guard let pa = points[a], let pb = points[b] else { continue }
                        path.move(to: map(pa))
                        path.addLine(to: map(pb))
                    }
                }
                .stroke(.cyan, style: StrokeStyle(lineWidth: 3, lineCap: .round))
                .shadow(color: .black.opacity(0.6), radius: 2)

                ForEach(Joint.allCases, id: \.self) { joint in
                    if let p = points[joint] {
                        Circle()
                            .fill(.white)
                            .frame(width: 8, height: 8)
                            .position(map(p))
                    }
                }
            }
        }
    }

    private func project(_ point: CGPoint, in size: CGSize) -> CGPoint {
        let viewAspect = size.width / size.height
        var x = point.x, y = point.y

        if viewAspect > sourceAspect {
            // View is wider: source is cropped top and bottom.
            let visible = sourceAspect / viewAspect
            y = (y - (1 - visible) / 2) / visible
        } else {
            // View is taller: source is cropped left and right.
            let visible = viewAspect / sourceAspect
            x = (x - (1 - visible) / 2) / visible
        }
        return CGPoint(x: x * size.width, y: y * size.height)
    }
}

/// Bridges ARKit's camera preview into SwiftUI.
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
