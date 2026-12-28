import SwiftUI
import ARKit
import AVFoundation

/// The capture screen: live camera, live stick figure, record button, and the
/// post-hoc processing that turns a finished recording into CSVs.
@available(iOS 17.0, *)
struct RecordView: View {
    @EnvironmentObject private var store: SessionStore
    @StateObject private var coordinator = ARSessionCoordinator()

    /// True between tapping stop and the recording being written to disk;
    /// processing itself is tracked by the store (store.processingID).
    @State private var isFinishing = false
    @State private var result: RecordingResult?
    /// The recording waiting on the crop screen.
    @State private var cropSession: Session?
    @State private var showCalibration = false
    @AppStorage("depthScale") private var depthScale: Double = 1.0
    @AppStorage("maxSubjectDistance") private var maxSubjectDistance: Double = 5.0
    @AppStorage("depthMapping") private var depthMappingRaw: String = DepthMapping.rotate90CW.rawValue
    /// MDS-UPDRS item for the next recording; remembered between launches.
    @AppStorage("testID") private var testID: String = MDSTest.gait.rawValue
    @State private var showTestPicker = false
    @State private var captureWarning: String?
    /// Self-timer, for recording yourself: seconds of spoken countdown before
    /// recording starts (0 = off), and seconds after which it stops on its own.
    @AppStorage("selfTimerSeconds") private var selfTimer: Int = 0
    @AppStorage("autoStopSeconds") private var autoStop: Int = 0
    @State private var countdown: Int?
    /// Seconds left before an automatic stop, shown for the last three.
    @State private var endingIn: Int?
    @State private var showTimer = false
    @State private var countdownTask: Task<Void, Never>?
    @State private var autoStopTask: Task<Void, Never>?

    private var selectedTest: MDSTest { MDSTest(rawValue: testID) ?? .gait }

    /// Tapping in to see "unprocessed" with no explanation is what this
    /// replaces: every recording now ends with a plain statement of how it went.
    enum RecordingResult: Identifiable {
        case saved(tracked: Int, frames: Int, test: MDSTest)
        case later
        case failed(String)
        case notRecorded
        var id: String {
            switch self {
            case .saved(let t, let f, _): return "saved-\(t)-\(f)"
            case .later:                  return "later"
            case .failed(let m):          return "failed-\(m)"
            case .notRecorded:            return "notRecorded"
            }
        }
    }

    /// Opens the Sessions tab; set by ContentView.
    var showSessions: () -> Void = {}

    private var isBusy: Bool { isFinishing || store.processingID != nil }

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
                    VStack(alignment: .trailing, spacing: 8) {
                        if let thumbnail = coordinator.depthThumbnail {
                            Image(uiImage: thumbnail)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(width: 96, height: 72)
                                .clipShape(RoundedRectangle(cornerRadius: 6))
                                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.white.opacity(0.6)))
                        }
                        // Calibration is a once-in-a-while check, so it lives
                        // up here; the bottom row is for recording.
                        Button {
                            showCalibration = true
                        } label: {
                            Label("Calibrate", systemImage: "ruler")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(.black.opacity(0.55), in: Capsule())
                        }
                        .disabled(coordinator.isRecording || isBusy || countdown != nil)
                        .opacity(coordinator.isRecording ? 0.3 : 1)
                    }
                }
                Spacer()
                testCard
                    .padding(.bottom, 12)
                controls
            }
            .padding()

            if coordinator.backgroundState.isCapturing {
                stageBanner("Hold still — capturing the empty room.\nMake sure nobody is in frame.")
            } else if countdown != nil || endingIn != nil {
                EmptyView()
            } else if coordinator.isRecording {
                stageBanner(autoStop > 0
                            ? "Recording. It stops by itself after \(autoStop) s, or tap the red button."
                            : "Recording. Tap the red button again when the test is done.")
            } else if !coordinator.backgroundState.isReady {
                stageBanner("Step 1: choose the test below, put the phone where it will stay, aim at the empty room and tap Scan empty room.\nStep 2: have the person get in position, then tap the red button to record.")
            } else {
                stageBanner("Ready. Keep the phone where it is, have the person get in position, then tap the red button to record.")
            }

            if let countdown {
                countdownOverlay(countdown, message: "Get to your starting spot.\nRecording starts when the countdown ends.",
                                 hint: "Tap the button to cancel")
            } else if let endingIn {
                countdownOverlay(endingIn, message: "Keep going.\nRecording stops when the countdown ends.",
                                 hint: "Tap the button to stop now")
            }

            if isFinishing {
                processingOverlay("Saving the recording…")
            } else if store.processingID != nil {
                processingOverlay(store.processingMessage)
            }
        }
        .onAppear {
            coordinator.depthScale = Float(depthScale)
            coordinator.maxSubjectDistance = Float(maxSubjectDistance)
            coordinator.depthMapping = DepthMapping(rawValue: depthMappingRaw) ?? .rotate90CW
            coordinator.start()
            Announcer.shared.prepare()
        }
        .onDisappear {
            countdownTask?.cancel()
            countdown = nil
            coordinator.setTorch(false)
            coordinator.stop()
        }
        .onChange(of: depthScale) { _, new in coordinator.depthScale = Float(new) }
        .onChange(of: maxSubjectDistance) { _, new in coordinator.maxSubjectDistance = Float(new) }
        // Leaving mid-processing is what used to strand recordings.
        .toolbar(isBusy ? .hidden : .visible, for: .tabBar)
        .alert(resultTitle, isPresented: Binding(
            get: { result != nil },
            set: { if !$0 { result = nil } })) {
            Button("View in Sessions") { result = nil; showSessions() }
            Button("Record another", role: .cancel) { result = nil }
        } message: {
            Text(resultMessage)
        }
        .sheet(item: $cropSession) { session in
            EditRecordingView(session: session, test: selectedTest,
                     onProcess: { range, rotation, test in
                         cropSession = nil
                         testID = test.rawValue   // start from it next time
                         Task { await process(session, crop: range, rotation: rotation, test: test) }
                     },
                     onLater: {
                         cropSession = nil
                         result = .later
                     })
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

    /// For recording yourself: a countdown long enough to walk to the start
    /// spot, spoken aloud so it can be heard from across the room, and an
    /// optional stop so nobody has to come back to the phone mid-walk.
    private var timerMenu: some View {
        Button {
            showTimer = true
        } label: {
            // Beside the record button and labelled, because recording
            // yourself starts here: set the countdown, then tap record.
            VStack(spacing: 4) {
                ZStack {
                    Circle().fill(timerActive ? Color.yellow : Color.black.opacity(0.55))
                    if selfTimer > 0 {
                        Text("\(selfTimer)s")
                            .font(.title3.weight(.bold).monospacedDigit())
                            .foregroundStyle(.black)
                    } else {
                        Image(systemName: "timer")
                            .font(.title2.weight(.semibold))
                            .foregroundStyle(timerActive ? .black : .white)
                    }
                }
                .frame(width: 64, height: 64)
                Text(timerLabel)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(.black.opacity(0.55), in: Capsule())
            }
        }
        .accessibilityLabel("Self-timer: \(timerLabel)")
        .sheet(isPresented: $showTimer) {
            TimerPicker(countdown: $selfTimer, autoStop: $autoStop)
        }
        .disabled(coordinator.isRecording || isBusy || countdown != nil)
        .opacity(coordinator.isRecording ? 0.4 : 1)
    }

    private var timerActive: Bool { selfTimer > 0 || autoStop > 0 }

    private var timerLabel: String {
        switch (selfTimer, autoStop) {
        case (0, 0):     return "Self-timer"
        case (let t, 0): return "\(t) s countdown"
        case (0, let a): return "stops at \(a) s"
        case (let t, let a): return "\(t) s · stops \(a) s"
        }
    }

    private func countdownOverlay(_ seconds: Int, message: String, hint: String) -> some View {
        VStack(spacing: 12) {
            Text("\(seconds)")
                .font(.system(size: 120, weight: .bold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(.white)
                .contentTransition(.numericText(countsDown: true))
            Text(message)
                .font(.callout)
                .multilineTextAlignment(.center)
                .foregroundStyle(.white)
            Text(hint)
                .font(.caption)
                .foregroundStyle(.white.opacity(0.7))
        }
        .padding(24)
        .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 20))
        .allowsHitTesting(false)
    }

    /// The test to record, chosen before recording, with the web app's
    /// description of what to do. Tap to choose another.
    private var testCard: some View {
        Button { showTestPicker = true } label: {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: selectedTest.isHand ? "hand.raised" : selectedTest.isFoot ? "shoeprints.fill"
                      : selectedTest.isSpine ? "figure.stand" : "figure.walk")
                    .font(.title3)
                    .frame(width: 28)
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Text("Test").font(.caption2.weight(.semibold)).foregroundStyle(.white.opacity(0.7))
                        Spacer()
                        Text(coordinator.isRecording ? "" : "Change ›").font(.caption.weight(.semibold))
                    }
                    Text(selectedTest.label).font(.callout.weight(.semibold)).lineLimit(1)
                    Text(selectedTest.instructions)
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.85))
                        .lineLimit(selectedTest.framingTip == nil ? 3 : 2)
                        .multilineTextAlignment(.leading)
                    if let tip = selectedTest.framingTip {
                        Text(tip).font(.caption.weight(.semibold)).foregroundStyle(.yellow).lineLimit(1)
                    }
                }
            }
            .foregroundStyle(.white)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 14))
        }
        .disabled(coordinator.isRecording || isBusy || countdown != nil)
        .sheet(isPresented: $showTestPicker) {
            TestPicker(selection: Binding(get: { selectedTest }, set: { testID = $0.rawValue }))
        }
    }

    private var controls: some View {
        HStack(alignment: .top) {
            timerMenu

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
            .disabled(!coordinator.isLiDARAvailable || isBusy)
            .animation(.easeInOut(duration: 0.2), value: coordinator.isRecording)

            Spacer()

            Button {
                coordinator.backgroundState.isReady
                    ? coordinator.clearBackground()
                    : coordinator.captureBackground()
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: coordinator.backgroundState.isReady
                          ? "square.dashed.inset.filled" : "square.dashed")
                        .font(.title2)
                        .foregroundStyle(coordinator.backgroundState.isReady ? .green : .white)
                        .frame(width: 64, height: 64)
                        .background(.black.opacity(0.55), in: Circle())
                    Text(coordinator.backgroundState.isReady ? "Room scanned" : "Scan empty room")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(.black.opacity(0.55), in: Capsule())
                }
            }
            .disabled(coordinator.isRecording || isBusy || countdown != nil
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
                .padding(.bottom, 270)   // clears the record button and the test card above it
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
                Text("Measuring the joints in the recording. This takes about a minute.\nThe screen stays on; please keep the app open.")
                    .font(.caption)
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.white.opacity(0.7))
            }
        }
    }

    // MARK: - Actions

    private func toggleRecording() {
        if countdown != nil {
            // Tapping during the countdown cancels it.
            countdownTask?.cancel()
            countdownTask = nil
            countdown = nil
            coordinator.setTorch(false)
            Announcer.shared.say("Cancelled")
        } else if coordinator.isRecording {
            autoStopTask?.cancel()
            autoStopTask = nil
            endingIn = nil
            coordinator.setTorch(false)
            Task { await finishRecording() }
        } else if selfTimer > 0 {
            startCountdown()
        } else {
            beginRecording()
        }
    }

    private func startCountdown() {
        let seconds = selfTimer
        countdown = seconds
        countdownTask = Task { @MainActor in
            let end = ContinuousClock.now + .seconds(seconds)
            guard await countDown(from: seconds, to: end, phrase: .startsIn, torch: 1,
                                  show: { countdown = $0 }) else { return }
            countdown = nil
            countdownTask = nil
            beginRecording()
        }
    }

    /// Counts down to `end`: "Recording starts in", then "3", "2", "1", each
    /// said as the rear torch flashes. The torch is the only light that faces
    /// the person: the screen points away from them. Timed against the clock,
    /// so the pauses' small overruns don't add up. Returns false if cancelled.
    private func countDown(from seconds: Int, to end: ContinuousClock.Instant, phrase: Announcer.Clip,
                           torch: Float, show: (Int) -> Void) async -> Bool {
        // The phrase finishes just before the "3".
        let phraseStart = end - .seconds(3) - .seconds(Announcer.shared.duration(phrase) + 0.1)
        var phraseSaid = false
        for remaining in stride(from: seconds, through: 1, by: -1) {
            show(remaining)
            if remaining <= 3 {
                Announcer.shared.play([.one, .two, .three][remaining - 1])
                coordinator.setTorch(true, brightness: torch)
                try? await Task.sleep(for: .milliseconds(350))
                coordinator.setTorch(false)
            }
            let next = end - .seconds(remaining - 1)
            if !phraseSaid, phraseStart < next {
                phraseSaid = true
                try? await Task.sleep(until: phraseStart, clock: .continuous)
                if Task.isCancelled { return false }
                Announcer.shared.play(phrase)
            }
            try? await Task.sleep(until: next, clock: .continuous)
            if Task.isCancelled { coordinator.setTorch(false); return false }
        }
        return true
    }

    private func beginRecording() {
        coordinator.startRecording()
        guard coordinator.isRecording else {
            // The camera wasn't ready; don't tell someone across the room
            // that it is recording.
            Announcer.shared.say("Recording did not start")
            result = .notRecorded
            return
        }
        if selfTimer > 0 || autoStop > 0 {
            Announcer.shared.chime(rising: true)
        }
        guard autoStop > 0 else { return }
        let seconds = autoStop
        autoStopTask = Task { @MainActor in
            let end = ContinuousClock.now + .seconds(seconds)
            // Dim: these flashes are in the recording, and a bright one would
            // change the picture's lighting while the test is still going.
            guard await countDown(from: seconds, to: end, phrase: .endsIn, torch: 0.1,
                                  show: { if $0 <= 3 { endingIn = $0 } }) else { return }
            endingIn = nil
            autoStopTask = nil
            guard coordinator.isRecording else { return }
            await finishRecording()
            Announcer.shared.chime(rising: false)
        }
    }

    /// Stop, then choose the part to keep on the crop screen; processing
    /// (the post-hoc pose pass that writes the CSVs) starts from there.
    private func finishRecording() async {
        isFinishing = true
        coordinator.testID = selectedTest.rawValue   // chosen before recording
        let session = await coordinator.stopRecording()
        isFinishing = false
        guard let session else {
            result = .failed("The recording couldn't be saved.")
            return
        }
        // The test was chosen before recording; Edit recording opens next.
        store.reload()
        cropSession = session
    }

    private func process(_ session: Session, crop: Range<Int>, rotation: Int, test: MDSTest) async {
        do {
            let done = try await store.process(session, test: test, crop: crop, rotation: rotation)
            // Only adopt a measurement we actually believe for the live
            // overlay; a fallback guess shouldn't become sticky.
            // (Not from a recording rotated on the edit screen: the live view
            // is always portrait.)
            if let outcome = done.outcome, outcome.isConfident, done.manifest.rotation == 0 {
                depthMappingRaw = outcome.mapping.rawValue
                coordinator.depthMapping = outcome.mapping
            }
            captureWarning = done.manifest.captureWarning
            result = .saved(tracked: done.manifest.resolvedFrames,
                            frames: done.manifest.processedRange.count, test: done.manifest.test)
        } catch {
            result = .failed(error.localizedDescription)
        }
    }

    private var resultTitle: String {
        switch result {
        case .saved(let tracked, _, _): return tracked == 0 ? "No body found" : "Recording saved"
        case .later:                    return "Saved for later"
        case .failed:                   return "Couldn't finish processing"
        case .notRecorded:              return "Recording didn't start"
        case nil:                       return ""
        }
    }

    private var resultMessage: String {
        switch result {
        case .saved(let tracked, let frames, let test):
            var text = tracked == 0
                ? "\(test.label): the person wasn't tracked in any frame. Open it in Sessions to see why."
                : "\(test.label): the person was tracked in \(tracked) of \(frames) frames."
            // A recording with no usable depth looks perfect on screen: the
            // skeleton comes from the camera image. Say so now, while the
            // person is still there to record again.
            if let warning = captureWarning { text += "\n\n⚠️ " + warning }
            return text
        case .later:
            return "The recording is saved but not processed. Open it in Sessions and tap Process recording when you're ready."
        case .failed(let message):
            return message + "\n\nThe recording itself is saved. Open it in Sessions and tap Process recording to try again."
        case .notRecorded:
            return "The camera wasn't ready, so nothing was recorded. Please try again."
        case nil:
            return ""
        }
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

/// Chooses the self-timer on two wheels, like the Clock app's timer: any
/// whole number of seconds from 5 to 30, or off.
struct TimerPicker: View {
    @Binding var countdown: Int
    @Binding var autoStop: Int
    @Environment(\.dismiss) private var dismiss

    static let choices = [0] + Array(5...30)

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                HStack(spacing: 0) {
                    wheel("Countdown", off: "None", value: $countdown)
                    wheel("Stop after", off: "Manual", value: $autoStop)
                }
                Text(summary)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal)
                Spacer(minLength: 0)
            }
            .padding(.top, 8)
            .navigationTitle("Self-timer")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
        .presentationDetents([.medium])
    }

    private func wheel(_ title: String, off: String, value: Binding<Int>) -> some View {
        VStack(spacing: 0) {
            Text(title).font(.headline)
            Picker(title, selection: value) {
                ForEach(Self.choices, id: \.self) { n in
                    Text(n == 0 ? off : "\(n) sec").monospacedDigit().tag(n)
                }
            }
            .pickerStyle(.wheel)
        }
        .frame(maxWidth: .infinity)
    }

    private var summary: String {
        let start = countdown > 0 ? "Recording starts \(countdown) seconds after you tap the red button"
                                  : "Recording starts as soon as you tap the red button"
        let stop = autoStop > 0 ? "and stops by itself after \(autoStop) seconds."
                                : "and stops when you tap it again."
        let cue = countdown > 0 || autoStop > 0 ? " The last 3 seconds are counted aloud, with a flash on each number." : ""
        return start + " " + stop + cue
    }
}

/// Speaks the countdown and plays the chimes. Neither uses system sounds: those are
/// silenced by the ring/silent switch, and a countdown nobody hears from
/// across the room is no help to someone recording themselves.
///
/// The countdown is rendered to audio beforehand: live speech starts a
/// varying moment after it is asked for, which put the numbers off the flashes.
@MainActor
final class Announcer {
    enum Clip: String, CaseIterable {
        case startsIn = "Recording starts in", endsIn = "Recording ends in"
        case three = "3", two = "2", one = "1"
    }

    static let shared = Announcer()
    private let synthesizer = AVSpeechSynthesizer()
    private var startChime: AVAudioPlayer?
    private var endChime: AVAudioPlayer?
    private var clips: [Clip: AVAudioPlayer] = [:]
    private var renderers: [AVSpeechSynthesizer] = []

    /// Renders the countdown's words and the chimes, once.
    func prepare() {
        guard renderers.isEmpty else { return }
        // Off the main thread: computing the notes takes a moment.
        Task {
            let (up, down) = await Task.detached { (Sound.arpeggio(rising: true), Sound.arpeggio(rising: false)) }.value
            startChime = try? AVAudioPlayer(data: up)
            endChime = try? AVAudioPlayer(data: down)
            startChime?.prepareToPlay()
            endChime?.prepareToPlay()
        }
        for clip in Clip.allCases {
            let renderer = AVSpeechSynthesizer()
            renderers.append(renderer)
            let recording = SpeechRecording()
            renderer.write(Self.utterance(clip.rawValue)) { buffer in
                guard let wav = recording.add(buffer) else { return }
                Task { @MainActor in
                    guard self.clips[clip] == nil, let player = try? AVAudioPlayer(data: wav) else { return }
                    player.prepareToPlay()
                    self.clips[clip] = player
                }
            }
        }
    }

    func duration(_ clip: Clip) -> Double { clips[clip]?.duration ?? 1.2 }

    func play(_ clip: Clip) {
        activate()
        guard let player = clips[clip] else { say(clip.rawValue); return }
        player.currentTime = 0
        player.play()
    }

    /// Marks the moment recording starts (rising) or stops (falling).
    func chime(rising: Bool) {
        activate()
        let player = rising ? startChime : endChime
        player?.currentTime = 0
        player?.play()
    }

    func say(_ text: String) {
        activate()
        clips.values.forEach { $0.stop() }
        synthesizer.stopSpeaking(at: .immediate)
        synthesizer.speak(Self.utterance(text))
    }

    private static func utterance(_ text: String) -> AVSpeechUtterance {
        let utterance = AVSpeechUtterance(string: text)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.volume = 1
        return utterance
    }

    private func activate() {
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try? session.setActive(true)
    }
}

/// Collects synthesized speech and returns it as a WAV with the silence
/// before and after the words cut off.
final class SpeechRecording: @unchecked Sendable {
    private var samples: [Float] = []
    private var rate = 22_050.0
    private var finished = false

    /// The WAV once the last (empty) buffer arrives; nil until then.
    func add(_ buffer: AVAudioBuffer) -> Data? {
        guard !finished, let pcm = buffer as? AVAudioPCMBuffer else { return nil }
        let n = Int(pcm.frameLength)
        if n > 0 {
            rate = pcm.format.sampleRate
            let step = pcm.stride
            if let f = pcm.floatChannelData { for i in 0..<n { samples.append(f[0][i * step]) } }
            else if let v = pcm.int16ChannelData { for i in 0..<n { samples.append(Float(v[0][i * step]) / 32_768) } }
            else if let v = pcm.int32ChannelData { for i in 0..<n { samples.append(Float(v[0][i * step]) / 2_147_483_648) } }
            return nil
        }
        finished = true
        let loud = (samples.map(abs).max() ?? 0) * 0.03
        guard loud > 0, let first = samples.firstIndex(where: { abs($0) > loud }),
              let last = samples.lastIndex(where: { abs($0) > loud }) else { return nil }
        return Sound.wav(samples: samples[first...last].map(Double.init), rate: Int(rate))
    }
}

enum Sound {
    /// A soft piano arpeggio, C major: up to start, down to end.
    static func arpeggio(rising: Bool) -> Data {
        let rate = 44_100.0, spacing = 0.12, ring = 1.3
        let up = [523.25, 659.26, 783.99, 1046.50]   // C5 E5 G5 C6
        let notes = rising ? up : up.reversed()
        var out = [Double](repeating: 0, count: Int((spacing * Double(notes.count - 1) + ring) * rate))
        for (k, f) in notes.enumerated() {
            let start = Int(Double(k) * spacing * rate)
            for i in 0..<Int(ring * rate) {
                let t = Double(i) / rate
                var v = 0.0
                // A struck string: overtones slightly sharp and quicker to
                // die away, and two strings a touch apart per note.
                for n in 1...6 {
                    let h = Double(n), partial = f * h * (1 + 0.0004 * h * h).squareRoot()
                    let level = pow(h, -1.6) * exp(-t * (2.6 + 1.5 * h))
                    v += level * (sin(2 * .pi * partial * t) + sin(2 * .pi * partial * 1.0007 * t)) / 2
                }
                out[start + i] += v * min(1, t / 0.004) * min(1, (ring - t) / 0.1)
            }
        }
        let peak = out.map(abs).max() ?? 1
        return wav(samples: out.map { $0 / peak * 0.5 }, rate: Int(rate))
    }

    /// 16-bit mono WAV.
    static func wav(samples: [Double], rate: Int) -> Data {
        var data = Data()
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        data.append(contentsOf: Array("RIFF".utf8)); put(UInt32(36 + samples.count * 2))
        data.append(contentsOf: Array("WAVEfmt ".utf8)); put(UInt32(16)); put(UInt16(1)); put(UInt16(1))
        put(UInt32(rate)); put(UInt32(rate * 2)); put(UInt16(2)); put(UInt16(16))
        data.append(contentsOf: Array("data".utf8)); put(UInt32(samples.count * 2))
        for v in samples { put(Int16(max(-1, min(1, v)) * 32_767)) }
        return data
    }
}
