import SwiftUI
import AVKit

/// "Edit recording": crop and rotate a recording before it is processed.
///
/// Crop: the ends of a walk are where results go wrong (the person still
/// walking to their spot at the start, or partly out of view at the end). The
/// coloured strip shows the live checks made during recording
/// (live_quality.csv), Auto-crop keeps the longest stretch with the whole body
/// in view (CropSuggestion), and the white handles adjust it. While a handle
/// is dragged the video shows the exact frame at that edge of the analysed
/// part: the first kept frame for the start, the last kept frame for the end.
///
/// Rotate: for a phone that wasn't held upright. It changes what is analysed
/// (Vision only finds an upright person), not just the preview.
@available(iOS 17.0, *)
struct EditRecordingView: View {
    let session: Session
    /// The test to start from (the last one used, or the recording's own).
    let test: MDSTest
    /// Something to know about this recording, shown first.
    var notice: String? = nil
    var onProcess: (_ crop: Range<Int>, _ rotation: Int, _ test: MDSTest) -> Void
    var onLater: () -> Void

    @State private var samples: [LiveQualitySample] = []
    /// The longest stretch with the whole body in view, whatever the test.
    @State private var bodySuggestion: Range<Int>?
    private var suggestion: Range<Int>? { CropSuggestion.applies(to: chosenTest) ? bodySuggestion : nil }
    @State private var frameCount = 1
    @State private var frameRate = 60.0
    /// First kept frame, and one past the last kept frame.
    @State private var start: Double = 0
    @State private var end: Double = 1
    @State private var rotation = 0
    /// Which MDS-UPDRS test this recording is: chosen on the record screen
    /// before recording (and saved with it); changeable here to fix a mistake.
    @State private var chosenTest: MDSTest = .gait
    @State private var showTestPicker = false
    /// What automatic detection found (nil: not run, or nothing clear), and
    /// whether it is still running.
    @State private var detectedRotation: Int?
    @State private var detecting = false
    /// Loaded, and the rotation check finished: processing earlier would use
    /// the wrong way up.
    @State private var ready = false
    @State private var player: AVPlayer?
    /// Presentation time of every video frame, so frame i can be shown
    /// exactly: a recording's frames aren't spaced at exactly 1/60 s.
    @State private var frameTimes: [CMTime] = []
    /// Which edge the video is showing.
    @State private var showing: Edge = .start

    private enum Edge { case start, end }

    /// Shortest crop allowed, seconds.
    private let minimumLength = 0.5

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                ZStack(alignment: .bottomLeading) {
                    VideoPlayer(player: player)
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                    Text(frameCaption)
                        .font(.caption.monospacedDigit().weight(.semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(.black.opacity(0.6), in: Capsule())
                        .padding(8)
                }
                .frame(maxHeight: .infinity)

                if let notice {
                    Label(notice, systemImage: "exclamationmark.triangle.fill")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Text(rotationNote)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(detectedRotation != nil && detectedRotation != 0 ? .orange : .secondary)

                Text(explanation)
                    .font(.callout)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)

                VStack(spacing: 6) {
                    strip.frame(height: 44)
                    HStack {
                        Text(time(start))
                        Spacer()
                        Text("keeping \(String(format: "%.1f", (end - start) / frameRate)) s of \(String(format: "%.1f", Double(frameCount) / frameRate)) s")
                            .fontWeight(.semibold)
                        Spacer()
                        Text(time(end))
                    }
                    .font(.caption.monospacedDigit())
                    if CropSuggestion.applies(to: chosenTest) { legend }
                }

                HStack(spacing: 8) {
                    Button {
                        if let suggestion { apply(suggestion) }
                    } label: {
                        Label("Auto", systemImage: "wand.and.stars").frame(maxWidth: .infinity)
                    }
                    .disabled(suggestion == nil)
                    .opacity(CropSuggestion.applies(to: chosenTest) ? 1 : 0.4)

                    Button {
                        apply(0..<frameCount)
                    } label: {
                        Label("Whole", systemImage: "arrow.left.and.right").frame(maxWidth: .infinity)
                    }

                    Button {
                        rotation = (rotation + 1) % 4
                        Task { await rebuildPlayer() }
                    } label: {
                        Label(rotation == 0 ? "Rotate" : "\(rotation * 90)°", systemImage: "rotate.right")
                            .frame(maxWidth: .infinity)
                    }
                    .disabled(!ready)
                }
                .buttonStyle(.bordered)
                .labelStyle(.titleAndIcon)

                testMenu

                Button {
                    player?.pause()
                    onProcess(Int(start.rounded())..<Int(end.rounded()), rotation, chosenTest)
                } label: {
                    Label("Process", systemImage: "gearshape.2")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
                .disabled(!ready || !TestPicker.available(chosenTest))
            }
            .padding()
            .navigationTitle("Edit recording")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Later") { player?.pause(); onLater() }
                }
            }
        }
        .interactiveDismissDisabled()
        .task { await load() }
    }

    // MARK: - Test

    /// The test, grouped as the web app's dropdown. Opens as a list page
    /// rather than a pop-up menu: a menu of 20 tests opening from the bottom
    /// of the screen is hard to scroll without picking one by accident.
    private var testMenu: some View {
        Button { showTestPicker = true } label: {
            HStack {
                Image(systemName: chosenTest.isHand ? "hand.raised" : chosenTest.isFoot ? "shoeprints.fill"
                      : chosenTest.isSpine ? "figure.stand" : "figure.walk")
                VStack(alignment: .leading, spacing: 1) {
                    Text("Test").font(.caption2).foregroundStyle(.secondary)
                    Text(chosenTest.label).font(.callout.weight(.semibold)).lineLimit(1)
                }
                Spacer()
                Text("Change").font(.caption)
                Image(systemName: "chevron.right").font(.caption)
            }
            .padding(10)
            .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.12)))
        }
        .foregroundStyle(.primary)
        .sheet(isPresented: $showTestPicker) {
            TestPicker(selection: $chosenTest)
        }
        // A crop made for a whole-body test doesn't suit the others.
        .onChange(of: chosenTest) { _, new in
            if let body = bodySuggestion, !CropSuggestion.applies(to: new),
               Int(start.rounded())..<Int(end.rounded()) == body { apply(0..<frameCount) }
        }
    }

    // MARK: - Strip

    /// The recording's timeline, coloured by the live checks, with the kept
    /// part clear and the cropped-off ends dimmed.
    private var strip: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let x = { (frame: Double) in CGFloat(frame / Double(max(frameCount, 1))) * w }
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 6).fill(Color.gray.opacity(0.25))
                // The live checks look for a whole body, so on a hand, foot or
                // posture test they'd paint a good recording red.
                ForEach(Array((CropSuggestion.applies(to: chosenTest) ? samples : []).enumerated()), id: \.offset) { _, s in
                    Rectangle()
                        .fill(color(for: s))
                        .frame(width: max(2, w / CGFloat(max(samples.count, 1))))
                        .offset(x: x(Double(s.frame)))
                }
                // Dim what will be cut off.
                Rectangle().fill(.black.opacity(0.55)).frame(width: x(start))
                Rectangle().fill(.black.opacity(0.55)).frame(width: max(0, w - x(end))).offset(x: x(end))
                handle.offset(x: x(start) - 8)
                    .gesture(DragGesture().onChanged { v in
                        let f = (Double(v.location.x / w) * Double(frameCount)).rounded()
                        start = min(max(0, f), end - minimumLength * frameRate)
                        show(.start)
                    })
                handle.offset(x: x(end) - 8)
                    .gesture(DragGesture().onChanged { v in
                        let f = (Double(v.location.x / w) * Double(frameCount)).rounded()
                        end = max(min(Double(frameCount), f), start + minimumLength * frameRate)
                        show(.end)
                    })
            }
            .clipShape(RoundedRectangle(cornerRadius: 6))
        }
    }

    private var handle: some View {
        RoundedRectangle(cornerRadius: 4)
            .fill(.white)
            .frame(width: 16)
            .overlay(RoundedRectangle(cornerRadius: 4).stroke(.black.opacity(0.4)))
            .shadow(radius: 2)
            .contentShape(Rectangle().inset(by: -14))
    }

    private var legend: some View {
        HStack(spacing: 14) {
            key(.green, "whole body in view")
            key(.yellow, "partly out of view")
            key(.red, "not tracked")
        }
        .font(.caption2)
        .foregroundStyle(.secondary)
    }

    private func key(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 4) { Circle().fill(color).frame(width: 8, height: 8); Text(text) }
    }

    private func color(for s: LiveQualitySample) -> Color {
        if CropSuggestion.isGood(s) { return .green }
        switch s.status {
        case .ok, .tooClose:     return .yellow
        case .rejected, .noBody: return .red
        }
    }

    // MARK: - Behaviour

    private var explanation: String {
        if chosenTest.isHand {
            return "The whole recording is kept. Drag the white handles to keep just the part where the hand is doing the test."
        }
        if chosenTest.isSpine {
            return "The whole recording is kept. Drag the white handles to keep just the part where the person is standing still."
        }
        if chosenTest.isFoot {
            return "The whole recording is kept. Drag the white handles to keep just the part where the foot is doing the test."
        }
        if samples.isEmpty {
            return "Drag the white handles to cut the start or end; Rotate if the phone wasn't upright."
        }
        if suggestion == nil {
            return "No stretch had the whole body in view. Drag the handles to keep the best part, or keep the whole recording."
        }
        return "Auto keeps the longest part with the whole body in view. Drag the white handles to adjust; Rotate if the phone wasn't upright."
    }

    private var rotationNote: String {
        if detecting { return "Checking which way up the recording is…" }
        switch detectedRotation {
        case nil:
            return rotation == 0 ? "Upright as recorded" : "Rotated \(rotation * 90)°"
        case let d? where d == rotation:
            return d == 0 ? "Upright as recorded (checked automatically)"
                          : "Phone wasn't upright: rotated \(d * 90)° automatically"
        case let d?:
            return "Rotation: \(rotation * 90)° (set by hand; detected \(d * 90)°)"
        }
    }

    /// Which frame the video is showing, numbered as processing numbers them.
    private var frameCaption: String {
        let f = showing == .start ? Int(start.rounded()) : Int(end.rounded()) - 1
        let label = showing == .start ? "first frame kept" : "last frame kept"
        return "\(label) · frame \(f) · \(String(format: "%.2f", seconds(ofFrame: f))) s"
    }

    private func time(_ frame: Double) -> String { String(format: "%.1f s", frame / frameRate) }

    private func seconds(ofFrame f: Int) -> Double {
        frameTimes.indices.contains(f) ? (frameTimes[f] - (frameTimes.first ?? .zero)).seconds
                                       : Double(f) / frameRate
    }

    private func apply(_ range: Range<Int>) {
        start = Double(range.lowerBound)
        end = Double(range.upperBound)
        show(.start)
    }

    /// Shows the exact frame at one edge of the kept part.
    private func show(_ edge: Edge) {
        showing = edge
        let f = edge == .start ? Int(start.rounded()) : Int(end.rounded()) - 1
        let t = frameTimes.indices.contains(f)
            ? frameTimes[f]
            : CMTime(seconds: Double(max(0, f)) / frameRate, preferredTimescale: 600)
        player?.seek(to: t, toleranceBefore: .zero, toleranceAfter: .zero)
    }

    private func load() async {
        defer { ready = true }
        guard let manifest = SessionStore.manifest(at: session.url) else { return }
        frameCount = max(manifest.frameCount, 1)
        frameRate = manifest.frameRate > 0 ? manifest.frameRate : 60
        rotation = manifest.rotation
        chosenTest = manifest.testID.flatMap(MDSTest.init(rawValue:)) ?? test
        samples = LiveQualitySample.read(from: session.url)
        bodySuggestion = CropSuggestion.suggest(samples, frameCount: frameCount, frameRate: frameRate)
        let initial = (CropSuggestion.applies(to: chosenTest) ? bodySuggestion : nil) ?? manifest.processedRange
        start = Double(initial.lowerBound)
        end = Double(max(initial.upperBound, initial.lowerBound + 1))
        frameTimes = await Self.frameTimes(of: session.rgbURL)
        await rebuildPlayer()

        // Unless a rotation was already chosen for this recording, work out
        // which way up it is: the phone is often held sideways, and the body
        // detector only works on an upright person.
        if manifest.rotationQuarterTurns == nil {
            detecting = true
            let result = await RotationDetector.detect(session: session)
            detecting = false
            detectedRotation = result?.turns
            if let turns = result?.turns, turns != rotation {
                rotation = turns
                await rebuildPlayer()
            }
        }
    }

    /// The video, turned the way it will be analysed, at the current edge.
    private func rebuildPlayer() async {
        let asset = AVURLAsset(url: session.rgbURL)
        let item = AVPlayerItem(asset: asset)
        if let composition = await VideoTab.rotation(
            for: asset, degrees: VideoTab.degrees(for: RecordingRotation.mapping(rotation))) {
            item.videoComposition = composition
        }
        player?.pause()
        player = AVPlayer(playerItem: item)
        show(showing)
    }

    /// Presentation time of each video frame, in order, read without decoding
    /// (compressed samples only), so it is quick even for a long recording.
    /// Frame i here is frame i to the pose pass, which walks the same track.
    static func frameTimes(of url: URL) async -> [CMTime] {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let reader = try? AVAssetReader(asset: asset) else { return [] }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { return [] }
        var times: [CMTime] = []
        while let sample = output.copyNextSampleBuffer() {
            if CMSampleBufferGetNumSamples(sample) > 0 {
                times.append(CMSampleBufferGetPresentationTimeStamp(sample))
            }
        }
        return times.sorted()
    }
}

/// The list of tests, grouped as the web app's dropdown; tests the phone
/// can't do are shown greyed with the reason.
@available(iOS 17.0, *)
struct TestPicker: View {
    static func available(_ test: MDSTest) -> Bool {
        KeypointTest.isAvailable(test)
    }

    @Binding var selection: MDSTest
    @Environment(\.dismiss) private var dismiss
    /// The test whose steps are showing, by number ("3.7").
    @State private var opened: String?

    var body: some View {
        NavigationStack {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 14) {
                        Text("Tap a test to see how to do it.")
                            .font(.title3)
                            .foregroundStyle(.secondary)
                        ForEach(MDSTest.families, id: \.name) { group in
                            Text(group.name).font(.title2.bold()).padding(.top, 8)
                            ForEach(group.tests, id: \.first) { family in
                                card(family).id(family[0].familyNumber)
                            }
                        }
                    }
                    .padding()
                }
                .background(Color(.systemGroupedBackground))
                .onAppear {
                    opened = selection.familyNumber
                    // After the opened card has been laid out.
                    DispatchQueue.main.async { proxy.scrollTo(selection.familyNumber, anchor: .top) }
                }
            }
            .navigationTitle("Which test?")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            }
        }
    }

    private func card(_ family: [MDSTest]) -> some View {
        let test = family.contains(selection) ? selection : family[0]
        let isOpen = opened == test.familyNumber
        return VStack(alignment: .leading, spacing: 14) {
            Button {
                withAnimation { opened = isOpen ? nil : test.familyNumber }
            } label: {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(alignment: .firstTextBaseline) {
                        Text("\(test.familyNumber)  \(test.familyTitle)").font(.title3.bold())
                        Spacer()
                        if family.contains(selection) {
                            Image(systemName: "checkmark.circle.fill").foregroundStyle(.tint)
                        }
                        Image(systemName: isOpen ? "chevron.up" : "chevron.down").foregroundStyle(.secondary)
                    }
                    Text(test.guide.summary).font(.title3)
                }
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityHint(isOpen ? "Hides the steps" : "Shows the steps")

            if isOpen { details(family, test.guide) }
        }
        .padding()
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16))
    }

    /// The choice above the steps, so it can be made without scrolling past
    /// them; any safety warning above both.
    @ViewBuilder
    private func details(_ family: [MDSTest], _ guide: TestGuide) -> some View {
        if let safety = guide.safety {
            Label(safety, systemImage: "exclamationmark.triangle.fill")
                .font(.title3.weight(.semibold))
                .foregroundStyle(.orange)
        }
        if let reason = Self.unavailableReason(family[0]) {
            Text(reason).font(.body).foregroundStyle(.secondary)
        } else {
            HStack(spacing: 10) {
                ForEach(family) { test in
                    Button {
                        selection = test
                        dismiss()
                    } label: {
                        // The tick marks the side in use now.
                        HStack(spacing: 6) {
                            if test == selection, test.sideLabel != nil { Image(systemName: "checkmark") }
                            Text(test.sideLabel ?? "Use this test")
                        }
                            .font(.title3.weight(.semibold))
                            .frame(maxWidth: .infinity, minHeight: 36)
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
        }
        list("What to do", guide.steps, numbered: true)
        list("Setting up the phone", guide.camera, numbered: false)
    }

    private func list(_ title: String, _ items: [String], numbered: Bool) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline).foregroundStyle(.secondary)
            ForEach(Array(items.enumerated()), id: \.offset) { i, item in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(numbered ? "\(i + 1)." : "•").bold().monospacedDigit()
                    Text(item).fixedSize(horizontal: false, vertical: true)
                }
                .font(.title3)
            }
        }
    }

    private static func unavailableReason(_ test: MDSTest) -> String? {
        if case .notOnPhone(let reason) = test.kind { return reason }
        if let t = KeypointTest(test: test), !WholeBodyPose.isInstalled(t.model) {
            return "Not available: the \(t.model.displayName) model isn't in this build."
        }
        return available(test) ? nil : "Not available on this phone."
    }
}
