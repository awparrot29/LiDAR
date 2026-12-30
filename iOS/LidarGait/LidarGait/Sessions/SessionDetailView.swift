import SwiftUI
import Charts
import UniformTypeIdentifiers
import AVKit

/// One session: the stick figure, the angle and detrended-depth charts, and
/// a share button that hands over the whole bundle.
@available(iOS 17.0, *)
struct SessionDetailView: View {
    let session: Session

    @EnvironmentObject private var store: SessionStore
    @Environment(\.dismiss) private var dismiss

    /// Gait-pipeline tests only: kept for the detrended-depth charts.
    @State private var series: GaitSeries?
    /// Every test's points, angles and traces, for the figure and charts.
    @State private var figureSeries: FigureSeries?
    @State private var loadFailed = false
    @State private var showShare = false
    @State private var showDeleteConfirmation = false
    @State private var exportURL: URL?
    @State private var exportFailed: String?
    @State private var processFailed: String?
    /// The last test used, the default for a recording with none chosen yet.
    @AppStorage("testID") private var lastTestID: String = MDSTest.gait.rawValue
    @State private var showCrop = false
    @State private var page: Page = .video

    enum Page: String, Identifiable {
        case video = "Video", figure = "Figure", charts = "Charts", details = "Details"
        var id: String { rawValue }
    }

    /// Video and details are there even when nothing was measured: seeing the
    /// video is how you tell a framing problem from a processing one.
    private var pages: [Page] { figureSeries == nil ? [.video, .details] : [.video, .figure, .charts, .details] }

    @ViewBuilder private var pageView: some View {
        switch (page, figureSeries) {
        case (.figure, let figure?): SkeletonPlaybackView(session: current, series: figure)
        case (.charts, let figure?): MeasurementChartsView(session: current, figure: figure, gait: series)
        case (.details, _):          DiagnosticsView(session: current)
        default:                     VideoTab(session: current)
        }
    }

    /// The store's current copy: it changes once a "Process recording" run
    /// finishes, while `session` is the snapshot this screen was opened with.
    private var current: Session { store.sessions.first { $0.id == session.id } ?? session }

    var body: some View {
        Group {
            if figureSeries != nil || loadFailed {
                VStack(spacing: 0) {
                    // A switch at the top, not a second tab bar: that sat
                    // underneath the app's own and was half covered by it.
                    Picker("Show", selection: $page) {
                        ForEach(pages) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .padding(.horizontal)
                    .padding(.vertical, 8)
                    pageView
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            } else {
                ProgressView("Loading…")
            }
        }
        // Rebuilt after processing again: the figure may be another test's.
        .id(current.processedAt)
        .safeAreaInset(edge: .bottom) {
            if !current.isProcessed || store.processingID == session.id { processPanel }
        }
        .sheet(isPresented: $showCrop) {
            EditRecordingView(session: current,
                     test: current.testChosen ? current.test : (MDSTest(rawValue: lastTestID) ?? .gait),
                     onProcess: { range, rotation, test in
                         showCrop = false
                         lastTestID = test.rawValue
                         Task {
                             do {
                                 try await store.process(current, test: test, crop: range, rotation: rotation)
                                 loadSeries()
                             } catch {
                                 processFailed = error.localizedDescription
                             }
                         }
                     },
                     onLater: { showCrop = false })
        }
        .alert("Couldn't process this recording", isPresented: Binding(
            get: { processFailed != nil }, set: { if !$0 { processFailed = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(processFailed ?? "")
        }
        .safeAreaInset(edge: .top) {
            // The capture check's finding stays visible on every tab: the
            // charts of a recording with no usable depth look plausible.
            if let warning = current.captureWarning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.white)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.orange)
            }
        }
        .navigationTitle(current.testChosen ? current.test.label.replacingOccurrences(of: "\(current.test.rawValue) · ", with: "") : "New recording")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button {
                        exportCSVs()
                    } label: {
                        Label("Download CSVs", systemImage: "tablecells")
                    }
                    .disabled(!current.isProcessed)

                    // For the wrong test, crop or rotation chosen the first time.
                    Button {
                        showCrop = true
                    } label: {
                        Label("Change test or crop", systemImage: "slider.horizontal.below.rectangle")
                    }
                    .disabled(!current.isProcessed || store.processingID != nil || !DepthArchive.canProcess(current))

                    Button {
                        showShare = true
                    } label: {
                        Label("Share whole session", systemImage: "shippingbox")
                    }

                    Divider()

                    Button(role: .destructive) {
                        showDeleteConfirmation = true
                    } label: {
                        Label("Delete recording", systemImage: "trash")
                    }
                    .disabled(store.processingID == session.id)
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
            }
        }
        .sheet(isPresented: $showShare) {
            ShareSheet(items: [session.url])
        }
        .sheet(item: $exportURL) { url in
            ShareSheet(items: [url])
        }
        .alert("Delete this recording?", isPresented: $showDeleteConfirmation) {
            Button("Delete", role: .destructive) {
                store.delete(session)
                dismiss()
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("The video, depth maps and CSVs are all removed. This can't be undone.")
        }
        .alert("Export failed", isPresented: Binding(get: { exportFailed != nil }, set: { if !$0 { exportFailed = nil } })) {
            Button("OK") { exportFailed = nil }
        } message: {
            Text(exportFailed ?? "")
        }
        .task { loadSeries() }
    }

    private func loadSeries() {
        if current.test.isHand || current.test.usesKeypointModel {
            figureSeries = current.test.isHand
                ? HandSeries.load(session: current, frameRate: current.frameRate).map(FigureSeries.init(hand:))
                : KeypointTest(test: current.test)?.figure(current)
            series = nil
            loadFailed = figureSeries == nil
            return
        }
        let loaded = GaitSeries.load(session: current, frameRate: current.frameRate)
        series = loaded
        figureSeries = loaded.map(FigureSeries.init(gait:))
        loadFailed = loaded == nil
    }

    /// Shown on a recording whose processing never finished (the app was
    /// left, the screen locked, or it failed), which used to be stuck as
    /// "unprocessed" with no way forward.
    private var processPanel: some View {
        VStack(spacing: 8) {
            if store.processingID == session.id {
                ProgressView(store.processingMessage)
                    .font(.callout.monospacedDigit())
                Text("About a minute. The screen stays on; please keep the app open.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                Text("This recording hasn't been measured yet.")
                    .font(.callout)
                    .multilineTextAlignment(.center)
                Button {
                    showCrop = true
                } label: {
                    Label("Check and process", systemImage: "slider.horizontal.below.rectangle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(store.processingID != nil)
            }
        }
        .padding()
        .frame(maxWidth: .infinity)
        .background(.regularMaterial)
    }

    /// Bundles just the 18 analysis CSVs, which is what anyone actually wants
    /// to open in a spreadsheet or a notebook. Sharing the whole session
    /// hands over 30 MB of video and thousands of depth PNGs alongside them.
    private func exportCSVs() {
        do {
            let fm = FileManager.default
            let staging = fm.temporaryDirectory
                .appendingPathComponent("LidarGait-\(session.id)-csv", isDirectory: true)
            try? fm.removeItem(at: staging)
            try fm.createDirectory(at: staging, withIntermediateDirectories: true)

            let files = try fm.contentsOfDirectory(at: session.dataDir, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension.lowercased() == "csv" }
            guard !files.isEmpty else {
                exportFailed = "This recording has no CSVs yet."
                return
            }
            for file in files {
                try fm.copyItem(at: file, to: staging.appendingPathComponent(file.lastPathComponent))
            }
            // joints.csv is the long-format version of the same numbers, handy
            // for pandas; ship it alongside rather than making people pick.
            for extra in [session.jointsURL,
                          session.url.appendingPathComponent("vision_joints.csv")]
            where fm.fileExists(atPath: extra.path) {
                try fm.copyItem(at: extra, to: staging.appendingPathComponent(extra.lastPathComponent))
            }

            var archive = fm.temporaryDirectory
                .appendingPathComponent("LidarGait-\(session.id)-csv.zip")
            try? fm.removeItem(at: archive)
            try zip(directory: staging, to: &archive)
            exportURL = archive
        } catch {
            exportFailed = error.localizedDescription
        }
    }

    /// Zips via NSFileCoordinator, which is the only zip Foundation exposes
    /// on iOS without pulling in a dependency. It archives a directory into a
    /// single file, which is exactly what is wanted here.
    private func zip(directory: URL, to destination: inout URL) throws {
        var coordinatorError: NSError?
        var copyError: Error?
        let target = destination

        NSFileCoordinator().coordinate(readingItemAt: directory,
                                       options: [.forUploading],
                                       error: &coordinatorError) { zipped in
            do { try FileManager.default.moveItem(at: zipped, to: target) }
            catch { copyError = error }
        }
        if let coordinatorError { throw coordinatorError }
        if let copyError { throw copyError }
        destination = target
    }
}

/// Charts for any test, as the web app's graphs (angles.py): a summary of
/// how much was tracked and each angle's range, every angle over time, the
/// distance from the camera of the profile's key points (*_TRACES), and any
/// point along any axis. Gait recordings also get the detrended depth.
@available(iOS 17.0, *)
struct MeasurementChartsView: View {
    let session: Session
    let figure: FigureSeries
    let gait: GaitSeries?

    @State private var point = 0
    @State private var axis = 2

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 28) {
                if session.isEmpty {
                    DiagnosticsBanner(session: session)
                }
                summary

                if !figure.angles.isEmpty {
                    Text("Joint angles").font(.headline)
                    ForEach(figure.angles.indices, id: \.self) { k in
                        chart(figure.angles[k].values.map(Double.init), title: Self.title(figure.angles[k].name),
                              unit: "Degrees", color: .purple)
                    }
                }

                Text("Distance from the camera").font(.headline)
                Text("How far each point is from the phone over time.")
                    .font(.caption).foregroundStyle(.secondary)
                ForEach(figure.traces, id: \.self) { k in
                    chart(component(k, 2), title: Self.title(figure.names[k]), unit: "Metres", color: .blue)
                }

                Text("Any point").font(.headline)
                Picker("Point", selection: $point) {
                    ForEach(figure.names.indices, id: \.self) { Text(Self.title(figure.names[$0])).tag($0) }
                }
                Picker("Direction", selection: $axis) {
                    Text("Sideways (x)").tag(0); Text("Up-down (y)").tag(1); Text("Depth (z)").tag(2)
                }
                .pickerStyle(.segmented)
                Text(axis == 1 ? "Measured from the camera; y grows downwards, as in the CSVs."
                               : "Measured from the camera, as in the CSVs.")
                    .font(.caption).foregroundStyle(.secondary)
                chart(component(point, axis), title: Self.title(figure.names[min(point, figure.names.count - 1)]),
                      unit: "Metres", color: .teal)

                if let gait {
                    Text("Detrended depth").font(.headline)
                    Text("Degree-2 trend removed, so the walk toward the camera drops out and the gait cycle is what's left.")
                        .font(.caption).foregroundStyle(.secondary)
                    ForEach([Joint.leftKnee, .rightKnee, .leftAnkle, .rightAnkle], id: \.self) { joint in
                        chart((gait.detrendedZ[joint] ?? []).map(Double.init), title: joint.csvName.capitalized,
                              unit: "Metres", color: .blue)
                    }
                }
            }
            .padding()
        }
    }

    /// As the web app's summary(): frames tracked, and each angle's range.
    private var summary: some View {
        let n = max(figure.frameCount, 1)
        return VStack(alignment: .leading, spacing: 6) {
            Text("Summary").font(.headline)
            Text("\(figure.trackedFrames) of \(figure.frameCount) frames tracked (\(Int((100.0 * Double(figure.trackedFrames) / Double(n)).rounded()))%)")
                .font(.callout)
            if !figure.angles.isEmpty {
                Grid(alignment: .trailing, horizontalSpacing: 12, verticalSpacing: 4) {
                    GridRow {
                        Text("Angle").gridColumnAlignment(.leading)
                        Text("Min"); Text("Median"); Text("Max"); Text("Valid")
                    }
                    .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                    ForEach(figure.angles.indices, id: \.self) { k in
                        let v = figure.angles[k].values.filter(\.isFinite).sorted()
                        GridRow {
                            Text(Self.title(figure.angles[k].name)).gridColumnAlignment(.leading)
                            Text(v.first.map { String(format: "%.1f°", $0) } ?? "—")
                            Text(v.isEmpty ? "—" : String(format: "%.1f°", v[v.count / 2]))
                            Text(v.last.map { String(format: "%.1f°", $0) } ?? "—")
                            Text("\(Int((100.0 * Double(v.count) / Double(n)).rounded()))%")
                        }
                        .font(.caption.monospacedDigit())
                    }
                }
            }
        }
    }

    private func component(_ k: Int, _ axis: Int) -> [Double] {
        guard figure.positions.indices.contains(k) else { return [] }
        return figure.positions[k].map { p in FigureSeries.usable(p) ? Double(p[axis]) : .nan }
    }

    private func chart(_ values: [Double], title: String, unit: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.subheadline.weight(.medium))
            Chart {
                // NaN frames are dropped rather than plotted as zero: an
                // undefined value is a gap in the trace, not a measurement.
                ForEach(Array(values.enumerated()).filter { $0.element.isFinite }, id: \.offset) { i, v in
                    LineMark(x: .value("Time", figure.time(i)), y: .value(unit, v))
                        .foregroundStyle(color)
                }
            }
            .chartXAxisLabel("Seconds")
            .chartYAxisLabel(unit)
            .chartYScale(domain: .automatic(includesZero: false))
            .frame(height: 150)
        }
    }

    /// "left ankle dorsiflexion" -> "Left ankle dorsiflexion"; keeps "PIP".
    static func title(_ name: String) -> String { name.prefix(1).uppercased() + name.dropFirst() }
}

/// Shares the session folder itself, so AirDrop hands over the video, the
/// depth PNGs and all 18 CSVs in one go — the same bundle the Flask app eats.
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}

/// `.sheet(item:)` needs Identifiable and URL isn't, by design — a URL is a
/// value, not an entity. Scoped to this file rather than made a global
/// conformance on a Foundation type.
extension URL: @retroactive Identifiable {
    public var id: String { absoluteString }
}

/// Plays the recorded walk back, standing it upright.
///
/// ARKit hands over frames in the sensor's native landscape orientation
/// whatever way the phone is held, so a portrait recording plays back on its
/// side. The rotation is applied as a **video composition at playback time**,
/// not baked into rgb.mp4: the bundle has to stay byte-compatible with Stray
/// Scanner, and writing a display transform into the file would make OpenCV
/// auto-rotate it on the Python side and then rotate it again from imu.csv,
/// landing the subject on their side in the analysis instead of the video.
///
/// The angle comes from the same DepthMapping the analysis measured, so the
/// video and the stick figure agree. `Rotate` steps it by hand when that
/// measurement was a fallback and got it wrong.
@available(iOS 17.0, *)
struct VideoTab: View {
    let session: Session

    @State private var player: AVPlayer?
    @State private var extraQuarterTurns = 0
    @State private var baseDegrees: Double = 90

    private var degrees: Double {
        (baseDegrees + Double(extraQuarterTurns) * 90).truncatingRemainder(dividingBy: 360)
    }

    var body: some View {
        Group {
            if FileManager.default.fileExists(atPath: session.rgbURL.path) {
                VStack(spacing: 0) {
                    VideoPlayer(player: player)
                    HStack {
                        Spacer()
                        Button {
                            extraQuarterTurns += 1
                            rebuild()
                        } label: {
                            Label("Turn video", systemImage: "rotate.right")
                        }
                        .font(.caption)
                    }
                    .padding(.horizontal)
                    .padding(.vertical, 8)
                    .background(.thinMaterial)
                }
                .task {
                    if let manifest = SessionStore.manifest(at: session.url) {
                        // Processed: the alignment actually measured. Not yet:
                        // the rotation chosen on the edit screen.
                        baseDegrees = Self.degrees(for: manifest.processedAt == nil
                                                   ? RecordingRotation.mapping(manifest.rotation)
                                                   : manifest.depthMapping)
                    }
                    rebuild()
                }
                .onDisappear { player?.pause() }
            } else {
                ContentUnavailableView("No video", systemImage: "film",
                                       description: Text("rgb.mp4 is missing from this session."))
            }
        }
    }

    /// The rotation that stands the recording up, matching how the depth
    /// buffer is turned for the analysis.
    static func degrees(for mapping: DepthMapping) -> Double {
        switch mapping {
        case .rotate90CW:  return 90
        case .rotate90CCW: return 270
        case .identity:    return 0
        case .rotate180:   return 180
        }
    }

    private func rebuild() {
        let asset = AVURLAsset(url: session.rgbURL)
        let item = AVPlayerItem(asset: asset)
        Task {
            if let composition = await Self.rotation(for: asset, degrees: degrees) {
                item.videoComposition = composition
            }
            await MainActor.run {
                player?.pause()
                player = AVPlayer(playerItem: item)
            }
        }
    }

    /// Builds a composition that rotates the frame and resizes the render
    /// surface to match, so a 90-degree turn produces a portrait video rather
    /// than a landscape one with the subject cropped out of the sides.
    static func rotation(for asset: AVURLAsset, degrees: Double) async -> AVMutableVideoComposition? {
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let size = try? await track.load(.naturalSize),
              let duration = try? await asset.load(.duration)
        else { return nil }

        let radians = CGFloat(degrees * .pi / 180)
        let quarterTurned = degrees == 90 || degrees == 270
        let rendered = quarterTurned ? CGSize(width: size.height, height: size.width) : size

        // Rotate about the origin, then translate the result back into frame.
        var transform = CGAffineTransform(rotationAngle: radians)
        switch degrees {
        case 90:  transform = transform.concatenating(.init(translationX: size.height, y: 0))
        case 180: transform = transform.concatenating(.init(translationX: size.width, y: size.height))
        case 270: transform = transform.concatenating(.init(translationX: 0, y: size.width))
        default:  break
        }

        let layer = AVMutableVideoCompositionLayerInstruction(assetTrack: track)
        layer.setTransform(transform, at: .zero)

        let instruction = AVMutableVideoCompositionInstruction()
        instruction.timeRange = CMTimeRange(start: .zero, duration: duration)
        instruction.layerInstructions = [layer]

        let composition = AVMutableVideoComposition()
        composition.instructions = [instruction]
        composition.renderSize = rendered
        composition.frameDuration = CMTime(value: 1, timescale: 60)
        return composition
    }
}

/// Why a recording produced no joints, read straight out of its manifest.
@available(iOS 17.0, *)
struct DiagnosticsView: View {
    let session: Session

    var body: some View {
        Form { DiagnosticsBanner(session: session) }
    }
}

@available(iOS 17.0, *)
struct DiagnosticsBanner: View {
    let session: Session
    @State private var manifest: SessionManifest?

    var body: some View {
        Section {
            if let m = manifest {
                LabeledContent("Test") { Text(m.testID == nil && m.processedAt == nil ? "Not chosen yet" : m.test.label) }
                LabeledContent("Recorded") { Text(m.startedAt.formatted(date: .abbreviated, time: .shortened)) }
                LabeledContent("Usable depth") {
                    Text(m.confidenceUsable.map { String(format: "%.0f%%", $0 * 100) } ?? "not checked")
                        .foregroundStyle(m.captureWarning != nil ? Color.orange : Color.primary)
                }
                LabeledContent("Frames tracked") {
                    Text("\(m.resolvedFrames) of \(m.processedRange.count)")
                        .foregroundStyle(m.resolvedFrames == 0 ? .red : .primary)
                }
                LabeledContent("Part measured") {
                    let r = m.processedRange, fps = Swift.max(m.frameRate, 1)
                    Text(r.count == m.frameCount
                         ? "whole recording"
                         : String(format: "%.1f–%.1f s of %.1f s", Double(r.lowerBound) / fps,
                                  Double(r.upperBound) / fps, Double(m.frameCount) / fps))
                }
                ForEach(m.rejectionSummary.filter { !HandLabel.isLabelCount($0.key) }
                            .sorted { $0.value > $1.value }, id: \.key) { kind, count in
                    LabeledContent(kind.capitalized) { Text("\(count) frames") }
                        .font(.caption)
                }
                if let note = HandLabel.note(m) {
                    Label(note, systemImage: "hand.raised")
                        .font(.caption)
                }
                if let note = Unsteady.note(m) {
                    Label(note, systemImage: "exclamationmark.triangle")
                        .font(.callout)
                        .foregroundStyle(.orange)
                }
                DisclosureGroup("Technical details") {
                    LabeledContent("Capture rate") { Text(String(format: "%.1f fps", m.frameRate)) }
                    LabeledContent("Dropped by encoder") { Text("\(m.droppedFrames)") }
                    LabeledContent("Depth alignment") {
                        Text(m.depthMappingUsedFallback ? "fallback (\(m.depthMapping.rawValue))" : m.depthMapping.rawValue)
                            .foregroundStyle(m.depthMappingUsedFallback ? .orange : .primary)
                    }
                    // Only the whole-body tests measure these.
                    if !m.test.isHand && !m.test.usesKeypointModel {
                        LabeledContent("Alignment fit") { Text(String(format: "%.0f%% plausible", m.depthMappingPlausibility * 100)) }
                        LabeledContent("Impossible samples dropped") { Text("\(m.impossibleSamples)") }
                        LabeledContent("Samples snapped onto subject") { Text("\(m.relocatedSamples)") }
                    }
                    LabeledContent("Points dropped (frame kept)") { Text("\(m.prunedJoints)") }
                    LabeledContent("Gaps written as NaN") { Text("\(m.gapSamples)") }
                }
            } else {
                Text("No manifest for this recording.")
            }
        } header: {
            Text(session.isEmpty ? "Nothing was tracked" : "About this recording")
        } footer: {
            Text(footerText)
        }
        .task { manifest = SessionStore.manifest(at: session.url) }
    }

    private var footerText: String {
        guard let m = manifest else { return "" }
        if m.resolvedFrames > 0 { return "" }
        if m.depthMappingUsedFallback {
            return "The depth alignment step couldn't find a rotation that produced a human-sized subject, so nothing passed the plausibility checks. The raw capture is intact — the video and depth maps are still here, so this recording can be re-run once the alignment is fixed."
        }
        return m.processedAt == nil ? "" : "Every frame was rejected. The most common reason is listed above. Check in the video that the \(m.test.subject) stayed in view and that the right test was chosen (the ··· menu can change it). Otherwise record the test again."
    }
}
