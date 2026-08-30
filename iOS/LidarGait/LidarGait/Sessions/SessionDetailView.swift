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

    @State private var series: GaitSeries?
    @State private var loadFailed = false
    @State private var showShare = false
    @State private var showDeleteConfirmation = false
    @State private var exportURL: URL?
    @State private var exportFailed: String?

    var body: some View {
        Group {
            if let series {
                TabView {
                    VideoTab(session: session)
                        .tabItem { Label("Video", systemImage: "play.rectangle") }
                    SkeletonPlaybackView(session: session, series: series)
                        .tabItem { Label("Stick figure", systemImage: "figure.walk") }
                    chartsTab(series)
                        .tabItem { Label("Charts", systemImage: "chart.xyaxis.line") }
                }
            } else if loadFailed {
                // The video is still worth showing: when the joint pass comes
                // out empty the recording itself is usually fine, and seeing
                // it is how you tell a framing problem from a code problem.
                TabView {
                    VideoTab(session: session)
                        .tabItem { Label("Video", systemImage: "play.rectangle") }
                    DiagnosticsView(session: session)
                        .tabItem { Label("Diagnosis", systemImage: "stethoscope") }
                }
            } else {
                ProgressView("Loading…")
            }
        }
        .navigationTitle(session.startedAt.formatted(date: .abbreviated, time: .shortened))
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button {
                        exportCSVs()
                    } label: {
                        Label("Download CSVs", systemImage: "tablecells")
                    }
                    .disabled(!session.isProcessed)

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
        .alert("Export failed", isPresented: .constant(exportFailed != nil)) {
            Button("OK") { exportFailed = nil }
        } message: {
            Text(exportFailed ?? "")
        }
        .task {
            let loaded = GaitSeries.load(session: session, frameRate: session.frameRate)
            await MainActor.run {
                series = loaded
                loadFailed = loaded == nil
            }
        }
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

    private func chartsTab(_ series: GaitSeries) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 28) {
                if session.isEmpty {
                    DiagnosticsBanner(session: session)
                }
                Text("Joint angles")
                    .font(.headline)
                ForEach(AngleJoint.all) { spec in
                    angleChart(spec, series: series)
                }

                Text("Detrended depth")
                    .font(.headline)
                Text("Degree-2 trend removed, so the walk toward the camera drops out and the gait cycle is what's left.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                ForEach([Joint.leftKnee, .rightKnee, .leftAnkle, .rightAnkle], id: \.self) { joint in
                    detrendChart(joint, series: series)
                }
            }
            .padding()
        }
    }

    private func angleChart(_ spec: AngleJoint, series: GaitSeries) -> some View {
        let values = series.angles[spec.vertex] ?? []
        return VStack(alignment: .leading, spacing: 4) {
            Text(spec.displayName).font(.subheadline.weight(.medium))
            Chart {
                // NaN frames are dropped rather than plotted as zero: an
                // undefined angle is a gap in the trace, not a straight leg.
                ForEach(Array(values.enumerated()).filter { $0.element.isFinite }, id: \.offset) { i, v in
                    LineMark(x: .value("Time", series.time(i)),
                             y: .value("Angle", Double(v)))
                }
            }
            .chartXAxisLabel("Seconds")
            .chartYAxisLabel("Degrees")
            .frame(height: 150)
        }
    }

    private func detrendChart(_ joint: Joint, series: GaitSeries) -> some View {
        let values = series.detrendedZ[joint] ?? []
        return VStack(alignment: .leading, spacing: 4) {
            Text(joint.csvName.capitalized).font(.subheadline.weight(.medium))
            Chart {
                ForEach(Array(values.enumerated()).filter { $0.element.isFinite }, id: \.offset) { i, v in
                    LineMark(x: .value("Time", series.time(i)),
                             y: .value("Detrended z", Double(v)))
                }
            }
            .chartXAxisLabel("Seconds")
            .chartYAxisLabel("Metres")
            .frame(height: 150)
        }
    }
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

/// Plays the recorded walk back. The bundle's rgb.mp4 is the raw capture, so
/// this is also the ground truth to check the stick figure against.
@available(iOS 17.0, *)
struct VideoTab: View {
    let session: Session
    @State private var player: AVPlayer?

    var body: some View {
        Group {
            if FileManager.default.fileExists(atPath: session.rgbURL.path) {
                VideoPlayer(player: player)
                    .onAppear {
                        // Built here rather than in an initializer: a
                        // SwiftUI View is recreated constantly, and a new
                        // AVPlayer per rebuild restarts playback.
                        if player == nil { player = AVPlayer(url: session.rgbURL) }
                    }
                    .onDisappear { player?.pause() }
            } else {
                ContentUnavailableView("No video", systemImage: "film",
                                       description: Text("rgb.mp4 is missing from this session."))
            }
        }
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
                LabeledContent("Frames recorded") { Text("\(m.frameCount)") }
                LabeledContent("Capture rate") { Text(String(format: "%.1f fps", m.frameRate)) }
                LabeledContent("Dropped by encoder") { Text("\(m.droppedFrames)") }
                LabeledContent("Frames tracked") {
                    Text("\(m.resolvedFrames)")
                        .foregroundStyle(m.resolvedFrames == 0 ? .red : .primary)
                }
                LabeledContent("Depth alignment") {
                    Text(m.depthMappingUsedFallback
                         ? "fallback (\(m.depthMapping.rawValue))"
                         : m.depthMapping.rawValue)
                        .foregroundStyle(m.depthMappingUsedFallback ? .orange : .primary)
                }
                LabeledContent("Impossible samples dropped") {
                    Text("\(m.impossibleSamples)")
                }
                LabeledContent("Alignment fit") {
                    Text(String(format: "%.0f%% plausible", m.depthMappingPlausibility * 100))
                }

                if !m.rejectionSummary.isEmpty {
                    ForEach(m.rejectionSummary.sorted { $0.value > $1.value }, id: \.key) { kind, count in
                        LabeledContent(kind.capitalized) { Text("\(count) frames") }
                            .font(.caption)
                    }
                }
            } else {
                Text("No manifest for this recording.")
            }
        } header: {
            Text(session.isEmpty ? "Nothing was tracked" : "Recording diagnostics")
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
        return "Every frame was rejected. The most common reason is listed above; check the subject range setting and that the walk stayed within it."
    }
}
