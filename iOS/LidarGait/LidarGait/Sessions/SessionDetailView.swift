import SwiftUI
import Charts

/// One session: the stick figure, the angle and detrended-depth charts, and
/// a share button that hands over the whole bundle.
@available(iOS 17.0, *)
struct SessionDetailView: View {
    let session: Session

    @State private var series: GaitSeries?
    @State private var loadFailed = false
    @State private var showShare = false

    var body: some View {
        Group {
            if let series {
                TabView {
                    SkeletonPlaybackView(session: session, series: series)
                        .tabItem { Label("Stick figure", systemImage: "figure.walk") }
                    chartsTab(series)
                        .tabItem { Label("Charts", systemImage: "chart.xyaxis.line") }
                }
            } else if loadFailed {
                ContentUnavailableView(
                    "No analysis data",
                    systemImage: "doc.questionmark",
                    description: Text("This recording has no data/ folder. It was probably interrupted before the joint pass finished.")
                )
            } else {
                ProgressView("Loading…")
            }
        }
        .navigationTitle(session.startedAt.formatted(date: .abbreviated, time: .shortened))
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button {
                    showShare = true
                } label: {
                    Image(systemName: "square.and.arrow.up")
                }
            }
        }
        .sheet(isPresented: $showShare) {
            ShareSheet(items: [session.url])
        }
        .task {
            let loaded = GaitSeries.load(session: session, frameRate: session.frameRate)
            await MainActor.run {
                series = loaded
                loadFailed = loaded == nil
            }
        }
    }

    private func chartsTab(_ series: GaitSeries) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 28) {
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
