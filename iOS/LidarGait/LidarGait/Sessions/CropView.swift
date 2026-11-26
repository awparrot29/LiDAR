import SwiftUI
import AVKit

/// Chooses which part of a recording to process, before processing.
///
/// The ends of a walk are where the results go wrong: at the start the person
/// is often still walking to their spot, and at the end they are too close for
/// their legs to be in frame, so the body detector guesses. The coloured strip
/// shows the live checks made during recording (live_quality.csv), and
/// Auto-crop keeps the longest stretch with the whole body in view at a good
/// distance (CropSuggestion). The handles adjust it by hand.
@available(iOS 17.0, *)
struct CropView: View {
    let session: Session
    let test: MDSTest
    var onProcess: (Range<Int>) -> Void
    var onLater: () -> Void

    @State private var samples: [LiveQualitySample] = []
    @State private var suggestion: Range<Int>?
    @State private var frameCount = 1
    @State private var frameRate = 60.0
    @State private var start: Double = 0
    @State private var end: Double = 1
    @State private var player: AVPlayer?

    /// Shortest crop allowed, seconds.
    private let minimumLength = 0.5

    var body: some View {
        NavigationStack {
            VStack(spacing: 14) {
                VideoPlayer(player: player)
                    .frame(maxHeight: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 10))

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
                    legend
                }

                HStack(spacing: 10) {
                    Button {
                        if let suggestion { apply(suggestion) }
                    } label: {
                        Label("Auto-crop", systemImage: "wand.and.stars")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .disabled(suggestion == nil)

                    Button {
                        apply(0..<frameCount)
                    } label: {
                        Label("Whole recording", systemImage: "arrow.left.and.right")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                }

                Button {
                    player?.pause()
                    onProcess(Int(start.rounded())..<Int(end.rounded()))
                } label: {
                    Label("Process \(test.label)", systemImage: "gearshape.2")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
            }
            .padding()
            .navigationTitle("Crop the recording")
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

    // MARK: - Strip

    /// The recording's timeline, coloured by the live checks, with the kept
    /// part clear and the cropped-off ends dimmed.
    private var strip: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let x = { (frame: Double) in CGFloat(frame / Double(max(frameCount, 1))) * w }
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 6).fill(Color.gray.opacity(0.25))
                ForEach(Array(samples.enumerated()), id: \.offset) { _, s in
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
                        let f = Double(v.location.x / w) * Double(frameCount)
                        start = min(max(0, f), end - minimumLength * frameRate)
                        seek(start)
                    })
                handle.offset(x: x(end) - 8)
                    .gesture(DragGesture().onChanged { v in
                        let f = Double(v.location.x / w) * Double(frameCount)
                        end = max(min(Double(frameCount), f), start + minimumLength * frameRate)
                        seek(end - 1)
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
        HStack(spacing: 12) {
            key(.green, "whole body")
            key(.yellow, "partly out of view")
            key(.orange, "too close")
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
        case .tooClose: return .orange
        case .ok:       return (s.distance ?? 0) < CropSuggestion.minimumDistance ? .orange : .yellow
        case .rejected, .noBody: return .red
        }
    }

    // MARK: - Behaviour

    private var explanation: String {
        if samples.isEmpty {
            return "This recording has no live checks saved, so there's no suggestion. Drag the white handles to cut off the start or end."
        }
        if suggestion == nil {
            return "No stretch had the whole body in view at a good distance. Drag the handles to keep the best part, or process the whole recording."
        }
        return "Auto-crop keeps the longest part with the whole body in view, at least \(Int(CropSuggestion.minimumDistance)) m away. Drag the white handles to adjust."
    }

    private func time(_ frame: Double) -> String { String(format: "%.1f s", frame / frameRate) }

    private func apply(_ range: Range<Int>) {
        start = Double(range.lowerBound)
        end = Double(range.upperBound)
        seek(start)
    }

    private func seek(_ frame: Double) {
        player?.seek(to: CMTime(seconds: max(0, frame) / frameRate, preferredTimescale: 600),
                     toleranceBefore: .zero, toleranceAfter: .zero)
    }

    private func load() async {
        guard let manifest = SessionStore.manifest(at: session.url) else { return }
        frameCount = max(manifest.frameCount, 1)
        frameRate = manifest.frameRate > 0 ? manifest.frameRate : 60
        samples = LiveQualitySample.read(from: session.url)
        suggestion = CropSuggestion.suggest(samples, frameCount: frameCount, frameRate: frameRate)
        let initial = suggestion ?? manifest.processedRange
        start = Double(initial.lowerBound)
        end = Double(max(initial.upperBound, initial.lowerBound + 1))

        let asset = AVURLAsset(url: session.rgbURL)
        let item = AVPlayerItem(asset: asset)
        if let composition = await VideoTab.rotation(for: asset,
                                                     degrees: VideoTab.degrees(for: manifest.depthMapping)) {
            item.videoComposition = composition
        }
        player = AVPlayer(playerItem: item)
        seek(start)
    }
}
