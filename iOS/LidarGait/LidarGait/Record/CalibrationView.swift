import SwiftUI

/// Depth calibration: point the phone squarely at a flat wall, type in the
/// tape-measured distance, and record the ratio between truth and what the
/// LiDAR reports.
///
/// **Why this is worth having, and why it is deliberately this small.**
/// Apple's LiDAR is factory-calibrated and generally accurate to a couple of
/// centimetres, so this is not here to fix a broken sensor. It is here
/// because the study's claim is that measurements are comparable *across
/// weeks and across devices* — a patient's phone in January against the same
/// phone in June, or the professor's iPad against Alex's iPhone. A silent
/// 2% scale difference between two devices is invisible in the charts and
/// would land squarely on top of the effect size being looked for. One
/// number, measured once, makes that checkable instead of assumed.
///
/// It corrects **scale only**. Lens distortion, depth bias that varies with
/// range, and per-pixel noise are all left alone — modelling those needs a
/// proper target and a rig, and pretending a wall measurement fixes them
/// would be worse than not calibrating at all.
@available(iOS 17.0, *)
struct CalibrationView: View {
    @ObservedObject var coordinator: ARSessionCoordinator
    @Binding var depthScale: Double
    @Binding var maxSubjectDistance: Double
    @Environment(\.dismiss) private var dismiss

    @State private var trueDistanceText = "1.00"
    @State private var captured: Float?

    private var trueDistance: Float? {
        guard let v = Float(trueDistanceText.replacingOccurrences(of: ",", with: ".")), v > 0.1, v < 10 else { return nil }
        return v
    }

    private var proposedScale: Double? {
        guard let captured, captured > 0, let trueDistance else { return nil }
        return Double(trueDistance / captured)
    }

    /// Apple's LiDAR is right to within a few centimetres, so a correction
    /// beyond 10% means a mistyped or mismeasured distance, and applying it
    /// would make every later measurement wrong.
    private var believable: Bool { proposedScale.map { (0.9...1.1).contains($0) } ?? false }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    LabeledContent("LiDAR reads") {
                        Text(coordinator.centreDepth.isFinite
                             ? String(format: "%.3f m", coordinator.centreDepth)
                             : "—")
                            .font(.body.monospacedDigit())
                    }
                    HStack {
                        Text("Actual distance")
                        Spacer()
                        TextField("metres", text: $trueDistanceText)
                            .keyboardType(.decimalPad)
                            .multilineTextAlignment(.trailing)
                            .frame(width: 100)
                        Text("m").foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Measure")
                } footer: {
                    Text("Optional: the LiDAR is accurate without this. Stand the phone facing a flat wall, square on, roughly a metre away. Measure that gap with a tape, type it in, then capture. The reading is taken at the middle of the picture.")
                }

                Section {
                    Button("Capture reading") {
                        captured = coordinator.centreDepth
                    }
                    .disabled(!coordinator.centreDepth.isFinite)

                    if let captured {
                        LabeledContent("Captured") {
                            Text(String(format: "%.3f m", captured)).font(.body.monospacedDigit())
                        }
                    }
                    if let proposedScale, let captured, let trueDistance {
                        LabeledContent("Scale factor") {
                            Text(String(format: "x%.4f", proposedScale)).font(.body.monospacedDigit())
                        }
                        LabeledContent("Error before") {
                            Text(String(format: "%+.1f mm", (captured - trueDistance) * 1000))
                                .font(.body.monospacedDigit())
                                .foregroundStyle(abs(captured - trueDistance) > 0.03 ? .orange : .green)
                        }
                    }
                }

                Section {
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Ignore beyond")
                            Spacer()
                            Text(String(format: "%.1f m", maxSubjectDistance))
                                .font(.body.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $maxSubjectDistance, in: 2...10, step: 0.5)
                    }
                } header: {
                    Text("Subject range")
                } footer: {
                    Text("Anything the detector finds further away than this is treated as background. Set it just past where the walk ends — the tighter it is, the less chance of picking up a figure across the room. Detections are also rejected when they aren't human-sized, so a patient who stops walking is still tracked.")
                }

                if proposedScale != nil, !believable {
                    Section {
                        Label("The phone and the tape measure disagree by more than 10%, which means one of them was measured wrong. Check the distance and that the phone faces a flat wall, then capture again.",
                              systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                    }
                }

                Section {
                    Button("Apply calibration") {
                        if let proposedScale { depthScale = proposedScale }
                        dismiss()
                    }
                    .disabled(!believable)

                    Button("Reset to uncalibrated", role: .destructive) {
                        depthScale = 1.0
                        captured = nil
                    }
                    .disabled(depthScale == 1.0)
                } footer: {
                    Text(depthScale == 1.0
                         ? "Currently uncalibrated (x1.0000). Recordings are saved with the raw LiDAR scale."
                         : String(format: "Currently applying x%.4f. The factor is stored in each session's manifest, so a recording can always be traced back to the calibration it was taken under.", depthScale))
                }
            }
            .navigationTitle("Depth calibration")
            .navigationBarTitleDisplayMode(.inline)
            .scrollDismissesKeyboard(.interactively)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
            }
        }
    }
}
