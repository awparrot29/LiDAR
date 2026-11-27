// Runs the app's real post-hoc pipeline (SessionProcessor) on a session folder,
// on the Mac. Same code the phone runs after Stop: Vision 3D pose over rgb.mp4,
// geometry resolution, depth fusion, gating, CSV writing. Then saves the
// manifest the way RecordView does, so session.json carries the diagnostics.
//
//     tools/mac_runner/run.sh <session folder>
//
// Pair with stray_to_session.py to run it on any Stray Scanner recording.
import Foundation

@main
struct MacRunner {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count == 2 else {
            print("usage: mac_runner <session folder>")
            exit(2)
        }
        let url = URL(fileURLWithPath: args[1])
        guard let manifest = SessionStore.manifest(at: url) else {
            print("no readable session.json in \(url.path)")
            exit(1)
        }
        let session = Session(id: manifest.id, url: url, startedAt: manifest.startedAt,
                              duration: manifest.duration, frameCount: manifest.frameCount,
                              frameRate: manifest.frameRate, processedAt: nil)
        // Report which way up the recording looks (Edit recording's auto-rotate).
        if let r = await RotationDetector.detect(videoURL: session.rgbURL) {
            print("detected rotation: \(r.turns) (\(r.turns * 90)°), upright frames \(r.uprightFrames.sorted { $0.key < $1.key }.map { "\($0.key):\($0.value)" }.joined(separator: " "))")
        } else {
            print("detected rotation: none")
        }
        if manifest.test.isHand {
            let hands = HandProcessor()
            let started = Date()
            do {
                try await hands.process(session: session, manifest: manifest) { progress in
                    if case .pose(let frame, let total) = progress, frame % 100 == 0 { print("  hand pose \(frame)/\(total)") }
                }
                var updated = manifest
                hands.record(into: &updated)
                try SessionStore.write(updated, to: url)
                print(String(format: "done in %.0f s", Date().timeIntervalSince(started)))
                print("test: \(manifest.test.label)")
                print("frames: \(updated.processedRange.count), resolved: \(updated.resolvedFrames), gaps: \(updated.gapSamples), dropped beyond 25 cm: \(updated.prunedJoints), no hand: \(updated.rejectionSummary["no hand found"] ?? 0)")
                print("capture check: " + (updated.confidenceUsable.map { String(format: "%.1f%% of depth usable", $0 * 100) } ?? "n/a"))
            } catch {
                print("processing failed: \(error)"); exit(1)
            }
            return
        }
        if manifest.test.isFoot {
            let feet = FootProcessor()
            let started = Date()
            do {
                try await feet.process(session: session, manifest: manifest) { progress in
                    if case .pose(let frame, let total) = progress, frame % 100 == 0 { print("  foot pose \(frame)/\(total)") }
                }
                var updated = manifest
                feet.record(into: &updated)
                try SessionStore.write(updated, to: url)
                print(String(format: "done in %.0f s", Date().timeIntervalSince(started)))
                print("test: \(manifest.test.label)")
                print("frames: \(updated.processedRange.count), resolved: \(updated.resolvedFrames), gaps: \(updated.gapSamples), dropped beyond extent: \(updated.prunedJoints), other: \(updated.rejectionSummary)")
                print("capture check: " + (updated.confidenceUsable.map { String(format: "%.1f%% of depth usable", $0 * 100) } ?? "n/a"))
            } catch {
                print("processing failed: \(error)"); exit(1)
            }
            return
        }
        let processor = SessionProcessor()
        let started = Date()
        do {
            let series = try await processor.process(session: session, manifest: manifest) { progress in
                if case .pose(let frame, let total) = progress, frame % 100 == 0 {
                    print("  pose \(frame)/\(total)")
                }
            }
            var updated = manifest
            processor.record(into: &updated)
            try SessionStore.write(updated, to: url)

            print(String(format: "done in %.0f s", Date().timeIntervalSince(started)))
            print("test: \(manifest.test.label)")
            print("capture check: " + (updated.confidenceUsable.map { String(format: "%.1f%% of depth usable", $0 * 100) } ?? "no confidence data")
                  + (updated.captureWarning.map { "  WARNING: \($0)" } ?? "  ok"))
            print("frames: \(series.frameCount), resolved: \(processor.resolvedFrameCount)")
            if let o = processor.geometryOutcome {
                print("geometry: \(o.mapping.rawValue), plausibility \(o.plausibility), "
                      + "correlation \(o.correlation), fallback \(o.usedFallback)")
            }
            print("rejections: \(processor.rejectionSummary)")
            print("impossible samples: \(processor.impossibleSamples), gaps: \(processor.gapSampleCount), "
                  + "pruned joints: \(processor.prunedJointCount)")
            print("CSVs in \(session.dataDir.path)")
        } catch {
            print("processing failed: \(error)")
            exit(1)
        }
    }
}
