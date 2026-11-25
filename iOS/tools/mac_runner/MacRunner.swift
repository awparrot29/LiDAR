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
        let processor = SessionProcessor()
        let started = Date()
        do {
            let series = try await processor.process(session: session, manifest: manifest) { progress in
                if case .pose(let frame, let total) = progress, frame % 100 == 0 {
                    print("  pose \(frame)/\(total)")
                }
            }
            var updated = manifest
            updated.processedAt = Date()
            updated.resolvedFrames = processor.resolvedFrameCount
            updated.rejectionSummary = processor.rejectionSummary
            updated.impossibleSamples = processor.impossibleSamples
            updated.gapSamples = processor.gapSampleCount
            updated.prunedJoints = processor.prunedJointCount
            updated.relocatedSamples = processor.relocatedSamples
            updated.prunedJointsByName = processor.prunedJointsByName
            if let outcome = processor.geometryOutcome {
                updated.depthMapping = outcome.mapping
                updated.depthMappingCorrelation = outcome.correlation
                updated.depthMappingPlausibility = outcome.plausibility
                updated.depthMappingUsedFallback = outcome.usedFallback
            }
            try SessionStore.write(updated, to: url)

            print(String(format: "done in %.0f s", Date().timeIntervalSince(started)))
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
