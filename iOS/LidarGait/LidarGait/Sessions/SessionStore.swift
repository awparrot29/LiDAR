import Foundation
import Combine
import UIKit

/// Owns `Documents/sessions/` — enumeration, manifests, deletion.
///
/// Sessions live in the app's Documents directory with `UIFileSharingEnabled`
/// + `LSSupportsOpeningDocumentsInPlace`, so the whole bundle shows up under
/// Files → On My iPhone → LidarGait and can be AirDropped to a Mac without
/// going through an in-app share sheet.
///
/// The published list is main-actor state, but the on-disk helpers are
/// deliberately `nonisolated`: the recording path calls them from ARKit's
/// delegate queue, and hopping to main just to build a file URL would put
/// filesystem work on the thread that has to stay responsive.
@MainActor
final class SessionStore: ObservableObject {

    @Published private(set) var sessions: [Session] = []
    /// The recording being processed right now, and what the processor is
    /// doing, for every screen that wants to show it.
    @Published private(set) var processingID: String?
    @Published private(set) var processingMessage = ""

    /// Turns a finished recording into CSVs: the post-hoc pose pass, then the
    /// results saved into its manifest. One place for it, so the record
    /// screen and the Sessions "Process recording" button behave the same.
    ///
    /// It takes about a minute, so it keeps the screen awake and asks iOS for
    /// background time: a locked screen or a switch to another app used to
    /// stop it silently, leaving the recording "unprocessed" for good.
    /// Pass `test` to label the recording (the record screen does); the
    /// choice is saved before processing starts, so a retry keeps it.
    @discardableResult
    func process(_ session: Session, test: MDSTest? = nil, crop: Range<Int>? = nil,
                 rotation: Int? = nil) async throws
        -> (manifest: SessionManifest, outcome: GeometryResolver.Outcome?) {
        guard processingID == nil else { throw SessionProcessor.ProcessError.alreadyProcessing }
        guard var manifest = Self.manifest(at: session.url) else { throw SessionProcessor.ProcessError.noManifest }
        guard FileManager.default.fileExists(atPath: session.depthBinURL.path) else {
            throw SessionProcessor.ProcessError.depthUnavailable
        }
        if let test { manifest.testID = test.rawValue }
        if let crop {
            // The whole recording is stored as no crop.
            let whole = crop.lowerBound <= 0 && crop.upperBound >= manifest.frameCount
            manifest.trimStart = whole ? nil : crop.lowerBound
            manifest.trimEnd = whole ? nil : crop.upperBound
        }
        if let rotation { manifest.rotationQuarterTurns = (((rotation % 4) + 4) % 4) == 0 ? nil : ((rotation % 4) + 4) % 4 }
        if test != nil || crop != nil || rotation != nil { try Self.write(manifest, to: session.url) }

        processingID = session.id
        processingMessage = "Starting…"
        UIApplication.shared.isIdleTimerDisabled = true
        var backgroundTask = UIBackgroundTaskIdentifier.invalid
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "Process recording") {
            UIApplication.shared.endBackgroundTask(backgroundTask)
            backgroundTask = .invalid
        }
        defer {
            processingID = nil
            processingMessage = ""
            UIApplication.shared.isIdleTimerDisabled = false
            if backgroundTask != .invalid { UIApplication.shared.endBackgroundTask(backgroundTask) }
            reload()
        }

        let processor = SessionProcessor()
        _ = try await processor.process(session: session, manifest: manifest) { [weak self] progress in
            Task { @MainActor in
                switch progress {
                case .pose(let frame, let total): self?.processingMessage = "Finding the body  \(frame) / \(total)"
                case .resolvingGeometry:          self?.processingMessage = "Lining up depth…"
                case .writing:                    self?.processingMessage = "Measuring joints…"
                case .done:                       break
                }
            }
        }
        processor.record(into: &manifest)
        try Self.write(manifest, to: session.url)
        return (manifest, processor.geometryOutcome)
    }

    init() {
        try? FileManager.default.createDirectory(at: Self.root, withIntermediateDirectories: true)
        reload()
    }

    func reload() {
        let fm = FileManager.default
        let dirs = (try? fm.contentsOfDirectory(at: Self.root,
                                                includingPropertiesForKeys: nil,
                                                options: [.skipsHiddenFiles])) ?? []
        sessions = dirs
            .filter { $0.hasDirectoryPath }
            .compactMap { Self.session(at: $0) }
            .sorted { $0.startedAt > $1.startedAt }
    }

    func delete(_ session: Session) {
        try? FileManager.default.removeItem(at: session.url)
        reload()
    }

    // MARK: - On-disk helpers

    nonisolated static var root: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("sessions", isDirectory: true)
    }

    nonisolated static func session(at url: URL) -> Session? {
        guard let manifest = manifest(at: url) else { return nil }
        return Session(id: manifest.id,
                       url: url,
                       startedAt: manifest.startedAt,
                       duration: manifest.duration,
                       frameCount: manifest.frameCount,
                       frameRate: manifest.frameRate,
                       processedAt: manifest.processedAt,
                       resolvedFrames: manifest.resolvedFrames,
                       resolvedFramesKnown: manifest.resolvedFramesCounted != false,
                       test: manifest.test,
                       captureWarning: manifest.captureWarning)
    }

    nonisolated static func manifest(at url: URL) -> SessionManifest? {
        guard let data = try? Data(contentsOf: url.appendingPathComponent("session.json")) else {
            return nil
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(SessionManifest.self, from: data)
    }

    nonisolated static func write(_ manifest: SessionManifest, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: url.appendingPathComponent("session.json"),
                                           options: .atomic)
    }

    /// A fresh bundle directory named for the wall-clock start, which is what
    /// the user sees in Files and what sorts sensibly there.
    nonisolated static func newSessionURL(now: Date = Date()) -> URL {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        return root.appendingPathComponent(f.string(from: now), isDirectory: true)
    }
}
