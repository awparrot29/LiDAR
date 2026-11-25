import Foundation
import Combine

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
