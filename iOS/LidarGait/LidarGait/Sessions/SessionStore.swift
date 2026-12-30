import Foundation
import Combine
import UIKit
import ImageIO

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
        guard DepthArchive.canProcess(session) else { throw SessionProcessor.ProcessError.depthUnavailable }
        if let test { manifest.testID = test.rawValue }
        if let crop {
            // The whole recording is stored as no crop.
            let whole = crop.lowerBound <= 0 && crop.upperBound >= manifest.frameCount
            manifest.trimStart = whole ? nil : crop.lowerBound
            manifest.trimEnd = whole ? nil : crop.upperBound
        }
        if let rotation { manifest.rotationQuarterTurns = (((rotation % 4) + 4) % 4) == 0 ? nil : ((rotation % 4) + 4) % 4 }
        // Processing again keeps the first results' settings until it has
        // worked, so a failure leaves the recording as it was.
        let again = manifest.processedAt != nil
        if !again, test != nil || crop != nil || rotation != nil { try Self.write(manifest, to: session.url) }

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
            // Rebuilt from the PNGs, so not worth their space if it failed
            // (after a success processing has already deleted them).
            if again, DepthArchive.hasPictures(session) {
                try? FileManager.default.removeItem(at: session.depthBinURL)
                try? FileManager.default.removeItem(at: session.confidenceBinURL)
            }
            reload()
        }

        // Processing again: the fast depth files were deleted the first time.
        try await Task.detached { [manifest] in
            try DepthArchive.restoreIfNeeded(session, manifest: manifest)
        }.value

        if case .notOnPhone(let why) = manifest.test.kind {
            throw SessionProcessor.ProcessError.notOnPhone(why)
        }
        // Hand tests have their own pipeline (the web app's hand profile).
        if manifest.test.isHand {
            let hands = HandProcessor()
            try await hands.process(session: session, manifest: manifest) { [weak self] progress in
                Task { @MainActor in
                    switch progress {
                    case .pose(let frame, let total): self?.processingMessage = "Finding the hand  \(frame) / \(total)"
                    case .measuring:                  self?.processingMessage = "Measuring joints…"
                    }
                }
            }
            hands.record(into: &manifest)
            try Self.write(manifest, to: session.url)
            Self.removeOtherTests(session, keep: manifest.test)
            return (manifest, nil)
        }

        // Foot and posture tests: RTMW's toe and heel points, or SpinePose's
        // spine points (the web app's foot, toe-tap and spine profiles).
        if let keypoints = KeypointTest(test: manifest.test) {
            let what = manifest.test.isSpine ? "spine" : "feet"
            try await keypoints.process(session, manifest) { [weak self] progress in
                Task { @MainActor in
                    switch progress {
                    case .pose(let frame, let total): self?.processingMessage = "Finding the \(what)  \(frame) / \(total)"
                    case .measuring:                  self?.processingMessage = "Measuring joints…"
                    }
                }
            }
            keypoints.record(&manifest)
            try Self.write(manifest, to: session.url)
            Self.removeOtherTests(session, keep: manifest.test)
            return (manifest, nil)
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
        Self.removeOtherTests(session, keep: manifest.test)
        return (manifest, processor.geometryOutcome)
    }

    /// After processing again as another test: the first test's files would
    /// otherwise be exported alongside the new ones.
    nonisolated static func removeOtherTests(_ session: Session, keep test: MDSTest) {
        let fm = FileManager.default
        for file in (try? fm.contentsOfDirectory(at: session.dataDir, includingPropertiesForKeys: nil)) ?? []
        where file.pathExtension == "csv" && !file.lastPathComponent.hasPrefix(test.rawValue + "_") {
            try? fm.removeItem(at: file)
        }
        if test.isHand || test.usesKeypointModel {
            try? fm.removeItem(at: session.jointsURL)
            try? fm.removeItem(at: session.url.appendingPathComponent("vision_joints.csv"))
        }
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
                       testChosen: manifest.testID != nil || manifest.processedAt != nil,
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

/// The depth of a finished recording. Processing reads depth.bin and
/// confidence.bin and then deletes them (they are the bulk of a recording);
/// the same readings stay as one PNG per frame, from which they are rebuilt.
enum DepthArchive {
    enum ArchiveError: LocalizedError {
        case unreadable(Int)
        var errorDescription: String? {
            if case .unreadable(let i) = self { return "The depth picture for frame \(i) is missing or damaged, so this recording can't be processed again." }
            return nil
        }
    }

    static func canProcess(_ session: Session) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: session.depthBinURL.path)
            || hasPictures(session)
    }

    static func hasPictures(_ session: Session) -> Bool {
        FileManager.default.fileExists(atPath: session.url.appendingPathComponent("depth/000000.png").path)
    }

    static func restoreIfNeeded(_ session: Session, manifest: SessionManifest) throws {
        let fm = FileManager.default
        guard !fm.fileExists(atPath: session.depthBinURL.path) else { return }
        // Under other names until complete, so a half-written file is never read.
        for (folder, bytes, target) in [("confidence", 1, session.confidenceBinURL), ("depth", 2, session.depthBinURL)] {
            let part = target.appendingPathExtension("part")
            fm.createFile(atPath: part.path, contents: nil)
            let out = try FileHandle(forWritingTo: part)
            defer { try? out.close() }
            for i in 0..<manifest.frameCount {
                let url = session.url.appendingPathComponent(folder).appendingPathComponent(String(format: "%06d.png", i))
                guard let data = autoreleasepool(invoking: {
                    gray(url, width: manifest.depthWidth, height: manifest.depthHeight, bytesPerSample: bytes)
                }) else {
                    try? fm.removeItem(at: part)
                    throw ArchiveError.unreadable(i)
                }
                try out.write(contentsOf: data)
            }
            try? fm.removeItem(at: target)
            try fm.moveItem(at: part, to: target)
        }
    }

    /// The stored samples exactly, 16-bit ones in this machine's byte order.
    static func gray(_ url: URL, width: Int, height: Int, bytesPerSample: Int) -> Data? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              image.width == width, image.height == height,
              image.bitsPerPixel == bytesPerSample * 8,
              let raw = image.dataProvider?.data as Data? else { return nil }
        let row = width * bytesPerSample
        guard raw.count >= image.bytesPerRow * (height - 1) + row else { return nil }
        var out = Data(capacity: row * height)
        for y in 0..<height { out.append(raw[(raw.startIndex + y * image.bytesPerRow)..<(raw.startIndex + y * image.bytesPerRow + row)]) }
        if bytesPerSample == 2, image.bitmapInfo.intersection(.byteOrderMask) != .byteOrder16Little {
            out.withUnsafeMutableBytes { p in
                let s = p.bindMemory(to: UInt16.self)
                for i in s.indices { s[i] = s[i].byteSwapped }
            }
        }
        return out
    }
}

#if DEBUG
/// Developer trigger, so recordings can be processed on the phone without
/// anyone tapping through the app (Jonathan, 2026-11-26: "instead of asking,
/// can you do things on the phone itself"). Developer builds only.
///
/// Copy a `dev_commands.json` next to the sessions folder (Documents/), e.g.
///     [{"session": "2026-11-26_11-57-09", "rotation": "auto", "crop": "keep"}]
/// then relaunch the app (`xcrun devicectl device process launch
/// --terminate-existing ...`). On launch the app processes each listed
/// recording exactly as Edit recording's Process button would, deletes the
/// commands file so it runs once, and writes `dev_results.json` beside it.
///
/// rotation: "auto" (RotationDetector), "0"..."3" quarter turns, or omitted
/// to keep the recording's own. crop: "auto" (CropSuggestion), "whole",
/// "keep" or omitted (the recording's own), or "start-end" in frames.
/// test: an MDS-UPDRS id such as "3.8a", or omitted for the recording's own.
extension SessionStore {
    struct DevCommand: Decodable {
        var session: String
        var rotation: String?
        var crop: String?
        /// A test id ("3.8a"); omitted: the recording's own.
        var test: String?
    }

    nonisolated static var devCommandsURL: URL {
        root.deletingLastPathComponent().appendingPathComponent("dev_commands.json")
    }

    func runDevCommands() async {
        let url = Self.devCommandsURL
        guard let data = try? Data(contentsOf: url) else { return }
        try? FileManager.default.removeItem(at: url)   // run once, whatever happens
        guard let commands = try? JSONDecoder().decode([DevCommand].self, from: data) else {
            writeDevResults([["ok": false, "error": "dev_commands.json didn't parse"]])
            return
        }
        reload()
        var results: [[String: Any]] = []
        for command in commands {
            guard let session = sessions.first(where: { $0.id == command.session }),
                  let manifest = Self.manifest(at: session.url) else {
                results.append(["session": command.session, "ok": false, "error": "no such session"])
                continue
            }
            var rotation: Int?
            var detected: Any = NSNull()
            switch command.rotation {
            case "auto"?:
                let r = await RotationDetector.detect(session: session)
                rotation = r?.turns ?? manifest.rotation
                if let r { detected = r.turns }
            case let value?:
                rotation = Int(value)
            case nil:
                rotation = nil
            }
            var crop: Range<Int>?
            switch command.crop {
            case "auto"?:
                let test = command.test.flatMap(MDSTest.init(rawValue:)) ?? manifest.test
                crop = CropSuggestion.applies(to: test)
                    ? CropSuggestion.suggest(LiveQualitySample.read(from: session.url),
                                             frameCount: manifest.frameCount, frameRate: manifest.frameRate)
                    : 0..<manifest.frameCount
            case "whole"?:
                crop = 0..<manifest.frameCount
            case let value? where value.contains("-"):
                let parts = value.split(separator: "-").compactMap { Int($0) }
                if parts.count == 2, parts[0] < parts[1] { crop = parts[0]..<parts[1] }
            default:
                crop = nil   // "keep" or omitted: the recording's own crop
            }
            do {
                let done = try await process(session, test: command.test.flatMap(MDSTest.init(rawValue:)),
                                             crop: crop, rotation: rotation)
                let m = done.manifest
                results.append(["session": command.session, "ok": true,
                                "detectedRotation": detected, "rotation": m.rotation,
                                "cropStart": m.processedRange.lowerBound, "cropEnd": m.processedRange.upperBound,
                                "resolvedFrames": m.resolvedFrames, "gapSamples": m.gapSamples,
                                "depthMapping": m.depthMapping.rawValue,
                                "captureWarning": m.captureWarning ?? NSNull()])
            } catch {
                results.append(["session": command.session, "ok": false, "error": error.localizedDescription])
            }
        }
        writeDevResults(results)
    }

    private func writeDevResults(_ results: [[String: Any]]) {
        let out = Self.root.deletingLastPathComponent().appendingPathComponent("dev_results.json")
        if let data = try? JSONSerialization.data(withJSONObject: ["ranAt": ISO8601DateFormatter().string(from: Date()),
                                                                    "results": results],
                                                  options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: out, options: .atomic)
        }
    }
}
#endif
