import Foundation

/// Metadata for one recorded session bundle at
/// ~/Documents/sessions/<timestamp>/ (Stray-Scanner-compatible: same file
/// names, formats, and units as the web app's existing pipeline expects).
struct Session: Identifiable, Codable, Hashable {
    let id: UUID
    let timestamp: Date
    let duration: TimeInterval
    let frameCount: Int
}
