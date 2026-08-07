import Foundation

/// Writes a Stray-Scanner-compatible session bundle to
/// ~/Documents/sessions/<timestamp>/: rgb.mp4 (AVAssetWriter), depth/ and
/// confidence/ 16-bit PNGs, camera_matrix.csv, joints.csv, session.json.
///
/// Same file names/formats/units as Stray Scanner output on purpose — lets
/// Alex zip a bundle and cross-check it against the existing Azure Flask
/// app unchanged. Don't "clean up" the format; the compatibility is a
/// feature (see handoff doc §6).
///
/// TODO (M3 — Recording + session bundle write).
final class FrameWriter {
    // Intentionally unimplemented until M3.
}
