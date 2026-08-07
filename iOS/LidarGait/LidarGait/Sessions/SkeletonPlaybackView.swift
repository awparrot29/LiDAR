import SwiftUI

/// SceneKit bones-over-time playback with a scrubber synced to the time
/// axis and a camera-follow toggle. Feeds ReplayKit for MP4 export.
/// TODO (M6 — SceneKit 3D playback).
struct SkeletonPlaybackView: View {
    let session: Session

    var body: some View {
        ContentUnavailableView(
            "3D playback arrives in M6",
            systemImage: "figure.walk"
        )
    }
}
