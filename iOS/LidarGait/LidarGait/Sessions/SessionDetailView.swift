import SwiftUI

/// Charts tab (joint angles + detrended Z over time) + 3D Playback tab
/// (SceneKit) + Share button (CSV zip or ReplayKit MP4) for one Session.
/// TODO (M5 — Swift Charts) and M6 (SceneKit 3D playback).
struct SessionDetailView: View {
    let session: Session

    var body: some View {
        Text("Detail view for \(session.id.uuidString) — charts land in M5, playback in M6.")
            .foregroundStyle(.secondary)
            .multilineTextAlignment(.center)
            .padding()
    }
}
