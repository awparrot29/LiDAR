import SwiftUI

/// Table of past sessions from ~/Documents/sessions/ (name, date, duration,
/// frame count), swipe-to-delete. Tapping a row opens SessionDetailView.
/// TODO (M4 — Session list + basic playback).
struct SessionListView: View {
    var body: some View {
        ContentUnavailableView(
            "Sessions arrive in M4",
            systemImage: "clock.arrow.circlepath",
            description: Text("Record + session bundle write ships in M3 first.")
        )
    }
}

#Preview {
    SessionListView()
}
