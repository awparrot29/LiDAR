import SwiftUI

/// Root NavigationStack. Only the Record screen exists as of M1; the
/// Sessions list (past recordings → charts + 3D playback) arrives at M4
/// (see Sessions/SessionListView.swift).
struct ContentView: View {
    var body: some View {
        NavigationStack {
            RecordView()
                .navigationBarHidden(true)
        }
    }
}

#Preview {
    ContentView()
}
