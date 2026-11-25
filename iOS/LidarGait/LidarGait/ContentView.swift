import SwiftUI

/// Two tabs: capture, and everything already captured.
@available(iOS 17.0, *)
struct ContentView: View {
    @StateObject private var store = SessionStore()
    @State private var tab = 0

    var body: some View {
        TabView(selection: $tab) {
            RecordView(showSessions: { tab = 1 })
                .environmentObject(store)
                .tabItem { Label("Record", systemImage: "record.circle") }
                .tag(0)

            NavigationStack {
                SessionListView()
                    .environmentObject(store)
            }
            .tabItem { Label("Sessions", systemImage: "list.bullet.rectangle") }
            .tag(1)
        }
    }
}
