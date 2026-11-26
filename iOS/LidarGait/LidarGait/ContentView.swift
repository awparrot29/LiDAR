import SwiftUI

/// Two tabs: capture, and everything already captured.
@available(iOS 17.0, *)
struct ContentView: View {
    @StateObject private var store = SessionStore()
    @State private var tab = 0

    var body: some View {
        TabView(selection: $tab) {
            RecordView(showSessions: { tab = 1 })
                .tabItem { Label("Record", systemImage: "record.circle") }
                .tag(0)

            NavigationStack {
                SessionListView()
            }
            .tabItem { Label("Sessions", systemImage: "list.bullet.rectangle") }
            .tag(1)
        }
        // Attached above the NavigationStack, not to the list inside it:
        // screens the stack pushes (SessionDetailView) take their environment
        // from the stack, so a store attached to the list never reached them
        // and reading it crashed (2026-11-25, opening an unprocessed session).
        .environmentObject(store)
        #if DEBUG
        // Developer trigger: process recordings listed in dev_commands.json.
        .task { await store.runDevCommands() }
        #endif
    }
}
