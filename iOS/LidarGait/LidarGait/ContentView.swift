import SwiftUI

/// Two tabs: capture, and everything already captured.
@available(iOS 17.0, *)
struct ContentView: View {
    @StateObject private var store = SessionStore()

    var body: some View {
        TabView {
            RecordView()
                .environmentObject(store)
                .tabItem { Label("Record", systemImage: "record.circle") }

            NavigationStack {
                SessionListView()
                    .environmentObject(store)
            }
            .tabItem { Label("Sessions", systemImage: "list.bullet.rectangle") }
        }
    }
}
