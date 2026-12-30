import SwiftUI

/// Past recordings. Bundles also appear in Files under
/// On My iPhone → LidarGait → sessions, so a whole session can be AirDropped
/// to a Mac without going through the app.
@available(iOS 17.0, *)
struct SessionListView: View {
    @EnvironmentObject private var store: SessionStore
    @State private var toDelete: Session?

    var body: some View {
        Group {
            if store.sessions.isEmpty {
                ContentUnavailableView(
                    "No recordings yet",
                    systemImage: "figure.walk",
                    description: Text("Choose a test on the Record tab and record it. It will show up here.")
                )
            } else {
                List {
                    ForEach(store.sessions) { session in
                        NavigationLink(value: session) {
                            row(session)
                        }
                        .deleteDisabled(store.processingID == session.id)
                    }
                    .onDelete { offsets in
                        toDelete = offsets.first.map { store.sessions[$0] }
                    }
                }
            }
        }
        .alert("Delete this recording?", isPresented: Binding(
            get: { toDelete != nil }, set: { if !$0 { toDelete = nil } }), presenting: toDelete) { session in
            Button("Delete", role: .destructive) { store.delete(session) }
            Button("Cancel", role: .cancel) {}
        } message: { session in
            Text("\(session.test.label), \(session.startedAt.formatted(date: .abbreviated, time: .shortened)). The video and all its measurements are removed. This can't be undone.")
        }
        .navigationTitle("Sessions")
        .navigationDestination(for: Session.self) { SessionDetailView(session: $0) }
        .toolbar { EditButton() }
        .refreshable { store.reload() }
    }

    private func row(_ session: Session) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(session.testChosen ? session.test.label : "Test not chosen yet")
                .font(.headline)
            Text(session.startedAt.formatted(date: .abbreviated, time: .shortened))
                .font(.subheadline)
                .foregroundStyle(.secondary)
            HStack(spacing: 10) {
                Label(String(format: "%.0f s", session.duration), systemImage: "clock")
                if session.captureWarning != nil {
                    Label("record again", systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                }
                if session.isEmpty {
                    Label("nothing found", systemImage: "exclamationmark.octagon.fill")
                        .foregroundStyle(.red)
                } else if session.isProcessed && !session.resolvedFramesKnown {
                    Label("older recording", systemImage: "clock.arrow.circlepath")
                } else if session.isProcessed {
                    Label("measured", systemImage: "checkmark.seal.fill")
                        .foregroundStyle(.green)
                } else if store.processingID == session.id {
                    Label("processing…", systemImage: "gearshape.2").foregroundStyle(.blue)
                } else {
                    Label("not measured yet: open it", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
    }
}
