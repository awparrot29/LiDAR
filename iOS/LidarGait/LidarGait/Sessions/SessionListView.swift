import SwiftUI

/// Past recordings. Bundles also appear in Files under
/// On My iPhone → LidarGait → sessions, so a whole session can be AirDropped
/// to a Mac without going through the app.
@available(iOS 17.0, *)
struct SessionListView: View {
    @EnvironmentObject private var store: SessionStore

    var body: some View {
        Group {
            if store.sessions.isEmpty {
                ContentUnavailableView(
                    "No recordings yet",
                    systemImage: "figure.walk",
                    description: Text("Record a walk on the Record tab. Joints are extracted when you stop.")
                )
            } else {
                List {
                    ForEach(store.sessions) { session in
                        NavigationLink(value: session) {
                            row(session)
                        }
                    }
                    .onDelete { offsets in
                        offsets.map { store.sessions[$0] }.forEach(store.delete)
                    }
                }
            }
        }
        .navigationTitle("Sessions")
        .navigationDestination(for: Session.self) { SessionDetailView(session: $0) }
        .toolbar { EditButton() }
        .refreshable { store.reload() }
    }

    private func row(_ session: Session) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(session.startedAt.formatted(date: .abbreviated, time: .shortened))
                .font(.headline)
            Text(session.testChosen ? session.test.label : "Test chosen when processed")
                .font(.subheadline)
                .foregroundStyle(.secondary)
            HStack(spacing: 10) {
                Label(String(format: "%.1fs", session.duration), systemImage: "clock")
                Label("\(session.frameCount)", systemImage: "square.stack.3d.down.right")
                if session.captureWarning != nil {
                    Label("check depth", systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                }
                if session.isEmpty {
                    Label("no joints", systemImage: "exclamationmark.octagon.fill")
                        .foregroundStyle(.red)
                } else if session.isProcessed && !session.resolvedFramesKnown {
                    Label("older recording", systemImage: "clock.arrow.circlepath")
                } else if session.isProcessed {
                    Label("\(session.resolvedFrames) tracked", systemImage: "checkmark.seal.fill")
                        .foregroundStyle(.green)
                } else if store.processingID == session.id {
                    Label("processing…", systemImage: "gearshape.2").foregroundStyle(.blue)
                } else {
                    Label("not processed: open to process", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
    }
}
