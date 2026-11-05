import SwiftUI

/// The History tab: all sessions, newest first.
struct HistoryView: View {
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL

    @State private var sessions: [SessionItem] = []
    @State private var loading = false
    @State private var errorText: String?

    var body: some View {
        NavigationStack {
            List {
                if let errorText {
                    Label(errorText, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.red)
                }
                ForEach(sessions) { session in
                    NavigationLink(value: session.id) {
                        SessionRow(session: session)
                    }
                }
            }
            .overlay {
                if sessions.isEmpty && !loading && errorText == nil {
                    ContentUnavailableView(
                        "No sessions yet",
                        systemImage: "clock",
                        description: Text("Sessions show here after you tap Listen.")
                    )
                }
            }
            .refreshable { await load() }
            .onAppear { Task { await load() } }
            .navigationDestination(for: Int.self) { id in
                SessionDetailView(sessionId: id)
            }
            .navigationTitle("History")
        }
    }

    private func load() async {
        loading = true
        do {
            sessions = try await APIClient(serverURL: serverURL).sessions()
            errorText = nil
        } catch {
            errorText = error.localizedDescription
        }
        loading = false
    }
}

private struct SessionRow: View {
    let session: SessionItem

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(session.displayTitle)
                .font(.headline)
            HStack(spacing: 12) {
                Text(session.startedAt.formatted(date: .abbreviated, time: .shortened))
                Text("\(session.lineCount) lines")
                if session.starredCount > 0 {
                    Label("\(session.starredCount)", systemImage: "star.fill")
                        .foregroundStyle(.yellow)
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
    }
}

/// One session: summary, starred lines, all lines, words.
struct SessionDetailView: View {
    let sessionId: Int

    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL

    @State private var detail: SessionDetail?
    @State private var lines: [LiveLine] = []
    @State private var errorText: String?
    @State private var explaining: LiveLine?

    var body: some View {
        List {
            if let errorText {
                Label(errorText, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
            }

            if let detail {
                Section("Summary") {
                    if let summary = detail.summary, !summary.isEmpty {
                        Text(markdown(summary))
                    } else {
                        Text("No summary yet. Summaries come in Phase 4.")
                            .foregroundStyle(.secondary)
                    }
                }

                let starred = lines.filter(\.starred)
                if !starred.isEmpty {
                    Section("Starred lines") {
                        ForEach(starred) { line in row(line) }
                    }
                }

                Section("All lines (\(lines.count))") {
                    if lines.isEmpty {
                        Text("No lines in this session.").foregroundStyle(.secondary)
                    }
                    ForEach(lines) { line in row(line) }
                }

                Section("Words") {
                    if detail.words.isEmpty {
                        Text("No words yet. Words come in Phase 4.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(detail.words, id: \.self) { word in
                        WordRow(phrase: word.phrase, meaning: word.meaning, example: word.example)
                    }
                }
            } else if errorText == nil {
                ProgressView()
                    .frame(maxWidth: .infinity)
            }
        }
        .navigationTitle(detail?.displayTitle ?? "Session")
        .navigationBarTitleDisplayMode(.inline)
        .refreshable { await load() }
        .task { await load() }
        .sheet(item: $explaining) { line in
            ExplainSheet(line: line)
        }
    }

    private func row(_ line: LiveLine) -> some View {
        LineRow(line: line, onStar: { Task { await toggleStar(line.id) } })
            .contentShape(Rectangle())
            .onTapGesture { explaining = line }
    }

    private func load() async {
        do {
            let detail = try await APIClient(serverURL: serverURL).session(id: sessionId)
            self.detail = detail
            lines = detail.lines
            errorText = nil
        } catch {
            errorText = error.localizedDescription
        }
    }

    /// The screen changes at once. If saving fails, it changes back.
    private func toggleStar(_ lineId: Int) async {
        guard let i = lines.firstIndex(where: { $0.id == lineId }) else { return }
        let starred = !lines[i].starred
        lines[i].starred = starred
        do {
            try await APIClient(serverURL: serverURL).setStar(lineId: lineId, starred: starred)
        } catch {
            if let i = lines.firstIndex(where: { $0.id == lineId }) { lines[i].starred = !starred }
            errorText = "Could not save the star. " + error.localizedDescription
        }
    }
}

/// One saved word: the phrase in bold, its meaning, and an example.
struct WordRow: View {
    let phrase: String
    let meaning: String
    let example: String?
    var note: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(phrase).font(.headline)
            Text(meaning)
            if let example, !example.isEmpty {
                Text(example).italic().foregroundStyle(.secondary)
            }
            if let note {
                Text(note).font(.caption).foregroundStyle(.tertiary)
            }
        }
        .padding(.vertical, 2)
    }
}

/// Show Markdown from Ollama: **bold** stays bold, and new lines stay.
func markdown(_ text: String) -> AttributedString {
    let options = AttributedString.MarkdownParsingOptions(
        interpretedSyntax: .inlineOnlyPreservingWhitespace
    )
    return (try? AttributedString(markdown: text, options: options)) ?? AttributedString(text)
}
