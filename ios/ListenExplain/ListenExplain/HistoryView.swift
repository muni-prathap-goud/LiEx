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
    @State private var exportFile: URL?

    var body: some View {
        List {
            if let errorText {
                Label(errorText, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
            }

            if let detail {
                Section("Summary") {
                    summarySection(detail)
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
                        Text(
                            detail.summaryStatus == "done"
                                ? "No new words in this session."
                                : "Words come with the summary."
                        )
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
        .toolbar {
            if let exportFile {
                // Save to Files, AirDrop, Mail, Notes…
                ShareLink(item: exportFile) {
                    Label("Share", systemImage: "square.and.arrow.up")
                }
            }
        }
        .refreshable { await load() }
        .task { await load() }
        .task(id: detail?.summaryStatus) { await waitForSummary() }
        .sheet(item: $explaining) { line in
            ExplainSheet(line: line)
        }
    }

    @ViewBuilder
    private func summarySection(_ detail: SessionDetail) -> some View {
        switch detail.summaryStatus {
        case "done":
            Text(markdown(detail.summary ?? ""))
                .textSelection(.enabled)
        case "working":
            HStack(spacing: 10) {
                ProgressView()
                Text("Making the summary and the words. This can take 1 to 2 minutes.")
                    .foregroundStyle(.secondary)
            }
        case "failed":
            Label(
                detail.summaryError ?? "Could not make the summary.",
                systemImage: "exclamationmark.triangle.fill"
            )
            .foregroundStyle(.red)
            Button("Try again") { Task { await makeSummary() } }
        default:
            Text("This session has no summary yet.")
                .foregroundStyle(.secondary)
            if !lines.isEmpty {
                Button("Make summary") { Task { await makeSummary() } }
            }
        }
    }

    /// While the Mac is working, check again every 3 seconds.
    /// The task stops by itself when you leave this screen.
    private func waitForSummary() async {
        while detail?.summaryStatus == "working" {
            try? await Task.sleep(for: .seconds(3))
            if Task.isCancelled { return }
            await load()
        }
    }

    private func makeSummary() async {
        do {
            try await APIClient(serverURL: serverURL).stopSession(id: sessionId)
            await load()
        } catch {
            errorText = error.localizedDescription
        }
    }

    private func row(_ line: LiveLine) -> some View {
        LineRow(line: line, onStar: { Task { await toggleStar(line.id) } })
            .contentShape(Rectangle())
            .onTapGesture { explaining = line }
    }

    private func load() async {
        do {
            let api = try APIClient(serverURL: serverURL)
            let detail = try await api.session(id: sessionId)
            self.detail = detail
            lines = detail.lines
            errorText = nil
            exportFile = try? await saveExport(api: api, detail: detail)
        } catch {
            errorText = error.localizedDescription
        }
    }

    /// Get the text from the Mac and keep it in a temporary file, ready to share.
    /// A new file each time, so it always has the newest stars and names.
    private func saveExport(api: APIClient, detail: SessionDetail) async throws -> URL {
        let data = try await api.exportText(sessionId: sessionId)
        let day = detail.startedAt.formatted(
            Date.ISO8601FormatStyle(timeZone: .current).year().month().day()
        )
        let file = URL.temporaryDirectory.appending(path: "listen-\(sessionId)-\(day).txt")
        try data.write(to: file, options: [.atomic, .completeFileProtection])
        return file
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
