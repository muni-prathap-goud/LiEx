import SwiftUI

/// One meeting: a header, then three parts: Summary, Transcript and Words.
struct MeetingView: View {
    let sessionId: Int

    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL

    @State private var detail: SessionDetail?
    @State private var lines: [LiveLine] = []
    @State private var part: MeetingPart = .summary
    @State private var errorText: String?
    @State private var explaining: LiveLine?
    @State private var exportFile: URL?
    @State private var renaming: String?  // the speaker name to change everywhere
    @State private var explainingTurn: TurnItem?
    @State private var newName = ""

    var body: some View {
        List {
            if let detail {
                Section {
                    header(detail)
                        .listRowBackground(Color.clear)
                        .listRowInsets(EdgeInsets(top: 4, leading: 4, bottom: 4, trailing: 4))
                }

                switch part {
                case .summary: summaryPart(detail)
                case .transcript: transcriptPart
                case .words: wordsPart(detail)
                }
            } else if errorText == nil {
                ProgressView()
                    .frame(maxWidth: .infinity)
                    .listRowBackground(Color.clear)
            }
        }
        .listStyle(.insetGrouped)
        .listSectionSpacing(14)
        .safeAreaInset(edge: .top) {
            if let errorText {
                ErrorBanner(text: errorText) { self.errorText = nil }
            }
        }
        .navigationTitle("Meeting")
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
        .sheet(item: $explainingTurn) { item in
            ExplainTurnSheet(item: item)
        }
        .alert("New name for “\(renaming ?? "")”", isPresented: renamingShown) {
            TextField("Name", text: $newName)
            Button("Save") {
                if let old = renaming {
                    Task { await rename(old, to: newName) }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("All lines of this speaker get the new name.")
        }
    }

    // MARK: - Header

    /// The title, "Monday, Dec 8, 10:30 AM · 34 min · 4 people", and the three parts.
    private func header(_ detail: SessionDetail) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(detail.displayTitle)
                .font(.system(.title2, design: .serif).bold())
            Text(meta(detail))
                .font(.subheadline)
                .foregroundStyle(.secondary)
            Picker("Part", selection: $part) {
                ForEach(MeetingPart.allCases) { part in
                    Text(part.rawValue).tag(part)
                }
            }
            .pickerStyle(.segmented)
            .padding(.top, 8)
        }
    }

    private func meta(_ detail: SessionDetail) -> String {
        let day = detail.startedAt.formatted(.dateTime.weekday(.wide).month(.abbreviated).day())
        let time = detail.startedAt.formatted(date: .omitted, time: .shortened)
        var parts = ["\(day), \(time)"]
        if let minutes = meetingMinutes(from: detail.startedAt, to: detail.endedAt) {
            parts.append("\(minutes) min")
        } else {
            parts.append("not finished")
        }
        let people = speakerOrder.count
        if people > 0 { parts.append(people == 1 ? "1 person" : "\(people) people") }
        return parts.joined(separator: " · ")
    }

    // MARK: - Summary

    @ViewBuilder
    private func summaryPart(_ detail: SessionDetail) -> some View {
        switch detail.summaryStatus {
        case "done":
            let blocks = summaryBlocks(detail.summary ?? "")
            if blocks.isEmpty {
                // Not in the usual format, for example "No one spoke in this session."
                Section { Text(markdown(detail.summary ?? "")).textSelection(.enabled) }
            }
            ForEach(blocks) { block in
                Section {
                    switch block.kind {
                    case .topic: TopicCard(block: block)
                    case .decisions: DecisionsCard(block: block)
                    case .todo: ToDoCard(block: block)
                    case .starred: TopicCard(block: block, title: "Starred")
                    }
                }
            }
        case "working":
            Section {
                HStack(spacing: 10) {
                    ProgressView()
                    Text("Making the summary and the words. This can take 1 to 2 minutes.")
                        .foregroundStyle(.secondary)
                }
            }
        case "failed":
            Section {
                Label(
                    detail.summaryError ?? "Could not make the summary.",
                    systemImage: "exclamationmark.triangle.fill"
                )
                .foregroundStyle(.red)
                Button("Try Again") { Task { await makeSummary() } }
            }
        default:
            Section {
                Text("This meeting has no summary yet.")
                    .foregroundStyle(.secondary)
                if !lines.isEmpty {
                    Button("Make Summary") { Task { await makeSummary() } }
                }
            }
        }
    }

    // MARK: - Transcript

    private var transcriptPart: some View {
        Section {
            if lines.isEmpty {
                Text("No one spoke in this meeting.").foregroundStyle(.secondary)
            }
            let names = speakerOrder
            ForEach(makeTurns(lines)) { turn in
                let bubble = turn.bubble
                TurnBlock(
                    bubble: bubble,
                    color: bubble.speaker.map { speakerColor($0, order: names) } ?? .secondary,
                    onExplain: { part in
                        if let line = lines.first(where: { $0.id == part.lineId }) {
                            explaining = line
                        }
                    },
                    onStar: { Task { await toggleStar(turn: turn) } }
                ) {
                    Button(
                        "Explain Everything \(bubble.speaker ?? "Someone") Said",
                        systemImage: "text.quote"
                    ) {
                        explainingTurn = TurnItem(bubble)
                    }
                    renameMenu(turn.speaker)
                }
                .listRowSeparator(.hidden)
                .padding(.vertical, 4)
            }
        } footer: {
            if !lines.isEmpty {
                Text("Tap a sentence to explain it. Tap a name for more.")
            }
        }
    }

    // MARK: - Words

    @ViewBuilder
    private func wordsPart(_ detail: SessionDetail) -> some View {
        if detail.words.isEmpty {
            Section {
                Text(
                    detail.summaryStatus == "done"
                        ? "No new words in this meeting."
                        : "Words come with the summary."
                )
                .foregroundStyle(.secondary)
            }
        }
        ForEach(detail.words, id: \.self) { word in
            Section { WordCard(word: word) }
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

    @ViewBuilder
    private func renameMenu(_ speaker: String?) -> some View {
        if let speaker {
            Button("Rename “\(speaker)” Everywhere…", systemImage: "person.2") {
                newName = ""
                renaming = speaker
            }
        }
    }

    /// The speakers in the order they first spoke. Gives each one a different color.
    private var speakerOrder: [String] {
        var names: [String] = []
        for line in lines {
            if let name = line.speaker, !names.contains(name) { names.append(name) }
        }
        return names
    }

    /// Star a whole turn. If any line of it has a star, all stars are removed instead.
    private func toggleStar(turn: Turn) async {
        let current = turn.lines.compactMap { line in lines.first { $0.id == line.id } }
        let targets = current.contains(where: \.starred) ? current.filter(\.starred) : current
        for line in targets { await toggleStar(line.id) }
    }

    private var renamingShown: Binding<Bool> {
        Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })
    }

    /// "Speaker 1" → "John" on all lines of this session.
    private func rename(_ old: String, to name: String) async {
        let new = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !new.isEmpty, new != old else { return }
        do {
            try await APIClient(serverURL: serverURL)
                .renameSpeaker(sessionId: sessionId, from: old, to: new)
            await load()
        } catch {
            errorText = "Could not save the name. " + error.localizedDescription
        }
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

/// Show Markdown from the language model: **bold** stays bold, and new lines stay.
func markdown(_ text: String) -> AttributedString {
    let options = AttributedString.MarkdownParsingOptions(
        interpretedSyntax: .inlineOnlyPreservingWhitespace
    )
    return (try? AttributedString(markdown: text, options: options)) ?? AttributedString(text)
}

// MARK: - Meeting parts

enum MeetingPart: String, CaseIterable, Identifiable {
    case summary = "Summary"
    case transcript = "Transcript"
    case words = "Words"

    var id: Self { self }
}

// MARK: - Summary blocks

/// The Mac writes the summary as **bold** block names with "- " points:
/// one block per topic, then Decisions, To do and (if any) Starred lines.
enum SummaryKind {
    case topic, decisions, todo, starred
}

struct SummaryBlock: Identifiable {
    let id: Int
    let name: String
    let kind: SummaryKind
    var points: [String] = []

    /// The points without "None." (the model writes it for an empty block).
    var realPoints: [String] { points.filter { $0.lowercased() != "none." && $0.lowercased() != "none" } }
}

/// "**Price**\n- Cost is 12.50." → one block "Price" with one point.
/// Text before the first block name is left out; a line without "- " is a point too.
func summaryBlocks(_ text: String) -> [SummaryBlock] {
    var blocks: [SummaryBlock] = []
    for raw in text.split(separator: "\n") {
        let line = raw.trimmingCharacters(in: .whitespaces)
        if line.hasPrefix("**"), line.hasSuffix("**"), line.count > 4 {
            let name = line.trimmingCharacters(in: CharacterSet(charactersIn: "* "))
            let kind: SummaryKind = switch name.lowercased() {
            case "decisions", "decided": .decisions
            case "to do", "to-do", "todo", "to dos", "to-dos": .todo
            case "starred lines", "starred": .starred
            default: .topic
            }
            blocks.append(SummaryBlock(id: blocks.count, name: name, kind: kind))
        } else if !blocks.isEmpty, !line.isEmpty {
            var point = line
            if ["- ", "* ", "• "].contains(where: { point.hasPrefix($0) }) {
                point = String(point.dropFirst(2)).trimmingCharacters(in: .whitespaces)
            }
            if !point.isEmpty { blocks[blocks.count - 1].points.append(point) }
        }
    }
    return blocks
}

/// "Send the numbers (Anna, Friday)" → task "Send the numbers", detail "Anna · Friday".
func splitToDo(_ text: String) -> (task: String, detail: String?) {
    var line = text.trimmingCharacters(in: .whitespaces)
    if line.hasSuffix(").") { line.removeLast() }
    guard line.hasSuffix(")"), let open = line.lastIndex(of: "(") else { return (text, nil) }
    let task = line[..<open].trimmingCharacters(in: .whitespaces)
    let inside = line[line.index(after: open)..<line.index(before: line.endIndex)]
    let detail = inside.split(separator: ",")
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
        .joined(separator: " · ")
    guard !task.isEmpty, !detail.isEmpty else { return (text, nil) }
    return (task, detail)
}

/// A bullet point: an indigo dot and the text (with **bold**).
private struct PointRow: View {
    let text: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("•").foregroundStyle(.indigo)
            Text(markdown(text))
        }
    }
}

/// One topic: its name, then short points.
private struct TopicCard: View {
    let block: SummaryBlock
    var title: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title ?? block.name).font(.headline)
            ForEach(Array(block.realPoints.enumerated()), id: \.offset) { _, point in
                PointRow(text: point)
            }
        }
        .padding(.vertical, 4)
    }
}

/// What they agreed on.
private struct DecisionsCard: View {
    let block: SummaryBlock

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label {
                Text("Decided")
            } icon: {
                Image(systemName: "checkmark.seal.fill").foregroundStyle(.indigo)
            }
            .font(.headline)
            if block.realPoints.isEmpty {
                Text("Nothing was decided.").foregroundStyle(.secondary)
            }
            ForEach(Array(block.realPoints.enumerated()), id: \.offset) { _, point in
                PointRow(text: point)
            }
        }
        .padding(.vertical, 4)
    }
}

/// The tasks: one row each, with who and when under it.
private struct ToDoCard: View {
    let block: SummaryBlock

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label {
                Text("To Do")
            } icon: {
                Image(systemName: "checklist").foregroundStyle(.indigo)
            }
            .font(.headline)
            if block.realPoints.isEmpty {
                Text("No to-dos.").foregroundStyle(.secondary)
            }
            ForEach(Array(block.realPoints.enumerated()), id: \.offset) { _, point in
                let todo = splitToDo(point)
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Image(systemName: "circle").foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(markdown(todo.task))
                        if let detail = todo.detail {
                            Text(detail)
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }
}

/// One new word of the meeting, in the same style as the Explain sheet.
private struct WordCard: View {
    let word: Word

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(word.phrase)
                .font(.system(.title3, design: .serif).bold())
            Text(word.meaning)
                .foregroundStyle(Color.primary.opacity(0.85))
            if let example = word.example, !example.isEmpty {
                Text(example)
                    .font(.system(.body, design: .serif).italic())
                    .foregroundStyle(.secondary)
                    .padding(.top, 2)
            }
        }
        .padding(.vertical, 4)
    }
}
