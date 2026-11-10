import SwiftUI

struct LiveView: View {
    @Environment(LiveModel.self) private var model
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    @AppStorage(SettingsKey.keepScreenOn) private var keepScreenOn = DefaultSettings.keepScreenOn
    @AppStorage(SettingsKey.speakersCount) private var speakersCount = DefaultSettings.speakersCount

    @State private var explaining: ExplainItem?
    @State private var naming: Bubble?
    @State private var picking: Bubble?  // a bubble with many parts: pick one
    @State private var explainNext: ExplainItem?
    @State private var newName = ""
    @State private var renaming: String?  // the speaker name to change everywhere
    #if DEBUG
    @State private var demoSession: DemoSession?
    #endif

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if model.phase == .listening || model.phase == .stopping {
                    RecordingBar(
                        recording: model.phase == .listening,
                        startedAt: model.startedAt,
                        notice: model.notice
                    )
                }

                if model.phase == .idle, let open = model.unfinished {
                    ResumeCard(
                        session: open,
                        onContinue: { Task { await model.resume() } },
                        onEnd: { model.forgetUnfinished() }
                    )
                } else if model.phase == .idle, let id = model.lastSessionId {
                    SavedCard(sessionId: id)
                }

                LinesList(
                    bubbles: model.bubbles,
                    isListening: model.phase == .listening,
                    names: nameChoices,
                    onTap: { bubble in
                        // One part: explain it. More: pick a part first.
                        if bubble.parts.count == 1 {
                            explaining = ExplainItem(bubble.parts[0])
                        } else {
                            picking = bubble
                        }
                    },
                    onStar: { bubble in Task { await model.toggleStar(bubble: bubble) } },
                    onName: { name, bubble in Task { await model.setSpeaker(name, for: bubble) } },
                    onNewName: { bubble in
                        newName = ""
                        naming = bubble
                    },
                    onRename: { speaker in
                        newName = ""
                        renaming = speaker
                    }
                )

                if let errorText = model.errorText {
                    Label(errorText, systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(.red)
                        .padding(.horizontal)
                        .padding(.top, 8)
                }

                bottomButton
                    .padding()
            }
            .navigationTitle("Live")
        }
        .sheet(item: $explaining) { item in
            ExplainSheet(item: item)
        }
        #if DEBUG
        .onReceive(NotificationCenter.default.publisher(for: DemoMode.explain)) { note in
            if let line = note.object as? LiveLine { explaining = ExplainItem(line: line) }
        }
        .onReceive(NotificationCenter.default.publisher(for: DemoMode.closeExplain)) { _ in
            explaining = nil
        }
        .onReceive(NotificationCenter.default.publisher(for: DemoMode.showSummary)) { note in
            demoSession = (note.object as? Int).map { DemoSession(id: $0) }
        }
        .sheet(item: $demoSession) { session in
            NavigationStack { SessionDetailView(sessionId: session.id) }
        }
        #endif
        .sheet(item: $picking, onDismiss: {
            // Open Explain only after the pick sheet is gone (one sheet at a time).
            if let item = explainNext {
                explainNext = nil
                explaining = item
            }
        }) { bubble in
            PartsSheet(parts: bubble.parts, onExplain: { explainNext = ExplainItem($0) })
        }
        .alert("Who said this?", isPresented: namingShown) {
            TextField("Name", text: $newName)
            Button("Save") {
                if let bubble = naming {
                    Task { await model.setSpeaker(newName, for: bubble) }
                }
            }
            Button("Cancel", role: .cancel) {}
        }
        .alert("New name for “\(renaming ?? "")”", isPresented: renamingShown) {
            TextField("Name", text: $newName)
            Button("Save") {
                if let old = renaming {
                    Task { await model.renameSpeaker(old, to: newName) }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("All lines of this speaker get the new name.")
        }
        .onChange(of: model.phase) { _, phase in
            // Keep the screen on while listening, if the setting is on.
            UIApplication.shared.isIdleTimerDisabled = keepScreenOn && phase != .idle
        }
    }

    /// Names to offer in the long-press menu: "Me" first, then names used in this session.
    private var nameChoices: [String] {
        ["Me"] + model.speakerNames.filter { $0 != "Me" }
    }

    private var namingShown: Binding<Bool> {
        Binding(get: { naming != nil }, set: { if !$0 { naming = nil } })
    }

    private var renamingShown: Binding<Bool> {
        Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })
    }

    @ViewBuilder
    private var bottomButton: some View {
        switch model.phase {
        case .idle:
            HStack(spacing: 10) {
                // How many people talk. The app never finds more speakers than this.
                Menu {
                    Picker("People talking", selection: $speakersCount) {
                        Text("Not sure").tag(0)
                        ForEach(1...8, id: \.self) { n in
                            Text(n == 1 ? "1 person" : "\(n) people").tag(n)
                        }
                    }
                } label: {
                    Label(
                        speakersCount == 0 ? "People?" : "\(speakersCount)",
                        systemImage: "person.2"
                    )
                    .frame(minHeight: 34)
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
                .accessibilityLabel("How many people talk")

                Button {
                    let count = speakersCount == 0 ? nil : speakersCount
                    Task { await model.start(serverURL: serverURL, speakers: count) }
                } label: {
                    Label("Listen", systemImage: "mic.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
            }
        case .starting:
            ProgressView("Starting…")
                .frame(maxWidth: .infinity, minHeight: 50)
        case .listening:
            Button(role: .destructive) {
                model.stop()
            } label: {
                Label("Stop", systemImage: "stop.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(.red)
            .controlSize(.large)
        case .stopping:
            ProgressView("Saving…")
                .frame(maxWidth: .infinity, minHeight: 50)
        }
    }
}

/// Shown when a session did not end with Stop. You choose; the app never starts the mic alone.
private struct ResumeCard: View {
    let session: OpenSession
    let onContinue: () -> Void
    let onEnd: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("A session was still open", systemImage: "exclamationmark.circle.fill")
                .font(.headline)
            Text(
                "Started \(session.startedAt.formatted(date: .omitted, time: .shortened))"
                    + " · \(session.lines.count) lines. The lines are saved on the Mac."
            )
            .font(.subheadline)
            .foregroundStyle(.secondary)
            HStack {
                Button(action: onContinue) {
                    Label("Continue listening", systemImage: "mic.fill")
                }
                .buttonStyle(.borderedProminent)
                Button("End it", role: .destructive, action: onEnd)
                    .buttonStyle(.bordered)
            }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.orange.opacity(0.15), in: RoundedRectangle(cornerRadius: 12))
        .padding()
    }
}

/// Shown after Stop. The Mac makes the summary in the background.
private struct SavedCard: View {
    let sessionId: Int

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: "checkmark.circle.fill")
                .font(.title2)
                .foregroundStyle(.green)
            VStack(alignment: .leading, spacing: 2) {
                Text("Session saved").font(.headline)
                Text("The Mac is making the summary and the words.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            NavigationLink("See summary") {
                SessionDetailView(sessionId: sessionId)
            }
            .buttonStyle(.bordered)
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.green.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
        .padding()
    }
}

/// The red bar at the top. It is always there while the mic is on.
private struct RecordingBar: View {
    let recording: Bool
    let startedAt: Date?
    let notice: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                if recording {
                    Image(systemName: "record.circle.fill")
                        .symbolEffect(.pulse)
                    Text("Recording").bold()
                } else {
                    Image(systemName: "stop.circle.fill")
                    Text("Stopped").bold()
                }
                Spacer()
                if let startedAt {
                    // Update the clock once a second.
                    TimelineView(.periodic(from: .now, by: 1)) { context in
                        Text(clock(context.date.timeIntervalSince(startedAt)))
                            .monospacedDigit()
                    }
                }
            }
            if let notice {
                Text(notice).font(.footnote)
            }
        }
        .foregroundStyle(.white)
        .padding(.horizontal)
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity)
        .background(recording ? Color.red : Color.gray)
    }
}

private struct LinesList: View {
    let bubbles: [Bubble]
    let isListening: Bool
    let names: [String]
    let onTap: (Bubble) -> Void
    let onStar: (Bubble) -> Void
    let onName: (String?, Bubble) -> Void
    let onNewName: (Bubble) -> Void
    let onRename: (String) -> Void

    var body: some View {
        if bubbles.isEmpty {
            ContentUnavailableView(
                isListening ? "Listening…" : "No lines yet",
                systemImage: isListening ? "waveform" : "mic",
                description: Text(
                    isListening ? "The words show here as people talk." : "Tap Listen and start talking."
                )
            )
        } else {
            ScrollViewReader { proxy in
                List(bubbles) { bubble in
                    TurnBubble(bubble: bubble, onStar: { onStar(bubble) })
                        .contentShape(Rectangle())
                        .onTapGesture { onTap(bubble) }
                        .contextMenu { nameMenu(for: bubble) }
                        .listRowSeparator(.hidden)
                        .id(bubble.id)
                }
                .listStyle(.plain)
                // Show the newest words: the end of the last bubble.
                .onChange(of: bubbles.last?.text) {
                    if let last = bubbles.last { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
        }
    }
}

extension LinesList {
    /// The long-press menu: pick who said this bubble.
    @ViewBuilder
    func nameMenu(for bubble: Bubble) -> some View {
        Section("Who said this?") {
            ForEach(names, id: \.self) { name in
                Button {
                    onName(name, bubble)
                } label: {
                    if bubble.speaker == name {
                        Label(name, systemImage: "checkmark")
                    } else {
                        Text(name)
                    }
                }
            }
            Button("New name…", systemImage: "person.badge.plus") { onNewName(bubble) }
            if let speaker = bubble.speaker {
                Button("Rename “\(speaker)” everywhere…", systemImage: "person.2") {
                    onRename(speaker)
                }
                Button("Remove name", systemImage: "person.slash", role: .destructive) {
                    onName(nil, bubble)
                }
            }
        }
    }
}

/// One line: time, text, and a star button. Also used in History.
/// Lines of the same speaker in a row form one block: the name shows only on the
/// first line, and a colored bar on the left joins them.
struct LineRow: View {
    let line: LiveLine
    var startsBlock = true
    let onStar: () -> Void

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(clock(line.start))
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                if startsBlock, let speaker = line.speaker {
                    Text(speaker)
                        .font(.caption)
                        .bold()
                        .foregroundStyle(speakerColor(speaker))
                }
                Text(line.text)
            }
            Spacer(minLength: 0)
            Button(action: onStar) {
                Image(systemName: line.starred ? "star.fill" : "star")
                    .foregroundStyle(line.starred ? Color.yellow : Color.secondary)
                    .imageScale(.large)
            }
            .buttonStyle(.borderless)
            .accessibilityLabel(line.starred ? "Remove star" : "Star this line")
        }
        .padding(.vertical, 2)
        .padding(.top, startsBlock ? 4 : 0)
        .overlay(alignment: .leading) {
            if let speaker = line.speaker {
                Capsule()
                    .fill(speakerColor(speaker).opacity(0.7))
                    .frame(width: 3)
                    .offset(x: -10)
            }
        }
        .listRowSeparator(startsBlock ? .automatic : .hidden, edges: .top)
    }
}

/// True if this line starts a new block: the first line, or a new speaker.
func startsBlock(_ lines: [LiveLine], at index: Int) -> Bool {
    index == 0 || lines[index - 1].speaker != lines[index].speaker
}

// MARK: - Turns: one bubble for each time a person speaks

/// A long pause starts a new bubble, even for the same person. Keeps bubbles readable.
let turnPauseSec = 10.0

/// All lines one person said in a row.
struct Turn: Identifiable {
    var lines: [LiveLine]
    var id: Int { lines[0].id }
    var speaker: String? { lines[0].speaker }
    var start: Double { lines[0].start }
    var anyStarred: Bool { lines.contains(where: \.starred) }
}

/// Lines → turns. A new turn starts when the speaker changes or after a long pause.
func makeTurns(_ lines: [LiveLine]) -> [Turn] {
    var turns: [Turn] = []
    for line in lines {
        if let last = turns.last?.lines.last,
           last.speaker == line.speaker,
           line.start - last.end < turnPauseSec {
            turns[turns.count - 1].lines.append(line)
        } else {
            turns.append(Turn(lines: [line]))
        }
    }
    return turns
}

extension Turn {
    /// For History: the same bubble look as the Live screen.
    var bubble: Bubble {
        Bubble(
            id: id,
            speaker: speaker,
            start: start,
            end: lines.last?.end ?? start,
            parts: lines.map { BubblePart(id: $0.id, text: $0.text, bold: $0.starred, lineId: $0.id) },
            lineIds: lines.map(\.id),
            starred: anyStarred
        )
    }
}

// MARK: - Bubbles: what the Live screen shows

/// A piece of text to show, with its time on the Mac's session clock.
/// From the phone's speech engine, or a Mac line (then lineId is set).
struct ShownPiece {
    let text: String
    let start: Double
    let end: Double
    var lineId: Int? = nil

    init(text: String, start: Double, end: Double) {
        self.text = text
        self.start = start
        self.end = end
    }

    init(line: LiveLine) {
        self.init(text: line.text, start: line.start, end: line.end)
        lineId = line.id
    }
}

struct BubblePart: Identifiable {
    let id: Int
    let text: String
    var bold = false  // a starred line
    var lineId: Int?  // set if this text is a Mac line (Explain can use its context)
}

/// One bubble: what one person said in a row.
struct Bubble: Identifiable {
    let id: Int
    var speaker: String?
    let start: Double
    var end: Double
    var parts: [BubblePart]
    var lineIds: [Int]  // the Mac lines at the same time: for star and name
    var starred: Bool

    var text: String { parts.map(\.text).joined(separator: " ") }
}

/// A quick name from the Mac while someone talks: "from 41.0 to 42.5 s, Speaker 2".
struct SpeakerHint {
    let start: Double
    let end: Double
    let speaker: String
}

/// Pieces → bubbles. Each piece gets the speaker of the Mac lines at the same time.
/// No line yet: the quick names (hints) at that time. Nothing: the person before.
/// A new bubble starts when the speaker changes, or after a long pause.
func makeBubbles(
    _ pieces: [ShownPiece], lines: [LiveLine], hints: [SpeakerHint] = []
) -> [Bubble] {
    let byId = Dictionary(lines.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
    var bubbles: [Bubble] = []
    var from = 0  // lines before this index end before the current piece
    var lastSpeaker: String?
    let slack = 0.3

    for (index, piece) in pieces.enumerated() {
        // The Mac lines at the same time as this piece, and how much they overlap.
        var matches: [(line: LiveLine, overlap: Double)] = []
        if let id = piece.lineId, let line = byId[id] {
            matches = [(line, 1)]
        } else {
            while from < lines.count && lines[from].end < piece.start - slack { from += 1 }
            var i = from
            while i < lines.count && lines[i].start < piece.end + slack {
                let overlap = min(lines[i].end, piece.end) - max(lines[i].start, piece.start)
                if overlap > -slack { matches.append((lines[i], max(overlap, 0.01))) }
                i += 1
            }
        }

        var talk: [String: Double] = [:]
        for match in matches {
            if let name = match.line.speaker { talk[name, default: 0] += match.overlap }
        }
        if talk.isEmpty {
            // The line is not here yet. Use the quick names at the same time.
            for hint in hints where hint.end > piece.start && hint.start < piece.end {
                talk[hint.speaker, default: 0] +=
                    min(hint.end, piece.end) - max(hint.start, piece.start)
            }
        }
        let speaker = talk.max(by: { $0.value < $1.value })?.key ?? lastSpeaker
        lastSpeaker = speaker
        let starred = matches.contains { $0.line.starred }
        let part = BubblePart(id: index, text: piece.text, bold: starred, lineId: piece.lineId)

        if var last = bubbles.last, last.speaker == speaker, piece.start - last.end < turnPauseSec {
            last.parts.append(part)
            last.end = max(last.end, piece.end)
            last.lineIds += matches.map(\.line.id).filter { !last.lineIds.contains($0) }
            last.starred = last.starred || starred
            bubbles[bubbles.count - 1] = last
        } else {
            bubbles.append(
                Bubble(
                    id: index, speaker: speaker, start: piece.start, end: piece.end,
                    parts: [part], lineIds: matches.map(\.line.id), starred: starred
                )
            )
        }
    }
    return bubbles
}

/// One bubble: the speaker name and time on top, then all the words as one paragraph.
/// Starred lines show in bold.
struct TurnBubble: View {
    let bubble: Bubble
    let onStar: () -> Void

    var body: some View {
        let color = bubble.speaker.map(speakerColor) ?? .secondary
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(bubble.speaker ?? "Someone")
                    .font(.caption)
                    .bold()
                    .foregroundStyle(color)
                Spacer()
                Text(clock(bubble.start))
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            HStack(alignment: .bottom, spacing: 8) {
                paragraph
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button(action: onStar) {
                    Image(systemName: bubble.starred ? "star.fill" : "star")
                        .foregroundStyle(bubble.starred ? Color.yellow : Color.secondary)
                        .imageScale(.large)
                }
                .buttonStyle(.borderless)
                .accessibilityLabel(bubble.starred ? "Remove star" : "Star this")
            }
            .padding(12)
            .background(color.opacity(0.10), in: RoundedRectangle(cornerRadius: 14))
        }
        .padding(.vertical, 4)
    }

    private var paragraph: Text {
        bubble.parts.enumerated().reduce(Text("")) { text, item in
            let (i, part) = item
            let piece = Text((i > 0 ? " " : "") + part.text)
            return text + (part.bold ? piece.bold() : piece)
        }
    }
}

/// Opens when you tap a bubble with many parts. Pick the part to explain.
struct PartsSheet: View {
    let parts: [BubblePart]
    let onExplain: (BubblePart) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List(parts) { part in
                Text(part.text)
                    .bold(part.bold)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
                    .onTapGesture {
                        dismiss()
                        onExplain(part)
                    }
            }
            .listStyle(.plain)
            .navigationTitle("Tap a sentence to explain")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                Button("Done") { dismiss() }
            }
        }
        .presentationDetents([.medium, .large])
    }
}

/// Opens when you tap a turn with more than one sentence. Pick a sentence to explain.
struct TurnSheet: View {
    let lines: [LiveLine]
    let onExplain: (LiveLine) -> Void
    let onStar: (LiveLine) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List(lines) { line in
                LineRow(line: line, startsBlock: false, onStar: { onStar(line) })
                    .contentShape(Rectangle())
                    .onTapGesture {
                        dismiss()
                        onExplain(line)
                    }
            }
            .listStyle(.plain)
            .navigationTitle("Tap a sentence to explain")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                Button("Done") { dismiss() }
            }
        }
        .presentationDetents([.medium, .large])
    }
}

/// The same color for the same name, every time.
func speakerColor(_ name: String) -> Color {
    let colors: [Color] = [.blue, .orange, .green, .purple, .pink, .teal, .brown, .indigo]
    let sum = name.unicodeScalars.reduce(0) { $0 + Int($1.value) }
    return colors[sum % colors.count]
}

/// Seconds → "m:ss", or "h:mm:ss" for long meetings.
func clock(_ seconds: Double) -> String {
    let total = max(0, Int(seconds))
    let h = total / 3600
    let m = (total % 3600) / 60
    let s = total % 60
    if h > 0 {
        return String(format: "%d:%02d:%02d", h, m, s)
    }
    return String(format: "%d:%02d", m, s)
}

#Preview {
    LiveView()
        .environment(LiveModel())
}

#if DEBUG
struct DemoSession: Identifiable {
    let id: Int
}
#endif
