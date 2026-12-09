import SwiftUI

/// The Listen tab. Before you start: the Mac's state, recent meetings, how many people,
/// and a big red record button. While recording: the words as a document, and a
/// floating panel with the timer and Stop. The tab bar hides while you record.
struct LiveView: View {
    @Environment(LiveModel.self) private var model
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    @AppStorage(SettingsKey.keepScreenOn) private var keepScreenOn = DefaultSettings.keepScreenOn
    @AppStorage(SettingsKey.speakersCount) private var speakersCount = DefaultSettings.speakersCount

    @State private var explaining: ExplainItem?
    @State private var explainingTurn: TurnItem?
    @State private var naming: Bubble?
    @State private var newName = ""
    @State private var renaming: String?  // the speaker name to change everywhere
    @State private var mac: MacState = .checking
    @State private var recent: [SessionItem] = []
    @State private var showSettings = false
    #if DEBUG
    @State private var demoSession: DemoSession?
    #endif

    private var recording: Bool { model.phase != .idle }

    var body: some View {
        NavigationStack {
            Group {
                if recording {
                    recordingScreen
                } else {
                    readyScreen
                }
            }
            .safeAreaInset(edge: .top) {
                if let errorText = model.errorText {
                    ErrorBanner(text: errorText) { model.errorText = nil }
                }
            }
            .toolbar(recording ? .hidden : .visible, for: .tabBar)
        }
        .sheet(item: $explaining) { item in
            ExplainSheet(item: item)
        }
        .sheet(item: $explainingTurn) { item in
            ExplainTurnSheet(item: item)
        }
        #if DEBUG
        .onReceive(NotificationCenter.default.publisher(for: DemoMode.explain)) { note in
            if let line = note.object as? LiveLine { explaining = ExplainItem(line: line) }
        }
        .onReceive(NotificationCenter.default.publisher(for: DemoMode.explainTurn)) { note in
            if let bubble = note.object as? Bubble { explainingTurn = TurnItem(bubble) }
        }
        .onReceive(NotificationCenter.default.publisher(for: DemoMode.closeExplain)) { _ in
            explaining = nil
            explainingTurn = nil
        }
        .onReceive(NotificationCenter.default.publisher(for: DemoMode.showSummary)) { note in
            demoSession = (note.object as? Int).map { DemoSession(id: $0) }
        }
        .sheet(item: $demoSession) { session in
            NavigationStack { MeetingView(sessionId: session.id) }
        }
        #endif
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
            if phase == .idle { Task { await refresh() } }
        }
        .task { await refresh() }
    }

    // MARK: - Before you start

    private var readyScreen: some View {
        List {
            Section {
                MacStatusRow(state: mac)
                    .listRowBackground(Color.clear)
                    .listRowInsets(EdgeInsets(top: 0, leading: 4, bottom: 4, trailing: 4))
            }

            if let open = model.unfinished {
                Section {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("A meeting was still open").font(.headline)
                        Text(
                            "Started \(open.startedAt.formatted(date: .omitted, time: .shortened))"
                                + " · \(open.lines.count) lines, saved on the Mac."
                        )
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 2)
                    Button("Continue Listening") { Task { await model.resume() } }
                    Button("End It", role: .destructive) { model.forgetUnfinished() }
                }
            } else if let id = model.lastSessionId {
                Section {
                    NavigationLink {
                        MeetingView(sessionId: id)
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Label("Meeting saved", systemImage: "checkmark.circle.fill")
                                .font(.headline)
                                .foregroundStyle(.green)
                            Text("The Mac is writing the summary and the words.")
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 2)
                    }
                }
            }

            if !recent.isEmpty {
                Section("Recent") {
                    ForEach(recent.prefix(3)) { session in
                        NavigationLink {
                            MeetingView(sessionId: session.id)
                        } label: {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(session.displayTitle)
                                    .lineLimit(1)
                                Text(session.startedAt.formatted(date: .abbreviated, time: .shortened))
                                    .font(.subheadline)
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.vertical, 1)
                        }
                    }
                }
            }

            Section {
                Stepper(value: $speakersCount, in: 0...8) {
                    Text(peopleText)
                }
            } footer: {
                Text("How many people talk. The app never finds more voices than this.")
            }
        }
        .listStyle(.insetGrouped)
        .refreshable { await refresh() }
        .navigationTitle("Listen")
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button("Settings", systemImage: "gearshape") { showSettings = true }
            }
        }
        .sheet(isPresented: $showSettings, onDismiss: { Task { await refresh() } }) {
            SettingsView()
        }
        .safeAreaInset(edge: .bottom) {
            RecordButton(starting: model.phase == .starting) {
                let count = speakersCount == 0 ? nil : speakersCount
                Task { await model.start(serverURL: serverURL, speakers: count) }
            }
            .disabled(model.unfinished != nil)
            .padding(.bottom, 12)
        }
    }

    private var peopleText: String {
        switch speakersCount {
        case 0: "People: not sure"
        case 1: "1 person"
        default: "\(speakersCount) people"
        }
    }

    /// Check the Mac and load the newest meetings. Runs when the screen opens
    /// and after each Stop.
    private func refresh() async {
        guard model.phase == .idle else { return }
        do {
            let api = try APIClient(serverURL: serverURL)
            async let health = api.health()
            async let sessions = api.sessions()
            mac = (try await health).isOK ? .ready : .problem
            recent = (try? await sessions) ?? recent
            #if DEBUG
            if DemoMode.isOn { recent = [] }  // the public demo video must not show real meetings
            #endif
        } catch APIError.badAddress {
            mac = .noAddress
        } catch {
            mac = .offline
        }
    }

    // MARK: - While recording

    private var recordingScreen: some View {
        Transcript(
            bubbles: model.bubbles,
            listening: model.phase == .listening,
            names: model.speakerNames,
            onExplain: { part, bubble in explaining = ExplainItem(part, speaker: bubble.speaker) },
            onStar: { bubble in Task { await model.toggleStar(bubble: bubble) } }
        ) { bubble in
            speakerMenu(for: bubble)
        }
        .safeAreaInset(edge: .bottom) {
            RecordingPanel(
                phase: model.phase,
                startedAt: model.startedAt,
                notice: model.notice,
                onStop: { model.stop() }
            )
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
        }
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .principal) {
                VStack(spacing: 0) {
                    Text("Meeting").font(.headline)
                    Text(speakersCount == 0 ? "People: not sure" : peopleText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    /// The menu on a speaker's name: explain the whole turn, or say who it is.
    @ViewBuilder
    private func speakerMenu(for bubble: Bubble) -> some View {
        let name = bubble.speaker ?? "Someone"
        Button("Explain Everything \(name) Said", systemImage: "text.quote") {
            explainingTurn = TurnItem(bubble)
        }
        if !bubble.lineIds.isEmpty {
            Section("Who said this?") {
                ForEach(nameChoices, id: \.self) { choice in
                    Button {
                        Task { await model.setSpeaker(choice, for: bubble) }
                    } label: {
                        if bubble.speaker == choice {
                            Label(choice, systemImage: "checkmark")
                        } else {
                            Text(choice)
                        }
                    }
                }
                Button("New Name…", systemImage: "person.badge.plus") {
                    newName = ""
                    naming = bubble
                }
            }
            if let speaker = bubble.speaker {
                Button("Rename “\(speaker)” Everywhere…", systemImage: "person.2") {
                    newName = ""
                    renaming = speaker
                }
                Button("Remove Name", systemImage: "person.slash", role: .destructive) {
                    Task { await model.setSpeaker(nil, for: bubble) }
                }
            }
        }
    }

    /// Names to offer: "Me" first, then names used in this session.
    private var nameChoices: [String] {
        ["Me"] + model.speakerNames.filter { $0 != "Me" }
    }

    private var namingShown: Binding<Bool> {
        Binding(get: { naming != nil }, set: { if !$0 { naming = nil } })
    }

    private var renamingShown: Binding<Bool> {
        Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })
    }
}

/// Is the Mac ready? Shown as one quiet line under the title.
enum MacState {
    case checking, ready, problem, offline, noAddress
}

private struct MacStatusRow: View {
    let state: MacState

    var body: some View {
        HStack(spacing: 8) {
            if state == .checking {
                ProgressView().controlSize(.mini)
            } else {
                Circle()
                    .fill(color)
                    .frame(width: 8, height: 8)
            }
            Text(text)
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }

    private var color: Color {
        switch state {
        case .ready: .green
        case .problem: .orange
        default: .red
        }
    }

    private var text: String {
        switch state {
        case .checking: "Checking the Mac…"
        case .ready: "The Mac is ready"
        case .problem: "The Mac has a problem. See Settings."
        case .offline: "Can't reach the Mac. Is Tailscale on?"
        case .noAddress: "Add the Mac's address in Settings."
        }
    }
}

/// The big red button, like Voice Memos.
private struct RecordButton: View {
    let starting: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .strokeBorder(Color.secondary.opacity(0.35), lineWidth: 4)
                    .frame(width: 78, height: 78)
                if starting {
                    ProgressView()
                } else {
                    Circle()
                        .fill(Color.red)
                        .frame(width: 62, height: 62)
                }
            }
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Listen")
        .accessibilityHint("Starts recording the meeting.")
    }
}

/// The floating panel while recording: red dot, timer, notes, and Stop.
/// It is always there while the mic is on, so you always know you are recording.
private struct RecordingPanel: View {
    let phase: LiveModel.Phase
    let startedAt: Date?
    let notice: String?
    let onStop: () -> Void

    var body: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(phase == .listening ? Color.red : Color.secondary)
                        .frame(width: 8, height: 8)
                    Text(status)
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(phase == .listening ? Color.red : Color.secondary)
                }
                if let startedAt {
                    // Update the clock once a second.
                    TimelineView(.periodic(from: .now, by: 1)) { context in
                        Text(clock(context.date.timeIntervalSince(startedAt)))
                            .font(.system(size: 34, weight: .light))
                            .monospacedDigit()
                    }
                }
                if let notice {
                    Text(notice)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 0)
            if phase == .listening {
                Button(action: onStop) {
                    ZStack {
                        Circle()
                            .fill(Color.red)
                            .frame(width: 58, height: 58)
                        RoundedRectangle(cornerRadius: 5)
                            .fill(Color.white)
                            .frame(width: 20, height: 20)
                    }
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Stop")
            } else {
                ProgressView()
                    .frame(width: 58, height: 58)
            }
        }
        .padding(.leading, 22)
        .padding(.trailing, 14)
        .padding(.vertical, 12)
        .glassPanel(cornerRadius: 32)
    }

    private var status: String {
        switch phase {
        case .listening: "Recording"
        case .starting: "Starting…"
        case .stopping: "Saving…"
        case .idle: "Stopped"
        }
    }
}

/// The words of the meeting as a document: the speaker's name, then what they said.
/// Tap a sentence to explain it. Tap a name for the speaker menu.
private struct Transcript<MenuItems: View>: View {
    let bubbles: [Bubble]
    let listening: Bool
    let names: [String]
    let onExplain: (BubblePart, Bubble) -> Void
    let onStar: (Bubble) -> Void
    @ViewBuilder let menuItems: (Bubble) -> MenuItems

    var body: some View {
        if bubbles.isEmpty {
            ContentUnavailableView(
                listening ? "Listening…" : "Getting ready…",
                systemImage: "waveform",
                description: Text("The words show here as people talk.")
            )
        } else {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 22) {
                        ForEach(bubbles) { bubble in
                            TurnBlock(
                                bubble: bubble,
                                color: bubble.speaker.map { speakerColor($0, order: names) } ?? .secondary,
                                onExplain: { part in onExplain(part, bubble) },
                                onStar: { onStar(bubble) }
                            ) {
                                menuItems(bubble)
                            }
                            .id(bubble.id)
                        }
                    }
                    .padding(.horizontal, 24)
                    .padding(.vertical, 16)
                }
                // Show the newest words: the end of the last turn.
                .onChange(of: bubbles.last?.text) {
                    if let last = bubbles.last {
                        withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            }
        }
    }
}

// MARK: - Lines (History's starred list)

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
                    .foregroundStyle(line.starred ? Color.indigo : Color.secondary)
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

/// One turn, as a paragraph in a document: the speaker's name (a menu) and the time,
/// then all the words. Each sentence is a link: tap it to explain that sentence.
/// Starred sentences have a soft highlight. Also used in History.
struct TurnBlock<MenuItems: View>: View {
    let bubble: Bubble
    let color: Color
    let onExplain: (BubblePart) -> Void
    let onStar: () -> Void
    @ViewBuilder let menuItems: () -> MenuItems

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 0) {
                Menu {
                    menuItems()
                } label: {
                    HStack(spacing: 4) {
                        Text(bubble.speaker ?? "Someone")
                            .fontWeight(.semibold)
                            .foregroundStyle(color)
                        Text("· \(clock(bubble.start))")
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                        Image(systemName: "chevron.down")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.tertiary)
                    }
                    .font(.footnote)
                    .padding(.vertical, 4)
                    .contentShape(Rectangle())
                }
                .accessibilityLabel("\(bubble.speaker ?? "Someone"), at \(clock(bubble.start))")
                .accessibilityHint("Explain everything they said, or change the name.")

                Spacer(minLength: 8)

                Button(action: onStar) {
                    Image(systemName: bubble.starred ? "star.fill" : "star")
                        .font(.footnote)
                        .foregroundStyle(bubble.starred ? Color.indigo : Color.secondary.opacity(0.6))
                        .frame(width: 36, height: 28)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.borderless)
                .accessibilityLabel(bubble.starred ? "Remove star" : "Star this")
            }

            Text(paragraph)
                .tint(Color.primary)
                .environment(\.openURL, OpenURLAction { url in
                    if let index = Int(url.host() ?? ""), bubble.parts.indices.contains(index) {
                        onExplain(bubble.parts[index])
                    }
                    return .handled
                })
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityHint("Tap a sentence to explain it.")
        }
    }

    /// All the sentences as one paragraph. Each one links to "explain://<its number>".
    private var paragraph: AttributedString {
        var result = AttributedString()
        for (index, part) in bubble.parts.enumerated() {
            if index > 0 { result += AttributedString(" ") }
            var piece = AttributedString(part.text)
            piece.link = URL(string: "explain://\(index)")
            piece[AttributeScopes.SwiftUIAttributes.ForegroundColorAttribute.self] = .primary
            if part.bold {
                piece[AttributeScopes.SwiftUIAttributes.BackgroundColorAttribute.self] =
                    Color.indigo.opacity(0.16)
            }
            result += piece
        }
        return result
    }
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
