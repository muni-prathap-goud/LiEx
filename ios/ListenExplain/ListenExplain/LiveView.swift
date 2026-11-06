import SwiftUI

struct LiveView: View {
    @Environment(LiveModel.self) private var model
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    @AppStorage(SettingsKey.keepScreenOn) private var keepScreenOn = DefaultSettings.keepScreenOn

    @State private var explaining: LiveLine?
    @State private var naming: Turn?
    @State private var picking: Turn?  // a turn with many sentences: pick one
    @State private var explainNext: LiveLine?
    @State private var newName = ""
    @State private var renaming: String?  // the speaker name to change everywhere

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
                    lines: model.lines,
                    preview: model.previewText,
                    isListening: model.phase == .listening,
                    names: nameChoices,
                    onTap: { turn in
                        // One sentence: explain it. More: pick a sentence first.
                        if turn.lines.count == 1 { explaining = turn.lines[0] } else { picking = turn }
                    },
                    onStar: { turn in Task { await model.toggleStar(turn: turn) } },
                    onName: { name, turn in Task { await model.setSpeaker(name, for: turn) } },
                    onNewName: { turn in
                        newName = ""
                        naming = turn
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
        .sheet(item: $explaining) { line in
            ExplainSheet(line: line)
        }
        .sheet(item: $picking, onDismiss: {
            // Open Explain only after the pick sheet is gone (one sheet at a time).
            if let line = explainNext {
                explainNext = nil
                explaining = line
            }
        }) { turn in
            let ids = Set(turn.lines.map(\.id))
            TurnSheet(
                lines: model.lines.filter { ids.contains($0.id) },
                onExplain: { explainNext = $0 },
                onStar: { line in Task { await model.toggleStar(line.id) } }
            )
        }
        .alert("Who said this?", isPresented: namingShown) {
            TextField("Name", text: $newName)
            Button("Save") {
                if let turn = naming {
                    Task { await model.setSpeaker(newName, for: turn) }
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
            Button {
                Task { await model.start(serverURL: serverURL) }
            } label: {
                Label("Listen", systemImage: "mic.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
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
    let lines: [LiveLine]
    let preview: String
    let isListening: Bool
    let names: [String]
    let onTap: (Turn) -> Void
    let onStar: (Turn) -> Void
    let onName: (String?, Turn) -> Void
    let onNewName: (Turn) -> Void
    let onRename: (String) -> Void

    var body: some View {
        if lines.isEmpty && preview.isEmpty {
            ContentUnavailableView(
                isListening ? "Listening…" : "No lines yet",
                systemImage: isListening ? "waveform" : "mic",
                description: Text(
                    isListening
                        ? "Lines show here 1 to 3 seconds after someone speaks."
                        : "Tap Listen and start talking."
                )
            )
        } else {
            let turns = makeTurns(lines)
            ScrollViewReader { proxy in
                List {
                    ForEach(turns) { turn in
                        TurnBubble(turn: turn, onStar: { onStar(turn) })
                            .contentShape(Rectangle())
                            .onTapGesture { onTap(turn) }
                            .contextMenu { nameMenu(for: turn) }
                            .listRowSeparator(.hidden)
                            .id(turn.id)
                    }
                    if !preview.isEmpty {
                        PreviewBubble(text: preview)
                            .listRowSeparator(.hidden)
                            .id(PreviewBubble.rowId)
                    }
                }
                .listStyle(.plain)
                .onChange(of: lines.count) { scrollToEnd(proxy, turns) }
                .onChange(of: preview) { scrollToEnd(proxy, turns) }
            }
        }
    }

    /// Show the newest text: the gray preview if there is one, else the last turn.
    private func scrollToEnd(_ proxy: ScrollViewProxy, _ turns: [Turn]) {
        if !preview.isEmpty {
            proxy.scrollTo(PreviewBubble.rowId, anchor: .bottom)
        } else if let last = turns.last {
            withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
        }
    }
}

/// The words being said right now (from the phone, before the Mac sends the line).
/// Gray, because they can still change.
struct PreviewBubble: View {
    static let rowId = -1  // real line ids are never negative
    let text: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label("Speaking…", systemImage: "waveform")
                .font(.caption)
                .foregroundStyle(.secondary)
                .symbolEffect(.variableColor.iterative)
            Text(text)
                .italic()
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: 14)
                        .strokeBorder(.secondary.opacity(0.4), style: StrokeStyle(lineWidth: 1, dash: [4]))
                )
        }
        .padding(.vertical, 4)
    }
}

extension LinesList {
    /// The long-press menu: pick who said this turn.
    @ViewBuilder
    func nameMenu(for turn: Turn) -> some View {
        Section("Who said this?") {
            ForEach(names, id: \.self) { name in
                Button {
                    onName(name, turn)
                } label: {
                    if turn.speaker == name {
                        Label(name, systemImage: "checkmark")
                    } else {
                        Text(name)
                    }
                }
            }
            Button("New name…", systemImage: "person.badge.plus") { onNewName(turn) }
            if let speaker = turn.speaker {
                Button("Rename “\(speaker)” everywhere…", systemImage: "person.2") {
                    onRename(speaker)
                }
                Button("Remove name", systemImage: "person.slash", role: .destructive) {
                    onName(nil, turn)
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

/// One turn: the speaker name and time on top, then all the sentences as one paragraph.
/// Starred sentences show in bold.
struct TurnBubble: View {
    let turn: Turn
    let onStar: () -> Void

    var body: some View {
        let color = turn.speaker.map(speakerColor) ?? .secondary
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(turn.speaker ?? "Someone")
                    .font(.caption)
                    .bold()
                    .foregroundStyle(color)
                Spacer()
                Text(clock(turn.start))
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            HStack(alignment: .bottom, spacing: 8) {
                paragraph
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button(action: onStar) {
                    Image(systemName: turn.anyStarred ? "star.fill" : "star")
                        .foregroundStyle(turn.anyStarred ? Color.yellow : Color.secondary)
                        .imageScale(.large)
                }
                .buttonStyle(.borderless)
                .accessibilityLabel(turn.anyStarred ? "Remove star" : "Star this turn")
            }
            .padding(12)
            .background(color.opacity(0.10), in: RoundedRectangle(cornerRadius: 14))
        }
        .padding(.vertical, 4)
    }

    private var paragraph: Text {
        turn.lines.enumerated().reduce(Text("")) { text, item in
            let (i, line) = item
            let part = Text((i > 0 ? " " : "") + line.text)
            return text + (line.starred ? part.bold() : part)
        }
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
