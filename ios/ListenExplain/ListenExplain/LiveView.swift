import SwiftUI

struct LiveView: View {
    @Environment(LiveModel.self) private var model
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    @AppStorage(SettingsKey.keepScreenOn) private var keepScreenOn = DefaultSettings.keepScreenOn

    @State private var explaining: LiveLine?
    @State private var naming: LiveLine?
    @State private var newName = ""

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
                    isListening: model.phase == .listening,
                    names: nameChoices,
                    onTap: { explaining = $0 },
                    onStar: { line in Task { await model.toggleStar(line.id) } },
                    onName: { name, line in Task { await model.setSpeaker(name, for: line.id) } },
                    onNewName: { line in
                        newName = ""
                        naming = line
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
        .alert("Who said this?", isPresented: namingShown) {
            TextField("Name", text: $newName)
            Button("Save") {
                if let line = naming {
                    Task { await model.setSpeaker(newName, for: line.id) }
                }
            }
            Button("Cancel", role: .cancel) {}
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
    let isListening: Bool
    let names: [String]
    let onTap: (LiveLine) -> Void
    let onStar: (LiveLine) -> Void
    let onName: (String?, LiveLine) -> Void
    let onNewName: (LiveLine) -> Void

    var body: some View {
        if lines.isEmpty {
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
            ScrollViewReader { proxy in
                List(lines) { line in
                    LineRow(line: line, onStar: { onStar(line) })
                        .contentShape(Rectangle())
                        .onTapGesture { onTap(line) }
                        .contextMenu { nameMenu(for: line) }
                        .id(line.id)
                }
                .listStyle(.plain)
                .onChange(of: lines.count) {
                    // Show the newest line.
                    if let last = lines.last {
                        withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            }
        }
    }
}

extension LinesList {
    /// The long-press menu: pick who said this line.
    @ViewBuilder
    func nameMenu(for line: LiveLine) -> some View {
        Section("Who said this?") {
            ForEach(names, id: \.self) { name in
                Button {
                    onName(name, line)
                } label: {
                    if line.speaker == name {
                        Label(name, systemImage: "checkmark")
                    } else {
                        Text(name)
                    }
                }
            }
            Button("New name…", systemImage: "person.badge.plus") { onNewName(line) }
            if line.speaker != nil {
                Button("Remove name", systemImage: "person.slash", role: .destructive) {
                    onName(nil, line)
                }
            }
        }
    }
}

/// One line: time, speaker (if tagged), text, and a star button. Also used in History.
struct LineRow: View {
    let line: LiveLine
    let onStar: () -> Void

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(clock(line.start))
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                if let speaker = line.speaker {
                    Text(speaker)
                        .font(.caption)
                        .bold()
                        .foregroundStyle(.tint)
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
