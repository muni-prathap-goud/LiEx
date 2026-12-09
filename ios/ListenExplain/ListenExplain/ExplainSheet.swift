import SwiftUI

/// What to explain: a saved line (the Mac adds the lines before it as context),
/// or plain text (words from the phone's live text).
struct ExplainItem: Identifiable {
    let id = UUID()
    let text: String
    var lineId: Int?
    var speaker: String?

    init(_ part: BubblePart, speaker: String?) {
        text = part.text
        lineId = part.lineId
        self.speaker = speaker
    }

    init(line: LiveLine) {
        text = line.text
        lineId = line.id
        speaker = line.speaker
    }
}

/// Opens from the bottom when you tap a sentence. Looks like the Dictionary app:
/// the sentence on top, its meaning, then each tricky phrase as a headword.
struct ExplainSheet: View {
    let item: ExplainItem

    init(item: ExplainItem) {
        self.item = item
    }

    init(line: LiveLine) {
        item = ExplainItem(line: line)
    }

    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    @Environment(\.dismiss) private var dismiss

    @State private var answer = ""
    @State private var working = false
    @State private var errorText: String?
    @State private var usedMoreContext = false
    @State private var lastAskedForMore = false

    private static let labels = ["Meaning", "Tricky words", "Example"]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    Text("\(item.speaker ?? "Someone") said")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)

                    Text("“\(item.text)”")
                        .font(.system(.title2, design: .serif))
                        .padding(.top, 6)
                        .textSelection(.enabled)

                    answerView
                        .padding(.top, 18)

                    if let errorText {
                        Label(errorText, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                            .padding(.top, 16)
                        Button("Try Again") {
                            Task { await explain(more: lastAskedForMore) }
                        }
                        .buttonStyle(.bordered)
                        .buttonBorderShape(.capsule)
                        .padding(.top, 8)
                    }

                    if usedMoreContext && !working {
                        Text("Explained with the 15 lines before it.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .padding(.top, 20)
                    }
                }
                .padding(.horizontal, 24)
                .padding(.bottom, 24)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .safeAreaInset(edge: .bottom) {
                if !working && !answer.isEmpty && item.lineId != nil && !usedMoreContext {
                    Button {
                        Task { await explain(more: true) }
                    } label: {
                        Text("More Context")
                            .font(.headline)
                            .frame(maxWidth: .infinity, minHeight: 34)
                    }
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .controlSize(.large)
                    .tint(Color.primary)
                    .padding(.horizontal, 24)
                    .padding(.bottom, 8)
                }
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        dismiss()
                    } label: {
                        Image(systemName: "xmark")
                    }
                    .accessibilityLabel("Close")
                }
            }
        }
        .presentationDetents([.medium, .large])
        .presentationCornerRadius(38)
        .task { await explain(more: false) }
    }

    @ViewBuilder
    private var answerView: some View {
        let parts = AnswerParts(answer, labels: Self.labels)
        if working && answer.isEmpty {
            ThinkingRow()
        } else if !parts.hasLabels {
            // The model did not use the labels. Show its answer as it is.
            Text(markdown(answer.trimmingCharacters(in: .whitespacesAndNewlines)))
                .textSelection(.enabled)
        } else {
            VStack(alignment: .leading, spacing: 0) {
                if let meaning = parts.text("Meaning") {
                    Text(markdown(meaning))
                        .textSelection(.enabled)
                }

                let tricky = parts.text("Tricky words").map(phrases(from:)) ?? []
                if !tricky.isEmpty {
                    Divider().padding(.vertical, 18)
                    VStack(alignment: .leading, spacing: 16) {
                        ForEach(tricky) { PhraseView(phrase: $0) }
                    }
                }

                if let example = parts.text("Example") {
                    PartHeading("Example")
                        .padding(.top, 20)
                    Text(markdown(example))
                        .font(.system(.body, design: .serif).italic())
                        .foregroundStyle(.secondary)
                        .padding(.top, 4)
                }
            }
        }
    }

    private func explain(more: Bool) async {
        working = true
        errorText = nil
        lastAskedForMore = more
        let oldAnswer = answer
        answer = ""
        do {
            let api = try APIClient(serverURL: serverURL)
            try await api.explainStream(lineId: item.lineId, text: item.text, more: more) { piece in
                answer += piece
            }
            if more { usedMoreContext = true }
        } catch is CancellationError {
            // The sheet was closed. Nothing to show.
        } catch {
            // The server keeps the old answer when a new one fails. Show the old one too.
            answer = oldAnswer
            errorText = error.localizedDescription
        }
        working = false
    }
}

// MARK: - Explain everything one person said

/// What to explain: everything one person said in a row (one turn).
struct TurnItem: Identifiable {
    let id = UUID()
    let speaker: String?
    let text: String
    /// The Mac lines of this turn. Empty: send the text (the phone's live words).
    let lineIds: [Int]
    let start: Double
    let end: Double
    let sentenceCount: Int

    init(_ bubble: Bubble) {
        speaker = bubble.speaker
        text = bubble.text
        start = bubble.start
        end = bubble.end
        sentenceCount = bubble.parts.count
        // Saved lines give the Mac the real text and the lines before it.
        // While listening, the phone's words can be ahead of the lines: then send the text.
        let allSaved = !bubble.parts.isEmpty && bubble.parts.allSatisfy { $0.lineId != nil }
        lineIds = allSaved ? bubble.parts.compactMap(\.lineId) : []
    }

    var name: String { speaker ?? "Someone" }
}

/// Opens when you pick "Explain Everything … Said" on a speaker's name.
/// In Short, Main Point, then the tricky phrases.
struct ExplainTurnSheet: View {
    let item: TurnItem

    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    @Environment(\.dismiss) private var dismiss

    @State private var answer = ""
    @State private var working = false
    @State private var errorText: String?
    @State private var showLines = false

    private static let labels = ["In short", "Main point", "Tricky phrases"]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    Text(header)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)

                    Text("Everything \(item.name) said")
                        .font(.system(.title, design: .serif).bold())
                        .padding(.top, 6)

                    answerView
                        .padding(.top, 18)

                    if let errorText {
                        Label(errorText, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                            .padding(.top, 16)
                        Button("Try Again") { Task { await explain() } }
                            .buttonStyle(.bordered)
                            .buttonBorderShape(.capsule)
                            .padding(.top, 8)
                    }

                    if showLines {
                        PartHeading("What \(item.name) Said")
                            .padding(.top, 24)
                        Text(item.text)
                            .font(.system(.body, design: .serif))
                            .textSelection(.enabled)
                            .padding(.top, 4)
                    }
                }
                .padding(.horizontal, 24)
                .padding(.bottom, 24)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .safeAreaInset(edge: .bottom) {
                if !working {
                    Button {
                        withAnimation { showLines.toggle() }
                    } label: {
                        Text(showLines ? "Hide the Lines" : "Show All Lines")
                            .font(.headline)
                            .frame(maxWidth: .infinity, minHeight: 34)
                    }
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .controlSize(.large)
                    .tint(Color.primary)
                    .padding(.horizontal, 24)
                    .padding(.bottom, 8)
                }
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        dismiss()
                    } label: {
                        Image(systemName: "xmark")
                    }
                    .accessibilityLabel("Close")
                }
            }
        }
        .presentationDetents([.large])
        .presentationCornerRadius(38)
        .task { await explain() }
    }

    /// "Anna · 11:41 – 11:44 · 7 sentences"
    private var header: String {
        let count = item.sentenceCount == 1 ? "1 sentence" : "\(item.sentenceCount) sentences"
        return "\(item.name) · \(clock(item.start)) – \(clock(item.end)) · \(count)"
    }

    @ViewBuilder
    private var answerView: some View {
        let parts = AnswerParts(answer, labels: Self.labels)
        if working && answer.isEmpty {
            ThinkingRow()
        } else if !parts.hasLabels {
            Text(markdown(answer.trimmingCharacters(in: .whitespacesAndNewlines)))
                .textSelection(.enabled)
        } else {
            VStack(alignment: .leading, spacing: 0) {
                if let short = parts.text("In short") {
                    PartHeading("In Short")
                    Text(markdown(short))
                        .textSelection(.enabled)
                        .padding(.top, 4)
                }

                if let point = parts.text("Main point") {
                    PartHeading("Main Point")
                        .padding(.top, 18)
                    Text(markdown(point))
                        .fontWeight(.semibold)
                        .textSelection(.enabled)
                        .padding(.top, 4)
                }

                let tricky = parts.text("Tricky phrases").map(phrases(from:)) ?? []
                if !tricky.isEmpty {
                    Divider().padding(.vertical, 18)
                    PartHeading("Tricky Phrases")
                    VStack(alignment: .leading, spacing: 14) {
                        ForEach(tricky) { PhraseView(phrase: $0) }
                    }
                    .padding(.top, 8)
                }
            }
        }
    }

    private func explain() async {
        working = true
        errorText = nil
        answer = ""
        do {
            let api = try APIClient(serverURL: serverURL)
            try await api.explainTurnStream(
                lineIds: item.lineIds, text: item.text, speaker: item.speaker
            ) { piece in
                answer += piece
            }
        } catch is CancellationError {
            // The sheet was closed. Nothing to show.
        } catch {
            errorText = error.localizedDescription
        }
        working = false
    }
}
