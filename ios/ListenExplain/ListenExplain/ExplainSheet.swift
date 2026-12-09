import SwiftUI

/// What to explain: a saved line (the Mac adds the lines before it as context),
/// or plain text (words from the phone's live text).
struct ExplainItem: Identifiable {
    let id = UUID()
    let text: String
    var lineId: Int?

    init(_ part: BubblePart) {
        text = part.text
        lineId = part.lineId
    }

    init(line: LiveLine) {
        text = line.text
        lineId = line.id
    }
}

/// Opens from the bottom when you tap a line. Shows the explanation while it is written.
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

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text(item.text)
                        .font(.title3)
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.quaternary, in: RoundedRectangle(cornerRadius: 10))

                    if working && answer.isEmpty {
                        HStack(spacing: 8) {
                            ProgressView()
                            Text("Thinking…").foregroundStyle(.secondary)
                        }
                    }

                    if !answer.isEmpty {
                        // The language model writes Markdown. **Meaning:** shows as bold.
                        Text(markdown(answer))
                            .textSelection(.enabled)
                    }

                    if let errorText {
                        Label(errorText, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                        Button("Try again") {
                            Task { await explain(more: lastAskedForMore) }
                        }
                        .buttonStyle(.bordered)
                    }

                    if !working && !answer.isEmpty && item.lineId != nil {
                        if usedMoreContext {
                            Text("Explained with the 15 lines before it.")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        } else {
                            Button {
                                Task { await explain(more: true) }
                            } label: {
                                Label("Explain with more context", systemImage: "text.magnifyingglass")
                            }
                            .buttonStyle(.bordered)
                        }
                    }
                }
                .padding()
            }
            .navigationTitle("Explain")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .presentationDetents([.medium, .large])
        .task { await explain(more: false) }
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
