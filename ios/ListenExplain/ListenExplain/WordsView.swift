import SwiftUI

/// The Words tab: saved words and phrases from all sessions, newest first.
struct WordsView: View {
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL

    @State private var words: [WordItem] = []
    @State private var loading = false
    @State private var errorText: String?

    var body: some View {
        NavigationStack {
            List {
                if let errorText {
                    Label(errorText, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.red)
                }
                ForEach(words) { word in
                    WordRow(
                        phrase: word.phrase,
                        meaning: word.meaning,
                        example: word.example,
                        note: note(for: word)
                    )
                }
            }
            .overlay {
                if words.isEmpty && !loading && errorText == nil {
                    ContentUnavailableView(
                        "No words yet",
                        systemImage: "text.book.closed",
                        description: Text("New words and phrases are saved when you tap Stop. This comes in Phase 4.")
                    )
                }
            }
            .refreshable { await load() }
            .onAppear { Task { await load() } }
            .navigationTitle("Words")
        }
    }

    private func note(for word: WordItem) -> String {
        let day = word.createdAt.formatted(date: .abbreviated, time: .omitted)
        if let title = word.sessionTitle { return "\(day) · \(title)" }
        return day
    }

    private func load() async {
        loading = true
        do {
            words = try await APIClient(serverURL: serverURL).words()
            errorText = nil
        } catch {
            errorText = error.localizedDescription
        }
        loading = false
    }
}
