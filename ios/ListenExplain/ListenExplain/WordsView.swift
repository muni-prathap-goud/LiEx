import SwiftUI

/// The Words tab: a few words to learn today, then all saved words, newest first.
struct WordsView: View {
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL

    @State private var today: [WordItem] = []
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
                if !today.isEmpty {
                    Section {
                        ForEach(today) { word in
                            WordRow(
                                phrase: word.phrase,
                                meaning: word.meaning,
                                example: word.example,
                                note: nil
                            )
                        }
                    } header: {
                        Text("Words for today")
                    } footer: {
                        Text("New words come tomorrow.")
                    }
                }
                if !words.isEmpty {
                    Section("All words") {
                        ForEach(words) { word in
                            WordRow(
                                phrase: word.phrase,
                                meaning: word.meaning,
                                example: word.example,
                                note: note(for: word)
                            )
                        }
                    }
                }
            }
            .overlay {
                if words.isEmpty && !loading && errorText == nil {
                    ContentUnavailableView(
                        "No words yet",
                        systemImage: "text.book.closed",
                        description: Text("New words and phrases are saved when you tap Stop.")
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
            let api = try APIClient(serverURL: serverURL)
            today = try await api.todayWords()
            words = try await api.words()
            errorText = nil
        } catch {
            errorText = error.localizedDescription
        }
        loading = false
    }
}
