import SwiftUI

/// The Words tab: today's cards (one at a time), then all saved words.
struct WordsView: View {
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    /// "I Know It" is kept on the phone for one day: the day, and the word ids.
    @AppStorage(SettingsKey.wordsDay) private var knownDay = ""
    @AppStorage(SettingsKey.wordsKnown) private var knownText = ""

    @State private var today: [WordItem] = []
    /// Today's words still to learn, in order. "Again" moves the first one to the end.
    @State private var queue: [WordItem] = []
    @State private var words: [WordItem] = []
    @State private var search = ""
    @State private var opened: WordItem?
    @State private var openMeeting: Int?
    @State private var loading = false
    @State private var errorText: String?

    var body: some View {
        NavigationStack {
            List {
                if search.isEmpty && !today.isEmpty {
                    todaySection
                }
                if !shownWords.isEmpty {
                    Section(search.isEmpty ? "All Words" : "Found") {
                        ForEach(shownWords) { word in
                            Button { opened = word } label: { WordListRow(word: word) }
                                .foregroundStyle(.primary)
                        }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .searchable(text: $search, prompt: "Search words")
            .overlay {
                if words.isEmpty && !loading && errorText == nil {
                    ContentUnavailableView(
                        "No words yet",
                        systemImage: "text.book.closed",
                        description: Text("New words and phrases are saved when you tap Stop.")
                    )
                } else if !search.isEmpty && shownWords.isEmpty {
                    ContentUnavailableView.search(text: search)
                }
            }
            .safeAreaInset(edge: .top) {
                if let errorText {
                    ErrorBanner(text: errorText) { self.errorText = nil }
                }
            }
            .refreshable { await load() }
            .onAppear { Task { await load() } }
            .navigationTitle("Words")
            .navigationDestination(item: $openMeeting) { id in
                MeetingView(sessionId: id)
            }
            .sheet(item: $opened) { word in
                WordSheet(word: word)
            }
        }
    }

    // MARK: - Today

    private var todaySection: some View {
        Section {
            if let word = queue.first {
                VStack(alignment: .leading, spacing: 16) {
                    WordCardContent(word: word) { openMeeting = $0 }
                    HStack(spacing: 12) {
                        Button {
                            withAnimation { again() }
                        } label: {
                            Label("Again", systemImage: "arrow.counterclockwise")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .disabled(queue.count < 2)
                        Button {
                            withAnimation { know(word) }
                        } label: {
                            Label("I Know It", systemImage: "checkmark")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                    }
                    .controlSize(.large)
                }
                .padding(.vertical, 8)
                .id(word.id)
                .transition(.push(from: .trailing))
            } else {
                VStack(spacing: 6) {
                    Image(systemName: "checkmark.seal.fill")
                        .font(.largeTitle)
                        .foregroundStyle(.indigo)
                    Text("All done for today").font(.headline)
                    Text("New words come tomorrow.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 16)
            }
        } header: {
            Text(todayTitle)
        }
    }

    /// "Today · 3 of 5": the card you are on. "Today · 5 of 5 done" at the end.
    private var todayTitle: String {
        let done = today.count - queue.count
        if queue.isEmpty { return "Today · \(today.count) of \(today.count) done" }
        return "Today · \(done + 1) of \(today.count)"
    }

    private func again() {
        guard queue.count > 1 else { return }
        queue.append(queue.removeFirst())
    }

    private func know(_ word: WordItem) {
        var known = knownIds
        known.insert(word.id)
        knownDay = dayKey
        knownText = known.map(String.init).joined(separator: ",")
        queue.removeAll { $0.id == word.id }
    }

    /// Today's date on the phone, like "2026-12-09".
    private var dayKey: String {
        Date.now.formatted(Date.ISO8601FormatStyle(timeZone: .current).year().month().day())
    }

    /// The words marked "I Know It" today. From another day: none.
    private var knownIds: Set<Int> {
        guard knownDay == dayKey else { return [] }
        return Set(knownText.split(separator: ",").compactMap { Int($0) })
    }

    // MARK: - All words

    private var shownWords: [WordItem] {
        let text = search.trimmingCharacters(in: .whitespaces)
        guard !text.isEmpty else { return words }
        return words.filter {
            $0.phrase.localizedCaseInsensitiveContains(text)
                || $0.meaning.localizedCaseInsensitiveContains(text)
        }
    }

    private func load() async {
        loading = true
        do {
            let api = try APIClient(serverURL: serverURL)
            let picked = try await api.todayWords()
            words = try await api.words()
            // Keep the "Again" order if the same words come back.
            if picked.map(\.id) != today.map(\.id) {
                today = picked
                let known = knownIds
                queue = picked.filter { !known.contains($0.id) }
            }
            errorText = nil
        } catch {
            errorText = error.localizedDescription
        }
        loading = false
    }
}

/// The big card: the phrase, its meaning, an example, and the meeting it came from.
struct WordCardContent: View {
    let word: WordItem
    /// Opens the meeting. nil: no link (the meeting was deleted).
    var onOpenMeeting: ((Int) -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(word.phrase)
                .font(.system(.title, design: .serif).bold())
            Text(word.meaning)
                .font(.title3)
                .foregroundStyle(Color.primary.opacity(0.85))
            if let example = word.example, !example.isEmpty {
                Text(quoted(example))
                    .font(.system(.body, design: .serif).italic())
                    .foregroundStyle(.secondary)
            }
            if let id = word.sessionId, let onOpenMeeting {
                Button {
                    onOpenMeeting(id)
                } label: {
                    Label("Heard in \(word.heardIn)", systemImage: "person.2.wave.2")
                        .font(.footnote)
                        .lineLimit(1)
                }
                .buttonStyle(.borderless)
                .padding(.top, 4)
            } else {
                Label("Heard in \(word.heardIn)", systemImage: "person.2.wave.2")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .padding(.top, 4)
            }
        }
    }

    /// Put the example in quotes, unless it already has them.
    private func quoted(_ text: String) -> String {
        let quotes: Set<Character> = ["\"", "“", "”"]
        if let first = text.first, quotes.contains(first) { return text }
        return "“\(text)”"
    }
}

/// One row in All Words: the phrase, and the meaning on one line.
private struct WordListRow: View {
    let word: WordItem

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(word.phrase)
                .font(.system(.headline, design: .serif))
            Text(word.meaning)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .padding(.vertical, 2)
    }
}

/// The full card for a word from All Words.
private struct WordSheet: View {
    let word: WordItem

    @Environment(\.dismiss) private var dismiss
    @State private var openMeeting: Int?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    WordCardContent(word: word) { openMeeting = $0 }
                        .padding(.vertical, 8)
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle("Word")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .navigationDestination(item: $openMeeting) { id in
                MeetingView(sessionId: id)
            }
        }
        .presentationDetents([.medium, .large])
    }
}

#Preview {
    WordsView()
}
