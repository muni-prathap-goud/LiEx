import SwiftUI

/// The Meetings tab: all meetings, newest first, grouped by week.
struct MeetingsView: View {
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL

    @State private var sessions: [SessionItem] = []
    @State private var loading = false
    @State private var errorText: String?

    var body: some View {
        NavigationStack {
            List {
                ForEach(groups) { group in
                    Section(group.name) {
                        ForEach(group.sessions) { session in
                            NavigationLink(value: session.id) {
                                MeetingCard(session: session)
                            }
                        }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .overlay {
                if sessions.isEmpty && !loading && errorText == nil {
                    ContentUnavailableView(
                        "No meetings yet",
                        systemImage: "person.2.wave.2",
                        description: Text("Meetings show here after you tap Listen.")
                    )
                }
            }
            .safeAreaInset(edge: .top) {
                if let errorText {
                    ErrorBanner(text: errorText) { self.errorText = nil }
                }
            }
            .refreshable { await load() }
            .onAppear { Task { await load() } }
            .navigationDestination(for: Int.self) { id in
                MeetingView(sessionId: id)
            }
            .navigationTitle("Meetings")
        }
    }

    /// "This Week", "Last Week", then one group per month. Newest first.
    private var groups: [MeetingGroup] {
        var result: [MeetingGroup] = []
        for session in sessions {
            let name = weekGroup(session.startedAt)
            if result.last?.name == name {
                result[result.count - 1].sessions.append(session)
            } else {
                result.append(MeetingGroup(name: name, sessions: [session]))
            }
        }
        return result
    }

    private func load() async {
        loading = true
        do {
            sessions = try await APIClient(serverURL: serverURL).sessions()
            errorText = nil
        } catch {
            errorText = error.localizedDescription
        }
        loading = false
    }
}

struct MeetingGroup: Identifiable {
    let name: String
    var sessions: [SessionItem]

    var id: String { name }
}

/// The group name for a day: "This Week", "Last Week", or the month ("November 2026").
func weekGroup(_ date: Date, now: Date = .now) -> String {
    let calendar = Calendar.current
    if calendar.isDate(date, equalTo: now, toGranularity: .weekOfYear) {
        return "This Week"
    }
    if let lastWeek = calendar.date(byAdding: .weekOfYear, value: -1, to: now),
       calendar.isDate(date, equalTo: lastWeek, toGranularity: .weekOfYear) {
        return "Last Week"
    }
    return date.formatted(.dateTime.month(.wide).year())
}

/// One meeting: the title and day, one line from the summary, how long and how many to-dos.
private struct MeetingCard: View {
    let session: SessionItem

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline) {
                Text(session.displayTitle)
                    .font(.headline)
                    .lineLimit(1)
                Spacer()
                Text(day)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            Text(gistText)
                .font(.subheadline)
                .foregroundStyle(session.gist == nil ? HierarchicalShapeStyle.tertiary : .secondary)
                .lineLimit(2)
            Text(footer)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 4)
    }

    /// "Mon" in the last two weeks, else "Nov 3".
    private var day: String {
        let twoWeeksAgo = Date.now.addingTimeInterval(-13 * 24 * 3600)
        return session.startedAt > twoWeeksAgo
            ? session.startedAt.formatted(.dateTime.weekday(.abbreviated))
            : session.startedAt.formatted(.dateTime.month(.abbreviated).day())
    }

    private var gistText: String {
        if let gist = session.gist { return gist }
        if session.endedAt == nil { return "Not finished." }
        if session.lineCount == 0 { return "No one spoke." }
        return "No summary yet."
    }

    /// "34 min · 4 people · 2 to-dos"
    private var footer: String {
        var parts: [String] = []
        if let minutes = session.minutes { parts.append("\(minutes) min") }
        if let people = session.speakerCount, people > 0 {
            parts.append(people == 1 ? "1 person" : "\(people) people")
        }
        switch session.todoCount {
        case nil: break
        case 0: parts.append("no to-dos")
        case 1: parts.append("1 to-do")
        case let count?: parts.append("\(count) to-dos")
        }
        if session.starredCount > 0 { parts.append("\(session.starredCount) starred") }
        return parts.isEmpty ? "\(session.lineCount) lines" : parts.joined(separator: " · ")
    }
}

#Preview {
    MeetingsView()
}
