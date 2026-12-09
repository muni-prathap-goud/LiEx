import Foundation

/// One meeting in the Meetings list (GET /sessions).
struct SessionItem: Identifiable, Decodable {
    let id: Int
    let title: String?
    let startedAt: Date
    let endedAt: Date?
    let lineCount: Int
    let starredCount: Int
    /// The next three are missing from an older Mac server, so they can be nil.
    let speakerCount: Int?
    /// The first point of the summary. nil: no summary yet.
    let gist: String?
    /// How many to-dos the summary has. nil: no summary yet.
    let todoCount: Int?

    enum CodingKeys: String, CodingKey {
        case id, title, gist
        case startedAt = "started_at"
        case endedAt = "ended_at"
        case lineCount = "line_count"
        case starredCount = "starred_count"
        case speakerCount = "speaker_count"
        case todoCount = "todo_count"
    }

    var displayTitle: String { meetingTitle(title, startedAt: startedAt) }
    var minutes: Int? { meetingMinutes(from: startedAt, to: endedAt) }
}

/// The title to show. Until the Mac writes real titles, the app's own default title
/// ("iPhone Dec 9, 2026 at 11:56 AM") becomes "Meeting at 11:56 AM".
func meetingTitle(_ title: String?, startedAt: Date) -> String {
    if let title, !title.isEmpty, !title.hasPrefix("iPhone ") { return title }
    return "Meeting at " + startedAt.formatted(date: .omitted, time: .shortened)
}

/// How long a meeting took, in whole minutes (at least 1). nil: not ended.
func meetingMinutes(from start: Date, to end: Date?) -> Int? {
    guard let end else { return nil }
    return max(1, Int((end.timeIntervalSince(start) / 60).rounded()))
}

/// One session with everything in it (GET /sessions/{id}).
struct SessionDetail: Decodable {
    let id: Int
    let title: String?
    let startedAt: Date
    let endedAt: Date?
    let summary: String?
    /// "none", "working", "done" or "failed".
    let summaryStatus: String
    let summaryError: String?
    let lines: [LiveLine]
    let words: [Word]

    enum CodingKeys: String, CodingKey {
        case id, title, summary, lines, words
        case startedAt = "started_at"
        case endedAt = "ended_at"
        case summaryStatus = "summary_status"
        case summaryError = "summary_error"
    }

    var displayTitle: String { meetingTitle(title, startedAt: startedAt) }
}

/// A saved word or phrase.
struct Word: Decodable, Hashable {
    let phrase: String
    let meaning: String
    let example: String?
}

/// A word in the Words tab (GET /words): also says when and in which session.
struct WordItem: Identifiable, Decodable {
    let id: Int
    let phrase: String
    let meaning: String
    let example: String?
    let createdAt: Date
    let sessionId: Int?
    let sessionTitle: String?

    enum CodingKeys: String, CodingKey {
        case id, phrase, meaning, example
        case createdAt = "created_at"
        case sessionId = "session_id"
        case sessionTitle = "session_title"
    }

    /// "Weekly team sync", or "a meeting on Dec 9" if the meeting has the app's default title.
    var heardIn: String {
        if let title = sessionTitle, !title.isEmpty, !title.hasPrefix("iPhone ") { return title }
        return "a meeting on " + createdAt.formatted(.dateTime.month(.abbreviated).day())
    }
}

extension JSONDecoder {
    /// Reads the server's times, like "2026-11-04T21:51:03.123456-08:00".
    static let server: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let text = try decoder.singleValueContainer().decode(String.self)
            if let date = parseServerDate(text) { return date }
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath, debugDescription: "Bad date: \(text)")
            )
        }
        return decoder
    }()
}

/// Postgres sends up to 6 digits after the dot. Apple's parser wants 3 or none, so we cut.
nonisolated func parseServerDate(_ text: String) -> Date? {
    var value = text
    if let dot = value.firstIndex(of: ".") {
        let digitsEnd = value[dot...].dropFirst().firstIndex { !$0.isNumber } ?? value.endIndex
        let digits = value[value.index(after: dot)..<digitsEnd].prefix(3)
        value = String(value[..<dot]) + "." + digits.padding(toLength: 3, withPad: "0", startingAt: 0)
            + String(value[digitsEnd...])
    }
    let withMillis = ISO8601DateFormatter()
    withMillis.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    if let date = withMillis.date(from: value) { return date }
    return ISO8601DateFormatter().date(from: value)
}
