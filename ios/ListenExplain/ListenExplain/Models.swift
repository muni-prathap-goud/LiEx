import Foundation

/// One row in History (GET /sessions).
struct SessionItem: Identifiable, Decodable {
    let id: Int
    let title: String?
    let startedAt: Date
    let endedAt: Date?
    let lineCount: Int
    let starredCount: Int

    enum CodingKeys: String, CodingKey {
        case id, title
        case startedAt = "started_at"
        case endedAt = "ended_at"
        case lineCount = "line_count"
        case starredCount = "starred_count"
    }

    var displayTitle: String { title ?? "Session \(id)" }
}

/// One session with everything in it (GET /sessions/{id}).
struct SessionDetail: Decodable {
    let id: Int
    let title: String?
    let startedAt: Date
    let summary: String?
    /// "none", "working", "done" or "failed".
    let summaryStatus: String
    let summaryError: String?
    let lines: [LiveLine]
    let words: [Word]

    enum CodingKeys: String, CodingKey {
        case id, title, summary, lines, words
        case startedAt = "started_at"
        case summaryStatus = "summary_status"
        case summaryError = "summary_error"
    }

    var displayTitle: String { title ?? "Session \(id)" }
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
    let sessionTitle: String?

    enum CodingKeys: String, CodingKey {
        case id, phrase, meaning, example
        case createdAt = "created_at"
        case sessionTitle = "session_title"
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
