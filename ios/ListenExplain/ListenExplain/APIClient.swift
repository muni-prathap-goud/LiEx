import Foundation

/// The answer from GET /health. Each part is "ok" or a message that says what is wrong.
struct Health: Decodable {
    let status: String
    /// The speech-to-text check. The server calls it "stt" (it was "whisper" before Parakeet).
    let stt: String
    /// Which speech model the Mac uses, like "parakeet (mlx-community/...)".
    let sttEngine: String?
    /// The language model check (Claude or Ollama). An older server calls it "ollama".
    let llm: String
    /// Which language model the Mac uses, like "Claude (claude-haiku-5-5, ...)".
    let llmEngine: String?
    let database: String

    var isOK: Bool { status == "ok" }

    enum CodingKeys: String, CodingKey {
        case status, stt, whisper, llm, ollama, database
        case sttEngine = "stt_engine"
        case llmEngine = "llm_engine"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        status = try c.decode(String.self, forKey: .status)
        // An older server sends "whisper". Accept both.
        stt = try c.decodeIfPresent(String.self, forKey: .stt)
            ?? c.decode(String.self, forKey: .whisper)
        sttEngine = try c.decodeIfPresent(String.self, forKey: .sttEngine)
        // An older server sends only "ollama". Accept both.
        llm = try c.decodeIfPresent(String.self, forKey: .llm)
            ?? c.decode(String.self, forKey: .ollama)
        llmEngine = try c.decodeIfPresent(String.self, forKey: .llmEngine)
        database = try c.decode(String.self, forKey: .database)
    }
}

enum APIError: LocalizedError {
    case badAddress
    case cannotConnect
    case server(String)

    var errorDescription: String? {
        switch self {
        case .badAddress:
            return "The server address is not right. It should start with https://"
        case .cannotConnect:
            return "Cannot reach the Mac. Is Tailscale on? Is the server running?"
        case .server(let message):
            return message
        }
    }
}

/// Talks to the server on the Mac Mini.
struct APIClient {
    let baseURL: URL

    init(serverURL: String) throws {
        let text = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: text),
              url.scheme == "https" || url.scheme == "http",
              url.host() != nil
        else {
            throw APIError.badAddress
        }
        baseURL = url
    }

    /// Check that speech to text, the language model and the database are ready.
    func health() async throws -> Health {
        // The server sends the same shape when something is wrong (status 503),
        // so we read the body in both cases.
        let data = try await get("health", okStatus: [200, 503])
        return try JSONDecoder().decode(Health.self, from: data)
    }

    /// Start a new session. Returns its id.
    func startSession(title: String) async throws -> Int {
        struct Answer: Decodable { let id: Int }
        let data = try await post("sessions", json: ["title": title])
        return try JSONDecoder().decode(Answer.self, from: data).id
    }

    /// End the session. The Mac makes the summary and the words in the background.
    /// Safe to call again: after a failure, it tries again.
    func stopSession(id: Int) async throws {
        _ = try await post("sessions/\(id)/stop", json: [:])
    }

    /// All saved lines of a session (used after a reconnect, to fill any gap).
    func lines(sessionId: Int) async throws -> [LiveLine] {
        struct Answer: Decodable { let lines: [LiveLine] }
        let data = try await get("sessions/\(sessionId)")
        return try JSONDecoder().decode(Answer.self, from: data).lines
    }

    /// Sessions, newest first.
    func sessions() async throws -> [SessionItem] {
        try JSONDecoder.server.decode([SessionItem].self, from: try await get("sessions"))
    }

    /// One session with its lines, summary and words.
    func session(id: Int) async throws -> SessionDetail {
        try JSONDecoder.server.decode(SessionDetail.self, from: try await get("sessions/\(id)"))
    }

    /// The whole session as plain text (summary, words, all lines), to share.
    func exportText(sessionId: Int) async throws -> Data {
        try await get("sessions/\(sessionId)/export")
    }

    /// Saved words from all sessions, newest first.
    func words() async throws -> [WordItem] {
        try JSONDecoder.server.decode([WordItem].self, from: try await get("words"))
    }

    /// A few words to learn today. The server keeps the same words all day.
    func todayWords() async throws -> [WordItem] {
        try JSONDecoder.server.decode([WordItem].self, from: try await get("words/today"))
    }

    func setStar(lineId: Int, starred: Bool) async throws {
        _ = try await post("lines/\(lineId)/star", json: ["starred": starred])
    }

    /// An empty name removes the tag.
    func setSpeaker(lineId: Int, speaker: String?) async throws {
        _ = try await post("lines/\(lineId)/speaker", json: ["speaker": speaker ?? ""])
    }

    /// Give one speaker a new name on all lines of a session: "Speaker 1" → "John".
    func renameSpeaker(sessionId: Int, from old: String, to new: String) async throws {
        _ = try await post("sessions/\(sessionId)/speakers/rename", json: ["old": old, "new": new])
    }

    /// Explain a saved line (lineId), or else plain text. The answer comes in pieces;
    /// onText gets each piece at once. more = true (lines only) uses the 15 lines before
    /// it and replaces the saved answer. Returns true if the answer came from the cache.
    @discardableResult
    func explainStream(
        lineId: Int?, text: String, more: Bool, onText: (String) -> Void
    ) async throws -> Bool {
        let path = more ? "explain_more/stream" : "explain/stream"
        let body: [String: Any] = lineId.map { ["line_id": $0] } ?? ["text": text]
        return try await streamAnswer(path: path, body: body, onText: onText)
    }

    /// Explain everything one person said in a row (POST /explain/turn/stream).
    /// Sends the Mac line ids if there are any, else the phone's own text.
    func explainTurnStream(
        lineIds: [Int], text: String, speaker: String?, onText: (String) -> Void
    ) async throws {
        var body: [String: Any] = lineIds.isEmpty ? ["text": text] : ["line_ids": lineIds]
        if let speaker { body["speaker"] = speaker }
        _ = try await streamAnswer(path: "explain/turn/stream", body: body, onText: onText)
    }

    /// POST a JSON body and read an answer that comes in pieces (NDJSON).
    /// Returns true if the Mac sent a saved answer.
    private func streamAnswer(
        path: String, body: [String: Any], onText: (String) -> Void
    ) async throws -> Bool {
        var request = URLRequest(url: baseURL.appending(path: path))
        request.httpMethod = "POST"
        request.timeoutInterval = 120  // a cold model can take a few seconds to start
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let bytes: URLSession.AsyncBytes
        let response: URLResponse
        do {
            (bytes, response) = try await URLSession.shared.bytes(for: request)
        } catch is URLError {
            throw APIError.cannotConnect
        }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if status != 200 {
            var body = Data()
            for try await byte in bytes { body.append(byte) }
            throw APIError.server(Self.message(from: body, status: status))
        }

        // One JSON object per line: text pieces, then "done" (or "error").
        struct Piece: Decodable {
            let type: String
            let text: String?
            let cached: Bool?
            let message: String?
        }
        for try await line in bytes.lines {
            guard let data = line.data(using: .utf8),
                  let piece = try? JSONDecoder().decode(Piece.self, from: data)
            else { continue }
            switch piece.type {
            case "text":
                onText(piece.text ?? "")
            case "done":
                return piece.cached ?? false
            case "error":
                throw APIError.server(piece.message ?? "Explain failed.")
            default:
                continue
            }
        }
        throw APIError.server("The answer stopped before the end. Try again.")
    }

    /// The WebSocket address for live audio: https → wss.
    /// speakers: how many people talk (nil = not sure, or keep what the Mac has).
    func listenURL(sessionId: Int, speakers: Int? = nil) -> URL {
        let url = baseURL.appending(path: "listen/\(sessionId)")
        var parts = URLComponents(url: url, resolvingAgainstBaseURL: false)!
        parts.scheme = baseURL.scheme == "https" ? "wss" : "ws"
        if let speakers {
            parts.queryItems = [URLQueryItem(name: "speakers", value: String(speakers))]
        }
        return parts.url!
    }

    // MARK: - Small helpers

    private func get(_ path: String, okStatus: Set<Int> = [200]) async throws -> Data {
        var request = URLRequest(url: baseURL.appending(path: path))
        request.timeoutInterval = 10
        return try await send(request, okStatus: okStatus)
    }

    private func post(_ path: String, json: [String: Any]) async throws -> Data {
        var request = URLRequest(url: baseURL.appending(path: path))
        request.httpMethod = "POST"
        request.timeoutInterval = 10
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: json)
        return try await send(request, okStatus: [200])
    }

    private func send(_ request: URLRequest, okStatus: Set<Int>) async throws -> Data {
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await URLSession.shared.data(for: request)
        } catch is URLError {
            throw APIError.cannotConnect
        }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard okStatus.contains(status) else {
            throw APIError.server(Self.message(from: data, status: status))
        }
        return data
    }

    /// FastAPI sends errors as {"detail": "..."}. Show that text if we can.
    private static func message(from data: Data, status: Int) -> String {
        struct Detail: Decodable { let detail: String }
        if let detail = try? JSONDecoder().decode(Detail.self, from: data) {
            return detail.detail
        }
        return "The server gave an error (status \(status))."
    }
}
