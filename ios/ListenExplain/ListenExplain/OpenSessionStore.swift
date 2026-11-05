import Foundation

/// A session that is still listening. Saved on the phone after every line.
/// If the app is closed before Stop, this file is still there on the next start,
/// and the app asks "Continue listening?".
struct OpenSession: Codable {
    let sessionId: Int
    let startedAt: Date
    let serverURL: String
    let lines: [LiveLine]
}

/// Reads and writes the one open session file. It is removed after Stop.
enum OpenSessionStore {
    private static var fileURL: URL {
        URL.applicationSupportDirectory.appending(path: "open-session.json")
    }

    static func load() -> OpenSession? {
        guard let data = try? Data(contentsOf: fileURL) else { return nil }
        return try? JSONDecoder().decode(OpenSession.self, from: data)
    }

    static func save(_ session: OpenSession) {
        do {
            try FileManager.default.createDirectory(
                at: URL.applicationSupportDirectory, withIntermediateDirectories: true
            )
            let data = try JSONEncoder().encode(session)
            // "Until first unlock": we can still write while the screen is locked.
            try data.write(
                to: fileURL, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
            )
        } catch {
            // Not saving here only means no "Continue listening?" prompt after a crash.
            // The lines are still saved on the Mac.
        }
    }

    static func clear() {
        try? FileManager.default.removeItem(at: fileURL)
    }
}
