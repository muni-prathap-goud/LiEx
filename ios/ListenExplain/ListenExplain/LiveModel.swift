import AVFoundation
import Foundation
import Observation

/// One line of text from the server.
struct LiveLine: Identifiable, Codable, Equatable {
    let id: Int
    let start: Double
    let end: Double
    let text: String
    var speaker: String? = nil
    var starred = false

    enum CodingKeys: String, CodingKey {
        case id, start, end, text, speaker, starred
    }

    init(id: Int, start: Double, end: Double, text: String) {
        self.id = id
        self.start = start
        self.end = end
        self.text = text
    }

    /// Live "line" frames have a speaker but no star. GET /sessions/{id} has both.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(Int.self, forKey: .id)
        start = try c.decode(Double.self, forKey: .start)
        end = try c.decode(Double.self, forKey: .end)
        text = try c.decode(String.self, forKey: .text)
        speaker = try c.decodeIfPresent(String.self, forKey: .speaker)
        starred = try c.decodeIfPresent(Bool.self, forKey: .starred) ?? false
    }
}

enum LiveError: LocalizedError {
    case micNotAllowed

    var errorDescription: String? {
        "The app may not use the mic. Allow it in Settings → Privacy & Security → Microphone."
    }
}

/// The live session: mic → WebSocket → lines.
///
/// Steps: Listen → new session on the server → open the WebSocket → start the mic.
/// Stop → stop the mic (send the last piece) → send {"type":"stop"} → the server sends
/// the last lines and closes.
@Observable
final class LiveModel {
    enum Phase: Equatable {
        case idle, starting, listening, stopping
    }

    private(set) var phase: Phase = .idle
    private(set) var lines: [LiveLine] = []
    private(set) var sessionId: Int?
    private(set) var startedAt: Date?
    /// A short note under the Recording bar: reconnecting, paused by a call, and so on.
    private(set) var notice: String?
    var errorText: String?
    /// A session that did not end with Stop (the app crashed or was closed).
    private(set) var unfinished: OpenSession? = OpenSessionStore.load()
    /// The session that just ended. The Live tab links to its summary.
    private(set) var lastSessionId: Int?

    /// Live text from the phone's own speech engine (see PhoneWords). Fixed pieces,
    /// then the piece that is still changing. Times: seconds since the mic started.
    private(set) var heard: [HeardText] = []
    private(set) var heardNow: HeardText?
    /// true: the Live screen shows the phone's words. false: it shows the Mac lines.
    private(set) var usesPhoneWords = false
    /// Quick names from the Mac while someone talks (before the line comes).
    private(set) var speakerHints: [SpeakerHint] = []
    /// How many people talk, picked before Listen. nil = not sure.
    private var speakersCount: Int?

    #if DEBUG
    private let capture: AudioSource = DemoMode.capture() ?? AudioCapture()
    #else
    private let capture: AudioSource = AudioCapture()
    #endif
    private var phoneWords: AnyObject?  // PhoneWords, on iOS 26+
    private let sender = FrameSender()
    // To find the phone time of a Mac line: the Mac counts session time from the
    // audio it got. Its first audio is the first audio of the mic (it waited in a queue).
    private var micStartedAt = Date()
    private var macTimeAtFirstAudio = 0.0
    private var api: APIClient?
    private var socket: URLSessionWebSocketTask?
    private var stopTimeout: Task<Void, Never>?

    static let reconnectTries = 3

    // MARK: - Listen

    /// Start a new session.
    func start(serverURL: String, speakers: Int? = nil) async {
        guard phase == .idle else { return }
        speakersCount = speakers
        forgetUnfinished()
        await begin(serverURL: serverURL, resuming: nil)
    }

    /// Continue the session that did not end with Stop. Same session, same lines.
    func resume() async {
        guard phase == .idle, let saved = unfinished else { return }
        await begin(serverURL: saved.serverURL, resuming: saved)
    }

    /// "End it": forget the open session. Its lines stay saved on the Mac,
    /// and the Mac makes its summary.
    func forgetUnfinished() {
        if let saved = unfinished, let api = try? APIClient(serverURL: saved.serverURL) {
            endOnServer(api: api, sessionId: saved.sessionId)
        }
        OpenSessionStore.clear()
        unfinished = nil
    }

    /// Tell the Mac the session is over, so it makes the summary and the words.
    /// If this fails, the session screen has a "Make summary" button.
    private func endOnServer(api: APIClient, sessionId: Int) {
        lastSessionId = sessionId
        Task { try? await api.stopSession(id: sessionId) }
    }

    private func begin(serverURL: String, resuming saved: OpenSession?) async {
        phase = .starting
        errorText = nil
        notice = nil
        lastSessionId = nil
        do {
            guard await AVAudioApplication.requestRecordPermission() else {
                throw LiveError.micNotAllowed
            }
            let api = try APIClient(serverURL: serverURL)

            // Turn on the mic first. If iOS says no, we stop here, and no empty
            // session is made on the Mac. Audio from now on waits in a small
            // queue and is sent as soon as the connection is open.
            sender.dropWaiting()
            capture.onFrame = { [sender] data in sender.send(.data(data)) }
            // The model lives as long as the app, so a strong reference is fine here.
            capture.onPaused = { [self] paused in
                Task { @MainActor in self.micPaused(paused) }
            }
            heard = []
            heardNow = nil
            speakerHints = []
            usesPhoneWords = false
            startPhoneWords()
            micStartedAt = Date()
            try capture.start()

            let id: Int
            let sessionZero = saved?.startedAt ?? Date()  // when the Mac's clock starts
            if let saved {
                // Load the lines from the Mac: it has every line, also ones the phone missed.
                id = saved.sessionId
                lines = try await api.lines(sessionId: id)
            } else {
                let title = "iPhone " + Date().formatted(date: .abbreviated, time: .shortened)
                id = try await api.startSession(title: title)
                lines = []
            }
            self.api = api
            sessionId = id

            try await connect()
            // The Mac gives the first audio the time "now, since the session began".
            macTimeAtFirstAudio = Date().timeIntervalSince(sessionZero)
            startedAt = saved?.startedAt ?? Date()
            phase = .listening
            unfinished = nil
            saveOpenSession()
        } catch {
            capture.stop()
            stopPhoneWords()
            closeSocket()  // this also drops any waiting audio
            phase = .idle
            errorText = error.localizedDescription
        }
    }

    // MARK: - Stop

    func stop() {
        guard phase == .listening else { return }
        phase = .stopping
        notice = "Saving the last lines…"
        capture.stop()  // this sends the last piece of audio
        stopPhoneWords()

        guard socket != nil else {
            finish()
            return
        }
        sender.send(.string(#"{"type":"stop"}"#))
        // The server closes the connection when it is done. Wait at most 30 s.
        stopTimeout = Task {
            try? await Task.sleep(for: .seconds(30))
            if phase == .stopping { finish() }
        }
    }

    /// keepOpen: the session did not end well (connection lost), so offer "Continue listening".
    private func finish(keepOpen: Bool = false) {
        stopTimeout?.cancel()
        stopTimeout = nil
        closeSocket()
        phase = .idle
        notice = nil
        startedAt = nil
        if keepOpen {
            unfinished = OpenSessionStore.load()
        } else {
            OpenSessionStore.clear()
            if let api, let sessionId { endOnServer(api: api, sessionId: sessionId) }
        }
    }

    /// Save the open session on the phone. Called after every change to the lines.
    private func saveOpenSession() {
        guard phase == .listening || phase == .stopping,
              let api, let sessionId, let startedAt
        else { return }
        OpenSessionStore.save(
            OpenSession(
                sessionId: sessionId,
                startedAt: startedAt,
                serverURL: api.baseURL.absoluteString,
                lines: lines
            )
        )
    }

    // MARK: - Words from the phone

    /// Start Apple's speech engine on the phone, if this iPhone has it (iOS 26+).
    /// Until it is ready (the first time it downloads the language model), and if it
    /// cannot run, the Live screen shows the Mac lines.
    private func startPhoneWords() {
        #if DEBUG
        if DemoMode.isOn && !DemoMode.phoneWords {  // the Simulator may lack the speech engine
            capture.onSamples = nil
            return
        }
        #endif
        guard #available(iOS 26, *) else {
            capture.onSamples = nil
            return
        }
        let words = PhoneWords()
        phoneWords = words
        capture.onSamples = { samples, _ in words.add(samples) }
        words.onFinal = { [self] piece in
            Task { @MainActor in
                guard self.phoneWords === words else { return }
                self.heard.append(piece)
                self.usesPhoneWords = true
            }
        }
        words.onVolatile = { [self] piece in
            Task { @MainActor in
                guard self.phoneWords === words else { return }
                self.heardNow = piece
                if piece != nil { self.usesPhoneWords = true }
            }
        }
        Task {
            if await !words.start() { capture.onSamples = nil }
        }
    }

    private func stopPhoneWords() {
        capture.onSamples = nil
        if #available(iOS 26, *), let words = phoneWords as? PhoneWords {
            words.stop()
        }
        phoneWords = nil
        heardNow = nil
    }

    // MARK: - Bubbles for the Live screen

    /// Phone time (seconds since the mic started) → the Mac's session time.
    private func sessionTime(_ phoneSec: Double) -> Double {
        phoneSec + macTimeAtFirstAudio
    }

    /// What the Live screen shows: one bubble each time a person speaks.
    /// The text is the phone's words (or the Mac lines, if the phone cannot do it).
    /// The speaker, star and name come from the Mac lines at the same time.
    var bubbles: [Bubble] {
        var pieces: [ShownPiece] = []
        let phone = heard + (heardNow.map { [$0] } ?? [])
        if usesPhoneWords, let first = phone.first {
            // Mac lines from before the phone's words began (for example, after "Continue").
            let from = sessionTime(first.start)
            pieces = lines.filter { $0.end <= from + 0.3 }.map { ShownPiece(line: $0) }
            pieces += phone.map { ShownPiece(text: $0.text, start: sessionTime($0.start), end: sessionTime($0.end)) }
        } else {
            pieces = lines.map { ShownPiece(line: $0) }
        }
        return makeBubbles(pieces, lines: lines, hints: speakerHints)
    }

    /// Star a bubble: its Mac lines. If any has a star, all stars are removed instead.
    func toggleStar(bubble: Bubble) async {
        let current = lines.filter { bubble.lineIds.contains($0.id) }
        let targets = current.contains(where: \.starred) ? current.filter(\.starred) : current
        for line in targets { await toggleStar(line.id) }
    }

    /// Tag who said every Mac line of a bubble. nil removes the tag.
    func setSpeaker(_ name: String?, for bubble: Bubble) async {
        for id in bubble.lineIds { await setSpeaker(name, for: id) }
    }

    // MARK: - WebSocket

    private func connect() async throws {
        guard let api, let sessionId else { return }
        var request = URLRequest(url: api.listenURL(sessionId: sessionId, speakers: speakersCount))
        request.timeoutInterval = 10
        let task = URLSession.shared.webSocketTask(with: request)
        task.resume()
        try await task.ping()  // wait until the connection is really open
        socket = task
        sender.use(task)
        Task { await receive(from: task) }
    }

    private func closeSocket() {
        sender.use(nil)
        sender.dropWaiting()
        socket?.cancel(with: .normalClosure, reason: nil)
        socket = nil
    }

    private func receive(from task: URLSessionWebSocketTask) async {
        while true {
            do {
                let message = try await task.receive()
                if case .string(let text) = message {
                    handle(text)
                }
            } catch {
                await connectionEnded(task)
                return
            }
        }
    }

    private func handle(_ text: String) {
        guard let data = text.data(using: .utf8),
              let frame = try? JSONDecoder().decode(ServerFrame.self, from: data)
        else { return }

        switch frame.type {
        case "line":
            if let id = frame.id, let start = frame.start, let end = frame.end,
               let text = frame.text, !lines.contains(where: { $0.id == id }) {
                var line = LiveLine(id: id, start: start, end: end, text: text)
                line.speaker = frame.speaker
                lines.append(line)
                saveOpenSession()
            }
        case "speaker":
            if let start = frame.start, let end = frame.end, let name = frame.speaker {
                speakerHints.append(SpeakerHint(start: start, end: end, speaker: name))
                // Only recent ones are needed: after that, the lines have the speaker.
                speakerHints.removeAll { $0.end < end - 60 }
            }
        case "error":
            errorText = frame.message
        default:
            break
        }
    }

    private func connectionEnded(_ task: URLSessionWebSocketTask) async {
        guard task === socket else { return }  // an old connection; ignore it
        socket = nil
        sender.use(nil)  // audio waits in a small queue until we are back

        if phase == .stopping {
            finish()  // the normal end after Stop
            return
        }
        guard phase == .listening else { return }
        await reconnect()
    }

    /// The connection dropped while listening. Try again: 3 times, 1 second apart.
    private func reconnect() async {
        for attempt in 1...Self.reconnectTries {
            notice = "Connection lost. Trying again (\(attempt) of \(Self.reconnectTries))…"
            try? await Task.sleep(for: .seconds(1))
            guard phase == .listening else { return }
            do {
                try await connect()
                notice = nil
                await reloadLines()
                return
            } catch {
                continue
            }
        }
        // All tries failed. Stop listening. The lines so far are saved on the Mac.
        capture.stop()
        stopPhoneWords()
        finish(keepOpen: true)
        errorText = "Lost the connection to the Mac. The lines so far are saved."
    }

    /// After a reconnect, the server may have saved lines we did not get. Load them all.
    private func reloadLines() async {
        guard let api, let sessionId,
              let saved = try? await api.lines(sessionId: sessionId)
        else { return }
        let known = Set(lines.map(\.id))
        let missing = saved.filter { !known.contains($0.id) }
        lines = (lines + missing).sorted { ($0.start, $0.id) < ($1.start, $1.id) }
        saveOpenSession()
    }

    // MARK: - Star and speaker

    /// Names used in this session, in the order they were first used.
    var speakerNames: [String] {
        var names: [String] = []
        for line in lines {
            if let name = line.speaker, !names.contains(name) { names.append(name) }
        }
        return names
    }

    /// Star or un-star a line. The screen changes at once; if saving fails, it changes back.
    func toggleStar(_ lineId: Int) async {
        guard let api, let i = lines.firstIndex(where: { $0.id == lineId }) else { return }
        let starred = !lines[i].starred
        lines[i].starred = starred
        saveOpenSession()
        do {
            try await api.setStar(lineId: lineId, starred: starred)
        } catch {
            if let i = lines.firstIndex(where: { $0.id == lineId }) { lines[i].starred = !starred }
            errorText = "Could not save the star. " + error.localizedDescription
        }
    }

    /// Tag who said a line. nil removes the tag.
    func setSpeaker(_ name: String?, for lineId: Int) async {
        guard let api, let i = lines.firstIndex(where: { $0.id == lineId }) else { return }
        let clean = name?.trimmingCharacters(in: .whitespacesAndNewlines)
        let new = (clean?.isEmpty ?? true) ? nil : clean
        let old = lines[i].speaker
        lines[i].speaker = new
        saveOpenSession()
        do {
            try await api.setSpeaker(lineId: lineId, speaker: new)
        } catch {
            if let i = lines.firstIndex(where: { $0.id == lineId }) { lines[i].speaker = old }
            errorText = "Could not save the name. " + error.localizedDescription
        }
    }

    /// Give one speaker a new name on all lines. New lines of that voice get it too.
    func renameSpeaker(_ old: String, to name: String) async {
        let new = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let api, let sessionId, !new.isEmpty, new != old else { return }
        do {
            try await api.renameSpeaker(sessionId: sessionId, from: old, to: new)
            for i in lines.indices where lines[i].speaker == old { lines[i].speaker = new }
            saveOpenSession()
        } catch {
            errorText = "Could not save the name. " + error.localizedDescription
        }
    }

    // MARK: - Phone calls

    private func micPaused(_ paused: Bool) {
        guard phase == .listening else { return }
        notice = paused ? "Paused: a call or another app is using the mic." : nil
    }
}

/// A frame from the server: {"type":"line",...} or {"type":"error",...}.
private struct ServerFrame: Decodable {
    let type: String
    let id: Int?
    let start: Double?
    let end: Double?
    let text: String?
    let speaker: String?  // "Speaker 1", from the voice
    let message: String?
}

/// Sends messages on the WebSocket. The mic calls this from its own audio thread.
///
/// While there is no connection (for example, during a reconnect), audio waits
/// in a small queue (up to 30 s) and is sent when we are connected again.
nonisolated final class FrameSender: @unchecked Sendable {
    private let lock = NSLock()
    private var task: URLSessionWebSocketTask?
    private var waiting: [URLSessionWebSocketTask.Message] = []
    private let maxWaiting = 60  // 60 × 0.5 s = 30 s

    func use(_ task: URLSessionWebSocketTask?) {
        lock.withLock {
            self.task = task
            guard let task else { return }
            for message in waiting {
                task.send(message) { _ in }
            }
            waiting = []
        }
    }

    func send(_ message: URLSessionWebSocketTask.Message) {
        lock.withLock {
            if let task {
                task.send(message) { _ in }
            } else {
                waiting.append(message)
                if waiting.count > maxWaiting { waiting.removeFirst() }
            }
        }
    }

    func dropWaiting() {
        lock.withLock { waiting = [] }
    }
}

extension URLSessionWebSocketTask {
    /// Wait for one ping answer. If it comes, the connection is open.
    nonisolated func ping() async throws {
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            sendPing { error in
                if let error {
                    done.resume(throwing: error)
                } else {
                    done.resume()
                }
            }
        }
    }
}
