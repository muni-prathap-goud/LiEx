import AVFoundation
import Speech

enum CaptureError: LocalizedError {
    case noMic
    case micBusy

    var errorDescription: String? {
        switch self {
        case .noMic:
            "Cannot use the mic. Check Settings → Privacy & Security → Microphone."
        case .micBusy:
            "Another app or a call is using the mic. Close it and try again."
        }
    }
}

/// Mic → 16 kHz, mono, 16-bit PCM, in 0.5 s pieces.
/// This is the same format the browser test page sends, so the server needs no changes.
///
/// The audio comes on a separate audio thread, not the main thread.
/// So this class is "nonisolated" and uses a lock for the shared parts.
nonisolated final class AudioCapture: @unchecked Sendable {
    static let sampleRate = 16_000.0
    static let frameSamples = 8_000  // 0.5 s

    /// Gets each 0.5 s piece of audio as bytes. Called on the audio thread.
    var onFrame: (@Sendable (Data) -> Void)?
    /// true: iOS took the mic away (for example, a phone call). false: we have it again.
    var onPaused: (@Sendable (Bool) -> Void)?
    /// Gets every new bit of 16 kHz audio at once, with the time it was heard.
    /// For the live preview text. Called on the audio thread.
    var onSamples: (@Sendable ([Int16], Date) -> Void)?

    private let engine = AVAudioEngine()
    private let outFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16, sampleRate: sampleRate, channels: 1, interleaved: true
    )!
    private let lock = NSLock()
    private var converter: AVAudioConverter?
    private var pending: [Int16] = []
    private var observers: [NSObjectProtocol] = []
    private var running = false

    // MARK: - Start and stop

    func start() throws {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(
                .playAndRecord, mode: .voiceChat, options: [.allowBluetoothHFP, .defaultToSpeaker]
            )
            // iOS says no here when a call or another app holds the mic.
            try session.setActive(true)
        } catch {
            throw CaptureError.micBusy
        }
        do {
            try startEngine()
        } catch let error as CaptureError {
            try? session.setActive(false, options: .notifyOthersOnDeactivation)
            throw error
        } catch {
            try? session.setActive(false, options: .notifyOthersOnDeactivation)
            throw CaptureError.micBusy
        }
        running = true
        watchForChanges()
    }

    func stop() {
        guard running else { return }
        running = false
        for observer in observers {
            NotificationCenter.default.removeObserver(observer)
        }
        observers = []
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()

        // Send the last part, even if it is shorter than 0.5 s.
        let rest = lock.withLock {
            let rest = pending
            pending = []
            return rest
        }
        if !rest.isEmpty { onFrame?(Self.bytes(rest)) }

        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func startEngine() throws {
        let input = engine.inputNode
        let inFormat = input.outputFormat(forBus: 0)
        guard inFormat.sampleRate > 0,
              let converter = AVAudioConverter(from: inFormat, to: outFormat)
        else {
            throw CaptureError.noMic
        }
        lock.withLock { self.converter = converter }

        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 4096, format: inFormat) { [weak self] buffer, _ in
            self?.convert(buffer)
        }
        engine.prepare()
        try engine.start()
    }

    // MARK: - Convert to 16 kHz pieces

    private func convert(_ buffer: AVAudioPCMBuffer) {
        guard let converter = lock.withLock({ self.converter }) else { return }

        let ratio = Self.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else {
            return
        }

        // Give the converter this one buffer, then say "no more for now".
        let given = Flag()
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if given.value {
                status.pointee = .noDataNow
                return nil
            }
            given.value = true
            status.pointee = .haveData
            return buffer
        }
        guard error == nil, let samples = out.int16ChannelData?[0] else { return }

        // Collect samples. Each time we have 0.5 s, send it.
        let new = UnsafeBufferPointer(start: samples, count: Int(out.frameLength))
        onSamples?(Array(new), Date())
        var frames: [Data] = []
        lock.withLock {
            pending.append(contentsOf: new)
            while pending.count >= Self.frameSamples {
                frames.append(Self.bytes(Array(pending.prefix(Self.frameSamples))))
                pending.removeFirst(Self.frameSamples)
            }
        }
        for frame in frames {
            onFrame?(frame)
        }
    }

    /// 16-bit samples → little-endian bytes (iPhones are little-endian).
    private static func bytes(_ samples: [Int16]) -> Data {
        samples.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    // MARK: - Phone calls and mic changes

    private func watchForChanges() {
        let center = NotificationCenter.default
        observers.append(
            center.addObserver(
                forName: AVAudioSession.interruptionNotification, object: nil, queue: nil
            ) { [weak self] note in
                self?.handleInterruption(note.userInfo)
            }
        )
        observers.append(
            center.addObserver(
                forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
            ) { [weak self] _ in
                // The mic changed (for example, AirPods connected). Start again with the new mic.
                guard let self, self.running else { return }
                try? self.startEngine()
            }
        )
    }

    private func handleInterruption(_ info: [AnyHashable: Any]?) {
        guard let raw = info?[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: raw)
        else { return }

        switch type {
        case .began:
            onPaused?(true)
        case .ended:
            // The call ended. Take the mic back and go on.
            do {
                try AVAudioSession.sharedInstance().setActive(true)
                try startEngine()
                onPaused?(false)
            } catch {
                // We stay paused. The screen still says so.
            }
        @unknown default:
            break
        }
    }
}

// MARK: - Live preview text

/// The words someone is saying right now, shown at once as gray text.
/// Only a preview: the Mac makes the real lines (Whisper), and they replace it.
///
/// Uses Apple's speech recognition ON THE PHONE ONLY (requiresOnDeviceRecognition).
/// If this iPhone cannot do it on the phone, there is no preview. Nothing is sent to
/// Apple, and the preview text is never saved.
nonisolated final class LivePreview: @unchecked Sendable {
    /// The preview text, again and again while it grows. Called on any thread.
    var onText: (@Sendable (String) -> Void)?

    private static let keepSec = 30.0  // recent audio, so we can start again from a time

    private let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
    private let format = AVAudioFormat(
        commonFormat: .pcmFormatInt16, sampleRate: AudioCapture.sampleRate, channels: 1,
        interleaved: true
    )!
    private let lock = NSLock()
    private var active = false
    private var recent: [(time: Date, samples: [Int16])] = []
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var cutTime = Date.distantPast  // the end of the newest line from the Mac

    /// Ask for permission (only the first time) and check that it works on the phone.
    func isReady() async -> Bool {
        guard recognizer?.supportsOnDeviceRecognition == true else { return false }
        let status = await withCheckedContinuation { done in
            SFSpeechRecognizer.requestAuthorization { done.resume(returning: $0) }
        }
        return status == .authorized
    }

    func start() {
        lock.withLock {
            active = true
            recent = []
            cutTime = .distantPast
        }
        restart(from: .distantPast)
    }

    func stop() {
        let old = lock.withLock {
            active = false
            recent = []
            request = nil
            defer { task = nil }
            return task
        }
        old?.cancel()
        onText?("")
    }

    /// New audio from the mic (audio thread).
    func add(_ samples: [Int16], at time: Date) {
        lock.withLock {
            guard active else { return }
            recent.append((time, samples))
            let oldest = time.addingTimeInterval(-Self.keepSec)
            recent.removeAll { $0.time < oldest }
            if let request, let buffer = buffer(samples) { request.append(buffer) }
        }
    }

    /// The Mac sent a line that ends at this time. Start again from there, so the
    /// gray text holds only what was said after that line.
    func restart(from time: Date) {
        guard let recognizer, recognizer.supportsOnDeviceRecognition else { return }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true  // never Apple's servers
        request.shouldReportPartialResults = true
        request.addsPunctuation = true

        let old: SFSpeechRecognitionTask? = lock.withLock {
            guard active else { return nil }
            cutTime = max(cutTime, time)
            self.request = request
            // The audio after the cut goes in first, then new audio follows (in add).
            for chunk in recent where chunk.time > cutTime {
                if let buffer = buffer(chunk.samples) { request.append(buffer) }
            }
            return task
        }
        old?.cancel()
        guard lock.withLock({ active }) else { return }
        onText?("")

        let newTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
            guard let self, self.lock.withLock({ self.request === request }) else { return }
            if let result {
                self.onText?(result.bestTranscription.formattedString)
            }
            if error != nil || result?.isFinal == true {
                // iOS ended this run (a long pause, or a time limit). Start a new one.
                DispatchQueue.global().asyncAfter(deadline: .now() + 0.5) {
                    guard self.lock.withLock({ self.active && self.request === request }) else {
                        return
                    }
                    self.restart(from: self.lock.withLock { self.cutTime })
                }
            }
        }
        lock.withLock { task = newTask }
    }

    private func buffer(_ samples: [Int16]) -> AVAudioPCMBuffer? {
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)
        ), let channel = buffer.int16ChannelData?[0]
        else { return nil }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { channel.update(from: $0.baseAddress!, count: samples.count) }
        return buffer
    }
}

/// A small box, so the converter's callback can remember if it gave the buffer.
private nonisolated final class Flag: @unchecked Sendable {
    var value = false
}
