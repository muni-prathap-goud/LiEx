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

// MARK: - Live words from the phone

/// A piece of text the phone heard. Times: seconds since the mic started.
struct HeardText: Sendable, Equatable {
    var text: String
    var start: Double
    var end: Double
}

/// The words people say, at once, for the Live screen. Apple's speech engine
/// (SpeechAnalyzer, iOS 26+). It always runs ON THE PHONE: no audio leaves it.
/// The first time, iOS downloads the English language model (no audio is sent).
///
/// This text is only shown live. The Mac makes the saved lines (Whisper).
@available(iOS 26, *)
nonisolated final class PhoneWords: @unchecked Sendable {
    /// Fixed text for a piece of time. It will not change any more.
    var onFinal: (@Sendable (HeardText) -> Void)?
    /// Text that is still changing (the end of what is being said). nil = none now.
    var onVolatile: (@Sendable (HeardText?) -> Void)?

    private static let micFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16, sampleRate: AudioCapture.sampleRate, channels: 1,
        interleaved: true
    )!

    private let lock = NSLock()
    private var input: AsyncStream<AnalyzerInput>.Continuation?
    private var analyzer: SpeechAnalyzer?
    private var reader: Task<Void, Never>?
    private var converter: AVAudioConverter?
    private var engineFormat: AVAudioFormat?
    private var samplesHeard: Int64 = 0  // all mic samples since start, for the times

    /// Get ready and start. false if this phone cannot do it (then the app uses the Mac lines).
    func start() async -> Bool {
        let status = await withCheckedContinuation { done in
            SFSpeechRecognizer.requestAuthorization { done.resume(returning: $0) }
        }
        guard status == .authorized, SpeechTranscriber.isAvailable,
              let locale = await SpeechTranscriber.supportedLocale(
                  equivalentTo: Locale(identifier: "en-US"))
        else { return false }

        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults, .fastResults],
            attributeOptions: [.audioTimeRange]
        )
        do {
            if let download = try await AssetInventory.assetInstallationRequest(
                supporting: [transcriber]
            ) {
                try await download.downloadAndInstall()  // the language model, only once
            }
            let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            try await analyzer.prepareToAnalyze(in: format)
            let (stream, input) = AsyncStream<AnalyzerInput>.makeStream()

            let reader = Task { [weak self] in
                do {
                    for try await result in transcriber.results {
                        self?.handle(result)
                    }
                } catch {
                    // The engine stopped. The Mac lines are still saved.
                }
            }
            lock.withLock {
                self.engineFormat = format
                if let format, format != Self.micFormat {
                    self.converter = AVAudioConverter(from: Self.micFormat, to: format)
                }
                self.analyzer = analyzer
                self.reader = reader
                self.input = input
            }
            try await analyzer.start(inputSequence: stream)
            return true
        } catch {
            stop()
            return false
        }
    }

    func stop() {
        let (input, analyzer, reader) = lock.withLock {
            defer {
                self.input = nil
                self.analyzer = nil
                self.reader = nil
            }
            return (self.input, self.analyzer, self.reader)
        }
        input?.finish()
        reader?.cancel()
        if let analyzer {
            Task { await analyzer.cancelAndFinishNow() }
        }
    }

    /// New mic audio (audio thread). Its time comes from counting the samples,
    /// so the times stay right even before the engine is ready.
    func add(_ samples: [Int16]) {
        lock.withLock {
            let first = samplesHeard
            samplesHeard += Int64(samples.count)
            guard let input, var buffer = Self.buffer(samples) else { return }
            if let converter, let engineFormat {
                guard let converted = Self.convert(buffer, with: converter, to: engineFormat) else {
                    return
                }
                buffer = converted
            }
            let time = CMTime(value: first, timescale: CMTimeScale(AudioCapture.sampleRate))
            input.yield(AnalyzerInput(buffer: buffer, bufferStartTime: time))
        }
    }

    private func handle(_ result: SpeechTranscriber.Result) {
        let text = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
        let piece = HeardText(
            text: text, start: result.range.start.seconds, end: result.range.end.seconds
        )
        if result.isFinal {
            onVolatile?(nil)
            if !text.isEmpty { onFinal?(piece) }
        } else {
            onVolatile?(text.isEmpty ? nil : piece)
        }
    }

    private static func buffer(_ samples: [Int16]) -> AVAudioPCMBuffer? {
        guard !samples.isEmpty,
              let buffer = AVAudioPCMBuffer(
                  pcmFormat: micFormat, frameCapacity: AVAudioFrameCount(samples.count)),
              let channel = buffer.int16ChannelData?[0]
        else { return nil }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { channel.update(from: $0.baseAddress!, count: samples.count) }
        return buffer
    }

    private static func convert(
        _ buffer: AVAudioPCMBuffer, with converter: AVAudioConverter, to format: AVAudioFormat
    ) -> AVAudioPCMBuffer? {
        let ratio = format.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            return nil
        }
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
        return error == nil ? out : nil
    }
}

/// A small box, so the converter's callback can remember if it gave the buffer.
private nonisolated final class Flag: @unchecked Sendable {
    var value = false
}
