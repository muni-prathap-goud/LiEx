import Foundation

/// Names of the settings we save on the phone (used with @AppStorage).
enum SettingsKey {
    static let serverURL = "serverURL"
    static let keepScreenOn = "keepScreenOn"
    /// How many people talk. 0 = not sure.
    static let speakersCount = "speakersCount"
    /// The Words tab: the day of today's cards, and the words marked "I Know It" that day.
    static let wordsDay = "wordsDay"
    static let wordsKnown = "wordsKnown"
}

/// Values we use until the user changes them in Settings.
enum DefaultSettings {
    /// Your Mac on your private Tailscale network. Set the real address once in Settings.
    static let serverURL = "https://your-mac.your-tailnet.ts.net"
    static let keepScreenOn = true
    static let speakersCount = 0
}
