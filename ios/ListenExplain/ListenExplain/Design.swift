import SwiftUI
import UIKit

// Small pieces of the "Version 2" look, used on many screens.

// MARK: - Glass

extension View {
    /// A floating panel. Liquid Glass on iOS 26, a blurred background before that.
    @ViewBuilder
    func glassPanel(cornerRadius: CGFloat) -> some View {
        if #available(iOS 26, *) {
            glassEffect(.regular, in: .rect(cornerRadius: cornerRadius))
        } else {
            background(.regularMaterial, in: RoundedRectangle(cornerRadius: cornerRadius))
                .shadow(color: .black.opacity(0.08), radius: 16, y: 4)
        }
    }
}

// MARK: - Speaker colors

/// Text colors for speaker names: dark enough to read on white, light enough on black.
private let speakerPalette: [Color] = [
    adaptive(light: 0x5856D6, dark: 0x8E8CF0),  // indigo
    adaptive(light: 0xC93400, dark: 0xFF9F5A),  // orange
    adaptive(light: 0x0B7A75, dark: 0x4FD1C5),  // teal
    adaptive(light: 0xC2185B, dark: 0xF48FB1),  // pink
    adaptive(light: 0x2E7D32, dark: 0x81C784),  // green
    adaptive(light: 0x8E24AA, dark: 0xCE93D8),  // purple
    adaptive(light: 0x1565C0, dark: 0x64B5F6),  // blue
    adaptive(light: 0x6D4C41, dark: 0xBCAAA4),  // brown
]

/// The color of a speaker's name. With `order` (the names in the order they first
/// spoke), the first 8 people always get 8 different colors. Without it, the same
/// name still always gets the same color.
func speakerColor(_ name: String, order: [String] = []) -> Color {
    if let index = order.firstIndex(of: name) {
        return speakerPalette[index % speakerPalette.count]
    }
    let sum = name.unicodeScalars.reduce(0) { $0 + Int($1.value) }
    return speakerPalette[sum % speakerPalette.count]
}

/// One color for light mode and one for dark mode.
private func adaptive(light: UInt32, dark: UInt32) -> Color {
    Color(UIColor { $0.userInterfaceStyle == .dark ? uiColor(hex: dark) : uiColor(hex: light) })
}

private func uiColor(hex: UInt32) -> UIColor {
    UIColor(
        red: CGFloat((hex >> 16) & 0xFF) / 255,
        green: CGFloat((hex >> 8) & 0xFF) / 255,
        blue: CGFloat(hex & 0xFF) / 255,
        alpha: 1
    )
}

// MARK: - Error banner

/// One clear message at the top of the screen. Tap the cross to close it.
struct ErrorBanner: View {
    let text: String
    let onClose: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            Text(text)
                .font(.subheadline)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button(action: onClose) {
                Image(systemName: "xmark")
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .frame(width: 28, height: 28)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Close message")
        }
        .padding(.leading, 16)
        .padding(.trailing, 8)
        .padding(.vertical, 10)
        .glassPanel(cornerRadius: 20)
        .padding(.horizontal, 16)
        .padding(.top, 4)
    }
}

// MARK: - Answers from the language model

/// Splits an answer into its labeled parts, like "Meaning:", "Tricky words:", "Example:".
/// Works on half answers too, so the screen can show each part while it is written.
/// The model sometimes writes the labels in bold (**Meaning:**). That is fine.
struct AnswerParts {
    private var parts: [String: String] = [:]
    /// Text before the first label (or the whole answer if it has no labels).
    private(set) var other = ""

    init(_ answer: String, labels: [String]) {
        var current: String?
        for rawLine in answer.components(separatedBy: "\n") {
            let clean = rawLine
                .replacingOccurrences(of: "**", with: "")
                .trimmingCharacters(in: .whitespaces)
                .trimmingCharacters(in: CharacterSet(charactersIn: "#-•* "))
            if let label = labels.first(where: { clean.lowercased().hasPrefix($0.lowercased() + ":") }) {
                current = label
                let rest = String(clean.dropFirst(label.count + 1)).trimmingCharacters(in: .whitespaces)
                parts[label, default: ""] += rest.isEmpty ? "" : rest + "\n"
            } else if let current {
                parts[current, default: ""] += rawLine + "\n"
            } else {
                other += rawLine + "\n"
            }
        }
    }

    /// The text of one part, or nil if it is missing, empty or "None."
    func text(_ label: String) -> String? {
        guard let value = parts[label]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !value.isEmpty, !isNone(value)
        else { return nil }
        return value
    }

    var hasLabels: Bool { !parts.isEmpty }
}

private func isNone(_ text: String) -> Bool {
    let clean = text.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: " .()"))
    return clean == "none" || clean.hasPrefix("none ") || clean == "skip"
}

/// One tricky phrase, shown like a dictionary entry.
struct Phrase: Identifiable {
    let id: Int
    /// The phrase itself. Empty if the model wrote a plain sentence instead.
    let headword: String
    /// "noun", "idiom" … if the model wrote it in brackets after the phrase.
    let kind: String?
    let meaning: String
}

/// "- **go down a rabbit hole** (idiom): to spend too long on a side topic" → a Phrase.
func phrases(from text: String) -> [Phrase] {
    var result: [Phrase] = []
    for rawLine in text.components(separatedBy: "\n") {
        var line = rawLine.trimmingCharacters(in: .whitespaces)
        for bullet in ["- ", "• ", "* "] where line.hasPrefix(bullet) {
            line = String(line.dropFirst(bullet.count))
        }
        line = line.replacingOccurrences(of: "**", with: "").trimmingCharacters(in: .whitespaces)
        guard !line.isEmpty, !isNone(line) else { continue }

        // The phrase ends at the first ":" or dash.
        let separators = [": ", " – ", " — ", " - "]
        let cut = separators.compactMap { line.range(of: $0) }.min { $0.lowerBound < $1.lowerBound }
        guard let cut else {
            result.append(Phrase(id: result.count, headword: "", kind: nil, meaning: line))
            continue
        }
        var headword = String(line[..<cut.lowerBound])
        let meaning = String(line[cut.upperBound...]).trimmingCharacters(in: .whitespaces)
        var kind: String?
        if headword.hasSuffix(")"), let open = headword.lastIndex(of: "(") {
            kind = String(headword[headword.index(after: open)..<headword.index(before: headword.endIndex)])
            headword = String(headword[..<open])
        }
        headword = headword.trimmingCharacters(in: CharacterSet(charactersIn: " \"'“”‘’"))
        result.append(Phrase(id: result.count, headword: headword, kind: kind, meaning: meaning))
    }
    return result
}

/// A tricky phrase: the phrase in a serif font (like the Dictionary app), then its meaning.
struct PhraseView: View {
    let phrase: Phrase

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            if !phrase.headword.isEmpty {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(phrase.headword)
                        .font(.system(.title3, design: .serif).bold())
                    if let kind = phrase.kind {
                        Text(kind)
                            .font(.system(.subheadline, design: .serif).italic())
                            .foregroundStyle(.secondary)
                    }
                }
            }
            Text(markdown(phrase.meaning))
                .foregroundStyle(Color.primary.opacity(0.85))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// A small grey heading over one part of an answer: "In Short", "Example".
struct PartHeading: View {
    let title: String

    init(_ title: String) {
        self.title = title
    }

    var body: some View {
        Text(title)
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.secondary)
    }
}

/// "Thinking…" with a spinner, while the first words are on the way.
struct ThinkingRow: View {
    var body: some View {
        HStack(spacing: 8) {
            ProgressView()
            Text("Thinking…").foregroundStyle(.secondary)
        }
        .padding(.vertical, 8)
    }
}
