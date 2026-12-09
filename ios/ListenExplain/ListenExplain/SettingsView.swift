import SwiftUI

struct SettingsView: View {
    @AppStorage(SettingsKey.serverURL) private var serverURL = DefaultSettings.serverURL
    @AppStorage(SettingsKey.keepScreenOn) private var keepScreenOn = DefaultSettings.keepScreenOn

    @State private var health: Health?
    @State private var errorText: String?
    @State private var checking = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("https://…ts.net", text: $serverURL)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Button("Use the default address") {
                        serverURL = DefaultSettings.serverURL
                    }
                    .disabled(serverURL == DefaultSettings.serverURL)
                } header: {
                    Text("Server")
                } footer: {
                    Text("The Mac Mini address on Tailscale. Tailscale must be on.")
                }

                Section("Connection") {
                    Button {
                        Task { await check() }
                    } label: {
                        HStack {
                            Text("Check connection")
                            Spacer()
                            if checking { ProgressView() }
                        }
                    }
                    .disabled(checking)

                    if let health {
                        PartRow(name: "Speech to text", value: health.stt)
                        if let engine = health.sttEngine {
                            Text(engine)
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                        PartRow(name: "Explain, summary, words", value: health.llm)
                        if let engine = health.llmEngine {
                            Text(engine)
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                        PartRow(name: "Database (Postgres)", value: health.database)
                    }
                    if let errorText {
                        Label(errorText, systemImage: "xmark.circle.fill")
                            .foregroundStyle(.red)
                    }
                }

                Section {
                    Toggle("Keep screen on during listening", isOn: $keepScreenOn)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }

    private func check() async {
        checking = true
        health = nil
        errorText = nil
        do {
            health = try await APIClient(serverURL: serverURL).health()
        } catch {
            errorText = error.localizedDescription
        }
        checking = false
    }
}

/// One part of the health check: a green tick, or a red cross and the message.
private struct PartRow: View {
    let name: String
    let value: String

    var body: some View {
        if value == "ok" {
            Label(name, systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
        } else {
            VStack(alignment: .leading, spacing: 4) {
                Label(name, systemImage: "xmark.circle.fill")
                    .foregroundStyle(.red)
                Text(value)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

#Preview {
    SettingsView()
}
