import SwiftUI

/// The main screen: four tabs at the bottom.
struct ContentView: View {
    var body: some View {
        TabView {
            LiveView()
                .tabItem { Label("Live", systemImage: "waveform") }

            ComingSoon(title: "History", text: "Old sessions come in step 5.")
                .tabItem { Label("History", systemImage: "clock") }

            ComingSoon(title: "Words", text: "Saved words come in step 5.")
                .tabItem { Label("Words", systemImage: "text.book.closed") }

            SettingsView()
                .tabItem { Label("Settings", systemImage: "gear") }
        }
    }
}

/// An empty screen for parts we have not built yet.
private struct ComingSoon: View {
    let title: String
    let text: String

    var body: some View {
        NavigationStack {
            ContentUnavailableView(title, systemImage: "hammer", description: Text(text))
                .navigationTitle(title)
        }
    }
}

#Preview {
    ContentView()
}
