import SwiftUI

/// The main screen: four tabs at the bottom. Indigo is the app's accent color.
struct ContentView: View {
    var body: some View {
        TabView {
            LiveView()
                .tabItem { Label("Listen", systemImage: "waveform") }

            HistoryView()
                .tabItem { Label("History", systemImage: "clock") }

            WordsView()
                .tabItem { Label("Words", systemImage: "text.book.closed") }

            SettingsView()
                .tabItem { Label("Settings", systemImage: "gear") }
        }
        .tint(.indigo)
    }
}

#Preview {
    ContentView()
        .environment(LiveModel())
}
