import SwiftUI

/// The main screen: four tabs at the bottom.
struct ContentView: View {
    var body: some View {
        TabView {
            LiveView()
                .tabItem { Label("Live", systemImage: "waveform") }

            HistoryView()
                .tabItem { Label("History", systemImage: "clock") }

            WordsView()
                .tabItem { Label("Words", systemImage: "text.book.closed") }

            SettingsView()
                .tabItem { Label("Settings", systemImage: "gear") }
        }
    }
}

#Preview {
    ContentView()
        .environment(LiveModel())
}
