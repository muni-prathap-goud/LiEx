import SwiftUI

/// The main screen: three tabs at the bottom. Settings is behind the gear on Listen.
/// Indigo is the app's accent color.
struct ContentView: View {
    var body: some View {
        TabView {
            LiveView()
                .tabItem { Label("Listen", systemImage: "waveform") }

            MeetingsView()
                .tabItem { Label("Meetings", systemImage: "person.2.wave.2") }

            WordsView()
                .tabItem { Label("Words", systemImage: "text.book.closed") }
        }
        .tint(.indigo)
    }
}

#Preview {
    ContentView()
        .environment(LiveModel())
}
