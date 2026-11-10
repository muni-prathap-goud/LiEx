import SwiftUI

@main
struct ListenExplainApp: App {
    /// One live session for the whole app, so it keeps going when you change tabs.
    @State private var live = LiveModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(live)
                #if DEBUG
                .task {
                    let url = UserDefaults.standard.string(forKey: SettingsKey.serverURL)
                    await DemoMode.run(live, serverURL: url ?? DefaultSettings.serverURL)
                }
                #endif
        }
    }
}
