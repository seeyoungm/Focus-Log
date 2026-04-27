import SwiftUI

@main
struct StudyFocusPrototypeApp: App {
    @StateObject private var viewModel = PrototypeViewModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(viewModel)
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase != .active {
                viewModel.persistAppState()
            }
        }
    }
}
