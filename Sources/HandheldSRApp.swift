import SwiftUI

@main
struct HandheldSRApp: App {
    init() {
        // Crash reports for Astrophotography / Night mode shots (Documents/Astro Crash Logs): turns a shot that
        // ended in a crash last time into a report and arms the handlers for this run.
        AstroCrashLog.install()
    }

    var body: some Scene {
        WindowGroup {
            CameraView()
                .preferredColorScheme(.dark)
                .statusBarHidden(true)
        }
    }
}
