import SwiftUI

@main
struct LidarGaitApp: App {
    var body: some Scene {
        WindowGroup {
            if #available(iOS 17.0, *) {
                ContentView()
            } else {
                // VNDetectHumanBodyPose3DRequest is iOS 17+, and without it
                // there is no 3D pose — falling back to 2D would be a step
                // backwards from the web app we already have.
                ContentUnavailableView("iOS 17 or later required",
                                       systemImage: "exclamationmark.triangle")
            }
        }
    }
}
