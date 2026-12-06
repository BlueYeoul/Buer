// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "BuerMac",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "buer-mac", path: "Sources/buer-mac",
                          linkerSettings: [.linkedFramework("ApplicationServices"), .linkedFramework("Vision"),
                                           .linkedFramework("AVFoundation"), .linkedFramework("AppKit")])
    ]
)
