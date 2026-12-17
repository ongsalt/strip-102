// swift-tools-version: 6.3
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "Demo",
    traits: [
        .trait(
            name: "PixelF32",
            description: "Build strip102 with the PixelF32 trait enabled."
        )
    ],
    dependencies: [
        .package(
            path: "..",
            traits: [
                .defaults,
                .trait(name: "PixelF32", condition: .when(traits: ["PixelF32"])),
            ]
        ),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.7.0"),
    ],
    targets: [
        .executableTarget(
            name: "Demo",
            dependencies: [
                .product(name: "strip102", package: "strip102"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        )
    ],
    swiftLanguageModes: [.v6]
)
