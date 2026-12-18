// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "strip102",
    products: [
        .library(
            name: "strip102",
            targets: ["strip102"]
        )
    ],
    traits: [
        .trait(
            name: "PixelF32",
            description: """
                Store canvas pixels as premultiplied float (SIMD4<Float>) instead of \
                premultiplied RGBA8. Blending never converts and values stay unclamped through \
                compositing, at four times the bytes per pixel — which costs more than the \
                conversions save once the canvas stops fitting in cache.
                """
        ),
        .trait(
            name: "ImageIO",
            description: "Enable image file decoding (stb_image) and PNG writing (stb_image_write)."
        ),
        .default(enabledTraits: ["ImageIO"]),
    ],
    targets: [
        // Targets are the basic building blocks of a package, defining a module or a test suite.
        // Targets can depend on other targets in this package and products from dependencies.
        .target(name: "Cnanosvg"),
        .target(name: "Cstb"),

        .target(
            name: "strip102",
            dependencies: [
                "Cnanosvg",
                .target(name: "Cstb", condition: .when(traits: ["ImageIO"])),
            ],
            swiftSettings: [
                .enableExperimentalFeature("Lifetimes")
            ]
        ),
        .testTarget(
            name: "strip102Tests",
            dependencies: ["strip102"]
        ),
    ],
    swiftLanguageModes: [.v6]
)
