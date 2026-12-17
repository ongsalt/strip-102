import ArgumentParser
import Foundation
import strip102

extension FillAlgorithm: @retroactive ExpressibleByArgument {}

@main
struct Demo: ParsableCommand {
    @Argument(help: "Path to the SVG file to render.")
    var file: String

    @Flag(help: "Run the render pipeline 1000 times with no file output, for benchmarking.")
    var bench = false

    @Flag(
        help: """
            Mark every path dirty each frame so the strip caches never hit. Models animating \
            geometry: the default benchmark redraws identical paths, so it only measures \
            compositing.
            """)
    var noCache = false

    @Option(
        name: .shortAndLong,
        help: "Output file path. Defaults to the input file's own directory.")
    var output: String?

    @Option(name: .shortAndLong, help: "Output resolution multiplier, e.g. 2 for 2x.")
    var scale: Float = 1.0

    @Option(
        name: [.customShort("f"), .customLong("fill")], help: "Fill algorithm to rasterize with.")
    var fillAlgorithm: FillAlgorithm = .default

    @Option(help: "Worker count for sparse-strip and banded-scanline (default: automatic). Scanline stays serial.")
    var threads: Int?

    func validate() throws {
        if let threads, threads < 1 {
            throw ValidationError("--threads must be greater than 0.")
        }

        guard scale > 0 else {
            throw ValidationError("--scale must be greater than 0.")
        }
    }

    func run() throws {
        if file == "triangle" {
            try idk(algorithm: fillAlgorithm)
        } else if bench {
            try benchSvg(
                file, scale: scale, algorithm: fillAlgorithm, threads: threads, invalidateEveryFrame: noCache)
        } else {
            try importSvg(file, scale: scale, algorithm: fillAlgorithm, output: output, threads: threads)
        }
    }

    func idk(algorithm: FillAlgorithm) throws {
        var path = Path()
        // path.quad(to: Point(100, 100), control: Point(0, 100))
        let n: Float = 9.0
        path.move(to: Point(19 * n, 2 * n))
        path.line(to: Point(15 * n, 8 * n))
        path.line(to: Point(20 * n, 2 * n))
        path.line(to: Point(19 * n, 2 * n))

        // let offset = Point(1, 1)
        // path.move(to: offset)
        // path.line(to: Point(4, 0) + offset)
        // path.line(to: Point(4, 4) + offset)
        // path.line(to: Point(0, 4) + offset)

        var canvas = Canvas(width: 1000, height: 1000, fillAlgorithm: algorithm, threads: threads)
        canvas.draw(path, color: .blue)
        canvas.flush()
        try canvas.save(to: "idk.png")
    }
}

func importSvg(
    _ filename: String, scale: Float = 1.0, algorithm: FillAlgorithm = .default,
    output: String? = nil, threads: Int? = nil
) throws {
    let clock = ContinuousClock()
    let start = clock.now

    let svg = try SVG(contentsOfFile: filename, verbose: true)
    var canvas = svg.rasterize(scale: scale, algorithm: algorithm, threads: threads)

    let pngPath =
        output
        ?? URL(fileURLWithPath: filename).deletingPathExtension().appendingPathExtension("png").path

    try canvas.save(to: pngPath)

    print("importSvg(\(filename)) took \(clock.now - start)")
}
