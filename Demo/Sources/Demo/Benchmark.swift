import strip102

/// Runs the rasterize step `iterations` times against a single parse, with no file I/O.
/// The draw list and the canvas are built once and reused across frames.
func benchSvg(
  _ filename: String,
  scale: Float = 1.0,
  algorithm: FillAlgorithm = .default,
  iterations: Int = 1000,
  threads: Int? = nil
) throws {
  let svg = try SVG(contentsOfFile: filename)
  let drawList = svg.shapes

  let width = Int((svg.width * scale).rounded(.up))
  let height = Int((svg.height * scale).rounded(.up))
  var surface = Surface(width: width, height: height)
  let renderer = Renderer(fillAlgorithm: algorithm, threads: threads)
  let transform = Affine.identity.scaled(x: scale, y: scale)
  var recording = Recording()
  for (path, color) in drawList {
    recording.fill(path, color: color, transform: transform)
  }

  let clock = ContinuousClock()
  var durations: [Duration] = []
  durations.reserveCapacity(iterations)

  for _ in 0..<iterations {
    let start = clock.now
    surface.clear()
    renderer.render(recording, into: &surface)
    durations.append(clock.now - start)
  }

  let total = durations.reduce(Duration.zero, +)
  let average = total / iterations
  let maximum = durations.max()!
  let slowestIteration = durations.firstIndex(of: maximum)!

  func seconds(_ duration: Duration) -> Double {
    let components = duration.components
    return Double(components.seconds) + Double(components.attoseconds) * 1e-18
  }

  func milliseconds(_ duration: Duration) -> String {
    String(format: "%.3f", seconds(duration) * 1000)
  }

  // percentiles, because a single max says nothing about whether the tail is one cold first
  // frame or jitter spread through the run
  let sorted = durations.sorted()
  func percentile(_ q: Double) -> Duration {
    sorted[min(Int(Double(sorted.count - 1) * q), sorted.count - 1)]
  }

  print(
    """
    bench \(filename) x\(iterations): total=\(String(format: "%.6f", seconds(total)))s \
    avg=\(milliseconds(average))ms
      min=\(milliseconds(sorted[0]))ms p50=\(milliseconds(percentile(0.5)))ms \
    p90=\(milliseconds(percentile(0.9)))ms p99=\(milliseconds(percentile(0.99)))ms \
    max=\(milliseconds(maximum))ms
      slowest was iteration \(slowestIteration); \
    first five: \(durations.prefix(5).map(milliseconds).joined(separator: ", "))ms
    """
  )
}
