public enum FillRule: Sendable, Equatable {
  case nonZero
  case evenOdd
}

/// Transform is baked in at record time so later transform changes do not retroactively move it.
struct DrawOp: Sendable {
  var path: Path
  var color: Color
  var transform: Affine
  var fillRule: FillRule = .nonZero
}

protocol Rasterizer: AnyObject {
  func rasterize(
    ops: Span<DrawOp>,
    into pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int
  )
}

// MARK: - Surface

/// Owned 2D pixel buffer; frees its storage on `deinit`.
public struct Surface: ~Copyable {
  public let width: Int
  public let height: Int
  /// Row length in pixels (`stride >= width`).
  public let stride: Int
  public private(set) var pixels: UnsafeMutableBufferPointer<Pixel>

  public init(width: Int, height: Int, stride: Int? = nil) {
    let stride = stride ?? width
    precondition(width > 0 && height > 0, "surface must have a positive size")
    precondition(stride >= width, "stride must be at least width")
    self.width = width
    self.height = height
    self.stride = stride
    self.pixels = .allocate(capacity: stride * height)
    self.pixels.initialize(repeating: .zero)
  }

  deinit {
    pixels.deallocate()
  }

  public mutating func clear(to color: Color = .transparent) {
    pixels.update(repeating: color.storage)
  }

  public func save(to path: String) throws {
    try writePng(
      pixels: UnsafeBufferPointer(pixels), width: width, height: height, stride: stride, to: path)
  }
}

// MARK: - Recording

/// Reusable list of draw operations plus a transform stack.
/// `Renderer.render` borrows a `Recording` without clearing it, so it can be replayed across
/// frames or targets (or built on another thread).
public struct Recording: Sendable {
  public var transform: Affine
  private var transformStack: [Affine] = []
  var ops: [DrawOp] = []

  public var count: Int { ops.count }

  public init(transform: Affine = .identity) {
    self.transform = transform
  }

  public mutating func saveState() { transformStack.append(transform) }

  public mutating func restoreState() {
    guard let previous = transformStack.popLast() else { return }
    transform = previous
  }

  public mutating func withSavedTransform<T>(_ body: (inout Recording) throws -> T) rethrows -> T {
    saveState()
    defer { restoreState() }
    return try body(&self)
  }

  public mutating func translate(x: Float, y: Float) { transform.translate(x: x, y: y) }
  public mutating func scale(x: Float, y: Float) { transform.scale(x: x, y: y) }
  public mutating func rotate(_ angle: Angle) { transform.rotate(angle) }
  public mutating func concatenate(_ other: Affine) { transform = transform.multiplied(by: other) }

  /// Pass `transform` to override `self.transform` for this op alone.
  public mutating func fill(
    _ path: Path, color: Color, fillRule: FillRule = .nonZero, transform: Affine? = nil
  ) {
    ops.append(
      DrawOp(path: path, color: color, transform: transform ?? self.transform, fillRule: fillRule))
  }

  public mutating func clear(keepingCapacity: Bool = true) {
    ops.removeAll(keepingCapacity: keepingCapacity)
  }
}

// MARK: - Renderer

/// Owns a long-lived rasterizer backend (worker contexts, arenas, scratch buffers) so it stays
/// warm across frames, resizes, and target surfaces.
public final class Renderer {
  public let fillAlgorithm: FillAlgorithm
  private let rasterizer: any Rasterizer

  public init(fillAlgorithm: FillAlgorithm = .default, threads: Int? = nil) {
    if let threads { precondition(threads > 0, "threads must be positive") }
    let threadCount = threads ?? max(1, getRealCoreCount())
    self.fillAlgorithm = fillAlgorithm
    self.rasterizer =
      switch fillAlgorithm {
      case .scanline: ScanlineRenderer()
      case .sparseStrip: SparseStripRenderer(threads: threadCount)
      case .bandedScanline: BandedScanlineRenderer(threads: threadCount)
      }
  }

  /// Rasterizes `recording` into `surface` without modifying or clearing `recording`.
  public func render(_ recording: borrowing Recording, into surface: inout Surface) {
    var span = surface.pixels.mutableSpan
    render(
      recording, into: &span, width: surface.width, height: surface.height, stride: surface.stride)
  }

  /// Rasterizes `recording` into an arbitrary pixel buffer without clearing `recording`.
  /// `stride` is in pixels and defaults to `width`.
  public func render(
    _ recording: borrowing Recording,
    into pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil
  ) {
    let stride = stride ?? width
    precondition(stride >= width, "stride must be at least width")
    guard width > 0, height > 0, !recording.ops.isEmpty else { return }
    precondition(
      pixels.count >= (height - 1) * stride + width, "pixel buffer smaller than the image")

    rasterizer.rasterize(
      ops: recording.ops.span, into: &pixels, width: width, height: height, stride: stride)
  }
}

// MARK: - Canvas

/// Convenience wrapper combining a `Renderer` and a `Recording`.
/// `render(into:)` flushes `recording` and clears it (keeping capacity).
public struct Canvas {
  public var recording: Recording
  public let renderer: Renderer

  public init(renderer: Renderer, transform: Affine = .identity) {
    self.renderer = renderer
    self.recording = Recording(transform: transform)
  }

  public init(
    fillAlgorithm: FillAlgorithm = .default,
    transform: Affine = .identity,
    threads: Int? = nil
  ) {
    self.init(renderer: Renderer(fillAlgorithm: fillAlgorithm, threads: threads), transform: transform)
  }

  public var fillAlgorithm: FillAlgorithm { renderer.fillAlgorithm }
  public var pendingCount: Int { recording.count }

  public var transform: Affine {
    get { recording.transform }
    set { recording.transform = newValue }
  }

  public mutating func saveState() { recording.saveState() }
  public mutating func restoreState() { recording.restoreState() }

  public mutating func withSavedTransform<T>(_ body: (inout Canvas) throws -> T) rethrows -> T {
    saveState()
    defer { restoreState() }
    return try body(&self)
  }

  public mutating func translate(x: Float, y: Float) { recording.translate(x: x, y: y) }
  public mutating func scale(x: Float, y: Float) { recording.scale(x: x, y: y) }
  public mutating func rotate(_ angle: Angle) { recording.rotate(angle) }
  public mutating func concatenate(_ other: Affine) { recording.concatenate(other) }

  public mutating func fill(
    _ path: Path, color: Color, fillRule: FillRule = .nonZero, transform: Affine? = nil
  ) {
    recording.fill(path, color: color, fillRule: fillRule, transform: transform)
  }

  public mutating func discard() { recording.clear() }

  public mutating func render(into surface: inout Surface) {
    renderer.render(recording, into: &surface)
    recording.clear()
  }

  public mutating func render(
    into pixels: inout MutableSpan<Pixel>, width: Int, height: Int, stride: Int? = nil
  ) {
    renderer.render(recording, into: &pixels, width: width, height: height, stride: stride)
    recording.clear()
  }
}
