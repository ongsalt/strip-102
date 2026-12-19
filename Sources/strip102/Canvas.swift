public enum FillRule: Sendable, Equatable, BitwiseCopyable {
  case nonZero
  case evenOdd
}

/// Transform is baked in at record time so later transform changes do not retroactively move it.
struct DrawOp: Sendable {
  var shape: Shape
  var color: Color
  var transform: Affine
  var style: DrawStyle = .fill(.nonZero)

  var fillRule: FillRule {
    switch style {
    case .fill(let rule): rule
    case .stroke: .nonZero
    }
  }
}

// MARK: - Recording

/// Stateless, reusable list of draw operations.
/// `Renderer.render` borrows a `Recording` without clearing it, so it can be replayed across
/// frames or targets (or built on another thread).
public struct Recording: Sendable {
  var ops: [DrawOp] = []

  public var count: Int { ops.count }

  public init() {}

  public mutating func fill(
    _ shape: some ShapeConvertible,
    color: Color,
    transform: Affine = .identity,
    fillRule: FillRule = .nonZero
  ) {
    ops.append(
      DrawOp(shape: shape.asShape, color: color, transform: transform, style: .fill(fillRule)))
  }

  public mutating func stroke(
    _ shape: some ShapeConvertible,
    color: Color,
    style: Stroke = Stroke(),
    transform: Affine = .identity
  ) {
    ops.append(
      DrawOp(shape: shape.asShape, color: color, transform: transform, style: .stroke(style)))
  }

  public mutating func strokeLine(
    from start: Point, to end: Point, color: Color, style: Stroke = Stroke(),
    transform: Affine = .identity
  ) {
    stroke(Line(start, end), color: color, style: style, transform: transform)
  }

  public mutating func clear(keepingCapacity: Bool = true) {
    ops.removeAll(keepingCapacity: keepingCapacity)
  }
}

// MARK: - Renderer

private enum RasterizerBackend: ~Copyable {
  case scanline(BumpAllocator)
  case sparseStrip(SparseStripCache)
  case bandedScanline(BandedScanlineRenderer)
  case sbir(SBIRRenderer)

  mutating func rasterize(
    ops: Span<DrawOp>,
    into target: inout SurfaceView,
    background: Color?
  ) {
    switch consume self {
    case .scanline(var arena):
      if let background {
        target.clear(to: background)
      }
      for i in ops.indices {
        let path = ops[unchecked: i].shape.makePath()
        fillScanline(
          path: path,
          color: ops[unchecked: i].color,
          transform: ops[unchecked: i].transform,
          style: ops[unchecked: i].style,
          into: &target,
          arena: &arena)
      }
      self = .scanline(arena)
    case .sparseStrip(var cache):
      fillSparseStrips(ops: ops, into: &target, cache: &cache, background: background)
      self = .sparseStrip(cache)
    case .bandedScanline(let renderer):
      self = .bandedScanline(renderer)
      renderer.rasterize(ops: ops, into: &target, background: background)
    case .sbir(let renderer):
      self = .sbir(renderer)
      renderer.rasterize(ops: ops, into: &target, background: background)
    }
  }
}

/// Owns a long-lived rasterizer backend (worker contexts, arenas, scratch buffers) so it stays
/// warm across frames, resizes, and target surfaces.
public final class Renderer {
  public let fillAlgorithm: FillAlgorithm
  private let threadCount: Int
  private var backend: RasterizerBackend

  public init(fillAlgorithm: FillAlgorithm = .default, threads: Int? = nil) {
    if let threads { precondition(threads > 0, "threads must be positive") }
    let threadCount = threads ?? max(1, getRealCoreCount())
    self.fillAlgorithm = fillAlgorithm
    self.threadCount = fillAlgorithm == .scanline ? 1 : threadCount
    self.backend =
      switch fillAlgorithm {
      case .scanline: .scanline(BumpAllocator())
      case .sparseStrip: .sparseStrip(SparseStripCache(threads: threadCount))
      case .bandedScanline: .bandedScanline(BandedScanlineRenderer(threads: threadCount))
      case .sbir: .sbir(SBIRRenderer(threads: threadCount))
      }
  }

  /// Rasterizes `recording` into `target` without modifying or clearing `recording`.
  public func render(
    _ recording: borrowing Recording,
    into target: inout SurfaceView,
    background: Color? = nil
  ) {
    guard target.width > 0, target.height > 0 else { return }
    if recording.ops.isEmpty {
      if let background {
        target.clear(to: background, threads: threadCount)
      }
      return
    }
    backend.rasterize(ops: recording.ops.span, into: &target, background: background)
  }

  /// Rasterizes `recording` into `surface` without modifying or clearing `recording`.
  public func render(
    _ recording: borrowing Recording,
    into surface: inout Surface,
    background: Color? = nil
  ) {
    var view = surface.view
    render(recording, into: &view, background: background)
  }

  /// Rasterizes `recording` into an arbitrary pixel buffer without clearing `recording`.
  /// `stride` is in pixels and defaults to `width`.
  public func render(
    _ recording: borrowing Recording,
    into pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil,
    colorSpace: ColorSpace = .srgb,
    background: Color? = nil
  ) {
    var view = SurfaceView(
      &pixels, width: width, height: height, stride: stride, colorSpace: colorSpace)
    render(recording, into: &view, background: background)
  }
}

// MARK: - Canvas

/// Stateful drawing wrapper combining a `Renderer` and a `Recording`.
/// `render(into:)` flushes `recording` and clears it (keeping capacity).
public struct Canvas {
  public var recording: Recording
  public let renderer: Renderer
  public var transform: Affine
  public var background: Color? = nil

  private var transformStack: [Affine] = []

  public init(renderer: Renderer, transform: Affine = .identity) {
    self.renderer = renderer
    self.recording = Recording()
    self.transform = transform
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

  public mutating func saveState() { transformStack.append(transform) }

  public mutating func restoreState() {
    guard let previous = transformStack.popLast() else { return }
    transform = previous
  }

  public mutating func withSavedTransform<T>(_ body: (inout Canvas) throws -> T) rethrows -> T {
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
    _ shape: some ShapeConvertible,
    color: Color,
    fillRule: FillRule = .nonZero,
    transform: Affine? = nil
  ) {
    recording.fill(shape, color: color, transform: transform ?? self.transform, fillRule: fillRule)
  }

  /// Pass `transform` to override `self.transform` for this op alone.
  public mutating func stroke(
    _ shape: some ShapeConvertible,
    color: Color,
    style: Stroke = Stroke(),
    transform: Affine? = nil
  ) {
    recording.stroke(shape, color: color, style: style, transform: transform ?? self.transform)
  }

  public mutating func strokeLine(
    from start: Point, to end: Point, color: Color, style: Stroke = Stroke(),
    transform: Affine? = nil
  ) {
    recording.strokeLine(
      from: start, to: end, color: color, style: style, transform: transform ?? self.transform)
  }

  /// Schedules a surface clear to `color` on the next `render(into:)` and discards any earlier
  /// pending ops (since they would be overwritten by the clear).
  public mutating func clear(to color: Color = .transparent) {
    recording.clear()
    background = color
  }

  public mutating func discard() {
    recording.clear()
    background = nil
  }

  public mutating func render(into target: inout SurfaceView) {
    renderer.render(recording, into: &target, background: background)
    recording.clear()
    background = nil
  }

  public mutating func render(into surface: inout Surface) {
    renderer.render(recording, into: &surface, background: background)
    recording.clear()
    background = nil
  }

  public mutating func render(
    into pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil,
    colorSpace: ColorSpace = .srgb
  ) {
    renderer.render(
      recording, into: &pixels, width: width, height: height, stride: stride,
      colorSpace: colorSpace, background: background)
    recording.clear()
    background = nil
  }
}
