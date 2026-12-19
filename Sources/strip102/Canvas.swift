public enum FillRule: Sendable, Equatable, BitwiseCopyable {
  case nonZero
  case evenOdd
}

/// Transform is baked in at record time so later transform changes do not retroactively move it.
struct DrawOp: Sendable {
  var path: Path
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
    _ path: Path, color: Color, transform: Affine = .identity, fillRule: FillRule = .nonZero
  ) {
    ops.append(DrawOp(path: path, color: color, transform: transform, style: .fill(fillRule)))
  }

  public mutating func stroke(
    _ path: Path, color: Color, style: Stroke = Stroke(), transform: Affine = .identity
  ) {
    ops.append(DrawOp(path: path, color: color, transform: transform, style: .stroke(style)))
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
    into target: inout SurfaceView
  ) {
    switch consume self {
    case .scanline(var arena):
      for i in ops.indices {
        fillScanline(
          path: ops[unchecked: i].path,
          color: ops[unchecked: i].color,
          transform: ops[unchecked: i].transform,
          fillRule: ops[unchecked: i].fillRule,
          into: &target,
          arena: &arena)
      }
      self = .scanline(arena)
    case .sparseStrip(var cache):
      fillSparseStrips(ops: ops, into: &target, cache: &cache)
      self = .sparseStrip(cache)
    case .bandedScanline(let renderer):
      self = .bandedScanline(renderer)
      renderer.rasterize(ops: ops, into: &target)
    case .sbir(let renderer):
      self = .sbir(renderer)
      renderer.rasterize(ops: ops, into: &target)
    }
  }
}

/// Owns a long-lived rasterizer backend (worker contexts, arenas, scratch buffers) so it stays
/// warm across frames, resizes, and target surfaces.
public final class Renderer {
  public let fillAlgorithm: FillAlgorithm
  private var backend: RasterizerBackend

  public init(fillAlgorithm: FillAlgorithm = .default, threads: Int? = nil) {
    if let threads { precondition(threads > 0, "threads must be positive") }
    let threadCount = threads ?? max(1, getRealCoreCount())
    self.fillAlgorithm = fillAlgorithm
    self.backend =
      switch fillAlgorithm {
      case .scanline: .scanline(BumpAllocator())
      case .sparseStrip: .sparseStrip(SparseStripCache(threads: threadCount))
      case .bandedScanline: .bandedScanline(BandedScanlineRenderer(threads: threadCount))
      case .sbir: .sbir(SBIRRenderer(threads: threadCount))
      }
  }

  /// Rasterizes `recording` into `target` without modifying or clearing `recording`.
  public func render(_ recording: borrowing Recording, into target: inout SurfaceView) {
    guard target.width > 0, target.height > 0, !recording.ops.isEmpty else { return }
    backend.rasterize(ops: recording.ops.span, into: &target)
  }

  /// Rasterizes `recording` into `surface` without modifying or clearing `recording`.
  public func render(_ recording: borrowing Recording, into surface: inout Surface) {
    var view = surface.view
    render(recording, into: &view)
  }

  /// Rasterizes `recording` into an arbitrary pixel buffer without clearing `recording`.
  /// `stride` is in pixels and defaults to `width`.
  public func render(
    _ recording: borrowing Recording,
    into pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil,
    colorSpace: ColorSpace = .srgb
  ) {
    var view = SurfaceView(
      &pixels, width: width, height: height, stride: stride, colorSpace: colorSpace)
    render(recording, into: &view)
  }
}

// MARK: - Canvas

/// Stateful drawing wrapper combining a `Renderer` and a `Recording`.
/// `render(into:)` flushes `recording` and clears it (keeping capacity).
public struct Canvas {
  public var recording: Recording
  public let renderer: Renderer
  public var transform: Affine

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
    _ path: Path, color: Color, fillRule: FillRule = .nonZero, transform: Affine? = nil
  ) {
    recording.fill(path, color: color, transform: transform ?? self.transform, fillRule: fillRule)
  }

  /// Pass `transform` to override `self.transform` for this op alone.
  public mutating func stroke(
    _ path: Path, color: Color, style: Stroke = Stroke(), transform: Affine? = nil
  ) {
    recording.stroke(path, color: color, style: style, transform: transform ?? self.transform)
  }

  public mutating func discard() { recording.clear() }

  public mutating func render(into target: inout SurfaceView) {
    renderer.render(recording, into: &target)
    recording.clear()
  }

  public mutating func render(into surface: inout Surface) {
    renderer.render(recording, into: &surface)
    recording.clear()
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
      colorSpace: colorSpace)
    recording.clear()
  }
}
