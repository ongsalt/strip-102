/// Non-owning, non-escapable mutable 2D view over premultiplied pixels.
///
/// Use `Surface.view` (or `Surface.withView`) for an owned `Surface`, or wrap an existing
/// `MutableSpan<Pixel>` / `UnsafeMutableBufferPointer<Pixel>` for zero-copy rendering into
/// foreign memory (swapchains, `Array`, etc.) or cropped sub-rectangles.
public struct SurfaceView: ~Copyable, ~Escapable {
  public var pixels: MutableSpan<Pixel>
  public let width: Int
  public let height: Int
  /// Row length in pixels (`stride >= width`).
  public let stride: Int
  /// Working RGB color space of the stored premultiplied pixels.
  public let colorSpace: ColorSpace

  /// Reborrows `pixels` for the lifetime of this view (`pixels` remains usable afterward).
  /// `width == 0` or `height == 0` is allowed and acts as an empty no-op target.
  @_lifetime(&pixels)
  public init(
    _ pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil,
    colorSpace: ColorSpace = .srgb
  ) {
    let stride = stride ?? width
    precondition(width >= 0 && height >= 0, "surface view dimensions must be non-negative")
    precondition(stride >= width, "stride must be at least width")
    precondition(
      height == 0 || pixels.count >= (height - 1) * stride + width,
      "pixel buffer smaller than the image")
    self.pixels = pixels._mutatingExtracting(0..<pixels.count)
    self.width = width
    self.height = height
    self.stride = stride
    self.colorSpace = colorSpace
  }

  /// Wraps a raw mutable buffer without taking ownership.
  /// Safety: `buffer` must stay valid and unaliased for the lifetime of this view.
  @_lifetime(borrow buffer)
  public init(
    unsafeBuffer buffer: UnsafeMutableBufferPointer<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil,
    colorSpace: ColorSpace = .srgb
  ) {
    let stride = stride ?? width
    precondition(width >= 0 && height >= 0, "surface view dimensions must be non-negative")
    precondition(stride >= width, "stride must be at least width")
    precondition(
      height == 0 || buffer.count >= (height - 1) * stride + width,
      "pixel buffer smaller than the image")
    self.pixels = MutableSpan(_unsafeElements: buffer)
    self.width = width
    self.height = height
    self.stride = stride
    self.colorSpace = colorSpace
  }

  /// Fills the view's `width x height` pixels, leaving any row padding (or pixels outside a
  /// cropped sub-view) untouched.
  public mutating func clear(to color: Color = .transparent) {
    guard width > 0, height > 0 else { return }
    let value = color.storage(in: colorSpace)
    let w = width
    let h = height
    let s = stride
    pixels.withUnsafeMutableBufferPointer { buf in
      guard let base = buf.baseAddress else { return }
      if s == w {
        UnsafeMutableBufferPointer(start: base, count: w * h).update(repeating: value)
      } else {
        for y in 0..<h {
          UnsafeMutableBufferPointer(start: base + y * s, count: w).update(repeating: value)
        }
      }
    }
  }

  /// Parallel row-chunked clear for multi-threaded renderers (e.g. empty `Recording` with a
  /// `background` color).
  mutating func clear(to color: Color, threads: Int) {
    if threads <= 1 || height < 16 {
      clear(to: color)
      return
    }
    guard width > 0, height > 0 else { return }
    let value = color.storage(in: colorSpace)
    let w = width
    let h = height
    let s = stride
    let workers = min(threads, h)
    let chunk = (h + workers - 1) / workers
    pixels.withUnsafeMutableBufferPointer { buf in
      guard let base = buf.baseAddress else { return }
      nonisolated(unsafe) let basePtr = base
      parallelFor(count: workers, threads: workers) { task, _ in
        let y0 = task * chunk
        let y1 = min(y0 + chunk, h)
        guard y0 < y1 else { return }
        if s == w {
          (basePtr + y0 * s).update(repeating: value, count: (y1 - y0) * w)
        } else {
          for y in y0..<y1 {
            (basePtr + y * s).update(repeating: value, count: w)
          }
        }
      }
    }
  }

  /// Returns a zero-copy mutable sub-rectangle sharing this view's `stride` and `colorSpace`.
  @_lifetime(&self)
  public mutating func cropped(x: Int, y: Int, width: Int, height: Int) -> SurfaceView {
    precondition(width >= 0 && height >= 0, "cropped dimensions must be non-negative")
    precondition(
      x >= 0 && y >= 0 && x + width <= self.width && y + height <= self.height,
      "crop rectangle out of bounds")
    let offset = y * stride + x
    let len = height == 0 ? 0 : (height - 1) * stride + width
    let subBuf: UnsafeMutableBufferPointer<Pixel> = pixels.withUnsafeMutableBufferPointer { buf in
      guard let base = buf.baseAddress, len > 0 else {
        return UnsafeMutableBufferPointer(start: nil, count: 0)
      }
      return UnsafeMutableBufferPointer(start: base + offset, count: len)
    }
    let view = SurfaceView(
      unsafeBuffer: subBuf, width: width, height: height, stride: stride, colorSpace: colorSpace)
    return _overrideLifetime(view, mutating: &self)
  }

  /// Copies this view's pixels into a tightly packed immutable `Image`.
  public func snapshot(isOpaque: Bool? = nil) -> Image {
    Image(
      copying: pixels.span, width: width, height: height, stride: stride, colorSpace: colorSpace,
      isOpaque: isOpaque)
  }

  #if ImageIO
    public func save(to path: String) throws {
      let w = width
      let h = height
      let s = stride
      let cs = colorSpace
      try pixels.withUnsafeBufferPointer { buf in
        try writePng(pixels: buf, width: w, height: h, stride: s, colorSpace: cs, to: path)
      }
    }
  #endif
}
