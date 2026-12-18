/// Owned 2D pixel buffer; frees its storage on `deinit`.
public struct Surface: ~Copyable {
  public let width: Int
  public let height: Int
  /// Row length in pixels (`stride >= width`).
  public let stride: Int
  /// Working RGB color space of the stored premultiplied pixels.
  public let colorSpace: ColorSpace
  public private(set) var pixels: UnsafeMutableBufferPointer<Pixel>

  public init(width: Int, height: Int, stride: Int? = nil, colorSpace: ColorSpace = .srgb) {
    let stride = stride ?? width
    precondition(width > 0 && height > 0, "surface must have a positive size")
    precondition(stride >= width, "stride must be at least width")
    self.width = width
    self.height = height
    self.stride = stride
    self.colorSpace = colorSpace
    self.pixels = .allocate(capacity: stride * height)
    self.pixels.initialize(repeating: .zero)
  }

  deinit {
    pixels.deallocate()
  }

  /// Non-owning mutable view borrowing this surface's storage.
  public var view: SurfaceView {
    @_lifetime(&self)
    mutating get {
      let v = SurfaceView(
        unsafeBuffer: pixels, width: width, height: height, stride: stride, colorSpace: colorSpace)
      return _overrideLifetime(v, mutating: &self)
    }
  }

  /// Runs `body` with a mutable `SurfaceView` borrowing this surface's storage.
  public mutating func withView<R, E: Error>(
    _ body: (inout SurfaceView) throws(E) -> R
  ) throws(E) -> R {
    var v = view
    return try body(&v)
  }

  public mutating func clear(to color: Color = .transparent) {
    var v = view
    v.clear(to: color)
  }

  #if ImageIO
    public func save(to path: String) throws {
      try writePng(
        pixels: UnsafeBufferPointer(pixels), width: width, height: height, stride: stride,
        colorSpace: colorSpace, to: path)
    }
  #endif

  /// Moves this surface's pixel buffer into an immutable `Image` with zero copying.
  public consuming func intoImage(isOpaque: Bool? = nil) -> Image {
    let buf = pixels
    let w = width
    let h = height
    let s = stride
    let cs = colorSpace
    discard self
    return Image(
      takingOwnershipOf: buf, width: w, height: h, stride: s, colorSpace: cs, isOpaque: isOpaque)
  }

  /// Copies this surface's pixels into an immutable `Image`, keeping `self` mutable.
  public func snapshot(isOpaque: Bool? = nil) -> Image {
    Image(
      copying: pixels.span, width: width, height: height, stride: stride, colorSpace: colorSpace,
      isOpaque: isOpaque)
  }
}
