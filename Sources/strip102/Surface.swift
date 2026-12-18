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

  #if ImageIO
    public func save(to path: String) throws {
      try writePng(
        pixels: UnsafeBufferPointer(pixels), width: width, height: height, stride: stride, to: path)
    }
  #endif

  /// Moves this surface's pixel buffer into an immutable `Image` with zero copying.
  public consuming func intoImage(isOpaque: Bool? = nil) -> Image {
    let buf = pixels
    let w = width
    let h = height
    let s = stride
    discard self
    return Image(takingOwnershipOf: buf, width: w, height: h, stride: s, isOpaque: isOpaque)
  }

  /// Copies this surface's pixels into an immutable `Image`, keeping `self` mutable.
  public func snapshot(isOpaque: Bool? = nil) -> Image {
    Image(copying: pixels.span, width: width, height: height, stride: stride, isOpaque: isOpaque)
  }
}
