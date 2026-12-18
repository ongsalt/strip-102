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
