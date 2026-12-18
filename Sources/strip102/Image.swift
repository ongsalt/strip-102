#if ImageIO
  import Cstb

  public struct ImageReadError: Error, Sendable {
    public let path: String
    public let reason: String
  }
#endif

/// Alpha representation of raw RGBA8 input bytes.
public enum AlphaMode: Sendable, Equatable {
  /// Unpremultiplied RGB (standard PNG/image-file format); premultiplied on ingestion.
  case straight
  /// Already premultiplied RGB.
  case premultiplied
}

/// Immutable, `Sendable` 2D premultiplied pixel buffer for sampling (`ImageBrush`).
public struct Image: @unchecked Sendable {
  private final class Storage: @unchecked Sendable {
    let buffer: UnsafeMutableBufferPointer<Pixel>

    init(buffer: UnsafeMutableBufferPointer<Pixel>) {
      self.buffer = buffer
    }

    deinit {
      buffer.deallocate()
    }
  }

  private let storage: Storage
  /// Pointer to pixel `(0, 0)` of this image (may be offset into `storage` for cropped views).
  let baseAddress: UnsafePointer<Pixel>

  public let width: Int
  public let height: Int
  /// Row length in pixels (`stride >= width`).
  public let stride: Int
  /// Color space of the stored premultiplied pixels.
  public let colorSpace: ColorSpace
  /// True when every pixel in this image has full alpha.
  public let isOpaque: Bool

  // MARK: - Internal Ownership Initializer

  /// Takes ownership of a heap-allocated pixel buffer (e.g. moved from `Surface.intoImage()`).
  init(
    takingOwnershipOf buffer: UnsafeMutableBufferPointer<Pixel>,
    width: Int,
    height: Int,
    stride: Int,
    colorSpace: ColorSpace = .srgb,
    isOpaque: Bool? = nil
  ) {
    precondition(width > 0 && height > 0, "image must have a positive size")
    precondition(stride >= width, "stride must be at least width")
    precondition(
      buffer.count >= (height - 1) * stride + width,
      "pixel buffer smaller than the image")
    self.storage = Storage(buffer: buffer)
    self.baseAddress = UnsafePointer(buffer.baseAddress!)
    self.width = width
    self.height = height
    self.stride = stride
    self.colorSpace = colorSpace
    self.isOpaque =
      isOpaque ?? detectOpaque(base: self.baseAddress, width: width, height: height, stride: stride)
  }

  private init(
    storage: Storage,
    baseAddress: UnsafePointer<Pixel>,
    width: Int,
    height: Int,
    stride: Int,
    colorSpace: ColorSpace,
    isOpaque: Bool
  ) {
    self.storage = storage
    self.baseAddress = baseAddress
    self.width = width
    self.height = height
    self.stride = stride
    self.colorSpace = colorSpace
    self.isOpaque = isOpaque
  }

  // MARK: - Public Initializers

  /// Copies premultiplied `Pixel`s into a tightly packed immutable `Image`.
  public init(
    copying pixels: Span<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil,
    colorSpace: ColorSpace = .srgb,
    isOpaque: Bool? = nil
  ) {
    let srcStride = stride ?? width
    precondition(width > 0 && height > 0, "image must have a positive size")
    precondition(srcStride >= width, "stride must be at least width")
    precondition(
      pixels.count >= (height - 1) * srcStride + width,
      "pixel buffer smaller than the image")

    let dst = UnsafeMutableBufferPointer<Pixel>.allocate(capacity: width * height)
    let dstBase = dst.baseAddress!
    pixels.withUnsafeBufferPointer { srcBuf in
      let srcBase = srcBuf.baseAddress!
      if srcStride == width {
        dstBase.initialize(from: srcBase, count: width * height)
      } else {
        for y in 0..<height {
          (dstBase + y * width).initialize(from: srcBase + y * srcStride, count: width)
        }
      }
    }

    self.init(
      takingOwnershipOf: dst, width: width, height: height, stride: width,
      colorSpace: colorSpace, isOpaque: isOpaque)
  }

  /// Creates an `Image` from raw 8-bit RGBA bytes, premultiplying when `alphaMode == .straight`.
  public init(
    rgba8 bytes: Span<UInt8>,
    width: Int,
    height: Int,
    strideBytes: Int? = nil,
    alphaMode: AlphaMode = .straight,
    colorSpace: ColorSpace = .srgb
  ) {
    let rowBytes = width * 4
    let srcStrideBytes = strideBytes ?? rowBytes
    precondition(width > 0 && height > 0, "image must have a positive size")
    precondition(srcStrideBytes >= rowBytes, "strideBytes must be at least width * 4")
    precondition(
      bytes.count >= (height - 1) * srcStrideBytes + rowBytes,
      "byte buffer smaller than the image")

    let dst = UnsafeMutableBufferPointer<Pixel>.allocate(capacity: width * height)
    let dstBase = dst.baseAddress!
    var allOpaque = true

    bytes.withUnsafeBufferPointer { srcBuf in
      let srcBase = srcBuf.baseAddress!
      for y in 0..<height {
        let srcRow = srcBase + y * srcStrideBytes
        let dstRow = dstBase + y * width
        for x in 0..<width {
          let r8 = srcRow[x * 4 + 0]
          let g8 = srcRow[x * 4 + 1]
          let b8 = srcRow[x * 4 + 2]
          let a8 = srcRow[x * 4 + 3]
          if a8 < 255 { allOpaque = false }

          #if PixelF32
            let pixel: Pixel
            switch alphaMode {
            case .straight:
              let a = Float(a8)
              let scale = a * (1.0 / 255.0)
              pixel = PixelF(Float(r8) * scale, Float(g8) * scale, Float(b8) * scale, a)
            case .premultiplied:
              pixel = PixelF(Float(r8), Float(g8), Float(b8), Float(a8))
            }
          #else
            let pixel: Pixel
            switch alphaMode {
            case .straight:
              if a8 == 255 {
                pixel = Pixel(r8, g8, b8, 255)
              } else if a8 == 0 {
                pixel = .zero
              } else {
                let a = UInt32(a8)
                pixel = Pixel(
                  UInt8((UInt32(r8) * a + 127) / 255),
                  UInt8((UInt32(g8) * a + 127) / 255),
                  UInt8((UInt32(b8) * a + 127) / 255),
                  a8)
              }
            case .premultiplied:
              pixel = Pixel(r8, g8, b8, a8)
            }
          #endif

          (dstRow + x).initialize(to: pixel)
        }
      }
    }

    self.init(
      takingOwnershipOf: dst, width: width, height: height, stride: width,
      colorSpace: colorSpace, isOpaque: allOpaque)
  }

  #if ImageIO
    /// Loads an image file (PNG, JPEG, BMP, TGA, GIF, etc.) via `stb_image`.
    public init(contentsOfFile path: String, colorSpace: ColorSpace = .srgb) throws {
      var w: Int32 = 0
      var h: Int32 = 0
      var channels: Int32 = 0
      guard let raw = stbi_load(path, &w, &h, &channels, 4) else {
        let reason = stbi_failure_reason().map { String(cString: $0) } ?? "unknown error"
        throw ImageReadError(path: path, reason: reason)
      }
      defer { stbi_image_free(raw) }

      let width = Int(w)
      let height = Int(h)
      guard width > 0, height > 0 else {
        throw ImageReadError(path: path, reason: "invalid image dimensions (\(width)x\(height))")
      }
      let buf = UnsafeBufferPointer(start: raw, count: width * height * 4)
      self.init(
        rgba8: buf.span, width: width, height: height, alphaMode: .straight, colorSpace: colorSpace)
    }

    /// Decodes an in-memory image (PNG, JPEG, BMP, TGA, GIF, etc.) via `stb_image`.
    public init(encodedBytes bytes: Span<UInt8>, colorSpace: ColorSpace = .srgb) throws {
      var w: Int32 = 0
      var h: Int32 = 0
      var channels: Int32 = 0
      let raw: UnsafeMutablePointer<UInt8>? = bytes.withUnsafeBufferPointer { buf in
        guard let base = buf.baseAddress, buf.count > 0, buf.count <= Int(Int32.max) else {
          return nil
        }
        return stbi_load_from_memory(base, Int32(buf.count), &w, &h, &channels, 4)
      }
      guard let raw else {
        let reason = stbi_failure_reason().map { String(cString: $0) } ?? "unknown error"
        throw ImageReadError(path: "<memory>", reason: reason)
      }
      defer { stbi_image_free(raw) }

      let width = Int(w)
      let height = Int(h)
      guard width > 0, height > 0 else {
        throw ImageReadError(
          path: "<memory>", reason: "invalid image dimensions (\(width)x\(height))")
      }
      let buf = UnsafeBufferPointer(start: raw, count: width * height * 4)
      self.init(
        rgba8: buf.span, width: width, height: height, alphaMode: .straight, colorSpace: colorSpace)
    }
  #endif

  // MARK: - Geometry, Cropping & Pixel Access

  public var size: SIMD2<Float> { SIMD2(Float(width), Float(height)) }

  public var bounds: Rect { Rect(top: 0, left: 0, width: Float(width), height: Float(height)) }

  /// Returns a zero-copy sub-image sharing this image's backing pixel storage.
  public func cropped(x: Int, y: Int, width: Int, height: Int) -> Image {
    precondition(width > 0 && height > 0, "cropped image must have a positive size")
    precondition(
      x >= 0 && y >= 0 && x + width <= self.width && y + height <= self.height,
      "crop rectangle out of image bounds")
    let subBase = baseAddress + y * stride + x
    let subOpaque =
      isOpaque ? true : detectOpaque(base: subBase, width: width, height: height, stride: stride)
    return Image(
      storage: storage,
      baseAddress: subBase,
      width: width,
      height: height,
      stride: stride,
      colorSpace: colorSpace,
      isOpaque: subOpaque)
  }

  @inline(__always)
  public subscript(x: Int, y: Int) -> Pixel {
    precondition(x >= 0 && x < width && y >= 0 && y < height, "Image coordinate out of bounds")
    return baseAddress[y * stride + x]
  }

  /// Contiguous pixel span for row `y` (`width` elements long).
  @inline(__always)
  @_lifetime(borrow self)
  public func row(_ y: Int) -> Span<Pixel> {
    precondition(y >= 0 && y < height, "Image row out of bounds")
    let s = Span(
      _unsafeElements: UnsafeBufferPointer(start: baseAddress + y * stride, count: width))
    return _overrideLifetime(s, borrowing: self)
  }

  /// Copies this image into a tightly packed mutable `Surface` in the same color space.
  public func copyToSurface() -> Surface {
    let surface = Surface(width: width, height: height, colorSpace: colorSpace)
    let dstBase = surface.pixels.baseAddress!
    if stride == width {
      dstBase.update(from: baseAddress, count: width * height)
    } else {
      for y in 0..<height {
        (dstBase + y * width).update(from: baseAddress + y * stride, count: width)
      }
    }
    return surface
  }

  #if ImageIO
    /// Writes this image as a straight-alpha sRGB PNG (converting from `colorSpace` if needed).
    public func save(to path: String) throws {
      let validCount = (height - 1) * stride + width
      try writePng(
        pixels: UnsafeBufferPointer(start: baseAddress, count: validCount),
        width: width, height: height, stride: stride, colorSpace: colorSpace, to: path)
    }
  #endif
}

private func detectOpaque(
  base: UnsafePointer<Pixel>,
  width: Int,
  height: Int,
  stride: Int
) -> Bool {
  #if PixelF32
    for y in 0..<height {
      let row = base + y * stride
      for x in 0..<width {
        if row[x].w < 255.0 { return false }
      }
    }
  #else
    for y in 0..<height {
      let row = base + y * stride
      for x in 0..<width {
        if row[x].w < 255 { return false }
      }
    }
  #endif
  return true
}
