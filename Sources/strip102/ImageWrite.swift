#if ImageIO
  import Cstb

  public struct ImageWriteError: Error, Sendable {
    public let path: String
  }

  /// Writes the canvas as a PNG via stb_image_write, keeping the alpha channel, so the AA living
  /// in partial coverage makes it into the file.
  ///
  /// The canvas stores premultiplied float; PNG wants straight RGBA8, so this is where the
  /// unpremultiply and the quantization happen — once per image rather than once per blend.
  func writePng(
    pixels: UnsafeBufferPointer<Pixel>, width: Int, height: Int, stride: Int? = nil,
    to filename: String
  ) throws {
    let stride = stride ?? width
    precondition(
      stride >= width && (height == 0 || pixels.count >= (height - 1) * stride + width),
      "pixel buffer smaller than the image")

    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    for y in 0..<height {
      for x in 0..<width {
        let pixel = pixels[y * stride + x]
        let alpha = pixel.w
        guard alpha > 0 else { continue }

        // straight = premultiplied / alpha
        let working = unpack(pixel)
        let scale = 255 / working.w
        let straight = packBytes(working * PixelF(scale, scale, scale, 1))

        let dst = (y * width + x) * 4
        bytes[dst + 0] = straight.x
        bytes[dst + 1] = straight.y
        bytes[dst + 2] = straight.z
        bytes[dst + 3] = straight.w
      }
    }

    let status = stbi_write_png(
      filename, Int32(width), Int32(height), 4, bytes, Int32(width * 4))
    guard status != 0 else {
      throw ImageWriteError(path: filename)
    }
  }
#endif
