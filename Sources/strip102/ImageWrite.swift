#if ImageIO
  import Cstb

  public struct ImageWriteError: Error, Sendable {
    public let path: String
  }

  /// Writes the canvas as a straight-alpha sRGB PNG via stb_image_write, converting from
  /// `colorSpace` when needed (zero extra math when `colorSpace == .srgb`).
  func writePng(
    pixels: UnsafeBufferPointer<Pixel>,
    width: Int,
    height: Int,
    stride: Int? = nil,
    colorSpace: ColorSpace = .srgb,
    to filename: String
  ) throws {
    let stride = stride ?? width
    precondition(
      stride >= width && (height == 0 || pixels.count >= (height - 1) * stride + width),
      "pixel buffer smaller than the image")

    let isSRGB = colorSpace == .srgb
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    for y in 0..<height {
      for x in 0..<width {
        let pixel = pixels[y * stride + x]
        let alpha = pixel.w
        guard alpha > 0 else { continue }

        // straight = premultiplied / alpha
        let working = unpack(pixel)
        let straight: SIMD4<UInt8>
        if isSRGB {
          let scale = 255 / working.w
          straight = packBytes(working * PixelF(scale, scale, scale, 1))
        } else {
          let invA = 1.0 / working.w
          let srcColor = Color(
            colorSpace,
            red: working.x * invA,
            green: working.y * invA,
            blue: working.z * invA,
            alpha: working.w * (1.0 / 255.0))
          let srgb = srcColor.gamutMapped(to: .srgb)
          straight = packBytes(PixelF(srgb.red * 255, srgb.green * 255, srgb.blue * 255, working.w))
        }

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
