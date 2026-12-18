import Cnanosvg

public struct SVGError: Error, Sendable {
  public let path: String
}

/// A parsed SVG: its intrinsic size and filled shapes in paint order.
public struct SVG: Sendable {
  public let width: Float
  public let height: Float
  public let shapes: [(path: Path, color: Color)]

  public init(contentsOfFile filename: String, verbose: Bool = false) throws {
    guard let image = nsvgParseFromFile(filename, "px", 96) else {
      throw SVGError(path: filename)
    }
    defer { nsvgDelete(image) }

    self.width = image.pointee.width
    self.height = image.pointee.height
    self.shapes = svgDrawList(image, verbose: verbose)
  }

  /// Rasterizes this SVG, returning the surface holding the rendered pixels. The surface
  /// frees them when it goes out of scope.
  public func rasterize(
    scale: Float = 1.0,
    algorithm: FillAlgorithm = .default,
    threads: Int? = nil,
    colorSpace: ColorSpace = .srgb
  ) -> Surface {
    let width = Int((self.width * scale).rounded(.up))
    let height = Int((self.height * scale).rounded(.up))

    var surface = Surface(width: width, height: height, colorSpace: colorSpace)
    var canvas = Canvas(fillAlgorithm: algorithm, threads: threads)
    canvas.scale(x: scale, y: scale)

    for (path, color) in shapes {
      canvas.fill(path, color: color)
    }
    canvas.render(into: &surface)

    return surface
  }
}

/// Converts the parsed SVG's shapes into (path, color) pairs in paint order.
private func svgDrawList(
  _ image: UnsafeMutablePointer<NSVGimage>, verbose: Bool = false
) -> [(path: Path, color: Color)] {
  var list: [(path: Path, color: Color)] = []
  var shape = image.pointee.shapes
  var index = 0

  while shape != nil {
    if shape!.pointee.fill.type == NSVG_PAINT_NONE.rawValue {
      shape = shape!.pointee.next
      index += 1
      continue
    }

    // nanosvg packs color as 0xAABBGGRR, not the 0xRRGGBB our Color(hex:) expects
    let rawColor = shape!.pointee.fill.color
    let r = (rawColor >> 0) & 0xFF
    let g = (rawColor >> 8) & 0xFF
    let b = (rawColor >> 16) & 0xFF
    let color = Color(hex: (r << 16) | (g << 8) | b)
    if verbose {
      print("shape: \(index), \(color)")
    }

    var path = shape?.pointee.paths
    while path != nil {
      let npts = Int(path!.pointee.npts)
      var built = Path()
      if npts > 1, let pts = path!.pointee.pts {
        built.operations.reserveCapacity((npts - 1) / 3 + 1)
        built.move(to: Point(pts[0], pts[1]))

        // oh my fucking god
        for i in stride(from: 0, to: npts - 1, by: 3) {
          let p = pts + i * 2

          // drawCubicBez(p[0],p[1], p[2],p[3], p[4],p[5], p[6],p[7]);
          built.cubic(
            to: Point(p[6], p[7]),
            control1: Point(p[2], p[3]),
            control2: Point(p[4], p[5])
          )
          // why tf is it cubic bez
        }
      }

      list.append((built, color))
      path = path!.pointee.next
    }

    shape = shape!.pointee.next
    index += 1
  }

  return list
}
