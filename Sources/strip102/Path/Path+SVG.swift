import Cnanosvg

public struct SVGError: Error, Sendable {
  public let path: String
}

/// A parsed SVG: its intrinsic size and filled/stroked shapes in paint order.
public struct SVG: Sendable {
  public let width: Float
  public let height: Float
  public let shapes: [(path: Path, color: Color, style: DrawStyle)]

  public init(contentsOfFile filename: String) throws {
    guard let image = nsvgParseFromFile(filename, "px", 96) else {
      throw SVGError(path: filename)
    }
    defer { nsvgDelete(image) }

    self.width = image.pointee.width
    self.height = image.pointee.height
    self.shapes = svgDrawList(image)
  }

  /// Appends all parsed fill and stroke ops into `recording`.
  public func record(into recording: inout Recording, transform: Affine = .identity) {
    for (path, color, style) in shapes {
      switch style {
      case .fill(let rule):
        recording.fill(path, color: color, transform: transform, fillRule: rule)
      case .stroke(let stroke):
        recording.stroke(path, color: color, style: stroke, transform: transform)
      }
    }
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

    for (path, color, style) in shapes {
      switch style {
      case .fill(let rule):
        canvas.fill(path, color: color, fillRule: rule)
      case .stroke(let stroke):
        canvas.stroke(path, color: color, style: stroke)
      }
    }
    canvas.render(into: &surface)

    return surface
  }
}

/// Decodes a nanosvg `0xAABBGGRR` color into `Color`.
private func decodeNsvgColor(_ rawColor: UInt32) -> Color {
  let r = (rawColor >> 0) & 0xFF
  let g = (rawColor >> 8) & 0xFF
  let b = (rawColor >> 16) & 0xFF
  return Color(hex: (r << 16) | (g << 8) | b)
}

/// Converts the parsed SVG's shapes into `(path, color, style)` draw ops in paint order.
private func svgDrawList(
  _ image: UnsafeMutablePointer<NSVGimage>, verbose: Bool = false
) -> [(path: Path, color: Color, style: DrawStyle)] {
  var list: [(path: Path, color: Color, style: DrawStyle)] = []
  var shape = image.pointee.shapes
  var index = 0

  while let s = shape {
    let sp = s.pointee
    let hasFill = sp.fill.type != NSVG_PAINT_NONE.rawValue
    let hasStroke = sp.stroke.type != NSVG_PAINT_NONE.rawValue && sp.strokeWidth > 0

    if (sp.flags & UInt8(NSVG_FLAGS_VISIBLE.rawValue)) != 0 && (hasFill || hasStroke) {
      var built = Path()
      var path = sp.paths
      while let p = path {
        let npts = Int(p.pointee.npts)
        if npts > 0, let pts = p.pointee.pts {
          built.operations.reserveCapacity(built.operations.count + (npts - 1) / 3 + 2)
          built.move(to: Point(pts[0], pts[1]))
          if npts > 1 {
            for i in stride(from: 0, to: npts - 1, by: 3) {
              let c = pts + i * 2
              built.cubic(
                to: Point(c[6], c[7]),
                control1: Point(c[2], c[3]),
                control2: Point(c[4], c[5])
              )
            }
          }
          if p.pointee.closed != 0 {
            built.close()
          }
        }
        path = p.pointee.next
      }

      if !built.operations.isEmpty {
        if hasFill {
          let fillColor = decodeNsvgColor(sp.fill.color)
          let rule: FillRule =
            sp.fillRule == Int8(NSVG_FILLRULE_EVENODD.rawValue) ? .evenOdd : .nonZero
          if verbose {
            print("shape: \(index), fill \(fillColor)")
          }
          list.append((built, fillColor, .fill(rule)))
        }

        if hasStroke {
          let strokeColor = decodeNsvgColor(sp.stroke.color)
          let cap: LineCap =
            switch Int32(sp.strokeLineCap) {
            case Int32(NSVG_CAP_ROUND.rawValue): .round
            case Int32(NSVG_CAP_SQUARE.rawValue): .square
            default: .butt
            }
          let join: LineJoin =
            switch Int32(sp.strokeLineJoin) {
            case Int32(NSVG_JOIN_ROUND.rawValue): .round
            case Int32(NSVG_JOIN_BEVEL.rawValue): .bevel
            default: .miter
            }
          let stroke = Stroke(
            width: sp.strokeWidth,
            cap: cap,
            join: join,
            miterLimit: sp.miterLimit > 0 ? sp.miterLimit : 4.0
          )
          if verbose {
            print("shape: \(index), stroke \(strokeColor) w=\(stroke.width)")
          }
          list.append((built, strokeColor, .stroke(stroke)))
        }
      }
    }

    shape = sp.next
    index += 1
  }

  return list
}
