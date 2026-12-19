import Foundation

/// Any geometry that can be converted into a `Path` (used as the universal fallback when a
/// rasterizer has no specialized fast path for a shape).
public protocol PathConvertible {
  func makePath() -> Path
}

/// Any geometry accepted directly by `Recording` and `Canvas` `fill` / `stroke` methods.
public protocol ShapeConvertible: PathConvertible {
  var asShape: Shape { get }
}

extension Path: ShapeConvertible {
  @inline(__always)
  public init(_ geometry: some PathConvertible) {
    self = geometry.makePath()
  }

  @inline(__always)
  public func makePath() -> Path { self }

  @inline(__always)
  public var asShape: Shape { .path(self) }
}

/// Corner curve style for a `RoundedRect`.
public enum CornerStyle: UInt8, Sendable, Equatable, Hashable {
  /// Standard circular quarter-arc corners (CSS `border-radius`).
  case circular
  /// Curvature-continuous squircle corners (Apple `CALayerCornerCurve.continuous` / Figma smoothing).
  case continuous
}

/// Four corner radii for a `RoundedRect`.
public struct CornerRadii: Sendable, Equatable, Hashable {
  public static let zero = CornerRadii(all: 0)

  public var topLeft: Float
  public var topRight: Float
  public var bottomRight: Float
  public var bottomLeft: Float

  public init(all radius: Float) {
    self.topLeft = radius
    self.topRight = radius
    self.bottomRight = radius
    self.bottomLeft = radius
  }

  public init(topLeft: Float = 0, topRight: Float = 0, bottomRight: Float = 0, bottomLeft: Float = 0)
  {
    self.topLeft = topLeft
    self.topRight = topRight
    self.bottomRight = bottomRight
    self.bottomLeft = bottomLeft
  }

  public var isZero: Bool {
    topLeft <= 0 && topRight <= 0 && bottomRight <= 0 && bottomLeft <= 0
  }
}

/// Axis-aligned rectangle with per-corner radii and corner curve style.
public struct RoundedRect: Sendable, Equatable {
  public var rect: Rect
  public var radii: CornerRadii
  public var style: CornerStyle

  public init(_ rect: Rect, radii: CornerRadii, style: CornerStyle = .circular) {
    self.rect = rect
    self.radii = radii
    self.style = style
  }

  public init(_ rect: Rect, radius: Float, style: CornerStyle = .circular) {
    self.rect = rect
    self.radii = CornerRadii(all: radius)
    self.style = style
  }

  public init(
    x: Float, y: Float, width: Float, height: Float, radius: Float,
    style: CornerStyle = .circular
  ) {
    self.rect = Rect(top: y, left: x, width: width, height: height)
    self.radii = CornerRadii(all: radius)
    self.style = style
  }
}

/// Circle defined by center and radius.
public struct Circle: Sendable, Equatable {
  public var center: Point
  public var radius: Float

  public init(center: Point, radius: Float) {
    self.center = center
    self.radius = radius
  }
}

/// Axis-aligned ellipse defined by center and x/y radii.
public struct Ellipse: Sendable, Equatable {
  public var center: Point
  public var radiusX: Float
  public var radiusY: Float

  public init(center: Point, radiusX: Float, radiusY: Float) {
    self.center = center
    self.radiusX = radiusX
    self.radiusY = radiusY
  }

  public init(in rect: Rect) {
    self.center = rect.center
    self.radiusX = rect.width * 0.5
    self.radiusY = rect.height * 0.5
  }
}

/// Drawable geometry stored in a `DrawOp`.
/// Simple primitives are kept structured so backends can dispatch specialized fast paths while
/// falling back to `makePath()` when no fast path applies.
public enum Shape: Sendable, Equatable {
  case path(Path)
  case rect(Rect)
  case roundedRect(RoundedRect)
  case circle(Circle)
  case ellipse(Ellipse)
  case line(start: Point, end: Point)
}

// MARK: - PathConvertible Conformances

/// Standard cubic Bezier kappa for a 90-degree circular arc: `4 * (sqrt(2) - 1) / 3`.
private let quarterArcKappa: Float = 0.55228475

extension Rect: ShapeConvertible {
  @inline(__always)
  public var asShape: Shape { .rect(self) }

  public func makePath() -> Path {
    guard width > 0, height > 0 else { return Path() }
    var path = Path()
    path.operations.reserveCapacity(5)
    path.move(to: Point(left, top))
    path.line(to: Point(right, top))
    path.line(to: Point(right, bottom))
    path.line(to: Point(left, bottom))
    path.close()
    return path
  }
}

extension RoundedRect: ShapeConvertible {
  @inline(__always)
  public var asShape: Shape { .roundedRect(self) }

  public func makePath() -> Path {
    let w = rect.width
    let h = rect.height
    guard w > 0, h > 0 else { return Path() }
    if radii.isZero { return rect.makePath() }

    // Clamp & scale corner radii per CSS/SVG spec so adjacent corners never overlap.
    var tl = max(0, radii.topLeft)
    var tr = max(0, radii.topRight)
    var br = max(0, radii.bottomRight)
    var bl = max(0, radii.bottomLeft)
    var scale: Float = 1.0
    if tl + tr > w { scale = min(scale, w / (tl + tr)) }
    if bl + br > w { scale = min(scale, w / (bl + br)) }
    if tl + bl > h { scale = min(scale, h / (tl + bl)) }
    if tr + br > h { scale = min(scale, h / (tr + br)) }
    tl *= scale
    tr *= scale
    br *= scale
    bl *= scale

    switch style {
    case .circular:
      return buildCircularPath(tl: tl, tr: tr, br: br, bl: bl)
    case .continuous:
      return buildContinuousPath(tl: tl, tr: tr, br: br, bl: bl)
    }
  }

  private func buildCircularPath(tl: Float, tr: Float, br: Float, bl: Float) -> Path {
    let l = rect.left
    let t = rect.top
    let r = rect.right
    let b = rect.bottom
    let k = quarterArcKappa

    var path = Path()
    path.operations.reserveCapacity(10)
    path.move(to: Point(l + tl, t))
    path.line(to: Point(r - tr, t))
    if tr > 0 {
      path.cubic(
        to: Point(r, t + tr),
        control1: Point(r - tr + tr * k, t),
        control2: Point(r, t + tr - tr * k))
    }
    path.line(to: Point(r, b - br))
    if br > 0 {
      path.cubic(
        to: Point(r - br, b),
        control1: Point(r, b - br + br * k),
        control2: Point(r - br + br * k, b))
    }
    path.line(to: Point(l + bl, b))
    if bl > 0 {
      path.cubic(
        to: Point(l, b - bl),
        control1: Point(l + bl - bl * k, b),
        control2: Point(l, b - bl + bl * k))
    }
    path.line(to: Point(l, t + tl))
    if tl > 0 {
      path.cubic(
        to: Point(l + tl, t),
        control1: Point(l, t + tl - tl * k),
        control2: Point(l + tl - tl * k, t))
    }
    path.close()
    return path
  }

  /// Builds a G2-smooth continuous-corner rounded rect (Apple/Figma squircle style): each corner
  /// consists of two curvature-ramping cubic shoulders (zero normal curvature at the straight edge)
  /// flanking a central circular arc, smoothly falling back to circular as radius approaches half
  /// the available edge length.
  private func buildContinuousPath(tl: Float, tr: Float, br: Float, bl: Float) -> Path {
    let l = rect.left
    let t = rect.top
    let r = rect.right
    let b = rect.bottom
    let w = rect.width
    let h = rect.height

    // iOS/Figma continuous corner target extension factor (~1.528665 * r at smoothing = 0.6).
    let targetSmoothing: Float = 0.6
    let extFactor: Float = 0.52866483

    // Compute per-corner effective smoothing so adjacent extended arms never overlap on an edge.
    func cornerParams(_ rad: Float, maxHoriz: Float, maxVert: Float) -> (arm: Float, s: Float) {
      guard rad > 0 else { return (0, 0) }
      let maxArm = min(maxHoriz, maxVert)
      let fullArm = rad * (1.0 + extFactor * targetSmoothing)
      if fullArm <= maxArm {
        return (fullArm, targetSmoothing)
      }
      let clampedArm = max(rad, maxArm)
      let s = max(0, (clampedArm / rad - 1.0) / extFactor)
      return (clampedArm, s)
    }

    // Budget each edge proportionally between its two corners.
    func edgeBudget(_ a: Float, _ b: Float, total: Float) -> (Float, Float) {
      let sum = a + b
      guard sum > 0 else { return (total * 0.5, total * 0.5) }
      return (total * (a / sum), total * (b / sum))
    }

    let (topL, topR) = edgeBudget(tl, tr, total: w)
    let (botL, botR) = edgeBudget(bl, br, total: w)
    let (leftT, leftB) = edgeBudget(tl, bl, total: h)
    let (rightT, rightB) = edgeBudget(tr, br, total: h)

    let pTL = cornerParams(tl, maxHoriz: topL, maxVert: leftT)
    let pTR = cornerParams(tr, maxHoriz: topR, maxVert: rightT)
    let pBR = cornerParams(br, maxHoriz: botR, maxVert: rightB)
    let pBL = cornerParams(bl, maxHoriz: botL, maxVert: leftB)

    // Emits one corner at `vertex` entering from `vertex + u * arm` and leaving at `vertex + v * arm`,
    // where `u` and `v` are orthonormal vectors pointing back along the incoming and outgoing edges.
    func emitCorner(
      into path: inout Path,
      vertex: Point,
      u: Point,
      v: Point,
      radius rad: Float,
      arm: Float,
      smoothing s: Float
    ) {
      guard rad > 0 else { return }
      @inline(__always)
      func pt(_ du: Float, _ dv: Float) -> Point {
        vertex + u * du + v * dv
      }

      if s <= 1e-4 {
        let k = quarterArcKappa * rad
        path.cubic(to: pt(0, rad), control1: pt(rad - k, 0), control2: pt(0, rad - k))
        return
      }

      let beta = (Float.pi * 0.25) * s
      let sinB = sin(beta)
      let cosB = cos(beta)
      let p1u = rad * (1.0 - sinB)
      let p1v = rad * (1.0 - cosB)
      // Intersection of the arc tangent at P1 with the incoming edge (v = 0).
      let q = p1u + rad * tan(beta * 0.5) * cosB
      let mid = (arm + q) * 0.5

      // Shoulder 1: straight edge (arm, 0) -> arc start (p1u, p1v).
      path.cubic(to: pt(p1u, p1v), control1: pt(mid, 0), control2: pt(q, 0))

      // Central circular arc from (p1u, p1v) to its mirror (p1v, p1u).
      let arcAngle = Float.pi * 0.5 - 2.0 * beta
      let kArc = (4.0 / 3.0) * tan(arcAngle * 0.25) * rad
      path.cubic(
        to: pt(p1v, p1u),
        control1: pt(p1u - cosB * kArc, p1v + sinB * kArc),
        control2: pt(p1v + sinB * kArc, p1u - cosB * kArc))

      // Shoulder 2: arc end (p1v, p1u) -> outgoing straight edge (0, arm).
      path.cubic(to: pt(0, arm), control1: pt(0, q), control2: pt(0, mid))
    }

    var path = Path()
    path.operations.reserveCapacity(18)
    path.move(to: Point(l + pTL.arm, t))

    // Top edge -> Top-right corner
    path.line(to: Point(r - pTR.arm, t))
    emitCorner(
      into: &path, vertex: Point(r, t), u: Point(-1, 0), v: Point(0, 1),
      radius: tr, arm: pTR.arm, smoothing: pTR.s)

    // Right edge -> Bottom-right corner
    path.line(to: Point(r, b - pBR.arm))
    emitCorner(
      into: &path, vertex: Point(r, b), u: Point(0, -1), v: Point(-1, 0),
      radius: br, arm: pBR.arm, smoothing: pBR.s)

    // Bottom edge -> Bottom-left corner
    path.line(to: Point(l + pBL.arm, b))
    emitCorner(
      into: &path, vertex: Point(l, b), u: Point(1, 0), v: Point(0, -1),
      radius: bl, arm: pBL.arm, smoothing: pBL.s)

    // Left edge -> Top-left corner
    path.line(to: Point(l, t + pTL.arm))
    emitCorner(
      into: &path, vertex: Point(l, t), u: Point(0, 1), v: Point(1, 0),
      radius: tl, arm: pTL.arm, smoothing: pTL.s)

    path.close()
    return path
  }
}

extension Ellipse: ShapeConvertible {
  @inline(__always)
  public var asShape: Shape { .ellipse(self) }

  public func makePath() -> Path {
    guard radiusX > 0, radiusY > 0 else { return Path() }
    let cx = center.x
    let cy = center.y
    let rx = radiusX
    let ry = radiusY
    let kx = rx * quarterArcKappa
    let ky = ry * quarterArcKappa

    var path = Path()
    path.operations.reserveCapacity(6)
    path.move(to: Point(cx + rx, cy))
    path.cubic(
      to: Point(cx, cy + ry),
      control1: Point(cx + rx, cy + ky),
      control2: Point(cx + kx, cy + ry))
    path.cubic(
      to: Point(cx - rx, cy),
      control1: Point(cx - kx, cy + ry),
      control2: Point(cx - rx, cy + ky))
    path.cubic(
      to: Point(cx, cy - ry),
      control1: Point(cx - rx, cy - ky),
      control2: Point(cx - kx, cy - ry))
    path.cubic(
      to: Point(cx + rx, cy),
      control1: Point(cx + kx, cy - ry),
      control2: Point(cx + rx, cy - ky))
    path.close()
    return path
  }
}

extension Circle: ShapeConvertible {
  @inline(__always)
  public var asShape: Shape { .circle(self) }

  public func makePath() -> Path {
    Ellipse(center: center, radiusX: radius, radiusY: radius).makePath()
  }
}

extension Line: ShapeConvertible {
  @inline(__always)
  public var asShape: Shape { .line(start: start, end: end) }

  public func makePath() -> Path {
    var path = Path()
    path.operations.reserveCapacity(2)
    path.move(to: start)
    path.line(to: end)
    return path
  }
}

extension Shape: ShapeConvertible {
  @inline(__always)
  public var asShape: Shape { self }

  /// Converts any shape into an equivalent `Path` (returns `.path` as-is).
  public func makePath() -> Path {
    switch self {
    case .path(let path):
      return path
    case .rect(let rect):
      return rect.makePath()
    case .roundedRect(let rrect):
      return rrect.makePath()
    case .circle(let circle):
      return circle.makePath()
    case .ellipse(let ellipse):
      return ellipse.makePath()
    case .line(let start, let end):
      return Line(start, end).makePath()
    }
  }

  /// Streams flattened outline `Line`s for this shape under `style`, falling back to `makePath()`.
  public func writeLines(
    style: DrawStyle,
    transform: Affine = .identity,
    tolerance: Float = defaultFlattenTolerance,
    into output: inout some Writer<Line> & ~Copyable
  ) {
    switch self {
    case .path(let path):
      path.writeLines(style: style, transform: transform, tolerance: tolerance, into: &output)
    default:
      makePath().writeLines(style: style, transform: transform, tolerance: tolerance, into: &output)
    }
  }
}
