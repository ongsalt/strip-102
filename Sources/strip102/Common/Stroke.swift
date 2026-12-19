/// Shape drawn at the open endpoints of a stroked subpath.
public enum LineCap: UInt8, Sendable, Equatable, Hashable {
  /// Flat edge flush with the endpoint (SVG default).
  case butt
  /// Semicircle of radius `width / 2` centered at the endpoint.
  case round
  /// Flat edge extended past the endpoint by `width / 2`.
  case square
}

/// Shape drawn where two segments of a stroked subpath meet.
public enum LineJoin: UInt8, Sendable, Equatable, Hashable {
  /// Sharp corner extending to the intersection of the outer edges, falling back to `bevel`
  /// when the miter length exceeds `miterLimit * width / 2` (SVG default).
  case miter
  /// Circular arc of radius `width / 2` connecting the outer edges.
  case round
  /// Straight line connecting the outer edges.
  case bevel
}

/// Stroke style parameters in user space (scaled by the active transform).
public struct Stroke: Sendable, Equatable, Hashable {
  public var width: Float
  public var cap: LineCap
  public var join: LineJoin
  public var miterLimit: Float

  public init(
    width: Float = 1.0,
    cap: LineCap = .butt,
    join: LineJoin = .miter,
    miterLimit: Float = 4.0
  ) {
    self.width = width
    self.cap = cap
    self.join = join
    self.miterLimit = miterLimit
  }

  /// Convenience preset with round caps and joins (e.g. Lucide / Feather icons).
  public static func round(width: Float = 1.0) -> Stroke {
    Stroke(width: width, cap: .round, join: .round)
  }
}

/// How a path is painted in a `DrawOp`.
public enum DrawStyle: Sendable, Equatable, Hashable {
  case fill(FillRule = .nonZero)
  case stroke(Stroke)
}
