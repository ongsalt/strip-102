import Foundation

// MARK: - Curves

public protocol Curve: Sendable, Equatable {
  var start: Point { get }
  var end: Point { get }

  func sample(_ t: Float) -> Point
  func reversed() -> Self
  func transformed(by transform: Affine) -> Self
  /// appends every point after `start`, so the caller can chain segments without duplicating joints
  func flatten(into output: inout some Writer<Point> & ~Copyable, tolerance: Float)
}

/// a cusp keeps failing the flatness test even as the chord shrinks to nothing, so cap the recursion
let maxSubdivisionDepth = 20

public let defaultFlattenTolerance: Float = 0.1

// MARK: - Segments

public enum PathSegment: Sendable, Equatable {
  case line(Line)
  case quadratic(QuadraticBezierCurve)
  case cubic(CubicBezierCurve)
  case arc(Arc)
}

extension PathSegment: Curve {
  public var start: Point {
    switch self {
    case .line(let line): line.start
    case .quadratic(let curve): curve.start
    case .cubic(let curve): curve.start
    case .arc(let arc): arc.start
    }
  }

  public var end: Point {
    switch self {
    case .line(let line): line.end
    case .quadratic(let curve): curve.end
    case .cubic(let curve): curve.end
    case .arc(let arc): arc.end
    }
  }

  public func sample(_ t: Float) -> Point {
    switch self {
    case .line(let line): line.sample(t)
    case .quadratic(let curve): curve.sample(t)
    case .cubic(let curve): curve.sample(t)
    case .arc(let arc): arc.sample(t)
    }
  }

  public func reversed() -> PathSegment {
    switch self {
    case .line(let line): .line(line.reversed())
    case .quadratic(let curve): .quadratic(curve.reversed())
    case .cubic(let curve): .cubic(curve.reversed())
    case .arc(let arc): .arc(arc.reversed())
    }
  }

  public func transformed(by transform: Affine) -> PathSegment {
    switch self {
    case .line(let line): .line(line.transformed(by: transform))
    case .quadratic(let curve): .quadratic(curve.transformed(by: transform))
    case .cubic(let curve): .cubic(curve.transformed(by: transform))
    case .arc(let arc): .arc(arc.transformed(by: transform))
    }
  }

  public func flatten(into output: inout some Writer<Point> & ~Copyable, tolerance: Float) {
    switch self {
    case .line(let line): line.flatten(into: &output, tolerance: tolerance)
    case .quadratic(let curve): curve.flatten(into: &output, tolerance: tolerance)
    case .cubic(let curve): curve.flatten(into: &output, tolerance: tolerance)
    case .arc(let arc): arc.flatten(into: &output, tolerance: tolerance)
    }
  }
}
