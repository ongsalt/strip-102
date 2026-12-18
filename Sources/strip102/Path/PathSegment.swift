import Foundation

// MARK: - Curves

public protocol Curve: Sendable, Equatable {
  var start: Point { get }
  var end: Point { get }

  func sample(_ t: Float) -> Point
  func reversed() -> Self
  func transformed(by transform: Affine) -> Self
  /// appends every point after `start`, so the caller can chain segments without duplicating joints
  func writeFlattened(tolerance: Float, into output: inout [Point])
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

  public func writeLines(tolerance: Float, into output: inout [Line]) {
    switch self {
    case .line(let line):
      output.append(line)
    case .quadratic(let curve):
      var points = [curve.start]
      curve.writeFlattened(tolerance: tolerance, into: &points)
      appendLines(points, into: &output)
    case .cubic(let curve):
      var points = [curve.start]
      curve.writeFlattened(tolerance: tolerance, into: &points)
      appendLines(points, into: &output)
    case .arc(let arc):
      var points = [arc.start]
      arc.writeFlattened(tolerance: tolerance, into: &points)
      appendLines(points, into: &output)
    }
  }

  private func appendLines(_ points: [Point], into output: inout [Line]) {
    var current = points[0]
    for point in points.dropFirst() {
      output.append(Line(current, point))
      current = point
    }
  }
}
