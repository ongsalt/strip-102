import Foundation

// MARK: - Curves
// MARK: - Line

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
    case .line(let line):
      .line(Line(line.end, line.start))
    case .quadratic(let curve):
      .quadratic(
        QuadraticBezierCurve(start: curve.end, control: curve.control, end: curve.start))
    case .cubic(let curve):
      .cubic(
        CubicBezierCurve(
          start: curve.end, control1: curve.control2, control2: curve.control1, end: curve.start))
    case .arc(let arc):
      .arc(arc.reversed())
    }
  }

  public func transformed(by transform: Affine) -> PathSegment {
    switch self {
    case .line(let line):
      .line(Line(transform.apply(line.start), transform.apply(line.end)))
    case .quadratic(let curve):
      .quadratic(
        QuadraticBezierCurve(
          start: transform.apply(curve.start),
          control: transform.apply(curve.control),
          end: transform.apply(curve.end)))
    case .cubic(let curve):
      .cubic(
        CubicBezierCurve(
          start: transform.apply(curve.start),
          control1: transform.apply(curve.control1),
          control2: transform.apply(curve.control2),
          end: transform.apply(curve.end)))
    case .arc(let arc):
      .arc(arc.transformed(by: transform))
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
