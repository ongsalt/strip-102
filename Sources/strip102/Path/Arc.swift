import Foundation // for math function

/// An elliptical arc stored as a center and two axis vectors instead of a radius, so it stays
/// closed under affine transforms: `P(θ) = center + cos(θ) * xAxis + sin(θ) * yAxis`.
/// The sweep direction follows the sign of `endAngle - startAngle`.
public struct Arc: Sendable, Equatable {
  public var center: Point
  /// vector from `center` to the point at angle 0
  public var xAxis: Point
  /// vector from `center` to the point at angle π/2
  public var yAxis: Point
  public var startAngle: Float
  public var endAngle: Float

  public init(center: Point, xAxis: Point, yAxis: Point, startAngle: Float, endAngle: Float) {
    self.center = center
    self.xAxis = xAxis
    self.yAxis = yAxis
    self.startAngle = startAngle
    self.endAngle = endAngle
  }

  /// circular arc
  public init(center: Point, radius: Float, startAngle: Angle, endAngle: Angle) {
    self.init(
      center: center,
      xAxis: Point(radius, 0),
      yAxis: Point(0, radius),
      startAngle: startAngle.radians,
      endAngle: endAngle.radians)
  }

  /// polyline that stays within `tolerance` of the arc
  public func flattenUniform(tolerance: Float) -> [Point] {
    var points = [start]
    flatten(into: &points, tolerance: tolerance)
    return points
  }
}

extension Arc: Curve {
  public var start: Point { sample(0) }
  public var end: Point { sample(1) }

  public func sample(_ t: Float) -> Point {
    let angle = startAngle + (endAngle - startAngle) * t
    return center + cos(angle) * xAxis + sin(angle) * yAxis
  }

  public func reversed() -> Arc {
    Arc(center: center, xAxis: xAxis, yAxis: yAxis, startAngle: endAngle, endAngle: startAngle)
  }

  public func transformed(by transform: Affine) -> Arc {
    Arc(
      center: transform.apply(center),
      xAxis: transform.applyVector(xAxis),
      yAxis: transform.applyVector(yAxis),
      startAngle: startAngle,
      endAngle: endAngle)
  }

  /// appends every point after `start`, so the caller can chain segments without duplicating joints
  public func flatten(into output: inout some Writer<Point> & ~Copyable, tolerance: Float) {
    // every point sits within sqrt(|xAxis|² + |yAxis|²) of the center, even when the axes
    // are sheared (Cauchy-Schwarz on cos·xAxis + sin·yAxis)
    let radius = (xAxis.lengthSquared + yAxis.lengthSquared).squareRoot()
    let sweep = abs(endAngle - startAngle)

    var steps = 1
    if radius > tolerance {
      // a chord spanning dθ sags r * (1 - cos(dθ / 2)) below the arc
      let maxStep = 2 * acos(1 - tolerance / radius)
      steps = max(Int((sweep / maxStep).rounded(.up)), 1)
    }

    for i in 1...steps {
      output.append(sample(Float(i) / Float(steps)))
    }
  }
}

