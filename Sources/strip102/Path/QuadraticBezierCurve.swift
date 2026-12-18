
public struct QuadraticBezierCurve: Sendable, Equatable {
  public var start: Point
  public var control: Point
  public var end: Point

  public init(start: Point, control: Point, end: Point) {
    self.start = start
    self.control = control
    self.end = end
  }

  /// de Casteljau split into two curves meeting at `sample(t)`
  public func split(at t: Float) -> (QuadraticBezierCurve, QuadraticBezierCurve) {
    let a = start.lerp(to: control, t)
    let b = control.lerp(to: end, t)
    let mid = a.lerp(to: b, t)

    return (
      QuadraticBezierCurve(start: start, control: a, end: mid),
      QuadraticBezierCurve(start: mid, control: b, end: end)
    )
  }

  /// distance of the control point to the chord start..end is within `tolerance`
  public func isFlat(tolerance: Float) -> Bool {
    let chord = end - start
    let arm = control - start

    let cross = chord.cross(arm)
    return tolerance * tolerance * chord.lengthSquared >= cross * cross
  }

  /// polyline of `segments + 1` points sampled at even `t`
  public func flattenUniform(segments: Int) -> [Point] {
    let segments = max(segments, 1)
    return (0...segments).map { sample(Float($0) / Float(segments)) }
  }

  /// polyline that stays within `tolerance` of the curve
  public func flattenRecursiveSubdivision(tolerance: Float) -> [Point] {
    var points = [start]
    flatten(into: &points, tolerance: tolerance)
    return points
  }
}

extension QuadraticBezierCurve: Curve {
  public func sample(_ t: Float) -> Point {
    let a = start.lerp(to: control, t)
    let b = control.lerp(to: end, t)
    return a.lerp(to: b, t)
  }

  public func reversed() -> QuadraticBezierCurve {
    QuadraticBezierCurve(start: end, control: control, end: start)
  }

  public func transformed(by transform: Affine) -> QuadraticBezierCurve {
    QuadraticBezierCurve(
      start: transform.apply(start),
      control: transform.apply(control),
      end: transform.apply(end))
  }

  /// appends every point after `start`, so the caller can chain segments without duplicating joints
  public func flatten(into output: inout some Writer<Point> & ~Copyable, tolerance: Float) {
    func walk(
      _ curve: QuadraticBezierCurve,
      _ depth: Int,
      into output: inout some Writer<Point> & ~Copyable
    ) {
      if curve.isFlat(tolerance: tolerance) || depth >= maxSubdivisionDepth {
        output.append(curve.end)
        return
      }

      let (left, right) = curve.split(at: 0.5)
      walk(left, depth + 1, into: &output)
      walk(right, depth + 1, into: &output)
    }

    walk(self, 0, into: &output)
  }
}

