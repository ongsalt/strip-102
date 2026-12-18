public struct CubicBezierCurve: Sendable, Equatable {
  public var start: Point
  public var control1: Point
  public var control2: Point
  public var end: Point

  public init(start: Point, control1: Point, control2: Point, end: Point) {
    self.start = start
    self.control1 = control1
    self.control2 = control2
    self.end = end
  }

  public func split(at t: Float) -> (CubicBezierCurve, CubicBezierCurve) {
    let ab = start.lerp(to: control1, t)
    let bc = control1.lerp(to: control2, t)
    let cd = control2.lerp(to: end, t)
    let abc = ab.lerp(to: bc, t)
    let bcd = bc.lerp(to: cd, t)
    let mid = abc.lerp(to: bcd, t)  // = B(t), on the curve

    return (
      CubicBezierCurve(start: start, control1: ab, control2: abc, end: mid),
      CubicBezierCurve(start: mid, control1: bcd, control2: cd, end: end)
    )
  }

  public func isFlat(tolerance: Float) -> Bool {
    let chord = end - start

    let arm1 = abs((control1 - start).cross(chord))
    let arm2 = abs((control2 - start).cross(chord))

    let cross = max(arm1, arm2)
    return tolerance * tolerance * chord.lengthSquared >= cross * cross
  }

  /// polyline that stays within `tolerance` of the curve
  public func flattenRecursiveSubdivision(tolerance: Float) -> [Point] {
    var points = [start]
    flatten(into: &points, tolerance: tolerance)
    return points
  }
}

extension CubicBezierCurve: Curve {
  public func sample(_ t: Float) -> Point {
    let a = start.lerp(to: control1, t)
    let b = control1.lerp(to: control2, t)
    let c = control2.lerp(to: end, t)

    let d = a.lerp(to: b, t)
    let e = b.lerp(to: c, t)
    return d.lerp(to: e, t)
  }

  public func reversed() -> CubicBezierCurve {
    CubicBezierCurve(start: end, control1: control2, control2: control1, end: start)
  }

  public func transformed(by transform: Affine) -> CubicBezierCurve {
    CubicBezierCurve(
      start: transform.apply(start),
      control1: transform.apply(control1),
      control2: transform.apply(control2),
      end: transform.apply(end))
  }

  /// appends every point after `start`, so the caller can chain segments without duplicating joints
  public func flatten(into output: inout some Writer<Point> & ~Copyable, tolerance: Float) {
    func walk(
      _ curve: CubicBezierCurve,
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

