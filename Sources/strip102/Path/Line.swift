
public struct Line: Sendable, Equatable {
  public var start: Point
  public var end: Point

  public init(_ start: Point, _ end: Point) {
    self.start = start
    self.end = end
  }

  public func sample(_ t: Float) -> Point {
    start.lerp(to: end, t)
  }

  public func split(atY y: Float) -> (Line, Line)? {
    let (a, b) = (start, end)
    let dy = b.y - a.y
    if dy == 0 {
      return nil
    }

    let t = (y - a.y) / dy
    if t < 0 || t > 1 {
      return nil
    }

    let p = Point(a.x + t * (b.x - a.x), y)
    return (Line(a, p), Line(p, b))
  }

  /// cell bounds, so its floor
  public var yBounds: (Int, Int) {
    (Int(min(start.y, end.y).rounded(.down)), Int(max(start.y, end.y).rounded(.down)))
  }

  /// cell bounds, so its floor
  public var xBounds: (Int, Int) {
    (Int(min(start.x, end.x).rounded(.down)), Int(max(start.x, end.x).rounded(.down)))
  }

  public var minX: Int {
    Int(min(start.x, end.x).rounded(.down))
  }

  /// -1 up, 1 down
  public var direction: Float {
    end.y > start.y ? 1 : -1
  }

  /// portion of the line inside the strip `startY...endY`, or `nil` if disjoint.
  /// keeps the original start-to-end direction, so winding is preserved.
  /// `startY` must be less than `endY`
  public func clipY(from startY: Float, to endY: Float) -> Line? {
    let (a, b) = (start, end)

    let dy = b.y - a.y
    if dy == 0 {
      // horizontal: wholly inside or wholly outside
      return (startY...endY).contains(a.y) ? self : nil
    }

    let ta = ((startY - a.y) / dy).clamped(from: 0, to: 1)
    let tb = ((endY - a.y) / dy).clamped(from: 0, to: 1)
    let (enter, exit) = ta <= tb ? (ta, tb) : (tb, ta)

    if exit <= enter {
      // both ends clamped to the same side: no overlap
      return nil
    }

    return Line(sample(enter), sample(exit))
  }

  /// `startX` must be less than `endX`
  public func clipX(from startX: Float, to endX: Float) -> Line? {
    let (a, b) = (start, end)

    let dx = b.x - a.x
    if dx == 0 {
      // vertical: wholly inside or wholly outside
      return (startX...endX).contains(a.x) ? self : nil
    }

    let ta = ((startX - a.x) / dx).clamped(from: 0, to: 1)
    let tb = ((endX - a.x) / dx).clamped(from: 0, to: 1)
    let (enter, exit) = ta <= tb ? (ta, tb) : (tb, ta)

    if exit <= enter {
      // both ends clamped to the same side: no overlap
      return nil
    }

    return Line(sample(enter), sample(exit))
  }

  public var bounds: Rect {
    Rect(
      top: min(start.y, end.y),
      left: min(start.x, end.x),
      bottom: max(start.y, end.y),
      right: max(start.x, end.x)
    )
  }

  var isPoint: Bool {
    start == end
  }

  func crop(y range: ClosedRange<Float>) -> Line {
    let dy = self.end.y - self.start.y
    if dy == 0 {
      return self
    }

    let t1 = ((range.lowerBound - self.start.y) / dy).clamped(from: 0.0, to: 1.0)
    let t2 = ((range.upperBound - self.start.y) / dy).clamped(from: 0.0, to: 1.0)

    return if start.y > end.y {
      Line(sample(t2), sample(t1))
    } else {
      Line(sample(t1), sample(t2))
    }
  }

  func crop(x range: ClosedRange<Float>) -> Line {
    let dx = self.end.x - self.start.x
    if dx == 0 {
      return self
    }

    let t1 = ((range.lowerBound - self.start.x) / dx).clamped(from: 0.0, to: 1.0)
    let t2 = ((range.upperBound - self.start.x) / dx).clamped(from: 0.0, to: 1.0)

    return if start.x > end.x {
      Line(sample(t2), sample(t1))
    } else {
      Line(sample(t1), sample(t2))
    }
  }
}
