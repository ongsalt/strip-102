import Foundation

// MARK: - Path

public enum PathOperation: Sendable, Equatable {
  case move(to: Point)
  case line(to: Point)
  case quad(to: Point, control: Point)
  case cubic(to: Point, control1: Point, control2: Point)
  case arc(Arc)
  case close
}

public struct Path: Sendable, Equatable {
  public var operations: [PathOperation]
}

extension Path {
  public init() {
    self.init(operations: [])
  }

  public init(_ callback: (inout Self) -> Void) {
    self.init()
    callback(&self)
  }

  public mutating func move(to point: Point) {
    operations.append(.move(to: point))
  }

  public mutating func line(to point: Point) {
    operations.append(.line(to: point))
  }

  public mutating func quad(to point: Point, control: Point) {
    operations.append(.quad(to: point, control: control))
  }

  public mutating func cubic(to point: Point, control1: Point, control2: Point) {
    operations.append(.cubic(to: point, control1: control1, control2: control2))
  }

  /// when the pen is not already at the arc's start, a line connects them first
  public mutating func arc(center: Point, radius: Float, startAngle: Angle, endAngle: Angle) {
    operations.append(
      .arc(Arc(center: center, radius: radius, startAngle: startAngle, endAngle: endAngle)))
  }

  /// when the pen is not already at the arc's start, a line connects them first
  public mutating func arc(_ arc: Arc) {
    operations.append(.arc(arc))
  }

  public mutating func close() {
    operations.append(.close)
  }

  public func subPaths(transform: Affine = .identity) -> SubPathSequence {
    SubPathSequence(operations: operations, transform: transform)
  }

  /// Streams transformed, flattened line segments directly into `output` without allocating
  /// intermediate `SubPath` or `[Point]` buffers.
  public func writeLines(
    transform: Affine = .identity,
    tolerance: Float = defaultFlattenTolerance,
    into output: inout some Writer<Line> & ~Copyable
  ) {
    let ops = operations.span
    var currentPoint: Point = .zero
    var subPathStart: Point = .zero
    var hasSubPath = false
    var subPathHasSegments = false
    var transformedStart: Point = .zero
    var transformedCurrent: Point = .zero

    for i in ops.indices {
      switch ops[unchecked: i] {
      case .move(let point):
        if subPathHasSegments {
          if currentPoint != subPathStart {
            output.append(Line(transformedCurrent, transformedStart))
          }
          subPathHasSegments = false
        }
        currentPoint = point
        subPathStart = point
        transformedStart = transform.apply(point)
        transformedCurrent = transformedStart
        hasSubPath = true
        continue

      case .line(let point):
        if !hasSubPath {
          subPathStart = currentPoint
          transformedStart = transform.apply(currentPoint)
          transformedCurrent = transformedStart
          hasSubPath = true
        }
        let nextT = transform.apply(point)
        output.append(Line(transformedCurrent, nextT))
        currentPoint = point
        transformedCurrent = nextT
        subPathHasSegments = true

      case .quad(let point, let control):
        if !hasSubPath {
          subPathStart = currentPoint
          transformedStart = transform.apply(currentPoint)
          transformedCurrent = transformedStart
          hasSubPath = true
        }
        let nextT = transform.apply(point)
        let curve = QuadraticBezierCurve(
          start: transformedCurrent,
          control: transform.apply(control),
          end: nextT)
        transformedCurrent = flattenSegmentToLines(
          curve, from: transformedCurrent, tolerance: tolerance, into: &output)
        currentPoint = point
        subPathHasSegments = true

      case .cubic(let point, let control1, let control2):
        if !hasSubPath {
          subPathStart = currentPoint
          transformedStart = transform.apply(currentPoint)
          transformedCurrent = transformedStart
          hasSubPath = true
        }
        let nextT = transform.apply(point)
        let curve = CubicBezierCurve(
          start: transformedCurrent,
          control1: transform.apply(control1),
          control2: transform.apply(control2),
          end: nextT)
        transformedCurrent = flattenSegmentToLines(
          curve, from: transformedCurrent, tolerance: tolerance, into: &output)
        currentPoint = point
        subPathHasSegments = true

      case .arc(let arc):
        let arcStart = arc.start
        if !hasSubPath {
          subPathStart = arcStart
          currentPoint = arcStart
          transformedStart = transform.apply(arcStart)
          transformedCurrent = transformedStart
          hasSubPath = true
        } else if currentPoint != arcStart {
          let arcStartT = transform.apply(arcStart)
          output.append(Line(transformedCurrent, arcStartT))
          transformedCurrent = arcStartT
        }
        let tArc = arc.transformed(by: transform)
        transformedCurrent = flattenSegmentToLines(
          tArc, from: transformedCurrent, tolerance: tolerance, into: &output)
        currentPoint = arc.end
        subPathHasSegments = true

      case .close:
        if subPathHasSegments {
          if currentPoint != subPathStart {
            output.append(Line(transformedCurrent, transformedStart))
          }
          subPathHasSegments = false
        }
        currentPoint = subPathStart
        transformedCurrent = transformedStart
        continue
      }

      if subPathHasSegments && currentPoint == subPathStart {
        subPathHasSegments = false
      }
    }

    if subPathHasSegments && currentPoint != subPathStart {
      output.append(Line(transformedCurrent, transformedStart))
    }
  }

  public func breakIntoLines(
    transform: Affine = .identity,
    tolerance: Float = defaultFlattenTolerance
  ) -> [Line] {
    var out: [Line] = []
    out.reserveCapacity(256)
    writeLines(transform: transform, tolerance: tolerance, into: &out)
    return out
  }
}

private struct LineChainingWriter<Target: Writer<Line> & ~Copyable>: ~Copyable, Writer {
  var prev: Point
  private let target: UnsafeMutablePointer<Target>

  @inline(__always)
  init(prev: Point, target: UnsafeMutablePointer<Target>) {
    self.prev = prev
    self.target = target
  }

  @inline(__always)
  mutating func append(_ point: Point) {
    target.pointee.append(Line(prev, point))
    prev = point
  }
}

@inline(__always)
private func flattenSegmentToLines<C: Curve, W: Writer<Line> & ~Copyable>(
  _ curve: C,
  from start: Point,
  tolerance: Float,
  into output: inout W
) -> Point {
  withUnsafeMutablePointer(to: &output) { ptr in
    var chain = LineChainingWriter(prev: start, target: ptr)
    curve.flatten(into: &chain, tolerance: tolerance)
    return chain.prev
  }
}

public struct SubPath: Sendable, Equatable {
  public var segments: [PathSegment]

  public init(segments: [PathSegment] = []) {
    self.segments = segments
  }

  /// twice the signed area; sign tells whether the subpath winds clockwise or counter-clockwise
  var shoelace: Float {
    var area: Float = 0

    for segment in segments {
      area += segment.start.x * segment.end.y
      area -= segment.end.x * segment.start.y
    }

    return area
  }

  public mutating func reverse() {
    segments = segments.reversed().map { $0.reversed() }
  }

  public func reversed() -> SubPath {
    var copy = self
    copy.reverse()
    return copy
  }

  public func writeLines(
    tolerance: Float = defaultFlattenTolerance,
    into output: inout some Writer<Line> & ~Copyable
  ) {
    guard let first = segments.first else { return }
    withUnsafeMutablePointer(to: &output) { ptr in
      var chain = LineChainingWriter(prev: first.start, target: ptr)
      for segment in segments {
        segment.flatten(into: &chain, tolerance: tolerance)
      }
    }
  }

  public func lines(tolerance: Float = defaultFlattenTolerance) -> [Line] {
    var out: [Line] = []
    writeLines(tolerance: tolerance, into: &out)
    return out
  }
}

/// Walks the operation list and cuts it into resolved subpaths, transforming each segment on the
/// way out. A subpath ends on `.close`, before a `.move` once segments have been emitted, or when
/// the pen comes back to the subpath's start point. Subpaths left open are closed with a line,
/// since a fill only makes sense on a closed contour.
public struct SubPathSequence: Sequence, IteratorProtocol {
  private let operations: [PathOperation]
  private let transform: Affine
  private var index: Int = 0
  private var currentPoint: Point = .zero
  private var subPathStart: Point = .zero
  private var hasSubPath: Bool = false

  init(operations: [PathOperation], transform: Affine) {
    self.operations = operations
    self.transform = transform
  }

  public mutating func next() -> SubPath? {
    var out: [PathSegment] = []

    while index < operations.count {
      switch operations[index] {
      case .move(let point):
        if !out.isEmpty {
          if currentPoint != subPathStart {
            out.append(.line(Line(transform.apply(currentPoint), transform.apply(subPathStart))))
          }
          return SubPath(segments: out)
        }
        currentPoint = point
        subPathStart = point
        hasSubPath = true
        index += 1
        continue

      case .line(let point):
        if !hasSubPath {
          subPathStart = currentPoint
          hasSubPath = true
        }
        out.append(PathSegment.line(Line(currentPoint, point)).transformed(by: transform))
        currentPoint = point
        index += 1

      case .quad(let point, let control):
        if !hasSubPath {
          subPathStart = currentPoint
          hasSubPath = true
        }
        out.append(
          PathSegment.quadratic(
            QuadraticBezierCurve(start: currentPoint, control: control, end: point)
          ).transformed(by: transform))
        currentPoint = point
        index += 1

      case .cubic(let point, let control1, let control2):
        if !hasSubPath {
          subPathStart = currentPoint
          hasSubPath = true
        }
        out.append(
          PathSegment.cubic(
            CubicBezierCurve(
              start: currentPoint, control1: control1, control2: control2, end: point)
          ).transformed(by: transform))
        currentPoint = point
        index += 1

      case .arc(let arc):
        if !hasSubPath {
          subPathStart = arc.start
          currentPoint = arc.start
          hasSubPath = true
        } else if currentPoint != arc.start {
          out.append(PathSegment.line(Line(currentPoint, arc.start)).transformed(by: transform))
        }
        out.append(PathSegment.arc(arc).transformed(by: transform))
        currentPoint = arc.end
        index += 1

      case .close:
        index += 1
        if !out.isEmpty {
          if currentPoint != subPathStart {
            out.append(.line(Line(transform.apply(currentPoint), transform.apply(subPathStart))))
          }
          currentPoint = subPathStart
          return SubPath(segments: out)
        }
        currentPoint = subPathStart
        continue
      }

      if currentPoint == subPathStart {
        return SubPath(segments: out)
      }
    }

    guard !out.isEmpty else { return nil }
    if currentPoint != subPathStart {
      out.append(.line(Line(transform.apply(currentPoint), transform.apply(subPathStart))))
    }
    return SubPath(segments: out)
  }
}
