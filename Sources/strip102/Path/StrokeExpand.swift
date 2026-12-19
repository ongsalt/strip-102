import Foundation

extension Path {
  /// Streams transformed, flattened line segments for either a fill or a stroke directly into `output`.
  public func writeLines(
    style: DrawStyle,
    transform: Affine = .identity,
    tolerance: Float = defaultFlattenTolerance,
    into output: inout some Writer<Line> & ~Copyable
  ) {
    switch style {
    case .fill:
      writeLines(transform: transform, tolerance: tolerance, into: &output)
    case .stroke(let stroke):
      writeStrokedLines(stroke: stroke, transform: transform, tolerance: tolerance, into: &output)
    }
  }

  /// Expands `self` into closed stroke-outline line segments in transformed space and streams them
  /// directly into `output`, ready for `nonZero` fill rasterization.
  public func writeStrokedLines(
    stroke: Stroke,
    transform: Affine = .identity,
    tolerance: Float = defaultFlattenTolerance,
    into output: inout some Writer<Line> & ~Copyable
  ) {
    guard stroke.width > 0 else { return }
    let halfWidth = stroke.width * 0.5
    let maxScale = max(
      max(hypot(transform.col0.x, transform.col0.y), hypot(transform.col1.x, transform.col1.y)),
      1e-4)
    let localTol = max(tolerance / maxScale, 1e-4)

    let ops = operations.span
    var poly: [Point] = []
    poly.reserveCapacity(64)

    var currentPoint: Point = .zero
    var subPathStart: Point = .zero
    var hasSubPath = false
    var hasDrawCommand = false

    func ensureStarted() {
      if !hasSubPath {
        subPathStart = currentPoint
        hasSubPath = true
        poly.append(currentPoint)
      }
    }

    func flush(closed: Bool) {
      guard hasSubPath else { return }
      expandSubPath(
        points: poly, isClosed: closed, hasDrawCommand: hasDrawCommand,
        stroke: stroke, halfWidth: halfWidth, localTol: localTol,
        transform: transform, into: &output)
      poly.removeAll(keepingCapacity: true)
      hasDrawCommand = false
    }

    for i in ops.indices {
      switch ops[unchecked: i] {
      case .move(let point):
        flush(closed: false)
        currentPoint = point
        subPathStart = point
        hasSubPath = true
        poly.append(point)

      case .line(let point):
        ensureStarted()
        poly.append(point)
        currentPoint = point
        hasDrawCommand = true

      case .quad(let point, let control):
        ensureStarted()
        QuadraticBezierCurve(start: currentPoint, control: control, end: point)
          .flatten(into: &poly, tolerance: localTol)
        currentPoint = point
        hasDrawCommand = true

      case .cubic(let point, let control1, let control2):
        ensureStarted()
        CubicBezierCurve(start: currentPoint, control1: control1, control2: control2, end: point)
          .flatten(into: &poly, tolerance: localTol)
        currentPoint = point
        hasDrawCommand = true

      case .arc(let arc):
        let arcStart = arc.start
        if !hasSubPath {
          subPathStart = arcStart
          currentPoint = arcStart
          hasSubPath = true
          poly.append(arcStart)
        } else if currentPoint != arcStart {
          poly.append(arcStart)
        }
        arc.flatten(into: &poly, tolerance: localTol)
        currentPoint = arc.end
        hasDrawCommand = true

      case .close:
        if hasSubPath {
          flush(closed: true)
          currentPoint = subPathStart
          hasSubPath = false
        }
      }
    }

    flush(closed: false)
  }

  /// Convenience returning a closed-outline `Path` in user space for this stroke.
  public func stroked(_ stroke: Stroke, tolerance: Float = defaultFlattenTolerance) -> Path {
    var lines: [Line] = []
    lines.reserveCapacity(128)
    writeStrokedLines(stroke: stroke, transform: .identity, tolerance: tolerance, into: &lines)

    var out = Path()
    var lastEnd: Point?
    for line in lines {
      if lastEnd != line.start {
        if lastEnd != nil { out.close() }
        out.move(to: line.start)
      }
      out.line(to: line.end)
      lastEnd = line.end
    }
    if lastEnd != nil { out.close() }
    return out
  }
}

// MARK: - Polyline Offset Core

private struct OutlineLoopWriter<Target: Writer<Line> & ~Copyable>: ~Copyable {
  let transform: Affine
  let target: UnsafeMutablePointer<Target>
  private var first: Point = .zero
  private var prev: Point = .zero
  private var hasFirst = false

  @inline(__always)
  init(transform: Affine, target: UnsafeMutablePointer<Target>) {
    self.transform = transform
    self.target = target
  }

  @inline(__always)
  mutating func vertex(_ p: Point) {
    let tp = transform.apply(p)
    if !hasFirst {
      first = tp
      prev = tp
      hasFirst = true
    } else if tp != prev {
      target.pointee.append(Line(prev, tp))
      prev = tp
    }
  }

  @inline(__always)
  mutating func close() {
    if hasFirst && prev != first {
      target.pointee.append(Line(prev, first))
    }
    hasFirst = false
  }
}

@inline(__always)
private func arcStepCount(angle: Float, radius: Float, tolerance: Float) -> Int {
  guard angle > 1e-5, radius > 0 else { return 1 }
  let ratio = 1.0 - tolerance / radius
  if ratio <= -1.0 { return 1 }
  let maxStep = 2.0 * acos(ratio)
  guard maxStep > 1e-4 else { return 64 }
  return max(1, min(128, Int((angle / maxStep).rounded(.up))))
}

@inline(__always)
private func edgeFrame(from a: Point, to b: Point) -> (tangent: Point, normal: Point, lenSq: Float) {
  let d = b - a
  let lenSq = d.x * d.x + d.y * d.y
  let t = lenSq > 0 ? d / sqrt(lenSq) : Point(1, 0)
  return (t, Point(-t.y, t.x), lenSq)
}

/// Emits the offset corner at `p` between incoming edge `prev -> p` and outgoing edge `p -> next`.
private func emitCorner<Target: Writer<Line> & ~Copyable>(
  prev: Point,
  at p: Point,
  next: Point,
  stroke: Stroke,
  halfWidth: Float,
  localTol: Float,
  into loop: inout OutlineLoopWriter<Target>
) {
  let (tIn, nIn, lenInSq) = edgeFrame(from: prev, to: p)
  let (tOut, nOut, lenOutSq) = edgeFrame(from: p, to: next)
  let cross = tIn.x * tOut.y - tIn.y * tOut.x
  let dot = max(-1.0 as Float, min(1.0 as Float, tIn.x * tOut.x + tIn.y * tOut.y))
  let denom = 1.0 + dot

  // Inner corner: emit exact intersection when it fits inside both segments; else route through `p`.
  if cross > 0 {
    if denom > 1e-6 && halfWidth * halfWidth * (1.0 - dot) <= min(lenInSq, lenOutSq) * denom {
      loop.vertex(p + (nIn + nOut) * (halfWidth / denom))
    } else {
      loop.vertex(p + nIn * halfWidth)
      loop.vertex(p)
      loop.vertex(p + nOut * halfWidth)
    }
    return
  }

  loop.vertex(p + nIn * halfWidth)
  if abs(cross) < 1e-5 && dot > 0 {
    loop.vertex(p + nOut * halfWidth)
    return
  }

  // Outer corner (`cross <= 0`).
  switch stroke.join {
  case .bevel:
    break
  case .miter:
    let limit = stroke.miterLimit
    if denom > 1e-6 && denom * limit * limit >= 2.0 {
      loop.vertex(p + (nIn + nOut) * (halfWidth / denom))
    }
  case .round:
    let alpha = acos(dot)
    let steps = arcStepCount(angle: alpha, radius: halfWidth, tolerance: localTol)
    if steps > 1 {
      let stepAngle = alpha / Float(steps)
      for k in 1..<steps {
        let theta = stepAngle * Float(k)
        loop.vertex(p + (nIn * cos(theta) + tIn * sin(theta)) * halfWidth)
      }
    }
  }
  loop.vertex(p + nOut * halfWidth)
}

/// Emits a cap at `p` extending along `t`, sweeping from `p + nStart * halfWidth` to `p - nStart * halfWidth`.
private func emitCap<Target: Writer<Line> & ~Copyable>(
  at p: Point,
  tangent t: Point,
  nStart: Point,
  cap: LineCap,
  halfWidth: Float,
  localTol: Float,
  into loop: inout OutlineLoopWriter<Target>
) {
  let nEnd = -nStart
  switch cap {
  case .butt:
    break
  case .square:
    loop.vertex(p + (nStart + t) * halfWidth)
    loop.vertex(p + (nEnd + t) * halfWidth)
  case .round:
    let steps = max(2, arcStepCount(angle: .pi, radius: halfWidth, tolerance: localTol))
    let stepAngle = Float.pi / Float(steps)
    for k in 1..<steps {
      let theta = stepAngle * Float(k)
      loop.vertex(p + (nStart * cos(theta) + t * sin(theta)) * halfWidth)
    }
  }
  loop.vertex(p + nEnd * halfWidth)
}

private func emitZeroLengthDot<Target: Writer<Line> & ~Copyable>(
  at p: Point,
  cap: LineCap,
  halfWidth: Float,
  localTol: Float,
  into loop: inout OutlineLoopWriter<Target>
) {
  switch cap {
  case .butt:
    return
  case .square:
    loop.vertex(Point(p.x - halfWidth, p.y - halfWidth))
    loop.vertex(Point(p.x + halfWidth, p.y - halfWidth))
    loop.vertex(Point(p.x + halfWidth, p.y + halfWidth))
    loop.vertex(Point(p.x - halfWidth, p.y + halfWidth))
    loop.close()
  case .round:
    let steps = max(8, arcStepCount(angle: 2.0 * .pi, radius: halfWidth, tolerance: localTol))
    let stepAngle = (2.0 * Float.pi) / Float(steps)
    for k in 0..<steps {
      let theta = stepAngle * Float(k)
      loop.vertex(Point(p.x + cos(theta) * halfWidth, p.y + sin(theta) * halfWidth))
    }
    loop.close()
  }
}

private func expandSubPath<Target: Writer<Line> & ~Copyable>(
  points rawPoints: [Point],
  isClosed: Bool,
  hasDrawCommand: Bool,
  stroke: Stroke,
  halfWidth: Float,
  localTol: Float,
  transform: Affine,
  into output: inout Target
) {
  guard !rawPoints.isEmpty else { return }

  let epsSq: Float = 1e-10
  var pts: [Point] = []
  pts.reserveCapacity(rawPoints.count)
  pts.append(rawPoints[0])
  for i in 1..<rawPoints.count {
    let d = rawPoints[i] - pts[pts.count - 1]
    if d.x * d.x + d.y * d.y > epsSq { pts.append(rawPoints[i]) }
  }
  if isClosed && pts.count > 1 {
    let d = pts[pts.count - 1] - pts[0]
    if d.x * d.x + d.y * d.y <= epsSq { pts.removeLast() }
  }

  withUnsafeMutablePointer(to: &output) { outPtr in
    var loop = OutlineLoopWriter(transform: transform, target: outPtr)
    if pts.count < 2 {
      if isClosed || hasDrawCommand {
        emitZeroLengthDot(
          at: pts[0], cap: stroke.cap, halfWidth: halfWidth, localTol: localTol, into: &loop)
      }
      return
    }

    let n = pts.count
    if !isClosed {
      let (t0, n0, _) = edgeFrame(from: pts[0], to: pts[1])
      let (tLast, nLast, _) = edgeFrame(from: pts[n - 2], to: pts[n - 1])

      loop.vertex(pts[0] + n0 * halfWidth)
      for i in 1..<(n - 1) {
        emitCorner(
          prev: pts[i - 1], at: pts[i], next: pts[i + 1],
          stroke: stroke, halfWidth: halfWidth, localTol: localTol, into: &loop)
      }
      loop.vertex(pts[n - 1] + nLast * halfWidth)
      emitCap(
        at: pts[n - 1], tangent: tLast, nStart: nLast,
        cap: stroke.cap, halfWidth: halfWidth, localTol: localTol, into: &loop)

      if n > 2 {
        for i in stride(from: n - 2, through: 1, by: -1) {
          emitCorner(
            prev: pts[i + 1], at: pts[i], next: pts[i - 1],
            stroke: stroke, halfWidth: halfWidth, localTol: localTol, into: &loop)
        }
      }
      loop.vertex(pts[0] - n0 * halfWidth)
      emitCap(
        at: pts[0], tangent: -t0, nStart: -n0,
        cap: stroke.cap, halfWidth: halfWidth, localTol: localTol, into: &loop)
      loop.close()
    } else {
      for i in 0..<n {
        emitCorner(
          prev: pts[(i + n - 1) % n], at: pts[i], next: pts[(i + 1) % n],
          stroke: stroke, halfWidth: halfWidth, localTol: localTol, into: &loop)
      }
      loop.close()
      for i in stride(from: n - 1, through: 0, by: -1) {
        emitCorner(
          prev: pts[(i + 1) % n], at: pts[i], next: pts[(i + n - 1) % n],
          stroke: stroke, halfWidth: halfWidth, localTol: localTol, into: &loop)
      }
      loop.close()
    }
  }
}
