import Testing
@testable import strip102

private func alphaArea(_ surface: borrowing Surface) -> Float {
  var sum: Float = 0
  let buf = surface.pixels
  for i in 0..<buf.count {
    sum += Float(buf[i].w) / 255.0
  }
  return sum
}

@Test func strokeCapsMatchAnalyticalArea() {
  var path = Path()
  path.move(to: Point(20, 20))
  path.line(to: Point(60, 20))

  // Segment length = 40, width = 10 (r = 5):
  // - butt:   40 * 10 = 400
  // - square: 50 * 10 = 500
  // - round:  40 * 10 + pi * 5^2 ~= 478.54
  let cases: [(LineCap, Float, Float)] = [
    (.butt, 400.0, 2.0),
    (.square, 500.0, 2.0),
    (.round, 400.0 + Float.pi * 25.0, 3.0),
  ]

  for (cap, expected, tol) in cases {
    var surface = Surface(width: 96, height: 48)
    var canvas = Canvas(fillAlgorithm: .sparseStrip, threads: 1)
    canvas.stroke(path, color: .white, style: Stroke(width: 10, cap: cap))
    canvas.render(into: &surface)

    let area = alphaArea(surface)
    #expect(abs(area - expected) <= tol, "cap=\(cap) area=\(area) expected=\(expected)")
  }
}

@Test func strokeJoinsAndMiterLimitMatchAnalyticalArea() {
  var path = Path()
  path.move(to: Point(20, 20))
  path.line(to: Point(60, 20))
  path.line(to: Point(60, 60))

  // Two 40x10 bars meeting at 90 deg (r = 5):
  // Base without outer corner = 400 + 400 - 25 = 775.
  // - miter (limit 4):   775 + 25 = 800
  // - bevel:             775 + 12.5 = 787.5
  // - round:             775 + pi * 25 / 4 ~= 794.635
  // - miter (limit 1.0): falls back to bevel (sqrt(2) > 1.0) -> 787.5
  let cases: [(Stroke, Float, Float)] = [
    (Stroke(width: 10, cap: .butt, join: .miter, miterLimit: 4.0), 800.0, 2.0),
    (Stroke(width: 10, cap: .butt, join: .bevel), 787.5, 2.0),
    (Stroke(width: 10, cap: .butt, join: .round), 775.0 + Float.pi * 25.0 * 0.25, 3.0),
    (Stroke(width: 10, cap: .butt, join: .miter, miterLimit: 1.0), 787.5, 2.0),
  ]

  for (style, expected, tol) in cases {
    var surface = Surface(width: 96, height: 96)
    var canvas = Canvas(fillAlgorithm: .sparseStrip, threads: 1)
    canvas.stroke(path, color: .white, style: style)
    canvas.render(into: &surface)

    let area = alphaArea(surface)
    #expect(abs(area - expected) <= tol, "style=\(style) area=\(area) expected=\(expected)")
  }
}

@Test func strokeClosedSquareLeavesHollowInterior() {
  var path = Path()
  path.move(to: Point(20, 20))
  path.line(to: Point(60, 20))
  path.line(to: Point(60, 60))
  path.line(to: Point(20, 60))
  path.close()

  var surface = Surface(width: 96, height: 96)
  var canvas = Canvas(fillAlgorithm: .sparseStrip, threads: 1)
  canvas.stroke(path, color: .white, style: Stroke(width: 10, cap: .butt, join: .miter))
  canvas.render(into: &surface)

  // Outer 50x50 (2500) minus inner 30x30 (900) = 1600.
  let area = alphaArea(surface)
  #expect(abs(area - 1600.0) <= 3.0, "closed square stroke area=\(area)")

  // Center pixel (40, 40) must remain completely transparent.
  let centerAlpha = surface.pixels[40 * 96 + 40].w
  #expect(centerAlpha == 0)
}

@Test func strokeZeroLengthSubpathsEmitDots() {
  var lineDot = Path()
  lineDot.move(to: Point(32, 32))
  lineDot.line(to: Point(32, 32))

  var closeDot = Path()
  closeDot.move(to: Point(32, 32))
  closeDot.close()

  for path in [lineDot, closeDot] {
    for (cap, expected, tol) in [
      (LineCap.butt, Float(0.0), Float(0.01)),
      (LineCap.square, Float(100.0), Float(2.0)),
      (LineCap.round, Float.pi * 25.0, Float(3.0)),
    ] {
      var surface = Surface(width: 64, height: 64)
      var canvas = Canvas(fillAlgorithm: .sparseStrip, threads: 1)
      canvas.stroke(path, color: .white, style: Stroke(width: 10, cap: cap))
      canvas.render(into: &surface)

      let area = alphaArea(surface)
      #expect(abs(area - expected) <= tol, "cap=\(cap) area=\(area) expected=\(expected)")
    }
  }
}

@Test func allAlgorithmsAgreeOnLucideStyleStrokedIcon() {
  // Alert-circle style icon: circle + vertical line + zero-length dot, scaled 2x.
  var icon = Path()
  icon.arc(
    center: Point(12, 12), radius: 10,
    startAngle: .radians(0), endAngle: .radians(2 * .pi))
  icon.close()
  icon.move(to: Point(12, 8))
  icon.line(to: Point(12, 12))
  icon.move(to: Point(12, 16))
  icon.line(to: Point(12, 16))

  var recording = Recording()
  recording.stroke(icon, color: .white, style: .round(width: 2), transform: Affine.identity.scaled(x: 2, y: 2))

  var refSurface = Surface(width: 48, height: 48)
  Renderer(fillAlgorithm: .scanline, threads: 1).render(recording, into: &refSurface)
  let refArea = alphaArea(refSurface)
  #expect(refArea > 150.0)

  for algo: FillAlgorithm in [.sparseStrip, .bandedScanline, .sbir] {
    var surf = Surface(width: 48, height: 48)
    Renderer(fillAlgorithm: algo, threads: 1).render(recording, into: &surf)

    var maxDiff = 0
    var worstX = 0
    var worstY = 0
    var worstRef: UInt8 = 0
    var worstGot: UInt8 = 0
    let refBuf = refSurface.pixels
    let buf = surf.pixels
    for i in 0..<buf.count {
      let d = abs(Int(buf[i].w) - Int(refBuf[i].w))
      if d > maxDiff {
        maxDiff = d
        worstX = i % 48
        worstY = i / 48
        worstRef = refBuf[i].w
        worstGot = buf[i].w
      }
    }
    #expect(
      maxDiff <= 6,
      "algo=\(algo) maxDiff=\(maxDiff) at (\(worstX),\(worstY)) ref=\(worstRef) got=\(worstGot) area=\(alphaArea(surf)) refArea=\(refArea)"
    )
  }
}
