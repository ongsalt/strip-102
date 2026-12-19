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

@Test func pathConvertiblePrimitivesMatchAnalyticalArea() {
  func measure(_ shape: Shape) -> Float {
    var surface = Surface(width: 128, height: 128)
    var canvas = Canvas(fillAlgorithm: .sparseStrip, threads: 1)
    canvas.fill(shape, color: .white)
    canvas.render(into: &surface)
    return alphaArea(surface)
  }

  // Verify protocol existential works on every primitive.
  let convertibles: [any PathConvertible] = [
    Rect(top: 10, left: 10, width: 40, height: 30),
    RoundedRect(x: 10, y: 10, width: 60, height: 40, radius: 10, style: .circular),
    RoundedRect(x: 10, y: 10, width: 60, height: 40, radius: 10, style: .continuous),
    Circle(center: Point(64, 64), radius: 20),
    Ellipse(center: Point(64, 64), radiusX: 30, radiusY: 15),
    Path(),
    Shape.rect(Rect(top: 0, left: 0, width: 10, height: 10)),
  ]
  #expect(convertibles.count == 7)
  #expect(!convertibles[0].makePath().operations.isEmpty)
  #expect(!Path(Rect(top: 0, left: 0, width: 10, height: 10)).operations.isEmpty)

  // Rect: 40 * 30 = 1200
  let rectArea = measure(.rect(Rect(top: 10, left: 10, width: 40, height: 30)))
  #expect(abs(rectArea - 1200.0) <= 2.0, "rectArea=\(rectArea)")

  // Circle: pi * 20^2 ~= 1256.64
  let circleArea = measure(.circle(Circle(center: Point(64, 64), radius: 20)))
  #expect(abs(circleArea - Float.pi * 400.0) <= 4.0, "circleArea=\(circleArea)")

  // Ellipse: pi * 30 * 15 ~= 1413.72
  let ellipseArea = measure(.ellipse(Ellipse(center: Point(64, 64), radiusX: 30, radiusY: 15)))
  #expect(abs(ellipseArea - Float.pi * 450.0) <= 4.0, "ellipseArea=\(ellipseArea)")

  // Circular RoundedRect: 80 * 60 - (4 - pi) * 16^2 ~= 4800 - 219.75 = 4580.25
  let circRR = RoundedRect(x: 20, y: 20, width: 80, height: 60, radius: 16, style: .circular)
  let circArea = measure(.roundedRect(circRR))
  let expectedCirc = 80.0 * 60.0 - (4.0 - Float.pi) * 256.0
  #expect(abs(circArea - expectedCirc) <= 4.0, "circArea=\(circArea) expected=\(expectedCirc)")

  // Continuous RoundedRect: starts curving earlier along each edge, so slightly smaller area
  // than circular, strictly greater than an inscribed ellipse/pill.
  let contRR = RoundedRect(x: 20, y: 20, width: 80, height: 60, radius: 16, style: .continuous)
  let contArea = measure(.roundedRect(contRR))
  #expect(contArea < circArea - 5.0 && contArea > expectedCirc - 120.0, "contArea=\(contArea) circArea=\(circArea)")

  // When radius == min(w, h) / 2, continuous smoothly collapses to circular (capsule/circle).
  let fullCirc = measure(.roundedRect(RoundedRect(x: 24, y: 24, width: 40, height: 40, radius: 20, style: .circular)))
  let fullCont = measure(.roundedRect(RoundedRect(x: 24, y: 24, width: 40, height: 40, radius: 20, style: .continuous)))
  #expect(abs(fullCirc - fullCont) <= 2.0, "fullCirc=\(fullCirc) fullCont=\(fullCont)")
}

@Test func allAlgorithmsAgreeOnSimpleShapes() {
  var rec = Recording()
  rec.fill(Rect(top: 8, left: 8, width: 40, height: 24), color: .red)
  rec.fill(
    RoundedRect(x: 56, y: 8, width: 48, height: 40, radius: 12, style: .continuous),
    color: .teal)
  rec.fill(Circle(center: Point(32, 76), radius: 18), color: .blue)
  rec.stroke(
    RoundedRect(x: 56, y: 56, width: 48, height: 40, radius: 10, style: .circular),
    color: .white, style: .round(width: 3))
  rec.strokeLine(from: Point(10, 110), to: Point(110, 110), color: .white, style: .round(width: 4))

  var ref = Surface(width: 128, height: 128)
  Renderer(fillAlgorithm: .scanline, threads: 1).render(rec, into: &ref, background: .transparent)

  for algo: FillAlgorithm in [.sparseStrip, .bandedScanline, .sbir] {
    var surf = Surface(width: 128, height: 128)
    Renderer(fillAlgorithm: algo, threads: 2).render(rec, into: &surf, background: .transparent)

    var maxDiff = 0
    for i in 0..<ref.pixels.count {
      let a = ref.pixels[i]
      let b = surf.pixels[i]
      maxDiff = max(
        maxDiff,
        abs(Int(a.x) - Int(b.x)), abs(Int(a.y) - Int(b.y)),
        abs(Int(a.z) - Int(b.z)), abs(Int(a.w) - Int(b.w)))
    }
    #expect(maxDiff <= 10, "algo=\(algo) maxDiff=\(maxDiff)")
  }
}
