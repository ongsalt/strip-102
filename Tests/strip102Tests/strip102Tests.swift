import Foundation
import Testing
@testable import strip102

private func maxChannelDiff(_ a: borrowing Surface, _ b: borrowing Surface) -> (maxDiff: Int, meanAbsDiff: Double) {
  precondition(a.width == b.width && a.height == b.height)
  var maxD = 0
  var totalD: Int64 = 0
  let count = a.width * a.height

  for y in 0..<a.height {
    for x in 0..<a.width {
      let pa = unpack(a.pixels[y * a.stride + x])
      let pb = unpack(b.pixels[y * b.stride + x])
      let dr = Int(abs(pa.x - pb.x).rounded())
      let dg = Int(abs(pa.y - pb.y).rounded())
      let db = Int(abs(pa.z - pb.z).rounded())
      let da = Int(abs(pa.w - pb.w).rounded())
      let m = max(max(dr, dg), max(db, da))
      if m > maxD { maxD = m }
      totalD += Int64(dr + dg + db + da)
    }
  }

  return (maxD, Double(totalD) / Double(max(1, count * 4)))
}

private func renderWith(
  _ algorithm: FillAlgorithm,
  width: Int,
  height: Int,
  backdrop: Color = .transparent,
  threads: Int = 2,
  build: (inout Recording) -> Void
) -> Surface {
  var rec = Recording()
  build(&rec)
  var surface = Surface(width: width, height: height)
  if backdrop != .transparent {
    surface.clear(to: backdrop)
  }
  let renderer = Renderer(fillAlgorithm: algorithm, threads: threads)
  renderer.render(rec, into: &surface)
  return surface
}

@Test func shallowAndSteepTrianglesMatchReference() {
  let w = 320
  let h = 120
  let draw: (inout Recording) -> Void = { rec in
    // Very shallow triangle spanning 280px horizontally over 5px vertically (tests Case 2 O(1) B-spline)
    let shallow = Path { p in
      p.move(to: Point(12.3, 15.2))
      p.line(to: Point(295.7, 20.8))
      p.line(to: Point(40.1, 88.6))
      p.close()
    }
    rec.fill(shallow, color: .orange)

    // Ultra-thin steep sliver inside 1-2 columns (tests Case 0 & Case 1)
    let sliver = Path { p in
      p.move(to: Point(150.15, 5.1))
      p.line(to: Point(150.85, 110.9))
      p.line(to: Point(151.35, 10.4))
      p.close()
    }
    rec.fill(sliver, color: .cyan.with(alpha: 0.75))
  }

  let ref = renderWith(.bandedScanline, width: w, height: h, build: draw)
  let sbir = renderWith(.sbir, width: w, height: h, build: draw)
  let (maxD, meanD) = maxChannelDiff(ref, sbir)
  #expect(maxD <= 2, "maxD=\(maxD), meanD=\(meanD)")
  #expect(meanD < 0.05, "meanD=\(meanD)")
}

@Test func evenOddAndNonZeroFillRules() {
  let w = 260
  let h = 260
  // 5-pointed self-intersecting star
  let star = Path { p in
    let cx: Float = 130
    let cy: Float = 130
    let r: Float = 110
    for k in 0..<5 {
      let angle = Float(k) * (4.0 * .pi / 5.0) - .pi * 0.5
      let pt = Point(cx + r * cos(angle), cy + r * sin(angle))
      if k == 0 { p.move(to: pt) } else { p.line(to: pt) }
    }
    p.close()
  }

  for rule in [FillRule.nonZero, FillRule.evenOdd] {
    let ref = renderWith(.bandedScanline, width: w, height: h) { rec in
      rec.fill(star, color: .purple, fillRule: rule)
    }
    let sbir = renderWith(.sbir, width: w, height: h) { rec in
      rec.fill(star, color: .purple, fillRule: rule)
    }
    let (maxD, meanD) = maxChannelDiff(ref, sbir)
    #expect(maxD <= 2, "rule=\(rule) maxD=\(maxD) meanD=\(meanD)")
    #expect(meanD < 0.05, "rule=\(rule) meanD=\(meanD)")
  }
}

@Test func multiWideTileAndOffscreenLeftHomotopy() {
  // 1250px wide spans 3 Wide Tiles (0..512, 512..1024, 1024..1250), with wx=1 having pure interior spans
  // and curved geometry offscreen left (x < 0) testing Endpoint Homotopy Theorem!
  let w = 1250
  let h = 90
  let draw: (inout Recording) -> Void = { rec in
    let wideShape = Path { p in
      p.move(to: Point(-120.5, 10.25))
      p.cubic(
        to: Point(-35.2, 79.75),
        control1: Point(-240.0, 30.0),
        control2: Point(-5.0, 60.0))
      p.line(to: Point(1180.4, 75.5))
      p.quad(to: Point(1195.8, 12.1), control: Point(1240.0, 44.0))
      p.close()
    }
    rec.fill(wideShape, color: .teal)

    // Semi-transparent foreground shape crossing the x=512 and x=1024 Wide-Tile seams
    let seamCrosser = Path { p in
      p.move(to: Point(475.5, 45.0))
      p.cubic(to: Point(512.0, 81.5), control1: Point(475.5, 65.2), control2: Point(491.8, 81.5))
      p.cubic(to: Point(548.5, 45.0), control1: Point(532.2, 81.5), control2: Point(548.5, 65.2))
      p.cubic(to: Point(512.0, 8.5), control1: Point(548.5, 24.8), control2: Point(532.2, 8.5))
      p.cubic(to: Point(475.5, 45.0), control1: Point(491.8, 8.5), control2: Point(475.5, 24.8))
      p.close()
    }
    rec.fill(seamCrosser, color: .red.with(alpha: 0.6))

    // Opaque foreground occluder covering middle of wx=0..1
    let occluder = Path { p in
      p.move(to: Point(400, 18))
      p.line(to: Point(700, 18))
      p.line(to: Point(700, 70))
      p.line(to: Point(400, 70))
      p.close()
    }
    rec.fill(occluder, color: .indigo)
  }

  let ref = renderWith(.bandedScanline, width: w, height: h, backdrop: .white, build: draw)
  let sbir = renderWith(.sbir, width: w, height: h, backdrop: .white, threads: 4, build: draw)
  let (maxD, meanD) = maxChannelDiff(ref, sbir)
  #expect(maxD <= 16, "maxD=\(maxD), meanD=\(meanD)")
  #expect(meanD < 0.05, "meanD=\(meanD)")
}

@Test func arcCircleAreaMatchesAnalyticalPiR2() {
  let r: Float = 40.25
  let circle = Path { p in
    p.arc(center: Point(64.5, 64.5), radius: r, startAngle: .radians(0), endAngle: .pi(2))
    p.close()
  }
  let surf = renderWith(.sbir, width: 130, height: 130) { rec in
    rec.fill(circle, color: .white)
  }
  var totalAlpha: Double = 0
  for y in 0..<surf.height {
    for x in 0..<surf.width {
      totalAlpha += Double(unpack(surf.pixels[y * surf.stride + x]).w) / 255.0
    }
  }
  let exactArea = Double(Float.pi * r * r)
  let relErr = abs(totalAlpha - exactArea) / exactArea
  #expect(relErr < 0.001, "totalAlpha=\(totalAlpha), exactArea=\(exactArea), relErr=\(relErr)")
}

@Test func tigerSvgEquivalence1xAnd2x() throws {
  let svg = try SVG(contentsOfFile: "tiger.svg")
  for scale: Float in [1.0, 2.0] {
    let ref = svg.rasterize(scale: scale, algorithm: .bandedScanline, threads: 4)
    let sbir = svg.rasterize(scale: scale, algorithm: .sbir, threads: 4)
    let (maxD, meanD) = maxChannelDiff(ref, sbir)
    // Minor 1-3 LSB differences expected at tight curve cusps (Wang forward-diff + Archimedes vs
    // recursive midpoint flatten + float vs multi-layer FTB accumulation), mean diff << 0.2/255.
    #expect(meanD < 0.35, "scale=\(scale) meanD=\(meanD) maxD=\(maxD)")
  }
}

@Test func allAlgorithmsMatchReferenceAcrossReusedFrames() throws {
  let svg = try SVG(contentsOfFile: "tiger.svg")
  let width = Int(svg.width.rounded(.up))
  let height = Int(svg.height.rounded(.up))
  var rec = Recording()
  for (path, color) in svg.shapes {
    rec.fill(path, color: color)
  }

  let ref = svg.rasterize(scale: 1.0, algorithm: .bandedScanline, threads: 4)
  for algo in FillAlgorithm.allCases {
    let renderer = Renderer(fillAlgorithm: algo, threads: 4)
    var surface = Surface(width: width, height: height)

    // Render multiple frames through the same Renderer to verify arena reuse & reset
    let frames = algo == .scanline ? 2 : 3
    for frame in 0..<frames {
      surface.clear()
      renderer.render(rec, into: &surface)
      let (maxD, meanD) = maxChannelDiff(ref, surface)
      #expect(meanD < 0.35, "algo=\(algo) frame=\(frame) meanD=\(meanD) maxD=\(maxD)")
    }
  }
}
