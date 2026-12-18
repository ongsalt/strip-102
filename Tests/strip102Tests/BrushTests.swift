import Testing
@testable import strip102

@Test func brushOpacityAndModifiers() {
  // Solid
  let opaqueSolid = Brush.solid(.red)
  #expect(opaqueSolid.isOpaque)
  #expect(!opaqueSolid.with(alpha: 0.5).isOpaque)

  // Gradients
  let stops = [
    ColorStop(offset: 0, color: .red),
    ColorStop(offset: 1, color: .blue),
  ]
  let linear = Brush.linearGradient(from: Point(0, 0), to: Point(100, 0), stops: stops)
  #expect(linear.isOpaque)
  #expect(!linear.with(alpha: 0.8).isOpaque)

  let transparentExtend = Brush.radialGradient(
    center: Point(50, 50), radius: 40, stops: stops, extend: .transparent)
  #expect(!transparentExtend.isOpaque)

  let translucentStop = Brush.sweepGradient(
    center: Point(50, 50),
    stops: [ColorStop(offset: 0, color: .white), ColorStop(offset: 1, color: .transparent)],
    interpolationSpace: .oklch,
    hueDirection: .longer)
  #expect(!translucentStop.isOpaque)

  let emptyStops = Gradient.linear(from: .zero, to: Point(1, 0), stops: [])
  #expect(!emptyStops.isOpaque)

  // ImageBrush
  var opaqueSurf = Surface(width: 4, height: 4)
  opaqueSurf.clear(to: .green)
  let opaqueImg = opaqueSurf.intoImage()

  let imgBrush = ImageBrush(opaqueImg)
  #expect(imgBrush.isOpaque)
  #expect(imgBrush.effectiveSrcRect == Rect(top: 0, left: 0, width: 4, height: 4))
  #expect(!imgBrush.with(alpha: 0.5).isOpaque)

  let transparentEdgeBrush = ImageBrush(opaqueImg, extendX: .transparent, extendY: .pad)
  #expect(!transparentEdgeBrush.isOpaque)

  let subRect = Rect(top: 1, left: 1, width: 2, height: 2)
  let croppedBrush = ImageBrush(opaqueImg, srcRect: subRect, extend: .repeat, sampling: .nearest)
  #expect(croppedBrush.effectiveSrcRect == subRect)
  #expect(croppedBrush.isOpaque)

  let transparentSurf = Surface(width: 4, height: 4)
  let transparentImg = transparentSurf.intoImage()
  #expect(!Brush.image(transparentImg).isOpaque)
}

@Test func colorStopBuilderExpressionsAndAutoSpacing() {
  // 1. Plain colors auto-spaced evenly across 0...1
  let even = Gradient.linear(from: .zero, to: Point(100, 0)) {
    Color.red
    Color.yellow
    Color.blue
  }
  #expect(even.stops.count == 3)
  #expect(even.stops[0] == ColorStop(offset: 0.0, color: .red))
  #expect(even.stops[1] == ColorStop(offset: 0.5, color: .yellow))
  #expect(even.stops[2] == ColorStop(offset: 1.0, color: .blue))

  // 2. Mixed explicit ColorStop, tuple (Float, Color), and auto-spaced Color
  let mixed = Gradient.radial(center: Point(50, 50), radius: 50) {
    Color.red                          // -> 0.0
    (0.2 as Float, Color.orange)       // -> 0.2
    Color.yellow                       // -> 0.6 (midpoint of 0.2...1.0)
    ColorStop(offset: 1.0, color: .blue)
  }
  #expect(mixed.stops.count == 4)
  #expect(mixed.stops[0].offset == 0.0)
  #expect(mixed.stops[1].offset == 0.2)
  #expect(abs(mixed.stops[2].offset - 0.6) < 1e-5)
  #expect(mixed.stops[3].offset == 1.0)

  // 3. Control flow (if, if/else, for) + Brush trailing-closure factories
  let includeMiddle = true
  let warm = false
  let extra: [Color] = [.green, .cyan]
  let brush = Brush.linearGradient(from: .zero, to: Point(1, 0)) {
    ColorStop(offset: 0.0, color: .black)
    if includeMiddle {
      if warm {
        Color.red
      } else {
        Color.blue
      }
    }
    for c in extra {
      c
    }
    Color.white
  }
  guard case .gradient(let g) = brush else {
    Issue.record("expected gradient brush")
    return
  }
  // 5 stops: 0.0, 0.25, 0.5, 0.75, 1.0
  #expect(g.stops.count == 5)
  #expect(g.stops[0] == ColorStop(offset: 0.0, color: .black))
  #expect(g.stops[1] == ColorStop(offset: 0.25, color: .blue))
  #expect(g.stops[2] == ColorStop(offset: 0.5, color: .green))
  #expect(g.stops[3] == ColorStop(offset: 0.75, color: .cyan))
  #expect(g.stops[4] == ColorStop(offset: 1.0, color: .white))

  // 4. Single & empty stops
  let single = Gradient.sweep(center: .zero) { Color.purple }
  #expect(single.stops == [ColorStop(offset: 0.0, color: .purple)])

  let empty = Gradient.linear(from: .zero, to: Point(1, 0)) {}
  #expect(empty.stops.isEmpty)
}
