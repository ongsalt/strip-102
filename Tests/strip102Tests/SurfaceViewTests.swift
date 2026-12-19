import Testing
@testable import strip102

@Test func surfaceViewReborrowsExternalBufferWithPaddedStride() {
  let sentinel = Color.magentaLike.storage(in: .srgb)
  let width = 8
  let height = 4
  let stride = 12
  var backing = [Pixel](repeating: sentinel, count: stride * height)

  let rect = Path { p in
    p.move(to: Point(1, 1))
    p.line(to: Point(Float(width - 1), 1))
    p.line(to: Point(Float(width - 1), Float(height - 1)))
    p.line(to: Point(1, Float(height - 1)))
    p.close()
  }
  var rec = Recording()
  rec.fill(rect, color: .green)
  let renderer = Renderer(fillAlgorithm: .sbir, threads: 1)

  backing.withUnsafeMutableBufferPointer { buf in
    var span = buf.mutableSpan
    do {
      var view = SurfaceView(&span, width: width, height: height, stride: stride)
      view.clear(to: .black)
      renderer.render(rec, into: &view)
    }
    // `span` remains usable because `SurfaceView` reborrows via `inout` rather than consuming.
    #expect(span[0] == Color.black.storage(in: .srgb))
    #expect(span[stride + 1] == Color.green.storage(in: .srgb))
    #expect(span[width] == sentinel)
  }

  let black = Color.black.storage(in: .srgb)
  let green = Color.green.storage(in: .srgb)
  for y in 0..<height {
    for x in 0..<width {
      let inside = (1..<(width - 1)).contains(x) && (1..<(height - 1)).contains(y)
      #expect(backing[y * stride + x] == (inside ? green : black))
    }
    for x in width..<stride {
      #expect(backing[y * stride + x] == sentinel, "padding at (\(x), \(y)) was overwritten")
    }
  }
}

@Test func surfaceViewCroppedClearAndRenderLeavesOutsideUntouched() {
  let bg = Color.blue.storage(in: .srgb)
  let cleared = Color.transparent.storage(in: .srgb)
  let fg = Color.orange.storage(in: .srgb)

  let inner = Path { p in
    p.move(to: Point(1, 1))
    p.line(to: Point(5, 1))
    p.line(to: Point(5, 4))
    p.line(to: Point(1, 4))
    p.close()
  }
  var rec = Recording()
  rec.fill(inner, color: .orange)

  for algo in FillAlgorithm.allCases {
    var surface = Surface(width: 16, height: 12)
    surface.clear(to: .blue)
    let renderer = Renderer(fillAlgorithm: algo, threads: 2)

    surface.withView { view in
      var sub = view.cropped(x: 4, y: 3, width: 6, height: 5)
      sub.clear(to: .transparent)
      renderer.render(rec, into: &sub)
    }

    for y in 0..<surface.height {
      for x in 0..<surface.width {
        let inCrop = (4..<10).contains(x) && (3..<8).contains(y)
        let inRect = (5..<9).contains(x) && (4..<7).contains(y)
        let expected = inRect ? fg : (inCrop ? cleared : bg)
        let got = surface.pixels[y * surface.stride + x]
        #expect(got == expected, "algo=\(algo) at (\(x), \(y))")
      }
    }
  }
}

@Test func surfaceViewEmptyIsNoOpAndSnapshotMatches() {
  var backing: [Pixel] = []
  let renderer = Renderer(fillAlgorithm: .sbir, threads: 1)
  var rec = Recording()
  rec.fill(
    Path { p in
      p.move(to: Point(0, 0))
      p.line(to: Point(4, 0))
      p.line(to: Point(4, 4))
      p.close()
    }, color: .red)

  backing.withUnsafeMutableBufferPointer { buf in
    var view = SurfaceView(unsafeBuffer: buf, width: 0, height: 0)
    view.clear(to: .white)
    renderer.render(rec, into: &view)
  }

  var surface = Surface(width: 4, height: 4, colorSpace: .displayP3)
  surface.clear(to: .teal)
  let snap = surface.withView { $0.snapshot() }
  #expect(snap.width == 4 && snap.height == 4 && snap.colorSpace == .displayP3)
  #expect(snap[0, 0] == Color.teal.storage(in: .displayP3))
}

@Test func renderBackgroundMatchesClearPlusLoadAcrossAllAlgorithms() {
  var rec = Recording()
  rec.fill(
    Path { p in
      p.move(to: Point(10, 10))
      p.line(to: Point(50, 12))
      p.line(to: Point(48, 52))
      p.line(to: Point(12, 48))
      p.close()
    }, color: Color(.srgb, red: 0.9, green: 0.2, blue: 0.1, alpha: 0.6))

  let emptyRec = Recording()

  for bg: Color in [.transparent, .white, .teal] {
    var ref = Surface(width: 64, height: 64)
    ref.clear(to: bg)
    Renderer(fillAlgorithm: .scanline, threads: 1).render(rec, into: &ref)

    for algo in FillAlgorithm.allCases {
      let renderer = Renderer(fillAlgorithm: algo, threads: 2)
      var surf = Surface(width: 64, height: 64)
      // Pre-fill with garbage color to prove `background:` actually overwrites every pixel.
      surf.clear(to: .magentaLike)
      renderer.render(rec, into: &surf, background: bg)

      var maxDiff = 0
      for i in 0..<ref.pixels.count {
        let a = ref.pixels[i]
        let b = surf.pixels[i]
        maxDiff = max(
          maxDiff,
          abs(Int(a.x) - Int(b.x)), abs(Int(a.y) - Int(b.y)),
          abs(Int(a.z) - Int(b.z)), abs(Int(a.w) - Int(b.w)))
      }
      #expect(maxDiff <= 2, "algo=\(algo) bg=\(bg) maxDiff=\(maxDiff)")

      // Empty recording with `background:` must still clear the entire surface.
      surf.clear(to: .magentaLike)
      renderer.render(emptyRec, into: &surf, background: bg)
      let expected = bg.storage(in: .srgb)
      #expect(surf.pixels[0] == expected && surf.pixels[64 * 64 - 1] == expected)
    }
  }
}

private extension Color {
  static let magentaLike = Color(.srgb, red: 0.9, green: 0.1, blue: 0.8, alpha: 1.0)
}
