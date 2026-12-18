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

private extension Color {
  static let magentaLike = Color(.srgb, red: 0.9, green: 0.1, blue: 0.8, alpha: 1.0)
}
