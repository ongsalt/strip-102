import Foundation
import Testing
@testable import strip102

@Test func colorSpaceTransferAndMatrixRoundTrips() {
  let spaces: [ColorSpace] = [
    .srgb, .linearSRGB, .displayP3, .linearDisplayP3, .rec2020, .linearRec2020,
  ]
  let samples: [SIMD3<Float>] = [
    SIMD3(0.0, 0.0, 0.0),
    SIMD3(1.0, 1.0, 1.0),
    SIMD3(0.5, 0.25, 0.75),
    SIMD3(0.02, 0.98, 0.4),
    // Extended-range (negative / HDR > 1) must round-trip cleanly without NaN
    SIMD3(-0.15, 1.35, 0.5),
  ]

  for src in spaces {
    for dst in spaces {
      for rgb in samples {
        let c = Color(src, red: rgb.x, green: rgb.y, blue: rgb.z, alpha: 0.7)
        let mid = c.converted(to: dst)
        let back = mid.converted(to: src)
        #expect(back.colorSpace == src)
        #expect(back.alpha == 0.7)
        #expect(!back.red.isNaN && !back.green.isNaN && !back.blue.isNaN)
        #expect(abs(back.red - rgb.x) < 1e-4, "\(src)->\(dst)->\(src) r=\(back.red) vs \(rgb.x)")
        #expect(abs(back.green - rgb.y) < 1e-4, "\(src)->\(dst)->\(src) g=\(back.green) vs \(rgb.y)")
        #expect(abs(back.blue - rgb.z) < 1e-4, "\(src)->\(dst)->\(src) b=\(back.blue) vs \(rgb.z)")
      }
    }
  }
}

@Test func cssColor4ReferenceValuesAndOKLabOKLCH() {
  // D65 White maps to OKLab (1, 0, 0) from every RGB space
  for space in [ColorSpace.srgb, .linearSRGB, .displayP3, .linearDisplayP3, .rec2020, .linearRec2020] {
    let w = Color(space, red: 1, green: 1, blue: 1)
    let lab = w.toOKLab()
    #expect(abs(lab.l - 1.0) < 1e-4, "space=\(space) L=\(lab.l)")
    #expect(abs(lab.a) < 1e-4, "space=\(space) a=\(lab.a)")
    #expect(abs(lab.b) < 1e-4, "space=\(space) b=\(lab.b)")
  }

  // Black -> OKLab (0, 0, 0)
  let blackLab = Color(.srgb, red: 0, green: 0, blue: 0).toOKLab()
  #expect(abs(blackLab.l) < 1e-6 && abs(blackLab.a) < 1e-6 && abs(blackLab.b) < 1e-6)

  // CSS Color 4 reference: sRGB pure red (1, 0, 0)
  //   -> Display P3 ≈ (0.9175, 0.2003, 0.1386)
  //   -> OKLab ≈ (0.62796, 0.22486, 0.12585)
  let srgbRed = Color(.srgb, red: 1, green: 0, blue: 0)
  let p3Red = srgbRed.converted(to: .displayP3)
  #expect(abs(p3Red.red - 0.91749) < 1e-3)
  #expect(abs(p3Red.green - 0.20029) < 1e-3)
  #expect(abs(p3Red.blue - 0.13856) < 1e-3)

  let redLab = srgbRed.toOKLab()
  #expect(abs(redLab.l - 0.62796) < 1e-3)
  #expect(abs(redLab.a - 0.22486) < 1e-3)
  #expect(abs(redLab.b - 0.12585) < 1e-3)

  // OKLab & OKLCH constructor round-trips
  let fromLab = Color.oklab(lightness: redLab.l, a: redLab.a, b: redLab.b, in: .srgb)
  #expect(abs(fromLab.red - 1.0) < 1e-3)
  #expect(abs(fromLab.green) < 1e-3)
  #expect(abs(fromLab.blue) < 1e-3)

  let redLCH = srgbRed.toOKLCH()
  let fromLCH = Color.oklch(lightness: redLCH.l, chroma: redLCH.c, hue: redLCH.h, in: .srgb)
  #expect(abs(fromLCH.red - 1.0) < 1e-3)
  #expect(abs(fromLCH.green) < 1e-3)
  #expect(abs(fromLCH.blue) < 1e-3)

  // Hex initializer preserves alpha
  let hexSemi = Color(hex: 0xFF8000, alpha: 0.25)
  #expect(hexSemi.colorSpace == .srgb)
  #expect(hexSemi.alpha == 0.25)
  #expect(abs(hexSemi.red - 1.0) < 1e-5)
  #expect(abs(hexSemi.green - (128.0 / 255.0)) < 1e-5)
  #expect(abs(hexSemi.blue) < 1e-5)
}

@Test func gamutMappingPreservesHueAndLightness() {
  // Vibrant Display P3 green is strictly outside sRGB gamut (negative red when converted).
  let p3Green = Color(.displayP3, red: 0, green: 1, blue: 0)
  let rawSRGB = p3Green.converted(to: .srgb)
  #expect(!rawSRGB.isInGamut)
  #expect(rawSRGB.red < -0.1)

  let mapped = p3Green.gamutMapped(to: .srgb)
  #expect(mapped.colorSpace == .srgb)
  #expect(mapped.isInGamut)

  let origLCH = p3Green.toOKLCH()
  let mappedLCH = mapped.toOKLCH()
  #expect(abs(mappedLCH.l - origLCH.l) < 0.03)
  #expect(abs(mappedLCH.h - origLCH.h) < 3.0)
  #expect(mappedLCH.c < origLCH.c)
}

@Test func premultipliedAndAchromaticInterpolation() {
  // 1. Premultiplied fade to transparent must preserve RGB (no dark-gray halo!)
  let red = Color(.srgb, red: 1, green: 0, blue: 0, alpha: 1)
  let clearBlack = Color(.srgb, red: 0, green: 0, blue: 0, alpha: 0)
  let midSRGB = red.mix(with: clearBlack, by: 0.5, in: .srgb)
  #expect(abs(midSRGB.red - 1.0) < 1e-5)
  #expect(abs(midSRGB.green) < 1e-5)
  #expect(abs(midSRGB.blue) < 1e-5)
  #expect(abs(midSRGB.alpha - 0.5) < 1e-5)

  let midOKLCH = red.mix(with: clearBlack, by: 0.5, in: .oklch)
  #expect(abs(midOKLCH.red - 1.0) < 1e-3)
  #expect(abs(midOKLCH.alpha - 0.5) < 1e-5)

  // 2. Achromatic hue carry-forward: white -> red in OKLCH keeps red's hue at midpoint
  let white = Color(.srgb, red: 1, green: 1, blue: 1)
  let redHue = red.toOKLCH().h
  let pinkMid = white.mix(with: red, by: 0.5, in: .oklch)
  let pinkHue = pinkMid.toOKLCH().h
  #expect(abs(pinkHue - redHue) < 0.5, "expected hue ~\(redHue), got \(pinkHue)")
}

@Test func oklchHueDirections() {
  // Two colors at hues 30° and 330° (60° apart the short way through 0°, 300° the long way through 180°)
  let c1 = Color.oklch(lightness: 0.65, chroma: 0.12, hue: 30, in: .displayP3)
  let c2 = Color.oklch(lightness: 0.65, chroma: 0.12, hue: 330, in: .displayP3)

  let shorter = c1.mix(with: c2, by: 0.5, in: .oklch, hueDirection: .shorter, outputSpace: .displayP3).toOKLCH().h
  let longer = c1.mix(with: c2, by: 0.5, in: .oklch, hueDirection: .longer, outputSpace: .displayP3).toOKLCH().h
  let increasing = c1.mix(with: c2, by: 0.5, in: .oklch, hueDirection: .increasing, outputSpace: .displayP3).toOKLCH().h
  let decreasing = c1.mix(with: c2, by: 0.5, in: .oklch, hueDirection: .decreasing, outputSpace: .displayP3).toOKLCH().h

  // Shorter goes 30 -> 0 -> 330 (midpoint 0°/360°)
  #expect(min(shorter, 360 - shorter) < 1.0, "shorter=\(shorter)")
  // Longer goes 30 -> 180 -> 330 (midpoint 180°)
  #expect(abs(longer - 180.0) < 1.0, "longer=\(longer)")
  // Increasing goes 30 -> 330 (midpoint 180°)
  #expect(abs(increasing - 180.0) < 1.0, "increasing=\(increasing)")
  // Decreasing goes 30 -> 0 -> 330 (midpoint 0°/360°)
  #expect(min(decreasing, 360 - decreasing) < 1.0, "decreasing=\(decreasing)")
}

@Test func gradientSamplingExtendModesAndLUT() {
  let grad = Gradient.linear(
    from: .zero, to: Point(100, 0),
    extend: .reflect,
    interpolationSpace: .oklab
  ) {
    Color(.srgb, red: 1, green: 0, blue: 0)
    Color(.srgb, red: 0, green: 0, blue: 1)
  }

  let s0 = grad.sample(at: 0.0, outputSpace: .srgb)
  let s1 = grad.sample(at: 1.0, outputSpace: .srgb)
  let sReflected = grad.sample(at: 1.5, outputSpace: .srgb)
  let sMid = grad.sample(at: 0.5, outputSpace: .srgb)
  #expect(abs(s0.red - 1.0) < 1e-4 && abs(s0.blue) < 1e-4)
  #expect(abs(s1.blue - 1.0) < 1e-4 && abs(s1.red) < 1e-4)
  #expect(abs(sReflected.red - sMid.red) < 1e-4 && abs(sReflected.blue - sMid.blue) < 1e-4)

  // Transparent extend returns 0 alpha outside 0...1
  var transGrad = grad
  transGrad.extend = .transparent
  #expect(transGrad.sample(at: -0.1).alpha == 0)
  #expect(transGrad.sample(at: 1.1).alpha == 0)

  // Bake LUT produces expected endpoints in premultiplied 0...255 scale
  let lut = grad.bakeLUT(count: 64, outputSpace: .srgb)
  #expect(lut.count == 64)
  #expect(abs(lut[0].x - 255.0) < 1e-2 && abs(lut[0].w - 255.0) < 1e-2)
  #expect(abs(lut[63].z - 255.0) < 1e-2 && abs(lut[63].w - 255.0) < 1e-2)
}

private enum Gamma22SRGB: ColorSpaceProtocol {
  static var linearSpace: ColorSpace { .linearSRGB }
  static var encodedSpace: ColorSpace { ColorSpace(Gamma22SRGB.self) }
  static func decodeChannel(_ x: Float) -> Float {
    (x < 0 ? -1 : 1) * pow(abs(x), 2.2)
  }
  static func encodeChannel(_ x: Float) -> Float {
    (x < 0 ? -1 : 1) * pow(abs(x), 1.0 / 2.2)
  }
  static func linearToXYZ(_ v: SIMD3<Float>) -> SIMD3<Float> { LinearSRGB.linearToXYZ(v) }
  static func xyzToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> { LinearSRGB.xyzToLinear(v) }
}

private extension ColorSpace {
  static let gamma22 = ColorSpace(Gamma22SRGB.self)
}

private extension ColorInterpolatingSpace {
  static let gamma22 = ColorInterpolatingSpace(Gamma22SRGB.self)
}

@Test func customProtocolColorSpaceAndMetatypeInterop() {
  // Construct directly via metatype OR static dot-syntax alias
  let c1 = Color(Gamma22SRGB.self, red: 0.5, green: 0.25, blue: 0.75)
  let c2 = Color(.gamma22, red: 0.5, green: 0.25, blue: 0.75)
  #expect(c1 == c2)
  #expect(c1.colorSpace == .gamma22)
  #expect(c1.colorSpace != .srgb)

  // Round-trip through sRGB and Display P3
  let back = c1.converted(to: SRGB.self).converted(to: .displayP3).converted(to: .gamma22)
  #expect(abs(back.red - 0.5) < 1e-4)
  #expect(abs(back.green - 0.25) < 1e-4)
  #expect(abs(back.blue - 0.75) < 1e-4)

  // Custom ColorSpaceProtocol automatically works as a ColorInterpolatingSpace in mix() & Gradient
  let grad = Gradient.linear(from: .zero, to: Point(10, 0), interpolationSpace: .gamma22) {
    Color(.gamma22, red: 0, green: 0, blue: 0)
    Color(.gamma22, red: 1, green: 1, blue: 1)
  }
  let mid = grad.sample(at: 0.5, outputSpace: .gamma22)
  #expect(abs(mid.red - 0.5) < 1e-4)
  #expect(abs(mid.green - 0.5) < 1e-4)
  #expect(abs(mid.blue - 0.5) < 1e-4)
}

@Test func allRasterizersRespectSurfaceColorSpace() throws {
  let square = Path { p in
    p.move(to: Point(2, 2))
    p.line(to: Point(14, 2))
    p.line(to: Point(14, 14))
    p.line(to: Point(2, 14))
    p.close()
  }

  // 1. Rendering an sRGB color into a .linearSRGB surface stores linearized values across all 4 backends
  let srgbMidGray = Color(.srgb, red: 0.5, green: 0.5, blue: 0.5)
  let expectedLinear = srgbMidGray.storage(in: .linearSRGB)
  #expect(unpack(expectedLinear).x < 60.0)  // 0.5^2.2 ≈ 0.214 -> ~55/255, far below 128!

  var rec = Recording()
  rec.fill(square, color: srgbMidGray)

  for algo in FillAlgorithm.allCases {
    var surf = Surface(width: 16, height: 16, colorSpace: .linearSRGB)
    let renderer = Renderer(fillAlgorithm: algo, threads: 2)
    renderer.render(rec, into: &surf)
    let px = unpack(surf.pixels[8 * 16 + 8])
    let exp = unpack(expectedLinear)
    #expect(abs(px.x - exp.x) <= 1.0, "algo=\(algo) got=\(px.x) expected=\(exp.x)")
    #expect(abs(px.y - exp.y) <= 1.0, "algo=\(algo) got=\(px.y) expected=\(exp.y)")
    #expect(abs(px.z - exp.z) <= 1.0, "algo=\(algo) got=\(px.z) expected=\(exp.z)")
  }

  // 2. Saving a .linearSRGB surface to PNG encodes back to sRGB (~128/255)
  #if ImageIO
    let tmpPath = FileManager.default.temporaryDirectory
      .appendingPathComponent("strip102_linear_png_\(UUID().uuidString).png").path
    defer { try? FileManager.default.removeItem(atPath: tmpPath) }

    var linSurf = Surface(width: 4, height: 4, colorSpace: .linearSRGB)
    linSurf.clear(to: srgbMidGray)
    try linSurf.save(to: tmpPath)

    let loaded = try Image(contentsOfFile: tmpPath)
    let px = unpack(loaded[0, 0])
    #expect(abs(px.x - 128.0) <= 2.0, "expected sRGB ~128, got \(px.x)")
  #endif
}
