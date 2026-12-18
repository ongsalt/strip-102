import Foundation

// MARK: - OKLab / OKLCH Matrices & Conversions (CSS Color 4 / Ottosson)

private let kXYZToLMS = ColorMat3x3(
  SIMD3(0.8190224379967030, 0.3619062600528904, -0.1288737815209879),
  SIMD3(0.0329836539323885, 0.9292868615863434, 0.0361446663506424),
  SIMD3(0.0481771893596242, 0.2642395317527308, 0.6335478284694309)
)

private let kLMSToXYZ = ColorMat3x3(
  SIMD3(1.2268798758459243, -0.5578149944602171, 0.2813910456659647),
  SIMD3(-0.0405757452148008, 1.1122868032803170, -0.0717110580655164),
  SIMD3(-0.0763729366746601, -0.4214933324022432, 1.5869240198367816)
)

private let kLMSPrimeToOKLab = ColorMat3x3(
  SIMD3(0.2104542683093140, 0.7936177747023054, -0.0040720430116193),
  SIMD3(1.9779985324311684, -2.4285922420485799, 0.4505937096174110),
  SIMD3(0.0259040424655478, 0.7827717124575296, -0.8086757549230774)
)

private let kOKLabToLMSPrime = ColorMat3x3(
  SIMD3(1.0, 0.3963377773761749, 0.2158037573099136),
  SIMD3(1.0, -0.1055613458156586, -0.0638541728258133),
  SIMD3(1.0, -0.0894841775298119, -1.2914855480194092)
)

private let kAchromaticChromaEps: Float = 1e-6

@inline(__always)
func xyzToOKLab(_ xyz: SIMD3<Float>) -> SIMD3<Float> {
  let lms = kXYZToLMS.multiply(xyz)
  let lmsPrime = SIMD3(cbrt(lms.x), cbrt(lms.y), cbrt(lms.z))
  return kLMSPrimeToOKLab.multiply(lmsPrime)
}

@inline(__always)
func okLabToXYZ(_ lab: SIMD3<Float>) -> SIMD3<Float> {
  let p = kOKLabToLMSPrime.multiply(lab)
  let lms = p * p * p
  return kLMSToXYZ.multiply(lms)
}

@inline(__always)
private func wrapDegrees360(_ h: Float) -> Float {
  let r = h.truncatingRemainder(dividingBy: 360.0)
  return r < 0 ? r + 360.0 : r
}

@inline(__always)
func okLabToOKLCH(_ lab: SIMD3<Float>) -> SIMD3<Float> {
  let c = hypot(lab.y, lab.z)
  let h = c < kAchromaticChromaEps ? 0.0 : wrapDegrees360(atan2(lab.z, lab.y) * (180.0 / .pi))
  return SIMD3(lab.x, c, h)
}

@inline(__always)
func okLCHToOKLab(_ lch: SIMD3<Float>) -> SIMD3<Float> {
  let rad = lch.z * (.pi / 180.0)
  return SIMD3(lch.x, lch.y * cos(rad), lch.y * sin(rad))
}

/// CSS Color 4 §12.4 hue angle interpolation (angles in degrees `[0, 360)`).
@inline(__always)
private func interpolateHue(_ h1Raw: Float, _ h2Raw: Float, t: Float, direction: HueDirection)
  -> Float
{
  var h1 = wrapDegrees360(h1Raw)
  var h2 = wrapDegrees360(h2Raw)
  let diff = h2 - h1

  switch direction {
  case .shorter:
    if diff > 180.0 {
      h1 += 360.0
    } else if diff < -180.0 {
      h2 += 360.0
    }
  case .longer:
    if diff > 0.0 && diff < 180.0 {
      h1 += 360.0
    } else if diff > -180.0 && diff <= 0.0 {
      h2 += 360.0
    }
  case .increasing:
    if h2 < h1 { h2 += 360.0 }
  case .decreasing:
    if h1 < h2 { h1 += 360.0 }
  }

  return wrapDegrees360(h1 + (h2 - h1) * t)
}

@inline(__always)
func interpolateRectangular(
  _ c0: Color,
  _ c1: Color,
  t: Float,
  toWork: (Color) -> SIMD3<Float>,
  fromWork: (SIMD3<Float>) -> SIMD3<Float>,
  outputSpace: ColorSpace
) -> Color {
  let a0 = c0.alpha.clamped(from: 0, to: 1)
  let a1 = c1.alpha.clamped(from: 0, to: 1)
  let alpha = a0 + (a1 - a0) * t

  let transparent0 = a0 <= 0
  let transparent1 = a1 <= 0
  if transparent0 && transparent1 {
    return Color(outputSpace, red: 0, green: 0, blue: 0, alpha: 0)
  }

  var v0 = toWork(c0)
  var v1 = toWork(c1)
  if transparent0 {
    v0 = v1
  } else if transparent1 {
    v1 = v0
  }

  let premul = (v0 * a0) + (v1 * a1 - v0 * a0) * t
  let mixed = alpha > 0 ? (premul * (1.0 / alpha)) : SIMD3<Float>.zero
  let rgb = fromWork(mixed)
  return Color(outputSpace, red: rgb.x, green: rgb.y, blue: rgb.z, alpha: alpha)
}

// MARK: - ColorInterpolatingSpaceProtocol

/// Protocol for any color interpolation space (RGB, perceptual OKLab/OKLCH, or user-defined).
///
/// Conform an uninhabited `enum` with static methods and wrap it via
/// `ColorInterpolatingSpace(MySpace.self)` (or add a static alias on `ColorInterpolatingSpace`).
public protocol ColorInterpolatingSpaceProtocol: Sendable {
  /// Default RGB output space when converting a mixed color out of this interpolation space.
  static var defaultOutputSpace: ColorSpace { get }
  /// True for polar cylindrical spaces (e.g. `OKLCH`) whose third channel is a hue angle in degrees.
  static var isPolar: Bool { get }
  /// Interpolates `c0` to `c1` at factor `t` and returns a `Color` in `outputSpace`.
  static func interpolate(
    _ c0: Color,
    _ c1: Color,
    t: Float,
    hueDirection: HueDirection,
    outputSpace: ColorSpace
  ) -> Color
}

extension ColorInterpolatingSpaceProtocol {
  public static var isPolar: Bool { false }
}

// MARK: - Built-In Perceptual Interpolating Spaces

/// Perceptual OKLab color interpolation space (CSS Color 4 / Ottosson).
public enum OKLab: ColorInterpolatingSpaceProtocol {
  public static var defaultOutputSpace: ColorSpace { .srgb }

  public static func interpolate(
    _ c0: Color,
    _ c1: Color,
    t: Float,
    hueDirection: HueDirection,
    outputSpace: ColorSpace
  ) -> Color {
    interpolateRectangular(
      c0, c1, t: t,
      toWork: { xyzToOKLab($0.toXYZ()) },
      fromWork: { outputSpace.fromXYZ(okLabToXYZ($0)) },
      outputSpace: outputSpace)
  }
}

/// Cylindrical perceptual OKLCH color interpolation space (CSS Color 4 / Ottosson).
public enum OKLCH: ColorInterpolatingSpaceProtocol {
  public static var defaultOutputSpace: ColorSpace { .srgb }
  public static var isPolar: Bool { true }

  public static func interpolate(
    _ c0: Color,
    _ c1: Color,
    t: Float,
    hueDirection: HueDirection,
    outputSpace: ColorSpace
  ) -> Color {
    let a0 = c0.alpha.clamped(from: 0, to: 1)
    let a1 = c1.alpha.clamped(from: 0, to: 1)
    let alpha = a0 + (a1 - a0) * t

    let transparent0 = a0 <= 0
    let transparent1 = a1 <= 0
    if transparent0 && transparent1 {
      return Color(outputSpace, red: 0, green: 0, blue: 0, alpha: 0)
    }

    var v0 = okLabToOKLCH(xyzToOKLab(c0.toXYZ()))
    var v1 = okLabToOKLCH(xyzToOKLab(c1.toXYZ()))
    if transparent0 {
      v0 = v1
    } else if transparent1 {
      v1 = v0
    }

    // Powerless hue on achromatic colors (CSS Color 4 §12.2)
    let achromatic0 = v0.y < kAchromaticChromaEps
    let achromatic1 = v1.y < kAchromaticChromaEps
    let h: Float
    if achromatic0 && achromatic1 {
      h = 0.0
    } else if achromatic0 {
      h = v1.z
    } else if achromatic1 {
      h = v0.z
    } else {
      h = interpolateHue(v0.z, v1.z, t: t, direction: hueDirection)
    }

    // Premultiply L and C (never H)
    let pL = (v0.x * a0) + (v1.x * a1 - v0.x * a0) * t
    let pC = (v0.y * a0) + (v1.y * a1 - v0.y * a0) * t
    let invA = alpha > 0 ? (1.0 / alpha) : 0.0
    let lch = SIMD3(pL * invA, pC * invA, h)
    let rgb = outputSpace.fromXYZ(okLabToXYZ(okLCHToOKLab(lch)))
    return Color(outputSpace, red: rgb.x, green: rgb.y, blue: rgb.z, alpha: alpha)
  }
}

// MARK: - ColorInterpolatingSpace Value Handle

/// Value-type handle wrapping any `ColorInterpolatingSpaceProtocol.Type` (16 bytes, `BitwiseCopyable`, zero ARC).
///
/// Built-in spaces are exposed as static aliases (`.srgb`, `.displayP3`, `.oklab`, `.oklch`, ...).
/// User-defined spaces can be passed via `ColorInterpolatingSpace(MySpace.self)` or aliased in an extension.
public struct ColorInterpolatingSpace: Sendable, Equatable, Hashable, BitwiseCopyable {
  public let type: any ColorInterpolatingSpaceProtocol.Type

  @inline(__always)
  public init(_ type: any ColorInterpolatingSpaceProtocol.Type) {
    self.type = type
  }

  public static let srgb = ColorInterpolatingSpace(SRGB.self)
  public static let linearSRGB = ColorInterpolatingSpace(LinearSRGB.self)
  public static let displayP3 = ColorInterpolatingSpace(DisplayP3.self)
  public static let linearDisplayP3 = ColorInterpolatingSpace(LinearDisplayP3.self)
  public static let rec2020 = ColorInterpolatingSpace(Rec2020.self)
  public static let linearRec2020 = ColorInterpolatingSpace(LinearRec2020.self)
  public static let oklab = ColorInterpolatingSpace(OKLab.self)
  public static let oklch = ColorInterpolatingSpace(OKLCH.self)

  @inline(__always)
  public static func == (lhs: ColorInterpolatingSpace, rhs: ColorInterpolatingSpace) -> Bool {
    ObjectIdentifier(lhs.type) == ObjectIdentifier(rhs.type)
  }

  public func hash(into hasher: inout Hasher) {
    hasher.combine(ObjectIdentifier(type))
  }

  @inline(__always) public var defaultOutputSpace: ColorSpace { type.defaultOutputSpace }
  @inline(__always) public var isPolar: Bool { type.isPolar }

  /// Interpolates `c0` to `c1` at factor `t` using this space's mixing rules.
  public func interpolate(
    _ c0: Color,
    _ c1: Color,
    t: Float,
    hueDirection: HueDirection = .shorter,
    outputSpace: ColorSpace? = nil
  ) -> Color {
    type.interpolate(
      c0, c1, t: t, hueDirection: hueDirection, outputSpace: outputSpace ?? defaultOutputSpace)
  }
}

// MARK: - Color OKLab / OKLCH, Gamut Mapping & Mixing

extension Color {
  /// Creates a `Color` from OKLab coordinates (`lightness` in `0...1`, `a`/`b` around `-0.4...0.4`).
  public static func oklab(
    lightness l: Float,
    a: Float,
    b: Float,
    alpha: Float = 1.0,
    in space: ColorSpace = .srgb
  ) -> Color {
    let rgb = space.fromXYZ(okLabToXYZ(SIMD3(l, a, b)))
    return Color(space, red: rgb.x, green: rgb.y, blue: rgb.z, alpha: alpha)
  }

  /// Creates a `Color` from OKLCH coordinates (`lightness` in `0...1`, `chroma >= 0`, `hue` in degrees).
  public static func oklch(
    lightness l: Float,
    chroma c: Float,
    hue h: Float,
    alpha: Float = 1.0,
    in space: ColorSpace = .srgb
  ) -> Color {
    let lab = okLCHToOKLab(SIMD3(l, max(0, c), h))
    let rgb = space.fromXYZ(okLabToXYZ(lab))
    return Color(space, red: rgb.x, green: rgb.y, blue: rgb.z, alpha: alpha)
  }

  /// Converts this color to perceptual OKLab `(l, a, b)`.
  public func toOKLab() -> (l: Float, a: Float, b: Float) {
    let v = xyzToOKLab(toXYZ())
    return (v.x, v.y, v.z)
  }

  /// Converts this color to cylindrical OKLCH `(l, c, h)` with `h` in degrees `[0, 360)`.
  public func toOKLCH() -> (l: Float, c: Float, h: Float) {
    let v = okLabToOKLCH(xyzToOKLab(toXYZ()))
    return (v.x, v.y, v.z)
  }

  /// Perceptual CSS Color 4 gamut mapping into `destination` via OKLCH chroma reduction,
  /// preserving lightness and hue instead of shifting hue via per-channel clamping.
  public func gamutMapped(to destination: ColorSpace) -> Color {
    let direct = converted(to: destination)
    if direct.isInGamut { return direct }

    let lab = xyzToOKLab(toXYZ())
    if lab.x <= 0.0 {
      return Color(destination, red: 0, green: 0, blue: 0, alpha: alpha)
    }
    if lab.x >= 1.0 {
      return Color(destination, red: 1, green: 1, blue: 1, alpha: alpha)
    }

    let lch = okLabToOKLCH(lab)
    let jnd: Float = 0.02
    let eps: Float = 0.0001
    var lo: Float = 0.0
    var hi: Float = lch.y
    var clipped = direct.clamped()

    for _ in 0..<16 {
      if hi - lo < eps { break }
      let mid = 0.5 * (lo + hi)
      let candLab = okLCHToOKLab(SIMD3(lch.x, mid, lch.z))
      let candRGB = destination.fromXYZ(okLabToXYZ(candLab))
      if candRGB.x >= 0 && candRGB.x <= 1 && candRGB.y >= 0 && candRGB.y <= 1
        && candRGB.z >= 0 && candRGB.z <= 1
      {
        lo = mid
        clipped = Color(destination, red: candRGB.x, green: candRGB.y, blue: candRGB.z, alpha: alpha)
      } else {
        let clampedRGB = SIMD3(
          candRGB.x.clamped(from: 0, to: 1),
          candRGB.y.clamped(from: 0, to: 1),
          candRGB.z.clamped(from: 0, to: 1))
        let clampedLab = xyzToOKLab(destination.toXYZ(clampedRGB))
        let delta = clampedLab - candLab
        let dist = (delta * delta).sum().squareRoot()
        if dist < jnd {
          return Color(
            destination, red: clampedRGB.x, green: clampedRGB.y, blue: clampedRGB.z, alpha: alpha)
        }
        hi = mid
      }
    }

    return clipped
  }

  /// Mixes `self` toward `other` by `t` in `space` using CSS Color 4 premultiplied interpolation.
  public func mix(
    with other: Color,
    by t: Float,
    in space: ColorInterpolatingSpace = .oklab,
    hueDirection: HueDirection = .shorter,
    outputSpace: ColorSpace? = nil
  ) -> Color {
    space.interpolate(self, other, t: t, hueDirection: hueDirection, outputSpace: outputSpace)
  }
}
