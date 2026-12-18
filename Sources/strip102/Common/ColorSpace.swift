import Foundation

// MARK: - Internal 3x3 Color Matrix

struct ColorMat3x3: Sendable, BitwiseCopyable {
  var r0: SIMD3<Float>
  var r1: SIMD3<Float>
  var r2: SIMD3<Float>

  @inline(__always)
  init(_ r0: SIMD3<Float>, _ r1: SIMD3<Float>, _ r2: SIMD3<Float>) {
    self.r0 = r0
    self.r1 = r1
    self.r2 = r2
  }

  @inline(__always)
  func multiply(_ v: SIMD3<Float>) -> SIMD3<Float> {
    SIMD3(
      (r0 * v).sum(),
      (r1 * v).sum(),
      (r2 * v).sum()
    )
  }
}

// Exact CSS Color 4 D65 matrices (derived from CIE 1931 xy primaries with D65 white point).
private let kLinSRGBToXYZ = ColorMat3x3(
  SIMD3(0.4123907992659595, 0.3575843393838780, 0.1804807884018343),
  SIMD3(0.21263900587151036, 0.7151686787677560, 0.07219231536073371),
  SIMD3(0.01933081871559185, 0.11919477979462599, 0.9505321522496607)
)

private let kXYZToLinSRGB = ColorMat3x3(
  SIMD3(3.2409699419045213, -1.5373831775700935, -0.4986107602930033),
  SIMD3(-0.9692436362808798, 1.8759675015077206, 0.04155505740717561),
  SIMD3(0.05563007969699361, -0.20397695888897657, 1.0569715142428786)
)

private let kLinP3ToXYZ = ColorMat3x3(
  SIMD3(0.4865709486482162, 0.26566769316909306, 0.1982172852343625),
  SIMD3(0.2289745640697488, 0.6917385218365064, 0.079286914093745),
  SIMD3(0.0000000000000000, 0.04511338185890264, 1.043944368900976)
)

private let kXYZToLinP3 = ColorMat3x3(
  SIMD3(2.493496911941425, -0.9313836179191239, -0.40271078445071684),
  SIMD3(-0.8294889695615747, 1.7626640603183463, 0.023624685841943577),
  SIMD3(0.03584583024378447, -0.07617238926804182, 0.9568845240076872)
)

private let kLinRec2020ToXYZ = ColorMat3x3(
  SIMD3(0.6369580483012914, 0.14461690358620832, 0.1688809751641721),
  SIMD3(0.2627002120112671, 0.6779980715188708, 0.05930171646986196),
  SIMD3(0.0000000000000000, 0.028072693049087428, 1.060985057710791)
)

private let kXYZToLinRec2020 = ColorMat3x3(
  SIMD3(1.7166511879712674, -0.35567078377639233, -0.25336628137365974),
  SIMD3(-0.6666843518324892, 1.6164812366349395, 0.01576854581391113),
  SIMD3(0.017639857445310783, -0.042770613257808524, 0.9421031212354738)
)

// MARK: - Transfer Functions (Extended-Range Signed)

@inline(__always)
private func srgbToLinear(_ x: Float) -> Float {
  let sign: Float = x < 0 ? -1 : 1
  let a = abs(x)
  return sign * (a <= 0.04045 ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4))
}

@inline(__always)
private func linearToSRGB(_ x: Float) -> Float {
  let sign: Float = x < 0 ? -1 : 1
  let a = abs(x)
  return sign * (a <= 0.0031308 ? (a * 12.92) : (1.055 * pow(a, 1.0 / 2.4) - 0.055))
}

private let kRec2020Alpha: Float = 1.09929682680944
private let kRec2020Beta: Float = 0.018053968510807

@inline(__always)
private func rec2020ToLinear(_ x: Float) -> Float {
  let sign: Float = x < 0 ? -1 : 1
  let a = abs(x)
  return sign
    * (a < 4.5 * kRec2020Beta
      ? (a / 4.5)
      : pow((a + kRec2020Alpha - 1.0) / kRec2020Alpha, 1.0 / 0.45))
}

@inline(__always)
private func linearToRec2020(_ x: Float) -> Float {
  let sign: Float = x < 0 ? -1 : 1
  let a = abs(x)
  return sign
    * (a < kRec2020Beta
      ? (a * 4.5)
      : (kRec2020Alpha * pow(a, 0.45) - (kRec2020Alpha - 1.0)))
}

// MARK: - ColorSpaceProtocol

/// Protocol for any D65 RGB color space (built-in or user-defined such as ACEScg / AdobeRGB).
///
/// Conforming types automatically conform to `ColorInterpolatingSpaceProtocol` using CSS Color 4
/// premultiplied rectangular interpolation.
public protocol ColorSpaceProtocol: ColorInterpolatingSpaceProtocol {
  /// True when channel values are linear light (no transfer curve).
  static var isLinear: Bool { get }
  /// Linear-light counterpart sharing the same primaries.
  static var linearSpace: ColorSpace { get }
  /// Gamma-encoded counterpart sharing the same primaries.
  static var encodedSpace: ColorSpace { get }
  /// Decodes a single channel from this space's transfer curve into linear light.
  static func decodeChannel(_ x: Float) -> Float
  /// Encodes a single linear-light channel using this space's transfer curve.
  static func encodeChannel(_ x: Float) -> Float
  /// Converts linear-light RGB in `Self` to CIE XYZ (D65).
  static func linearToXYZ(_ linear: SIMD3<Float>) -> SIMD3<Float>
  /// Converts CIE XYZ (D65) to linear-light RGB in `Self`.
  static func xyzToLinear(_ xyz: SIMD3<Float>) -> SIMD3<Float>
}

extension ColorSpaceProtocol {
  public static var isLinear: Bool { false }
  public static var defaultOutputSpace: ColorSpace { ColorSpace(Self.self) }

  @inline(__always)
  public static func decode(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
    if isLinear { return rgb }
    return SIMD3(decodeChannel(rgb.x), decodeChannel(rgb.y), decodeChannel(rgb.z))
  }

  @inline(__always)
  public static func encode(_ linear: SIMD3<Float>) -> SIMD3<Float> {
    if isLinear { return linear }
    return SIMD3(encodeChannel(linear.x), encodeChannel(linear.y), encodeChannel(linear.z))
  }

  @inline(__always)
  public static func toXYZ(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
    linearToXYZ(decode(rgb))
  }

  @inline(__always)
  public static func fromXYZ(_ xyz: SIMD3<Float>) -> SIMD3<Float> {
    encode(xyzToLinear(xyz))
  }

  public static func interpolate(
    _ c0: Color,
    _ c1: Color,
    t: Float,
    hueDirection: HueDirection,
    outputSpace: ColorSpace
  ) -> Color {
    let space = ColorSpace(Self.self)
    return interpolateRectangular(
      c0, c1, t: t,
      toWork: { $0.colorSpace.convert($0.rgb, to: space) },
      fromWork: { space.convert($0, to: outputSpace) },
      outputSpace: outputSpace)
  }
}

// MARK: - Built-In RGB Color Spaces

/// IEC 61966-2-1 gamma-encoded sRGB (D65).
public enum SRGB: ColorSpaceProtocol {
  public static var linearSpace: ColorSpace { .linearSRGB }
  public static var encodedSpace: ColorSpace { .srgb }
  @inline(__always) public static func decodeChannel(_ x: Float) -> Float { srgbToLinear(x) }
  @inline(__always) public static func encodeChannel(_ x: Float) -> Float { linearToSRGB(x) }
  @inline(__always) public static func linearToXYZ(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kLinSRGBToXYZ.multiply(v)
  }
  @inline(__always) public static func xyzToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kXYZToLinSRGB.multiply(v)
  }
}

/// Linear-light sRGB (sRGB primaries, gamma 1.0, D65).
public enum LinearSRGB: ColorSpaceProtocol {
  public static var isLinear: Bool { true }
  public static var linearSpace: ColorSpace { .linearSRGB }
  public static var encodedSpace: ColorSpace { .srgb }
  @inline(__always) public static func decodeChannel(_ x: Float) -> Float { x }
  @inline(__always) public static func encodeChannel(_ x: Float) -> Float { x }
  @inline(__always) public static func linearToXYZ(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kLinSRGBToXYZ.multiply(v)
  }
  @inline(__always) public static func xyzToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kXYZToLinSRGB.multiply(v)
  }
}

/// Display P3 (DCI-P3 primaries, sRGB transfer function, D65).
public enum DisplayP3: ColorSpaceProtocol {
  public static var linearSpace: ColorSpace { .linearDisplayP3 }
  public static var encodedSpace: ColorSpace { .displayP3 }
  @inline(__always) public static func decodeChannel(_ x: Float) -> Float { srgbToLinear(x) }
  @inline(__always) public static func encodeChannel(_ x: Float) -> Float { linearToSRGB(x) }
  @inline(__always) public static func linearToXYZ(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kLinP3ToXYZ.multiply(v)
  }
  @inline(__always) public static func xyzToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kXYZToLinP3.multiply(v)
  }
}

/// Linear-light Display P3 (D65).
public enum LinearDisplayP3: ColorSpaceProtocol {
  public static var isLinear: Bool { true }
  public static var linearSpace: ColorSpace { .linearDisplayP3 }
  public static var encodedSpace: ColorSpace { .displayP3 }
  @inline(__always) public static func decodeChannel(_ x: Float) -> Float { x }
  @inline(__always) public static func encodeChannel(_ x: Float) -> Float { x }
  @inline(__always) public static func linearToXYZ(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kLinP3ToXYZ.multiply(v)
  }
  @inline(__always) public static func xyzToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kXYZToLinP3.multiply(v)
  }
}

/// ITU-R BT.2020 (Rec.2020 primaries, BT.2020 transfer function, D65).
public enum Rec2020: ColorSpaceProtocol {
  public static var linearSpace: ColorSpace { .linearRec2020 }
  public static var encodedSpace: ColorSpace { .rec2020 }
  @inline(__always) public static func decodeChannel(_ x: Float) -> Float { rec2020ToLinear(x) }
  @inline(__always) public static func encodeChannel(_ x: Float) -> Float { linearToRec2020(x) }
  @inline(__always) public static func linearToXYZ(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kLinRec2020ToXYZ.multiply(v)
  }
  @inline(__always) public static func xyzToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kXYZToLinRec2020.multiply(v)
  }
}

/// Linear-light Rec.2020 (D65).
public enum LinearRec2020: ColorSpaceProtocol {
  public static var isLinear: Bool { true }
  public static var linearSpace: ColorSpace { .linearRec2020 }
  public static var encodedSpace: ColorSpace { .rec2020 }
  @inline(__always) public static func decodeChannel(_ x: Float) -> Float { x }
  @inline(__always) public static func encodeChannel(_ x: Float) -> Float { x }
  @inline(__always) public static func linearToXYZ(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kLinRec2020ToXYZ.multiply(v)
  }
  @inline(__always) public static func xyzToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> {
    kXYZToLinRec2020.multiply(v)
  }
}

// MARK: - ColorSpace Value Handle

/// Value-type handle wrapping any `ColorSpaceProtocol.Type` (16 bytes, `BitwiseCopyable`, zero ARC).
///
/// Built-in spaces are exposed as static aliases (`.srgb`, `.displayP3`, `.rec2020`, ...).
/// User-defined spaces can be passed via `ColorSpace(MySpace.self)` or aliased in an `extension ColorSpace`.
public struct ColorSpace: Sendable, Equatable, Hashable, BitwiseCopyable {
  public let type: any ColorSpaceProtocol.Type

  @inline(__always)
  public init(_ type: any ColorSpaceProtocol.Type) {
    self.type = type
  }

  public static let srgb = ColorSpace(SRGB.self)
  public static let linearSRGB = ColorSpace(LinearSRGB.self)
  public static let displayP3 = ColorSpace(DisplayP3.self)
  public static let linearDisplayP3 = ColorSpace(LinearDisplayP3.self)
  public static let rec2020 = ColorSpace(Rec2020.self)
  public static let linearRec2020 = ColorSpace(LinearRec2020.self)

  @inline(__always)
  public static func == (lhs: ColorSpace, rhs: ColorSpace) -> Bool {
    ObjectIdentifier(lhs.type) == ObjectIdentifier(rhs.type)
  }

  public func hash(into hasher: inout Hasher) {
    hasher.combine(ObjectIdentifier(type))
  }

  @inline(__always) public var isLinear: Bool { type.isLinear }
  @inline(__always) public var linearSpace: ColorSpace { type.linearSpace }
  @inline(__always) public var encodedSpace: ColorSpace { type.encodedSpace }
  @inline(__always) public var interpolatingSpace: ColorInterpolatingSpace {
    ColorInterpolatingSpace(type)
  }

  @inline(__always) public func decodeChannel(_ x: Float) -> Float { type.decodeChannel(x) }
  @inline(__always) public func encodeChannel(_ x: Float) -> Float { type.encodeChannel(x) }

  @inline(__always)
  public func toXYZ(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
    type.toXYZ(rgb)
  }

  @inline(__always)
  public func fromXYZ(_ xyz: SIMD3<Float>) -> SIMD3<Float> {
    type.fromXYZ(xyz)
  }

  /// Converts an RGB triple directly from `self` into `destination` (unclamped).
  @inline(__always)
  public func convert(_ rgb: SIMD3<Float>, to destination: ColorSpace) -> SIMD3<Float> {
    if self == destination { return rgb }
    let linear = type.decode(rgb)
    if linearSpace == destination.linearSpace {
      return destination.type.encode(linear)
    }
    return destination.type.encode(destination.type.xyzToLinear(type.linearToXYZ(linear)))
  }
}
