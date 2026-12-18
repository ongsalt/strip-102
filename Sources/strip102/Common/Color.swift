public struct Color: Sendable, Equatable, BitwiseCopyable {
  public var red: Float
  public var green: Float
  public var blue: Float
  public var alpha: Float = 1.0
  public var colorSpace: ColorSpace

  public init(
    _ colorSpace: ColorSpace = .displayP3, red: Float, green: Float, blue: Float, alpha: Float = 1.0
  ) {
    self.red = red
    self.green = green
    self.blue = blue
    self.alpha = alpha
    self.colorSpace = colorSpace
  }

  public init(
    _ colorSpace: any ColorSpaceProtocol.Type,
    red: Float,
    green: Float,
    blue: Float,
    alpha: Float = 1.0
  ) {
    self.init(ColorSpace(colorSpace), red: red, green: green, blue: blue, alpha: alpha)
  }

  public init(hex rgb: UInt32, alpha: Float = 1.0, colorSpace: ColorSpace = .srgb) {
    let r = Float((rgb >> 16) & 0xFF) / 255.0
    let g = Float((rgb >> 8) & 0xFF) / 255.0
    let b = Float((rgb >> 0) & 0xFF) / 255.0
    self = Color(colorSpace, red: r, green: g, blue: b, alpha: alpha)
  }

  @inline(__always)
  public var rgb: SIMD3<Float> {
    SIMD3(red, green, blue)
  }

  var values: (Float, Float, Float, Float) {
    (red, green, blue, alpha)
  }

  /// True when all three RGB channels lie within `0...1` for `colorSpace`.
  public var isInGamut: Bool {
    red >= 0 && red <= 1 && green >= 0 && green <= 1 && blue >= 0 && blue <= 1
  }

  /// Simple channel clamp into `0...1` (and alpha into `0...1`).
  public func clamped() -> Color {
    Color(
      colorSpace,
      red: red.clamped(from: 0, to: 1),
      green: green.clamped(from: 0, to: 1),
      blue: blue.clamped(from: 0, to: 1),
      alpha: alpha.clamped(from: 0, to: 1))
  }

  /// Converts this color to CIE XYZ (D65).
  public func toXYZ() -> SIMD3<Float> {
    colorSpace.toXYZ(rgb)
  }

  /// Exact (unclamped) conversion to `destination`. Extended out-of-gamut values are preserved.
  public func converted(to destination: ColorSpace) -> Color {
    if colorSpace == destination { return self }
    let out = colorSpace.convert(rgb, to: destination)
    return Color(destination, red: out.x, green: out.y, blue: out.z, alpha: alpha)
  }

  /// Exact (unclamped) conversion to a `ColorSpaceProtocol` metatype (e.g. `SRGB.self`).
  public func converted(to destination: any ColorSpaceProtocol.Type) -> Color {
    converted(to: ColorSpace(destination))
  }

  /// Linear-light version of this color (with `colorSpace` updated to `colorSpace.linearSpace`).
  public var linearized: Color {
    converted(to: colorSpace.linearSpace)
  }

  /// Gamma-encoded version of this color (with `colorSpace` updated to `colorSpace.encodedSpace`).
  public var encoded: Color {
    converted(to: colorSpace.encodedSpace)
  }

  var premultiplied: Color {
    Color(
      colorSpace,
      red: red * alpha,
      green: green * alpha,
      blue: blue * alpha,
      alpha: alpha
    )
  }
}

extension Color {
  public static let transparent = Color(red: 0, green: 0, blue: 0, alpha: 0)
  public static let black = Color(red: 0, green: 0, blue: 0)
  public static let white = Color(red: 1, green: 1, blue: 1)

  public static let red = Color(red: 1.0, green: 0.2196, blue: 0.2353)
  public static let orange = Color(red: 1.0, green: 0.5529, blue: 0.1569)
  public static let yellow = Color(red: 1.0, green: 0.8, blue: 0.0)
  public static let green = Color(red: 0.2039, green: 0.7804, blue: 0.349)
  public static let mint = Color(red: 0.0, green: 0.7843, blue: 0.702)
  public static let teal = Color(red: 0.0, green: 0.7647, blue: 0.8157)
  public static let cyan = Color(red: 0.0, green: 0.7529, blue: 0.9098)
  public static let blue = Color(red: 0.0, green: 0.5333, blue: 1.0)
  public static let indigo = Color(red: 0.3804, green: 0.3333, blue: 0.9608)
  public static let purple = Color(red: 0.7961, green: 0.1882, blue: 0.8784)
  public static let pink = Color(red: 1.0, green: 0.1765, blue: 0.3333)
  public static let brown = Color(red: 0.6745, green: 0.498, blue: 0.3686)

  public func with(alpha: Float) -> Self {
    var new = self
    new.alpha = alpha
    return new
  }
}

/// RGBA8 straight-alpha color, quantized straight from `Color` with no linear-light conversion.
public struct Color8: Sendable, Equatable, Hashable {
  public var red: UInt8
  public var green: UInt8
  public var blue: UInt8
  public var alpha: UInt8

  public init(red: UInt8, green: UInt8, blue: UInt8, alpha: UInt8 = 255) {
    self.red = red
    self.green = green
    self.blue = blue
    self.alpha = alpha
  }

  public init(_ color: Color, in targetSpace: ColorSpace = .srgb) {
    let c = color.colorSpace == targetSpace ? color : color.gamutMapped(to: targetSpace)
    self.red = UInt8((c.red.clamped(from: 0, to: 1) * 255).rounded())
    self.green = UInt8((c.green.clamped(from: 0, to: 1) * 255).rounded())
    self.blue = UInt8((c.blue.clamped(from: 0, to: 1) * 255).rounded())
    self.alpha = UInt8((c.alpha.clamped(from: 0, to: 1) * 255).rounded())
  }
}
