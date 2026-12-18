// MARK: - Extend & Sampling Modes

/// How a gradient or image brush behaves outside its `0...1` / source-rect bounds.
public enum ExtendMode: UInt8, Sendable, Equatable, Hashable, BitwiseCopyable {
  /// Clamp to the nearest boundary stop or edge pixel.
  case pad
  /// Tile periodically.
  case `repeat`
  /// Mirror back and forth at every boundary.
  case reflect
  /// Sample as transparent outside the bounds (avoids edge smearing on unclipped images).
  case transparent

  /// Maps a normalized ramp parameter `t` into `0...1`, or returns `nil` for `.transparent` out of bounds.
  @inline(__always)
  public func apply(_ t: Float) -> Float? {
    switch self {
    case .pad:
      return t.clamped(from: 0, to: 1)
    case .repeat:
      return t - t.rounded(.down)
    case .reflect:
      let p = t - 2.0 * (t * 0.5).rounded(.down)
      return p <= 1.0 ? p : (2.0 - p)
    case .transparent:
      return (t >= 0.0 && t <= 1.0) ? t : nil
    }
  }
}

/// Hue interpolation direction for polar color spaces such as `.oklch`.
public enum HueDirection: UInt8, Sendable, Equatable, Hashable, BitwiseCopyable {
  case shorter
  case longer
  case increasing
  case decreasing
}

/// Pixel sampling filter for `ImageBrush`.
public enum ImageSampling: UInt8, Sendable, Equatable, Hashable, BitwiseCopyable {
  /// Nearest-neighbor (crisp pixel art or 1:1 aligned UI).
  case nearest
  /// Bilinear interpolation (smooth scaling and rotation).
  case bilinear
}

// MARK: - Gradients

/// One color anchor along a 1D gradient ramp (`offset` in `0...1`).
public struct ColorStop: Sendable, Equatable, BitwiseCopyable {
  public var offset: Float
  public var color: Color

  public init(offset: Float, color: Color) {
    self.offset = offset
    self.color = color
  }
}

/// Result builder for constructing `[ColorStop]` lists declaratively.
///
/// Accepts `ColorStop`, `(Float, Color)` tuples, plain `Color`s (auto-spaced between neighboring
/// explicit offsets, matching CSS Color 4 stop distribution), arrays, `if`/`else`, `switch`, and `for`.
@resultBuilder
public enum ColorStopBuilder {
  public struct Entry: Sendable, BitwiseCopyable {
    var offset: Float?
    var color: Color
  }

  public static func buildExpression(_ stop: ColorStop) -> [Entry] {
    [Entry(offset: stop.offset, color: stop.color)]
  }

  public static func buildExpression(_ color: Color) -> [Entry] {
    [Entry(offset: nil, color: color)]
  }

  public static func buildExpression(_ pair: (Float, Color)) -> [Entry] {
    [Entry(offset: pair.0, color: pair.1)]
  }

  public static func buildExpression(_ stops: [ColorStop]) -> [Entry] {
    stops.map { Entry(offset: $0.offset, color: $0.color) }
  }

  public static func buildExpression(_ colors: [Color]) -> [Entry] {
    colors.map { Entry(offset: nil, color: $0) }
  }

  public static func buildBlock(_ components: [Entry]...) -> [Entry] {
    var out: [Entry] = []
    var total = 0
    for c in components { total += c.count }
    out.reserveCapacity(total)
    for c in components { out.append(contentsOf: c) }
    return out
  }

  public static func buildOptional(_ component: [Entry]?) -> [Entry] {
    component ?? []
  }

  public static func buildEither(first component: [Entry]) -> [Entry] {
    component
  }

  public static func buildEither(second component: [Entry]) -> [Entry] {
    component
  }

  public static func buildArray(_ components: [[Entry]]) -> [Entry] {
    var out: [Entry] = []
    var total = 0
    for c in components { total += c.count }
    out.reserveCapacity(total)
    for c in components { out.append(contentsOf: c) }
    return out
  }

  public static func buildLimitedAvailability(_ component: [Entry]) -> [Entry] {
    component
  }

  public static func buildFinalResult(_ component: [Entry]) -> [ColorStop] {
    let n = component.count
    guard n > 0 else { return [] }
    if n == 1 {
      return [ColorStop(offset: component[0].offset ?? 0.0, color: component[0].color)]
    }

    var offsets = component.map(\.offset)
    if offsets[0] == nil { offsets[0] = 0.0 }
    if offsets[n - 1] == nil { offsets[n - 1] = 1.0 }

    var i = 1
    while i < n - 1 {
      if offsets[i] == nil {
        let anchorStart = i - 1
        var anchorEnd = i + 1
        while anchorEnd < n && offsets[anchorEnd] == nil {
          anchorEnd += 1
        }
        let startVal = offsets[anchorStart]!
        let endVal = offsets[anchorEnd]!
        let span = Float(anchorEnd - anchorStart)
        for k in (anchorStart + 1)..<anchorEnd {
          offsets[k] = startVal + (endVal - startVal) * Float(k - anchorStart) / span
        }
        i = anchorEnd + 1
      } else {
        i += 1
      }
    }

    var result: [ColorStop] = []
    result.reserveCapacity(n)
    for idx in 0..<n {
      result.append(ColorStop(offset: offsets[idx]!, color: component[idx].color))
    }
    return result
  }
}

/// Spatial mapping from 2D paint-space coordinates to a 1D ramp parameter `t`.
public enum GradientKind: Sendable, Equatable, BitwiseCopyable {
  /// Linear ramp from `start` (`t = 0`) to `end` (`t = 1`).
  case linear(start: Point, end: Point)
  /// Two-point conical / radial ramp from circle `(startCenter, startRadius)` to `(endCenter, endRadius)`.
  case radial(startCenter: Point, startRadius: Float, endCenter: Point, endRadius: Float)
  /// Angular sweep ramp around `center` from `startAngle` to `endAngle` (radians).
  case sweep(center: Point, startAngle: Float, endAngle: Float)
}

/// 1D color ramp brush supporting linear, radial/conical, and sweep gradients.
public struct Gradient: Sendable, Equatable {
  public var kind: GradientKind
  public var stops: [ColorStop]
  public var extend: ExtendMode
  public var interpolationSpace: ColorInterpolatingSpace
  public var hueDirection: HueDirection
  /// Overall opacity multiplier (`0...1`).
  public var alpha: Float

  public init(
    kind: GradientKind,
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) {
    self.kind = kind
    self.stops = stops
    self.extend = extend
    self.interpolationSpace = interpolationSpace
    self.hueDirection = hueDirection
    self.alpha = alpha
  }

  public static func linear(
    from start: Point,
    to end: Point,
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) -> Gradient {
    Gradient(
      kind: .linear(start: start, end: end),
      stops: stops,
      extend: extend,
      interpolationSpace: interpolationSpace,
      hueDirection: hueDirection,
      alpha: alpha)
  }

  public static func radial(
    center: Point,
    radius: Float,
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) -> Gradient {
    Gradient(
      kind: .radial(startCenter: center, startRadius: 0, endCenter: center, endRadius: radius),
      stops: stops,
      extend: extend,
      interpolationSpace: interpolationSpace,
      hueDirection: hueDirection,
      alpha: alpha)
  }

  public static func radial(
    startCenter: Point,
    startRadius: Float,
    endCenter: Point,
    endRadius: Float,
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) -> Gradient {
    Gradient(
      kind: .radial(
        startCenter: startCenter, startRadius: startRadius,
        endCenter: endCenter, endRadius: endRadius),
      stops: stops,
      extend: extend,
      interpolationSpace: interpolationSpace,
      hueDirection: hueDirection,
      alpha: alpha)
  }

  public static func sweep(
    center: Point,
    startAngle: Angle = .radians(0),
    endAngle: Angle = .pi(2),
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) -> Gradient {
    Gradient(
      kind: .sweep(center: center, startAngle: startAngle.radians, endAngle: endAngle.radians),
      stops: stops,
      extend: extend,
      interpolationSpace: interpolationSpace,
      hueDirection: hueDirection,
      alpha: alpha)
  }

  public init(
    kind: GradientKind,
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) {
    self.init(
      kind: kind, stops: stops(), extend: extend,
      interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha)
  }

  public static func linear(
    from start: Point,
    to end: Point,
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) -> Gradient {
    .linear(
      from: start, to: end, stops: stops(), extend: extend,
      interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha)
  }

  public static func radial(
    center: Point,
    radius: Float,
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) -> Gradient {
    .radial(
      center: center, radius: radius, stops: stops(), extend: extend,
      interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha)
  }

  public static func radial(
    startCenter: Point,
    startRadius: Float,
    endCenter: Point,
    endRadius: Float,
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) -> Gradient {
    .radial(
      startCenter: startCenter, startRadius: startRadius,
      endCenter: endCenter, endRadius: endRadius,
      stops: stops(), extend: extend,
      interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha)
  }

  public static func sweep(
    center: Point,
    startAngle: Angle = .radians(0),
    endAngle: Angle = .pi(2),
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) -> Gradient {
    .sweep(
      center: center, startAngle: startAngle, endAngle: endAngle, stops: stops(), extend: extend,
      interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha)
  }

  /// True when every sampled point of this gradient is guaranteed opaque.
  public var isOpaque: Bool {
    guard alpha >= 1.0, extend != .transparent, !stops.isEmpty else { return false }
    for stop in stops where stop.color.alpha < 1.0 {
      return false
    }
    return true
  }

  public func with(alpha: Float) -> Gradient {
    var copy = self
    copy.alpha *= alpha
    return copy
  }

  /// Evaluates the gradient ramp at `rawT` (applying `extend`, `interpolationSpace`,
  /// `hueDirection`, and `alpha`) and returns the color in `outputSpace`.
  public func sample(at rawT: Float, outputSpace: ColorSpace = .srgb) -> Color {
    guard !stops.isEmpty else {
      return Color(outputSpace, red: 0, green: 0, blue: 0, alpha: 0)
    }
    guard let t = extend.apply(rawT) else {
      return Color(outputSpace, red: 0, green: 0, blue: 0, alpha: 0)
    }

    let first = stops[0]
    let last = stops[stops.count - 1]
    let base: Color
    if stops.count == 1 || t <= first.offset {
      base = first.color.converted(to: outputSpace)
    } else if t >= last.offset {
      base = last.color.converted(to: outputSpace)
    } else {
      var idx = 0
      while idx + 1 < stops.count && stops[idx + 1].offset < t {
        idx += 1
      }
      let s0 = stops[idx]
      let s1 = stops[idx + 1]
      let span = s1.offset - s0.offset
      if span <= 1e-7 {
        base = s1.color.converted(to: outputSpace)
      } else {
        let localT = ((t - s0.offset) / span).clamped(from: 0, to: 1)
        base = interpolationSpace.interpolate(
          s0.color, s1.color, t: localT, hueDirection: hueDirection, outputSpace: outputSpace)
      }
    }

    return alpha >= 1.0 ? base : base.with(alpha: base.alpha * alpha)
  }

  /// Pre-bakes the 1D gradient ramp into a premultiplied `PixelF` lookup table (gamut-mapped to `outputSpace`).
  public func bakeLUT(count: Int = 256, outputSpace: ColorSpace = .srgb) -> [PixelF] {
    precondition(count >= 2, "LUT count must be at least 2")
    let inv = 1.0 / Float(count - 1)
    var lut: [PixelF] = []
    lut.reserveCapacity(count)
    for i in 0..<count {
      let t = Float(i) * inv
      let c = sample(at: t, outputSpace: outputSpace).gamutMapped(to: outputSpace)
      lut.append(c.pixel)
    }
    return lut
  }
}

// MARK: - Image Brush

/// Samples an immutable `Image` (or a `srcRect` sub-region of it) as a paint.
public struct ImageBrush: Sendable {
  public var image: Image
  /// Optional source rectangle in pixel coordinates; `nil` samples the full `image`.
  public var srcRect: Rect?
  public var extendX: ExtendMode
  public var extendY: ExtendMode
  public var sampling: ImageSampling
  /// Overall opacity multiplier (`0...1`).
  public var alpha: Float

  public init(
    _ image: Image,
    srcRect: Rect? = nil,
    extendX: ExtendMode = .pad,
    extendY: ExtendMode = .pad,
    sampling: ImageSampling = .bilinear,
    alpha: Float = 1.0
  ) {
    self.image = image
    self.srcRect = srcRect
    self.extendX = extendX
    self.extendY = extendY
    self.sampling = sampling
    self.alpha = alpha
  }

  public init(
    _ image: Image,
    srcRect: Rect? = nil,
    extend: ExtendMode,
    sampling: ImageSampling = .bilinear,
    alpha: Float = 1.0
  ) {
    self.init(
      image, srcRect: srcRect, extendX: extend, extendY: extend, sampling: sampling, alpha: alpha)
  }

  public var effectiveSrcRect: Rect {
    srcRect ?? image.bounds
  }

  /// True when every sampled pixel of this brush is guaranteed opaque.
  public var isOpaque: Bool {
    alpha >= 1.0 && image.isOpaque && extendX != .transparent && extendY != .transparent
  }

  public func with(alpha: Float) -> ImageBrush {
    var copy = self
    copy.alpha *= alpha
    return copy
  }
}

// MARK: - Brush

/// Paint source used to fill or stroke geometry.
public enum Brush: Sendable {
  case solid(Color)
  case gradient(Gradient)
  case image(ImageBrush)

  public static func linearGradient(
    from start: Point,
    to end: Point,
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) -> Brush {
    .gradient(
      .linear(
        from: start, to: end, stops: stops, extend: extend,
        interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha))
  }

  public static func radialGradient(
    center: Point,
    radius: Float,
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) -> Brush {
    .gradient(
      .radial(
        center: center, radius: radius, stops: stops, extend: extend,
        interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha))
  }

  public static func sweepGradient(
    center: Point,
    startAngle: Angle = .radians(0),
    endAngle: Angle = .pi(2),
    stops: [ColorStop],
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0
  ) -> Brush {
    .gradient(
      .sweep(
        center: center, startAngle: startAngle, endAngle: endAngle, stops: stops, extend: extend,
        interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha))
  }

  public static func linearGradient(
    from start: Point,
    to end: Point,
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) -> Brush {
    .gradient(
      .linear(
        from: start, to: end, stops: stops(), extend: extend,
        interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha))
  }

  public static func radialGradient(
    center: Point,
    radius: Float,
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) -> Brush {
    .gradient(
      .radial(
        center: center, radius: radius, stops: stops(), extend: extend,
        interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha))
  }

  public static func sweepGradient(
    center: Point,
    startAngle: Angle = .radians(0),
    endAngle: Angle = .pi(2),
    extend: ExtendMode = .pad,
    interpolationSpace: ColorInterpolatingSpace = .srgb,
    hueDirection: HueDirection = .shorter,
    alpha: Float = 1.0,
    @ColorStopBuilder stops: () -> [ColorStop]
  ) -> Brush {
    .gradient(
      .sweep(
        center: center, startAngle: startAngle, endAngle: endAngle, stops: stops(), extend: extend,
        interpolationSpace: interpolationSpace, hueDirection: hueDirection, alpha: alpha))
  }

  public static func image(
    _ image: Image,
    srcRect: Rect? = nil,
    extend: ExtendMode = .pad,
    sampling: ImageSampling = .bilinear,
    alpha: Float = 1.0
  ) -> Brush {
    .image(
      ImageBrush(image, srcRect: srcRect, extend: extend, sampling: sampling, alpha: alpha))
  }

  /// True when every sampled pixel of this brush is guaranteed opaque.
  public var isOpaque: Bool {
    switch self {
    case .solid(let color): color.alpha >= 1.0
    case .gradient(let gradient): gradient.isOpaque
    case .image(let imageBrush): imageBrush.isOpaque
    }
  }

  /// Returns a copy of this brush with its opacity multiplied by `alpha`.
  public func with(alpha: Float) -> Brush {
    switch self {
    case .solid(let color): .solid(color.with(alpha: color.alpha * alpha))
    case .gradient(let gradient): .gradient(gradient.with(alpha: alpha))
    case .image(let imageBrush): .image(imageBrush.with(alpha: alpha))
    }
  }
}
