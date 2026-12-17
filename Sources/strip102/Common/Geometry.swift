public typealias Point = SIMD2<Float>

extension SIMD2 where Scalar == Float {
  @inline(__always)
  public func lerp(to other: Self, _ t: Float) -> Self {
    self + (other - self) * t
  }

  /// z-component of the 3D cross product; signed area of the parallelogram
  @inline(__always)
  public func cross(_ other: Self) -> Float {
    x * other.y - y * other.x
  }

  @inline(__always)
  public var lengthSquared: Float {
    x * x + y * y
  }
}

extension Comparable {
  func clamped(from lowerBound: Self, to upperBound: Self) -> Self {
    max(min(upperBound, self), lowerBound)
  }
}

public enum Angle: Sendable, Equatable {
  case radians(Float)
  case degrees(Float)
  case pi(Float)

  var radians: Float {
    switch self {
    case .radians(let r): return r
    case .degrees(let d): return d * .pi / 180
    case .pi(let p): return p * .pi
    }
  }
}
