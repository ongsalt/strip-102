/// The working format: premultiplied RGBA, one float per channel, on a 0...255 scale.
/// Premultiplied because source-over is then a multiply and a fused multiply-add, with no
/// division anywhere. Everything composites in this type whatever `Pixel` is.
public typealias PixelF = SIMD4<Float>

/// Clamps and rounds a working value into bytes. Used for image output regardless of what
/// `Pixel` is.
///
/// The rounding goes through the magic-number bias: adding 2^23 pushes the value against the
/// mantissa's low end, leaving the round-to-nearest integer in the low bits for the truncating
/// narrow to pick up. The obvious `SIMD4<Int32>(clamped)` traps on out-of-range input, so Swift
/// emits a call per lane instead of one vectorized convert.
@inline(__always)
func packBytes(_ value: PixelF) -> SIMD4<UInt8> {
  let clamped =
    value
    .replacing(with: PixelF.zero, where: value .< PixelF.zero)
    .replacing(with: PixelF(repeating: 255), where: value .> PixelF(repeating: 255))

  let biased = clamped + PixelF(repeating: 0x1p23)
  return SIMD4<UInt8>(truncatingIfNeeded: unsafeBitCast(biased, to: SIMD4<UInt32>.self))
}

#if PixelF32

  /// Premultiplied RGBA, float per channel, 0...255. Build with `--traits PixelF32`.
  ///
  /// Blending never converts, and values stay unclamped through compositing — but the buffer is
  /// four times the bytes, which dominates once the canvas stops fitting in cache.
  public typealias Pixel = PixelF

  @inline(__always)
  func unpack(_ pixel: Pixel) -> PixelF { pixel }

  @inline(__always)
  func pack(_ value: PixelF) -> Pixel { value }

#else

  /// Premultiplied RGBA8. Storage only — nothing composites in this type.
  ///
  /// The pixel buffer is the one allocation that scales with the canvas, so its width decides
  /// whether large renders are DRAM-bound: at 3600² this is 52MB against a float buffer's
  /// 207MB. The cost is 8 bits of precision, which heavy overdraw can band.
  public typealias Pixel = SIMD4<UInt8>

  @inline(__always)
  func unpack(_ pixel: Pixel) -> PixelF {
    // widening vectorizes in both steps; it is the float->int direction that needs the bias
    PixelF(pixel)
  }

  @inline(__always)
  func pack(_ value: PixelF) -> Pixel { packBytes(value) }

#endif

extension Color {
  /// this color premultiplied, in the working scale (in its own `colorSpace`).
  var pixel: PixelF {
    let scaled = alpha.clamped(from: 0, to: 1) * 255
    return PixelF(red * scaled, green * scaled, blue * scaled, scaled)
  }

  /// Converts `self` into `targetSpace` (gamut-mapping if needed) and returns premultiplied `PixelF`.
  /// Zero conversion overhead when `colorSpace == targetSpace`.
  @inline(__always)
  func pixel(in targetSpace: ColorSpace) -> PixelF {
    let c = colorSpace == targetSpace ? self : gamutMapped(to: targetSpace)
    let scaled = c.alpha.clamped(from: 0, to: 1) * 255
    return PixelF(c.red * scaled, c.green * scaled, c.blue * scaled, scaled)
  }

  /// this color in the canvas' storage format (in its own `colorSpace`)
  var storage: Pixel { pack(pixel) }

  /// this color converted to `targetSpace` in the canvas' storage format
  @inline(__always)
  func storage(in targetSpace: ColorSpace) -> Pixel {
    pack(pixel(in: targetSpace))
  }
}


/// Selects which rasterizer `fill` dispatches to.
public enum FillAlgorithm: String, CaseIterable, Sendable {
  /// `fillScanline`: analytic (trapezoid) coverage, one active edge list per scanline.
  case scanline
  /// `fillSparseStrip`: tile-binned lines gathered into sparse strips.
  case sparseStrip = "sparse-strip"
  /// `BandedScanlineRenderer`: scanline over cached 16-row bands, rendered in parallel with
  /// a SIMD16 (one lane per row) winding accumulator.
  case bandedScanline = "banded-scanline"
  /// `SBIRRenderer`: Sparse B-Spline Impulse Rasterization with Bitboard Front-to-Back Compositing.
  case sbir = "sbir"

  public static let `default`: FillAlgorithm = .sparseStrip
}

// To be fair, this one can also `breakIntoLines` in parallel
/// Scanline fill with analytic (trapezoid) coverage.
///
/// `pixels` is tightly packed RGBA8, one `Pixel` per pixel, `width * height` long. A byte buffer
/// can be viewed as one with `rawBuffer.bindMemory(to: Pixel.self)`: `Pixel` is 4 bytes, stride 4.
public func fillScanline(
  path: borrowing Path,
  color: borrowing Color,
  transform: Affine = .identity,
  fillRule: FillRule = .nonZero,
  into target: inout SurfaceView
) {
  var arena = BumpAllocator()
  fillScanline(
    path: path, color: color, transform: transform, style: .fill(fillRule),
    into: &target, arena: &arena)
}

public func fillScanline(
  path: borrowing Path,
  color: borrowing Color,
  transform: Affine = .identity,
  fillRule: FillRule = .nonZero,
  pixels: inout MutableSpan<Pixel>,
  width: Int,
  height: Int,
  stride: Int? = nil,
  colorSpace: ColorSpace = .srgb
) {
  var view = SurfaceView(
    &pixels, width: width, height: height, stride: stride, colorSpace: colorSpace)
  fillScanline(
    path: path, color: color, transform: transform, fillRule: fillRule, into: &view)
}

func fillScanline(
  path: borrowing Path,
  color: borrowing Color,
  transform: Affine = .identity,
  style: DrawStyle = .fill(.nonZero),
  into target: inout SurfaceView,
  arena: inout BumpAllocator
) {
  let fillRule: FillRule =
    switch style {
    case .fill(let rule): rule
    case .stroke: .nonZero
    }
  let width = target.width
  let height = target.height
  let stride = target.stride
  let colorSpace = target.colorSpace
  guard width > 0, height > 0 else { return }

  let saved = arena.mark()
  defer { arena.rewind(to: saved) }

  let lines = arena.buildArray(Line.self, capacity: 256) { writer in
    path.writeLines(
      style: style, transform: transform, tolerance: defaultFlattenTolerance, into: &writer)
  }
  guard !lines.isEmpty else { return }

  var minY = Int.max
  var maxY = Int.min
  for i in lines.indices {
    let (y1, y2) = lines[unchecked: i].yBounds
    if y1 < minY { minY = y1 }
    if y2 > maxY { maxY = y2 }
  }

  // a path may sit partly outside the image; the tables and the row slice are only valid inside it
  minY = max(minY, 0)
  maxY = min(maxY, height - 1)
  guard minY <= maxY else { return }

  let rowSpan = maxY - minY + 1
  let startCounts = arena.allocateZeroed(Int.self, count: rowSpan)
  let endCounts = arena.allocateZeroed(Int.self, count: rowSpan)

  for i in lines.indices {
    let (y1, y2) = lines[unchecked: i].yBounds
    if y1 >= minY && y1 <= maxY { startCounts[y1 - minY] += 1 }
    if y2 >= minY && y2 <= maxY { endCounts[y2 - minY] += 1 }
  }

  let startOffsets = arena.allocate(Int.self, count: rowSpan + 1)
  let endOffsets = arena.allocate(Int.self, count: rowSpan + 1)
  var sRun = 0
  var eRun = 0
  for r in 0..<rowSpan {
    startOffsets[r] = sRun
    sRun += startCounts[r]
    startCounts[r] = startOffsets[r]
    endOffsets[r] = eRun
    eRun += endCounts[r]
    endCounts[r] = endOffsets[r]
  }
  startOffsets[rowSpan] = sRun
  endOffsets[rowSpan] = eRun

  let startIndices = arena.allocate(Int.self, count: sRun)
  let endIndices = arena.allocate(Int.self, count: eRun)
  for i in lines.indices {
    let (y1, y2) = lines[unchecked: i].yBounds
    if y1 >= minY && y1 <= maxY {
      let r = y1 - minY
      startIndices[startCounts[r]] = i
      startCounts[r] += 1
    }
    if y2 >= minY && y2 <= maxY {
      let r = y2 - minY
      endIndices[endCounts[r]] = i
      endCounts[r] += 1
    }
  }

  let w = width

  // per-line flag so dropping ending segments is O(active) without allocating a Set
  let isEnding = arena.allocateZeroed(UInt8.self, count: lines.count)

  // fill of the current pixel
  let fillTable = arena.allocateZeroed(Float.self, count: w)
  // fill of everything after the current pixel
  let coverageTable = arena.allocateZeroed(Float.self, count: w)

  // sorted (by x) indices into `lines` — allocated last so it can grow in-place at chunk tip
  var activeSegments = BumpArray<Int>(capacity: 64, in: &arena)

  // premultiply once per fill, not once per pixel
  let source = color.pixel(in: colorSpace)

  // x-range still holding nonzero values from the last row that wrote to the tables (empty
  // when dirtyStart > dirtyEnd). Only that range needs clearing before the next row's
  // accumulation, instead of the whole `w`-wide table — a shape narrow relative to the
  // canvas would otherwise pay for zeroing columns it never touches, every row.
  var dirtyStart = 0
  var dirtyEnd = -1

  for y in minY...maxY {
    let rowIdx = y - minY
    let s0 = startOffsets[rowIdx]
    let s1 = startOffsets[rowIdx + 1]
    if s0 < s1 {
      for k in s0..<s1 {
        activeSegments.append(startIndices[k], in: &arena)
      }
      // its nearly sorted btw
      activeSegments.sort { lines[unchecked: $0].minX < lines[unchecked: $1].minX }
    }

    var rowStart = w
    var rowEnd = 0
    let shouldSkip = activeSegments.isEmpty

    if !shouldSkip {
      if dirtyStart <= dirtyEnd {
        for x in dirtyStart...dirtyEnd {
          fillTable[x] = 0
          coverageTable[x] = 0
        }
      }

      for aIdx in activeSegments.indices {
        let lineIndex = activeSegments[unchecked: aIdx]
        // clip it to the y-strip
        guard let strip = lines[unchecked: lineIndex].clipY(from: Float(y), to: Float(y + 1))
        else {
          continue
        }

        let (xStart, xEnd) = strip.xBounds
        let clampedStart = max(xStart, 0)
        let clampedEnd = min(xEnd, w - 1)
        guard clampedStart <= clampedEnd else { continue }

        rowStart = min(rowStart, clampedStart)
        rowEnd = max(rowEnd, clampedEnd)

        for x in clampedStart...clampedEnd {
          guard let cell = strip.clipX(from: Float(x), to: Float(x + 1)) else {
            continue
          }

          let dy = cell.end.y - cell.start.y
          let xMid = (cell.start.x + cell.end.x) / 2 - Float(x)

          // x is clamped to 0..<w and the tables are w long
          coverageTable[x] += dy
          // trapezoid, see https://www.youtube.com/watch?v=B9bztU1sTFA
          fillTable[x] += dy * (1 - xMid)
        }
      }
    }

    // drop the segments that end on this row
    let e0 = endOffsets[rowIdx]
    let e1 = endOffsets[rowIdx + 1]
    if e0 < e1 {
      for k in e0..<e1 { isEnding[endIndices[k]] = 1 }
      var writeIdx = 0
      for readIdx in activeSegments.indices {
        let seg = activeSegments[unchecked: readIdx]
        if isEnding[seg] == 0 {
          activeSegments[unchecked: writeIdx] = seg
          writeIdx += 1
        }
      }
      activeSegments.truncate(to: writeIdx)
      for k in e0..<e1 { isEnding[endIndices[k]] = 0 }
    }

    guard !shouldSkip, rowStart <= rowEnd else { continue }

    // this row's writes are the only nonzero region now, since the old dirty range (if any)
    // was cleared above before accumulating into this one
    dirtyStart = rowStart
    dirtyEnd = rowEnd

    // resolve pass
    var acc: Float = 0

    for x in rowStart...rowEnd {
      // rowStart/rowEnd came from clamped line bounds, so they are inside the tables
      let winding = acc + fillTable[x]
      acc += coverageTable[x]

      let opacity =
        switch fillRule {
        case .nonZero:
          min(abs(winding), 1)
        case .evenOdd:
          evenOddOpacity(winding)
        }

      if opacity < .ulpOfOne {
        continue
      }

      // y < height, x < w, and `target.pixels` holds at least (height - 1) * stride + width of them
      blend(source, &target.pixels[unchecked: stride * y + x], opacity)
    }
  }
}


/// Source-over in encoded (non-linear) space, premultiplied: scale the source by coverage, then
/// one fused multiply-add against the destination. No division, and all four channels at once.
///
/// `source` must already be premultiplied — use `Color.pixel`. Blending in encoded rather than
/// linear-light space darkens edges where a light shape overlaps a dark background, which is the
/// same tradeoff the byte-integer version made.
@inline(__always)
func blend(_ source: PixelF, _ destination: inout Pixel, _ opacity: Float) {
  // scaling a premultiplied color by coverage scales its alpha too, which is exactly right
  let contribution = source * opacity
  let inverse = 1 - contribution.w * (1 / 255)
  destination = pack(contribution + unpack(destination) * inverse)
}

/// triangle wave: 0 -> 1 over the first winding, 1 -> 0 over the second, and so on
@inline(__always)
func evenOddOpacity(_ winding: Float) -> Float {
  let magnitude = min(abs(winding), Float(1 << 24))
  let fraction = magnitude.truncatingRemainder(dividingBy: 1)
  return Int(magnitude) % 2 == 0 ? fraction : 1 - fraction
}
