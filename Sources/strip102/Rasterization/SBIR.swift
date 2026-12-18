import Foundation

// MARK: - Constants

private let SBIR_TILE_H: Int = 4
private let SBIR_BLOCK_W: Int = 8
private let SBIR_BLOCKS_PER_WT: Int = 64
private let SBIR_WIDE_W: Int = SBIR_BLOCK_W * SBIR_BLOCKS_PER_WT  // 512
/// 64 active 8-pixel blocks + 2 guard blocks (16 ints) so 32-byte aligned block indexing stays safe
private let SBIR_ROW_VEC_STRIDE: Int = 66  // 66 * 8 = 528 Int32s (2112 bytes, 64B-aligned)

private let SBIR_FP_ONE: Int32 = 1 << 20  // 1_048_576
private let SBIR_FP_TWO: Int32 = 1 << 21  // 2_097_152
private let SBIR_FP_MOD2_MASK: Int32 = (1 << 21) - 1  // 0x1F_FFFF
private let SBIR_FP_SCALE: Float = 1_048_576.0
private let SBIR_FP_INV: Float = 1.0 / 1_048_576.0

/// Transmittance threshold (< 0.5 of an 8-bit LSB) below which a translucent stack seals opaqueMask.
private let SBIR_TRANSMITTANCE_SEAL_EPS: Float = 1.0 / 512.0

// MARK: - Zero-Libm Fast Math Primitives (Zero rintf/floorf/fmaf @PLT on SSE2 & NEON)

/// Exact IEEE-754 round-to-nearest-even for any signed `Float` in `[-4_194_304, +4_194_304]`.
/// Compiles to 2 ALU/SSE/NEON instructions with ZERO `rintf@PLT` calls!
@inline(__always)
private func fastRoundInt32(_ x: Float) -> Int32 {
  let biased = x + 12_582_912.0  // 1.5 * 2^23 = 0x4B40_0000
  return Int32(bitPattern: biased.bitPattern &- 0x4B40_0000)
}

/// Exact IEEE-754 round-to-nearest-even across 4 signed `Float`s in `[-4_194_304, +4_194_304]`.
/// Compiles to `addps + psubd` (2 SIMD instructions, ZERO `rintf@PLT` calls)!
@inline(__always)
private func fastRoundInt32x4(_ x: SIMD4<Float>) -> SIMD4<Int32> {
  let biased = x + SIMD4<Float>(repeating: 12_582_912.0)
  let bits = unsafeBitCast(biased, to: SIMD4<UInt32>.self) &- SIMD4<UInt32>(repeating: 0x4B40_0000)
  return unsafeBitCast(bits, to: SIMD4<Int32>.self)
}

@inline(__always)
private func fastFloor(_ x: Float) -> Int {
  let i = Int(x)
  return Float(i) > x ? i &- 1 : i
}

@inline(__always)
private func fastCeilPositive(_ x: Float) -> Int {
  let i = Int(x)
  return Float(i) < x ? i &+ 1 : i
}

// MARK: - Symbolic Geometry & Metadata

private enum SymbolicPrimKind: UInt8 {
  case line = 0
  case quad = 1
  case cubic = 2
}

private struct SymbolicPrim {
  var p0: Point
  var p1: Point
  var p2: Point
  var p3: Point
  var xMin: Float
  var xMax: Float
  var yMin: Float
  var yMax: Float
  var steps: UInt16
  var kind: SymbolicPrimKind

  @inline(__always)
  var endPoint: Point {
    switch kind {
    case .line: p1
    case .quad: p2
    case .cubic: p3
    }
  }
}

private struct OpMeta {
  var sR: Float = 0
  var sG: Float = 0
  var sB: Float = 0
  var negSA: Float = 0
  var packedSolid: Pixel = .zero
  var primStart: Int32 = 0
  var primCount: Int32 = 0
  var wyMin: Int32 = 0
  var wyMax: Int32 = -1
  var opXMax: Float = 0
  /// >= 0 when this op built a local per-wy CSR in its owning Stage1Arena
  var rowOffsetsStart: Int32 = -1
  var worker: UInt16 = 0
  var fillRule: FillRule = .nonZero
  var isOpaque: Bool = false
}

/// One DrawOp's footprint inside a single 512x4 Wide Tile.
private struct TileOpEntry {
  var wLeft: SIMD4<Int32>
  var footprintMask: UInt64
  var opIndex: Int32
  var primOffset: Int32
  var primCount: Int32
}

// MARK: - Growable Raw Buffers (Zero ARC, Zero Re-Zeroing on Reuse)

private struct RawArena<Element> {
  var ptr: UnsafeMutablePointer<Element>
  var count: Int = 0
  var capacity: Int

  init(capacity: Int = 1024) {
    let cap = max(capacity, 16)
    self.ptr = .allocate(capacity: cap)
    self.capacity = cap
  }

  mutating func deallocate() {
    ptr.deallocate()
    capacity = 0
    count = 0
  }

  @inline(__always)
  mutating func reset() {
    count = 0
  }

  @inline(never)
  mutating func grow(toAtLeast needed: Int) {
    var newCap = max(capacity * 2, 16)
    while newCap < needed { newCap *= 2 }
    let newPtr = UnsafeMutablePointer<Element>.allocate(capacity: newCap)
    if count > 0 {
      newPtr.moveInitialize(from: ptr, count: count)
    }
    ptr.deallocate()
    ptr = newPtr
    capacity = newCap
  }

  @inline(__always)
  mutating func append(_ value: Element) {
    if count >= capacity {
      grow(toAtLeast: count + 1)
    }
    (ptr + count).initialize(to: value)
    count += 1
  }

  @inline(__always)
  mutating func reserveRange(_ length: Int) -> Int {
    let start = count
    let end = start + length
    if end > capacity {
      grow(toAtLeast: end)
    }
    count = end
    return start
  }
}

// MARK: - Per-Thread Stage 1 & Stage 2 Arenas

private struct Stage1WorkerArena {
  var prims = RawArena<SymbolicPrim>(capacity: 4096)
  var rowOffsets = RawArena<Int32>(capacity: 2048)
  var rowPrims = RawArena<Int32>(capacity: 8192)
  var rowCountsScratch = RawArena<Int32>(capacity: 512)

  mutating func reset() {
    prims.reset()
    rowOffsets.reset()
    rowPrims.reset()
  }

  mutating func deallocate() {
    prims.deallocate()
    rowOffsets.deallocate()
    rowPrims.deallocate()
    rowCountsScratch.deallocate()
  }
}

private struct BinBandArena {
  var entries = RawArena<TileOpEntry>(capacity: 4096)
  var primRefs = RawArena<Int32>(capacity: 8192)
  /// Per-wide-tile-in-band slice `(entryStart, entryCount)` stored for each wide tile owned by band
  var tileSlices = RawArena<SIMD2<Int32>>(capacity: 512)
  /// Active op indices overlapping `[wyStart, wyEnd)` so inner row loop skips out-of-band ops
  var bandOps = RawArena<Int32>(capacity: 512)
  /// Temporary per-wx scratch during multi-wide-tile binning
  var wxPrimScratch = RawArena<(absIdx: Int32, wx0: Int, wx1: Int)>(capacity: 256)
  var wxCounts = RawArena<Int32>(capacity: 32)
  var wxOffsets = RawArena<Int32>(capacity: 32)
  var wxMinBlock = RawArena<Int32>(capacity: 32)
  var wxMaxBlock = RawArena<Int32>(capacity: 32)
  var wLeftDiff = RawArena<SIMD4<Int32>>(capacity: 32)
  var wxTileEntryCounts = RawArena<Int>(capacity: 32)
  var wxCursors = RawArena<Int>(capacity: 32)
  var rowEntries = RawArena<(Int, TileOpEntry)>(capacity: 512)

  mutating func reset() {
    entries.reset()
    primRefs.reset()
    tileSlices.reset()
    bandOps.reset()
  }

  mutating func deallocate() {
    entries.deallocate()
    primRefs.deallocate()
    tileSlices.deallocate()
    bandOps.deallocate()
    wxPrimScratch.deallocate()
    wxCounts.deallocate()
    wxOffsets.deallocate()
    wxMinBlock.deallocate()
    wxMaxBlock.deallocate()
    wLeftDiff.deallocate()
    wxTileEntryCounts.deallocate()
    wxCursors.deallocate()
    rowEntries.deallocate()
  }
}

/// 64 micro-blocks x 4 rows x 4 channels (R, G, B, T) of `SIMD8<Float>` + 4 rows of `delta2`.
private struct TileWorkerScratch {
  var delta2Vecs: UnsafeMutablePointer<SIMD8<Int32>>
  var planarAcc: UnsafeMutablePointer<SIMD8<Float>>

  init() {
    let d2Count = SBIR_TILE_H * SBIR_ROW_VEC_STRIDE
    delta2Vecs = .allocate(capacity: d2Count)
    delta2Vecs.initialize(repeating: .zero, count: d2Count)

    let accCount = SBIR_BLOCKS_PER_WT * SBIR_TILE_H * 4
    planarAcc = .allocate(capacity: accCount)
    planarAcc.initialize(repeating: .zero, count: accCount)
  }

  mutating func deallocate() {
    delta2Vecs.deallocate()
    planarAcc.deallocate()
  }
}

// MARK: - SBIR-FTB Renderer

/// Sparse B-Spline Impulse Rasterization with Bitboard Front-to-Back Compositing (SBIR-FTB).
final class SBIRRenderer: @unchecked Sendable {
  let coreCount: Int

  private var stage1Workers: UnsafeMutableBufferPointer<Stage1WorkerArena>
  private var binBands: UnsafeMutableBufferPointer<BinBandArena>
  private var tileWorkers: UnsafeMutableBufferPointer<TileWorkerScratch>
  private var opMetas = RawArena<OpMeta>(capacity: 512)
  private var tileDirectory = RawArena<SIMD2<Int32>>(capacity: 1024)

  init(threads: Int) {
    let t = max(1, threads)
    self.coreCount = t

    stage1Workers = .allocate(capacity: t)
    for i in 0..<t {
      (stage1Workers.baseAddress! + i).initialize(to: Stage1WorkerArena())
    }

    binBands = .allocate(capacity: t)
    for i in 0..<t {
      (binBands.baseAddress! + i).initialize(to: BinBandArena())
    }

    tileWorkers = .allocate(capacity: t)
    for i in 0..<t {
      (tileWorkers.baseAddress! + i).initialize(to: TileWorkerScratch())
    }
  }

  deinit {
    for i in 0..<coreCount {
      stage1Workers[i].deallocate()
      binBands[i].deallocate()
      tileWorkers[i].deallocate()
    }
    stage1Workers.deallocate()
    binBands.deallocate()
    tileWorkers.deallocate()
    opMetas.deallocate()
    tileDirectory.deallocate()
  }

  func rasterize(
    ops: Span<DrawOp>,
    into pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int
  ) {
    let opCount = ops.count
    guard width > 0, height > 0, opCount > 0 else { return }

    let wideTileXCount = (width + SBIR_WIDE_W - 1) / SBIR_WIDE_W
    let wideTileYCount = (height + SBIR_TILE_H - 1) / SBIR_TILE_H
    let totalWideTiles = wideTileXCount * wideTileYCount

    for t in 0..<coreCount {
      stage1Workers[t].reset()
      binBands[t].reset()
    }
    opMetas.reset()
    _ = opMetas.reserveRange(opCount)
    tileDirectory.reset()
    _ = tileDirectory.reserveRange(totalWideTiles)

    nonisolated(unsafe) let s1Base = stage1Workers.baseAddress!
    nonisolated(unsafe) let metasPtr = opMetas.ptr

    // Stage 1: Symbolic curve ingestion, offscreen/left-homotopy culling & Wang step bounding
    parallelFor(count: opCount, threads: coreCount) { i, thread in
      ingestOp(
        ops[unchecked: i],
        workerIndex: thread,
        arena: &s1Base[thread],
        width: width,
        height: height,
        wideTileYCount: wideTileYCount,
        into: &metasPtr[i]
      )
    }

    // Stage 1b: Coarse Wide-Tile CSR Binning + Endpoint-Homotopy Left-Winding Prefix
    let bandThreads = max(1, min(coreCount, wideTileYCount))
    let rowsPerBand = (wideTileYCount + bandThreads - 1) / bandThreads
    nonisolated(unsafe) let bandsBase = binBands.baseAddress!
    nonisolated(unsafe) let dirPtr = tileDirectory.ptr

    parallelFor(count: bandThreads, threads: bandThreads) { band, _ in
      let wyStart = band * rowsPerBand
      let wyEnd = min(wyStart + rowsPerBand, wideTileYCount)
      guard wyStart < wyEnd else { return }

      binRowBand(
        wyStart: wyStart,
        wyEnd: wyEnd,
        bandIndex: band,
        opCount: opCount,
        opMetas: metasPtr,
        stage1Workers: s1Base,
        wideTileXCount: wideTileXCount,
        arena: &bandsBase[band],
        tileDirectory: dirPtr
      )
    }

    // Stage 2: Dynamic Work-Stealing Front-to-Back Wide-Tile Execution
    nonisolated(unsafe) let twBase = tileWorkers.baseAddress!
    pixels.withUnsafeMutableBufferPointer { pixBuf in
      nonisolated(unsafe) let pixPtr = pixBuf.baseAddress!
      parallelFor(count: totalWideTiles, threads: coreCount) { wtIndex, thread in
        let dir = dirPtr[wtIndex]
        let bandIdx = Int(dir.x)
        let localIdx = Int(dir.y)
        let slice = bandsBase[bandIdx].tileSlices.ptr[localIdx]
        guard slice.y > 0 else { return }

        let wx = wtIndex % wideTileXCount
        let wy = wtIndex / wideTileXCount
        executeWideTileFTB(
          wx: wx,
          wy: wy,
          entryStart: Int(slice.x),
          entryCount: Int(slice.y),
          bandArena: &bandsBase[bandIdx],
          opMetas: metasPtr,
          stage1Workers: s1Base,
          scratch: &twBase[thread],
          pixels: pixPtr,
          width: width,
          height: height,
          stride: stride
        )
      }
    }
  }
}

// MARK: - Stage 1: Symbolic Curve Ingestion (Zero Closures, Zero swift_beginAccess)

private struct Affine2D {
  var m00: Float
  var m01: Float
  var m10: Float
  var m11: Float
  var tx: Float
  var ty: Float

  @inline(__always)
  init(_ a: Affine) {
    m00 = a.col0.x
    m01 = a.col0.y
    m10 = a.col1.x
    m11 = a.col1.y
    tx = a.col3.x
    ty = a.col3.y
  }

  @inline(__always)
  func apply(_ p: Point) -> Point {
    Point(m00 * p.x + m10 * p.y + tx, m01 * p.x + m11 * p.y + ty)
  }

  @inline(__always)
  func applyVector(_ v: Point) -> Point {
    Point(m00 * v.x + m10 * v.y, m01 * v.x + m11 * v.y)
  }
}

private struct IngestBounds {
  var yMin: Float = .greatestFiniteMagnitude
  var yMax: Float = -.greatestFiniteMagnitude
  var xMax: Float = -.greatestFiniteMagnitude
}

@inline(__always)
private func appendLinePrim(
  _ a: Point,
  _ b: Point,
  fWidth: Float,
  fHeight: Float,
  bounds: inout IngestBounds,
  prims: inout RawArena<SymbolicPrim>
) {
  let dy = b.y - a.y
  guard abs(dy) >= 1e-7 else { return }
  let y0 = min(a.y, b.y)
  let y1 = max(a.y, b.y)
  if y1 <= 0 || y0 >= fHeight { return }
  let x0 = min(a.x, b.x)
  if x0 >= fWidth { return }
  let x1 = max(a.x, b.x)

  if y0 < bounds.yMin { bounds.yMin = y0 }
  if y1 > bounds.yMax { bounds.yMax = y1 }
  if x1 > bounds.xMax { bounds.xMax = x1 }
  prims.append(
    SymbolicPrim(
      p0: a, p1: b, p2: .zero, p3: .zero,
      xMin: x0, xMax: x1, yMin: y0, yMax: y1,
      steps: 1, kind: .line
    ))
}

@inline(__always)
private func appendQuadPrim(
  _ q0: Point,
  _ q1: Point,
  _ q2: Point,
  fWidth: Float,
  fHeight: Float,
  bounds: inout IngestBounds,
  prims: inout RawArena<SymbolicPrim>
) {
  var stack: [32 of (Point, Point, Point, Int)] = .init(repeating: (.zero, .zero, .zero, 0))
  stack[0] = (q0, q1, q2, 0)
  var sp = 1

  while sp > 0 {
    sp -= 1
    let (p0, p1, p2, depth) = stack[sp]

    let y0 = min(p0.y, min(p1.y, p2.y))
    let y1 = max(p0.y, max(p1.y, p2.y))
    if y1 <= 0 || y0 >= fHeight { continue }
    let x0 = min(p0.x, min(p1.x, p2.x))
    if x0 >= fWidth { continue }
    let x1 = max(p0.x, max(p1.x, p2.x))

    if x1 <= 0 {
      appendLinePrim(p0, p2, fWidth: fWidth, fHeight: fHeight, bounds: &bounds, prims: &prims)
      continue
    }

    let dd = p0 - 2.0 * p1 + p2
    let d2 = dd.lengthSquared
    if d2 <= 0.04 {
      appendLinePrim(p0, p2, fWidth: fWidth, fHeight: fHeight, bounds: &bounds, prims: &prims)
      continue
    }

    if (y1 - y0 > 8.0 || x1 - x0 > 64.0) && depth < 5 && sp + 2 <= 32 {
      let a = (p0 + p1) * 0.5
      let b = (p1 + p2) * 0.5
      let mid = (a + b) * 0.5
      stack[sp] = (mid, b, p2, depth + 1)
      stack[sp + 1] = (p0, a, mid, depth + 1)
      sp += 2
      continue
    }

    let n = min(256, max(2, fastCeilPositive((5.0 * d2.squareRoot()).squareRoot())))
    if y0 < bounds.yMin { bounds.yMin = y0 }
    if y1 > bounds.yMax { bounds.yMax = y1 }
    if x1 > bounds.xMax { bounds.xMax = x1 }
    prims.append(
      SymbolicPrim(
        p0: p0, p1: p1, p2: p2, p3: .zero,
        xMin: x0, xMax: x1, yMin: y0, yMax: y1,
        steps: UInt16(n), kind: .quad
      ))
  }
}

@inline(__always)
private func appendCubicPrim(
  _ c0: Point,
  _ c1: Point,
  _ c2: Point,
  _ c3: Point,
  fWidth: Float,
  fHeight: Float,
  bounds: inout IngestBounds,
  prims: inout RawArena<SymbolicPrim>
) {
  var stack: [32 of (Point, Point, Point, Point, Int)] = .init(
    repeating: (.zero, .zero, .zero, .zero, 0))
  stack[0] = (c0, c1, c2, c3, 0)
  var sp = 1

  while sp > 0 {
    sp -= 1
    let (p0, p1, p2, p3, depth) = stack[sp]

    let y0 = min(min(p0.y, p1.y), min(p2.y, p3.y))
    let y1 = max(max(p0.y, p1.y), max(p2.y, p3.y))
    if y1 <= 0 || y0 >= fHeight { continue }
    let x0 = min(min(p0.x, p1.x), min(p2.x, p3.x))
    if x0 >= fWidth { continue }
    let x1 = max(max(p0.x, p1.x), max(p2.x, p3.x))

    if x1 <= 0 {
      appendLinePrim(p0, p3, fWidth: fWidth, fHeight: fHeight, bounds: &bounds, prims: &prims)
      continue
    }

    let d1 = p0 - 2.0 * p1 + p2
    let d2 = p1 - 2.0 * p2 + p3
    let maxD2 = max(d1.lengthSquared, d2.lengthSquared)
    // Wang flatness at tol = 0.05px -> (3/(4*0.05))^2 = 225 => maxD2 <= 1/225 = 0.004444
    if maxD2 <= 0.00444444 {
      appendLinePrim(p0, p3, fWidth: fWidth, fHeight: fHeight, bounds: &bounds, prims: &prims)
      continue
    }

    // Split tall curves down to ~8px so they touch at most 2-3 Wide-Tile rows (avoids redundant stepping)
    if (y1 - y0 > 8.0 || x1 - x0 > 64.0) && depth < 5 && sp + 2 <= 32 {
      let ab = (p0 + p1) * 0.5
      let bc = (p1 + p2) * 0.5
      let cd = (p2 + p3) * 0.5
      let abc = (ab + bc) * 0.5
      let bcd = (bc + cd) * 0.5
      let mid = (abc + bcd) * 0.5
      stack[sp] = (mid, bcd, cd, p3, depth + 1)
      stack[sp + 1] = (p0, ab, abc, mid, depth + 1)
      sp += 2
      continue
    }

    let n = min(256, max(2, fastCeilPositive((15.0 * maxD2.squareRoot()).squareRoot())))
    if y0 < bounds.yMin { bounds.yMin = y0 }
    if y1 > bounds.yMax { bounds.yMax = y1 }
    if x1 > bounds.xMax { bounds.xMax = x1 }
    prims.append(
      SymbolicPrim(
        p0: p0, p1: p1, p2: p2, p3: p3,
        xMin: x0, xMax: x1, yMin: y0, yMax: y1,
        steps: UInt16(n), kind: .cubic
      ))
  }
}

private func appendArcPrim(
  _ rawArc: Arc,
  xform: Affine2D,
  fWidth: Float,
  fHeight: Float,
  bounds: inout IngestBounds,
  prims: inout RawArena<SymbolicPrim>
) {
  let center = xform.apply(rawArc.center)
  let xAxis = xform.applyVector(rawArc.xAxis)
  let yAxis = xform.applyVector(rawArc.yAxis)
  let totalSweep = rawArc.endAngle - rawArc.startAngle
  guard abs(totalSweep) >= 1e-7 else { return }

  let segs = max(1, fastCeilPositive(abs(totalSweep) / (.pi * 0.5)))
  let dTheta = totalSweep / Float(segs)
  let k = (4.0 / 3.0) * tan(dTheta * 0.25)

  var c0 = cos(rawArc.startAngle)
  var s0 = sin(rawArc.startAngle)
  var p0 = center + c0 * xAxis + s0 * yAxis

  for s in 1...segs {
    let theta1 = s == segs ? rawArc.endAngle : (rawArc.startAngle + Float(s) * dTheta)
    let c1 = cos(theta1)
    let s1 = sin(theta1)
    let p3 = center + c1 * xAxis + s1 * yAxis
    let t0 = -s0 * xAxis + c0 * yAxis
    let t1 = -s1 * xAxis + c1 * yAxis
    appendCubicPrim(
      p0, p0 + k * t0, p3 - k * t1, p3,
      fWidth: fWidth, fHeight: fHeight, bounds: &bounds, prims: &prims)
    c0 = c1
    s0 = s1
    p0 = p3
  }
}

private func ingestOp(
  _ op: borrowing DrawOp,
  workerIndex: Int,
  arena: inout Stage1WorkerArena,
  width: Int,
  height: Int,
  wideTileYCount: Int,
  into meta: inout OpMeta
) {
  let color = op.color
  let alpha = color.alpha.clamped(from: 0, to: 1)
  if alpha <= 0 {
    meta.primCount = 0
    meta.wyMin = 0
    meta.wyMax = -1
    return
  }

  let scaledA = alpha * 255.0
  let pF = PixelF(color.red * scaledA, color.green * scaledA, color.blue * scaledA, scaledA)
  meta.sR = pF.x
  meta.sG = pF.y
  meta.sB = pF.z
  meta.negSA = -alpha
  meta.packedSolid = pack(pF)
  meta.isOpaque = alpha >= (1.0 - 1.0 / 512.0)
  meta.fillRule = op.fillRule
  meta.worker = UInt16(workerIndex)
  meta.rowOffsetsStart = -1

  let fWidth = Float(width)
  let fHeight = Float(height)
  let xform = Affine2D(op.transform)
  let primStart = arena.prims.count
  var bounds = IngestBounds()

  let opsSpan = op.path.operations.span
  var currentPoint: Point = .zero
  var subPathStart: Point = .zero
  var hasSubPath = false
  var subPathHasSegments = false
  var transformedStart: Point = .zero
  var transformedCurrent: Point = .zero

  for idx in opsSpan.indices {
    switch opsSpan[unchecked: idx] {
    case .move(let pt):
      if subPathHasSegments {
        if currentPoint != subPathStart {
          appendLinePrim(
            transformedCurrent, transformedStart, fWidth: fWidth, fHeight: fHeight,
            bounds: &bounds, prims: &arena.prims)
        }
        subPathHasSegments = false
      }
      currentPoint = pt
      subPathStart = pt
      transformedStart = xform.apply(pt)
      transformedCurrent = transformedStart
      hasSubPath = true
      continue

    case .line(let pt):
      if !hasSubPath {
        subPathStart = currentPoint
        transformedStart = xform.apply(currentPoint)
        transformedCurrent = transformedStart
        hasSubPath = true
      }
      let nextT = xform.apply(pt)
      appendLinePrim(
        transformedCurrent, nextT, fWidth: fWidth, fHeight: fHeight,
        bounds: &bounds, prims: &arena.prims)
      currentPoint = pt
      transformedCurrent = nextT
      subPathHasSegments = true

    case .quad(let pt, let ctrl):
      if !hasSubPath {
        subPathStart = currentPoint
        transformedStart = xform.apply(currentPoint)
        transformedCurrent = transformedStart
        hasSubPath = true
      }
      let ctrlT = xform.apply(ctrl)
      let nextT = xform.apply(pt)
      appendQuadPrim(
        transformedCurrent, ctrlT, nextT, fWidth: fWidth, fHeight: fHeight,
        bounds: &bounds, prims: &arena.prims)
      currentPoint = pt
      transformedCurrent = nextT
      subPathHasSegments = true

    case .cubic(let pt, let c1, let c2):
      if !hasSubPath {
        subPathStart = currentPoint
        transformedStart = xform.apply(currentPoint)
        transformedCurrent = transformedStart
        hasSubPath = true
      }
      let c1T = xform.apply(c1)
      let c2T = xform.apply(c2)
      let nextT = xform.apply(pt)
      appendCubicPrim(
        transformedCurrent, c1T, c2T, nextT, fWidth: fWidth, fHeight: fHeight,
        bounds: &bounds, prims: &arena.prims)
      currentPoint = pt
      transformedCurrent = nextT
      subPathHasSegments = true

    case .arc(let arc):
      let arcStart = arc.start
      if !hasSubPath {
        subPathStart = arcStart
        currentPoint = arcStart
        transformedStart = xform.apply(arcStart)
        transformedCurrent = transformedStart
        hasSubPath = true
      } else if currentPoint != arcStart {
        let arcStartT = xform.apply(arcStart)
        appendLinePrim(
          transformedCurrent, arcStartT, fWidth: fWidth, fHeight: fHeight,
          bounds: &bounds, prims: &arena.prims)
        transformedCurrent = arcStartT
      }
      appendArcPrim(
        arc, xform: xform, fWidth: fWidth, fHeight: fHeight,
        bounds: &bounds, prims: &arena.prims)
      currentPoint = arc.end
      transformedCurrent = xform.apply(currentPoint)
      subPathHasSegments = true

    case .close:
      if subPathHasSegments {
        if currentPoint != subPathStart {
          appendLinePrim(
            transformedCurrent, transformedStart, fWidth: fWidth, fHeight: fHeight,
            bounds: &bounds, prims: &arena.prims)
        }
        subPathHasSegments = false
      }
      currentPoint = subPathStart
      transformedCurrent = transformedStart
      continue
    }

    if subPathHasSegments && currentPoint == subPathStart {
      subPathHasSegments = false
    }
  }

  if subPathHasSegments && currentPoint != subPathStart {
    appendLinePrim(
      transformedCurrent, transformedStart, fWidth: fWidth, fHeight: fHeight,
      bounds: &bounds, prims: &arena.prims)
  }

  let primCount = arena.prims.count - primStart
  guard primCount > 0 else {
    meta.primStart = Int32(primStart)
    meta.primCount = 0
    meta.wyMin = 0
    meta.wyMax = -1
    return
  }

  let wyMin = max(0, fastFloor(bounds.yMin * 0.25))
  let wyMax = min(wideTileYCount - 1, fastFloor(bounds.yMax * 0.25))
  guard wyMin <= wyMax else {
    meta.primStart = Int32(primStart)
    meta.primCount = 0
    meta.wyMin = 0
    meta.wyMax = -1
    return
  }

  meta.primStart = Int32(primStart)
  meta.primCount = Int32(primCount)
  meta.wyMin = Int32(wyMin)
  meta.wyMax = Int32(wyMax)
  meta.opXMax = bounds.xMax

  // Build O(1) local per-wy CSR index for multi-row paths so binning never scans off-row prims
  let rowSpan = wyMax - wyMin + 1
  if primCount > 12 && rowSpan >= 3 {
    arena.rowCountsScratch.reset()
    let countsStart = arena.rowCountsScratch.reserveRange(rowSpan)
    let countsPtr = arena.rowCountsScratch.ptr + countsStart
    countsPtr.update(repeating: 0, count: rowSpan)

    let primsPtr = arena.prims.ptr
    for p in 0..<primCount {
      let idx = primStart + p
      let r0 = max(wyMin, fastFloor(primsPtr[idx].yMin * 0.25)) - wyMin
      let r1 = min(wyMax, fastFloor(primsPtr[idx].yMax * 0.25)) - wyMin
      if r0 <= r1 {
        for r in r0...r1 {
          countsPtr[r] &+= 1
        }
      }
    }

    let offsetsBase = arena.rowOffsets.reserveRange(rowSpan + 1)
    let offsetsPtr = arena.rowOffsets.ptr + offsetsBase
    var running: Int32 = Int32(arena.rowPrims.count)
    for r in 0..<rowSpan {
      offsetsPtr[r] = running
      running &+= countsPtr[r]
      countsPtr[r] = offsetsPtr[r]
    }
    offsetsPtr[rowSpan] = running
    _ = arena.rowPrims.reserveRange(Int(running) - arena.rowPrims.count)
    let rowPrimsPtr = arena.rowPrims.ptr

    for p in 0..<primCount {
      let absIdx = Int32(primStart + p)
      let r0 = max(wyMin, fastFloor(primsPtr[Int(absIdx)].yMin * 0.25)) - wyMin
      let r1 = min(wyMax, fastFloor(primsPtr[Int(absIdx)].yMax * 0.25)) - wyMin
      if r0 <= r1 {
        for r in r0...r1 {
          let dst = Int(countsPtr[r])
          rowPrimsPtr[dst] = absIdx
          countsPtr[r] = Int32(dst + 1)
        }
      }
    }
    meta.rowOffsetsStart = Int32(offsetsBase)
  }
}

// MARK: - Stage 1b: Coarse Wide-Tile CSR Binning

@inline(__always)
private func clamp4(_ v: SIMD4<Float>, _ lo: SIMD4<Float>, _ hi: SIMD4<Float>) -> SIMD4<Float> {
  v.replacing(with: lo, where: v .< lo).replacing(with: hi, where: v .> hi)
}

@inline(__always)
private func quantizedRowDy(yStart: Float, yEnd: Float, yBand0: Float) -> SIMD4<Int32> {
  let relSy = SIMD4<Float>(repeating: yStart - yBand0)
  let relEy = SIMD4<Float>(repeating: yEnd - yBand0)
  let rows = SIMD4<Float>(0, 1, 2, 3)
  let rowEnds = SIMD4<Float>(1, 2, 3, 4)
  let y0 = clamp4(relSy, rows, rowEnds) - rows
  let y1 = clamp4(relEy, rows, rowEnds) - rows
  let q0 = fastRoundInt32x4(y0 * SBIR_FP_SCALE)
  let q1 = fastRoundInt32x4(y1 * SBIR_FP_SCALE)
  return q1 &- q0
}

@inline(__always)
private func bitRangeMask(from lo: Int, through hi: Int) -> UInt64 {
  guard lo <= hi, hi >= 0, lo < 64 else { return 0 }
  let cLo = max(0, lo)
  let cHi = min(63, hi)
  let hiMask = cHi == 63 ? UInt64.max : ((UInt64(1) &<< (cHi + 1)) &- 1)
  let loMask = cLo == 0 ? 0 : ((UInt64(1) &<< cLo) &- 1)
  return hiMask & ~loMask
}

@inline(__always)
private func primXSpanOnBand(
  _ primPtr: UnsafePointer<SymbolicPrim>, yBand0: Float, yBand1: Float
) -> (Float, Float)? {
  let yMax = primPtr.pointee.yMax
  let yMin = primPtr.pointee.yMin
  if yMax <= yBand0 || yMin >= yBand1 { return nil }
  if primPtr.pointee.kind == .line {
    let p0 = primPtr.pointee.p0
    let p1 = primPtr.pointee.p1
    let invDy = 1.0 / (p1.y - p0.y)
    let ta = ((yBand0 - p0.y) * invDy).clamped(from: 0, to: 1)
    let tb = ((yBand1 - p0.y) * invDy).clamped(from: 0, to: 1)
    if ta == tb { return nil }
    let dx = p1.x - p0.x
    let xa = p0.x + ta * dx
    let xb = p0.x + tb * dx
    return xa <= xb ? (xa, xb) : (xb, xa)
  }
  return (primPtr.pointee.xMin, primPtr.pointee.xMax)
}

@inline(__always)
private func visitSingleWideTilePrim(
  absPrimIdx: Int32,
  primsPtr: UnsafePointer<SymbolicPrim>,
  yBand0: Float,
  yBand1: Float,
  needExitWinding: Bool,
  wLeft: inout SIMD4<Int32>,
  wTotalInTile: inout SIMD4<Int32>,
  minBlock: inout Int,
  maxBlock: inout Int,
  primRefs: inout RawArena<Int32>
) {
  let prPtr = primsPtr + Int(absPrimIdx)
  guard let (x0, x1) = primXSpanOnBand(prPtr, yBand0: yBand0, yBand1: yBand1) else { return }
  if x0 >= Float(SBIR_WIDE_W) { return }

  if x1 <= 0 {
    wLeft &+= quantizedRowDy(
      yStart: prPtr.pointee.p0.y, yEnd: prPtr.pointee.endPoint.y, yBand0: yBand0)
    return
  }

  primRefs.append(absPrimIdx)
  if needExitWinding {
    wTotalInTile &+= quantizedRowDy(
      yStart: prPtr.pointee.p0.y, yEnd: prPtr.pointee.endPoint.y, yBand0: yBand0)
  }
  let b0 = max(0, fastFloor(x0) >> 3)
  let b1 = min(63, (fastFloor(x1) + 2) >> 3)
  if b0 < minBlock { minBlock = b0 }
  if b1 > maxBlock { maxBlock = b1 }
}

private func binRowBand(
  wyStart: Int,
  wyEnd: Int,
  bandIndex: Int,
  opCount: Int,
  opMetas: UnsafePointer<OpMeta>,
  stage1Workers: UnsafePointer<Stage1WorkerArena>,
  wideTileXCount: Int,
  arena: inout BinBandArena,
  tileDirectory: UnsafeMutablePointer<SIMD2<Int32>>
) {
  let bandTileCount = (wyEnd - wyStart) * wideTileXCount
  _ = arena.tileSlices.reserveRange(bandTileCount)

  // Pre-filter ops overlapping `[wyStart, wyEnd)` once per band
  arena.bandOps.reset()
  for opIdx in 0..<opCount {
    let m = opMetas + opIdx
    if m.pointee.primCount > 0 && Int(m.pointee.wyMax) >= wyStart && Int(m.pointee.wyMin) < wyEnd {
      arena.bandOps.append(Int32(opIdx))
    }
  }
  let bandOpCount = arena.bandOps.count
  let bandOpsPtr = arena.bandOps.ptr

  if wideTileXCount == 1 {
    for wy in wyStart..<wyEnd {
      let localTileIdx = wy - wyStart
      tileDirectory[wy] = SIMD2<Int32>(Int32(bandIndex), Int32(localTileIdx))

      let entryStart = arena.entries.count
      let yBand0 = Float(wy * SBIR_TILE_H)
      let yBand1 = yBand0 + Float(SBIR_TILE_H)

      for bIdx in 0..<bandOpCount {
        let opIdx = Int(bandOpsPtr[bIdx])
        let meta = opMetas[opIdx]
        guard Int(meta.wyMin) <= wy, Int(meta.wyMax) >= wy else { continue }

        let s1 = stage1Workers[Int(meta.worker)]
        let primsPtr = s1.prims.ptr
        // Closed paths strictly left of 512 cannot carry winding past x=512!
        let needExitWinding = meta.opXMax >= Float(SBIR_WIDE_W)

        var wLeft = SIMD4<Int32>.zero
        var wTotalInTile = SIMD4<Int32>.zero
        let primRefStart = arena.primRefs.count
        var minBlock = 64
        var maxBlock = -1

        if meta.rowOffsetsStart >= 0 {
          let rOff = Int(meta.rowOffsetsStart) + (wy - Int(meta.wyMin))
          let pStart = Int(s1.rowOffsets.ptr[rOff])
          let pEnd = Int(s1.rowOffsets.ptr[rOff + 1])
          let rpPtr = s1.rowPrims.ptr
          for k in pStart..<pEnd {
            visitSingleWideTilePrim(
              absPrimIdx: rpPtr[k], primsPtr: primsPtr, yBand0: yBand0, yBand1: yBand1,
              needExitWinding: needExitWinding, wLeft: &wLeft, wTotalInTile: &wTotalInTile,
              minBlock: &minBlock, maxBlock: &maxBlock, primRefs: &arena.primRefs)
          }
        } else {
          let pStart = meta.primStart
          let pEnd = pStart + meta.primCount
          for p in pStart..<pEnd {
            visitSingleWideTilePrim(
              absPrimIdx: p, primsPtr: primsPtr, yBand0: yBand0, yBand1: yBand1,
              needExitWinding: needExitWinding, wLeft: &wLeft, wTotalInTile: &wTotalInTile,
              minBlock: &minBlock, maxBlock: &maxBlock, primRefs: &arena.primRefs)
          }
        }

        let addedPrims = arena.primRefs.count - primRefStart
        if addedPrims == 0 && wLeft == .zero { continue }

        let wExit = needExitWinding ? (wLeft &+ wTotalInTile) : .zero
        let effMin = wLeft != .zero ? 0 : minBlock
        let effMax = wExit != .zero ? 63 : maxBlock
        let fpMask = bitRangeMask(from: effMin, through: effMax)
        guard fpMask != 0 else {
          arena.primRefs.count = primRefStart
          continue
        }

        arena.entries.append(
          TileOpEntry(
            wLeft: wLeft,
            footprintMask: fpMask,
            opIndex: Int32(opIdx),
            primOffset: Int32(primRefStart),
            primCount: Int32(addedPrims)
          ))
      }

      let entryCount = arena.entries.count - entryStart
      arena.tileSlices.ptr[localTileIdx] = SIMD2<Int32>(Int32(entryStart), Int32(entryCount))
    }
    return
  }

  // General multi-wide-tile row binning (width > 512, e.g. 1080p / 4K)
  arena.wxCounts.reset()
  _ = arena.wxCounts.reserveRange(wideTileXCount)
  arena.wxOffsets.reset()
  _ = arena.wxOffsets.reserveRange(wideTileXCount + 1)
  arena.wxMinBlock.reset()
  _ = arena.wxMinBlock.reserveRange(wideTileXCount)
  arena.wxMaxBlock.reset()
  _ = arena.wxMaxBlock.reserveRange(wideTileXCount)
  arena.wLeftDiff.reset()
  _ = arena.wLeftDiff.reserveRange(wideTileXCount + 1)
  arena.wxTileEntryCounts.reset()
  _ = arena.wxTileEntryCounts.reserveRange(wideTileXCount)
  arena.wxCursors.reset()
  _ = arena.wxCursors.reserveRange(wideTileXCount)

  let invWideW: Float = 1.0 / Float(SBIR_WIDE_W)

  for wy in wyStart..<wyEnd {
    arena.rowEntries.reset()
    let countsPtr = arena.wxCounts.ptr
    let wDiffPtr = arena.wLeftDiff.ptr
    let minBPtr = arena.wxMinBlock.ptr
    let maxBPtr = arena.wxMaxBlock.ptr
    let tileEntryCountsPtr = arena.wxTileEntryCounts.ptr
    tileEntryCountsPtr.update(repeating: 0, count: wideTileXCount)

    let yBand0 = Float(wy * SBIR_TILE_H)
    let yBand1 = yBand0 + Float(SBIR_TILE_H)

    for bIdx in 0..<bandOpCount {
      let opIdx = Int(bandOpsPtr[bIdx])
      let meta = opMetas[opIdx]
      guard Int(meta.wyMin) <= wy, Int(meta.wyMax) >= wy else { continue }

      let s1 = stage1Workers[Int(meta.worker)]
      let primsPtr = s1.prims.ptr

      countsPtr.update(repeating: 0, count: wideTileXCount)
      wDiffPtr.update(repeating: .zero, count: wideTileXCount + 1)
      minBPtr.update(repeating: 64, count: wideTileXCount)
      maxBPtr.update(repeating: -1, count: wideTileXCount)
      arena.wxPrimScratch.reset()

      let useCSR = meta.rowOffsetsStart >= 0
      let loopStart: Int
      let loopEnd: Int
      let rpPtr = s1.rowPrims.ptr
      if useCSR {
        let rOff = Int(meta.rowOffsetsStart) + (wy - Int(meta.wyMin))
        loopStart = Int(s1.rowOffsets.ptr[rOff])
        loopEnd = Int(s1.rowOffsets.ptr[rOff + 1])
      } else {
        loopStart = Int(meta.primStart)
        loopEnd = loopStart + Int(meta.primCount)
      }

      for iter in loopStart..<loopEnd {
        let absPrimIdx = useCSR ? rpPtr[iter] : Int32(iter)
        let prPtr = primsPtr + Int(absPrimIdx)
        guard let (x0, x1) = primXSpanOnBand(prPtr, yBand0: yBand0, yBand1: yBand1) else { continue }
        if x0 >= Float(wideTileXCount * SBIR_WIDE_W) { continue }

        let dY4 = quantizedRowDy(
          yStart: prPtr.pointee.p0.y, yEnd: prPtr.pointee.endPoint.y, yBand0: yBand0)
        if x1 <= 0 {
          wDiffPtr[0] &+= dY4
          continue
        }

        let rawWx0 = fastFloor(x0 * invWideW)
        let rawWx1 = fastFloor(x1 * invWideW)
        let wx0 = max(0, rawWx0)
        let wx1 = min(wideTileXCount - 1, rawWx1)

        if wx0 <= wx1 {
          arena.wxPrimScratch.append((absPrimIdx, wx0, wx1))
          for wx in wx0...wx1 {
            countsPtr[wx] &+= 1
            let tileX0 = Float(wx * SBIR_WIDE_W)
            let lx0 = max(0.0, x0 - tileX0)
            let lx1 = min(Float(SBIR_WIDE_W), x1 - tileX0)
            let b0 = Int32(max(0, Int(lx0) >> 3))
            let b1 = Int32(min(63, (Int(lx1) + 2) >> 3))
            if b0 < minBPtr[wx] { minBPtr[wx] = b0 }
            if b1 > maxBPtr[wx] { maxBPtr[wx] = b1 }
          }
        }

        let rightStart = max(0, rawWx1 + 1)
        if rightStart < wideTileXCount {
          wDiffPtr[rightStart] &+= dY4
        }
      }

      let offPtr = arena.wxOffsets.ptr
      let refBase = arena.primRefs.count
      var totalRefs = 0
      for wx in 0..<wideTileXCount {
        offPtr[wx] = Int32(refBase + totalRefs)
        totalRefs += Int(countsPtr[wx])
      }
      if totalRefs > 0 {
        _ = arena.primRefs.reserveRange(totalRefs)
        let refsPtr = arena.primRefs.ptr
        for wx in 0..<wideTileXCount {
          countsPtr[wx] = offPtr[wx]
        }
        let scratchPtr = arena.wxPrimScratch.ptr
        for sIdx in 0..<arena.wxPrimScratch.count {
          let item = scratchPtr[sIdx]
          for wx in item.wx0...item.wx1 {
            let pos = Int(countsPtr[wx])
            refsPtr[pos] = item.absIdx
            countsPtr[wx] = Int32(pos + 1)
          }
        }
      }

      var runningWLeft = SIMD4<Int32>.zero
      for wx in 0..<wideTileXCount {
        runningWLeft &+= wDiffPtr[wx]
        let pStart = offPtr[wx]
        let pCount = totalRefs > 0 ? (countsPtr[wx] - pStart) : 0
        if pCount == 0 && runningWLeft == .zero { continue }

        var wExit = runningWLeft &+ wDiffPtr[wx + 1]
        if pCount > 0 {
          let nextStartX = Float((wx + 1) * SBIR_WIDE_W)
          let refsPtr = arena.primRefs.ptr
          for k in Int(pStart)..<Int(pStart + pCount) {
            if primsPtr[Int(refsPtr[k])].xMax > nextStartX {
              wExit |= SIMD4<Int32>(repeating: 1)
              break
            }
          }
        }

        let effMin = runningWLeft != .zero ? 0 : Int(minBPtr[wx])
        let effMax = wExit != .zero ? 63 : Int(maxBPtr[wx])
        let fpMask = bitRangeMask(from: effMin, through: effMax)
        guard fpMask != 0 else { continue }

        tileEntryCountsPtr[wx] += 1
        arena.rowEntries.append(
          (
            wx,
            TileOpEntry(
              wLeft: runningWLeft,
              footprintMask: fpMask,
              opIndex: Int32(opIdx),
              primOffset: pStart,
              primCount: pCount
            )
          ))
      }
    }

    let wxCursorsPtr = arena.wxCursors.ptr
    for wx in 0..<wideTileXCount {
      let localTileIdx = (wy - wyStart) * wideTileXCount + wx
      let wtIndex = wy * wideTileXCount + wx
      tileDirectory[wtIndex] = SIMD2<Int32>(Int32(bandIndex), Int32(localTileIdx))

      let cnt = tileEntryCountsPtr[wx]
      let start = arena.entries.reserveRange(cnt)
      wxCursorsPtr[wx] = start
      arena.tileSlices.ptr[localTileIdx] = SIMD2<Int32>(Int32(start), Int32(cnt))
    }

    let entriesPtr = arena.entries.ptr
    let rePtr = arena.rowEntries.ptr
    for i in 0..<arena.rowEntries.count {
      let (wx, entry) = rePtr[i]
      let pos = wxCursorsPtr[wx]
      entriesPtr[pos] = entry
      wxCursorsPtr[wx] = pos + 1
    }
  }
}

// MARK: - Stage 2: Second-Order B-Spline Impulses & Bitboard Front-to-Back Execution

@inline(__always)
private func addImpulse3(
  at col: Int,
  rowBase: UnsafeMutablePointer<Int32>,
  a0: Int32,
  a1: Int32,
  a2: Int32
) {
  rowBase[col] &+= a0
  rowBase[col &+ 1] &+= a1
  rowBase[col &+ 2] &+= a2
}

@inline(__always)
private func addImpulse4(
  at col: Int,
  rowBase: UnsafeMutablePointer<Int32>,
  t0: Int32,
  t1: Int32,
  t2: Int32,
  t3: Int32
) {
  rowBase[col] &+= t0
  rowBase[col &+ 1] &+= t1
  rowBase[col &+ 2] &+= t2
  rowBase[col &+ 3] &+= t3
}

/// Emits O(1) Dual-Conservation Second-Order B-Spline impulses (`\delta^2`) across all 4 rows
/// of a Wide Tile for a single line segment `(sx, sy) -> (ex, ey)` (in Wide-Tile-local X, global Y).
@inline(__always)
private func emitLineImpulses4(
  sx: Float,
  sy: Float,
  ex: Float,
  ey: Float,
  tileStartY: Float,
  rowCount: Int,
  firstVisX: Float,
  lastVisEndX: Float,
  rawD2Base: UnsafeMutablePointer<Int32>,
  wInit: inout SIMD4<Int32>,
  impulseMask: inout UInt64,
  guardDirty: inout Bool
) {
  let dy = ey - sy
  guard abs(dy) >= 1e-7 else { return }

  let relSy = sy - tileStartY
  let relEy = ey - tileStartY
  let fRowCount = Float(rowCount)
  if (relSy <= 0 && relEy <= 0) || (relSy >= fRowCount && relEy >= fRowCount) {
    return
  }

  let segMinX = min(sx, ex)
  if segMinX >= lastVisEndX { return }
  let segMaxX = max(sx, ex)

  let rows = SIMD4<Float>(0, 1, 2, 3)
  let rowEnds = SIMD4<Float>(1, 2, 3, 4)
  let eachSy = SIMD4<Float>(repeating: relSy)
  let eachEy = SIMD4<Float>(repeating: relEy)

  let y0 = clamp4(eachSy, rows, rowEnds)
  let y1 = clamp4(eachEy, rows, rowEnds)

  // Fast Left-of-Visible Homotopy Shortcut
  if segMaxX <= firstVisX {
    let q0 = fastRoundInt32x4((y0 - rows) * SBIR_FP_SCALE)
    let q1 = fastRoundInt32x4((y1 - rows) * SBIR_FP_SCALE)
    wInit &+= (q1 &- q0)
    return
  }

  let invSlope = (ex - sx) / dy
  let eachSx = SIMD4<Float>(repeating: sx)
  let eachEx = SIMD4<Float>(repeating: ex)

  var rawX0 = eachSx + (y0 - eachSy) * invSlope
  var rawX1 = eachSx + (y1 - eachSy) * invSlope
  rawX0 = rawX0.replacing(with: eachSx, where: y0 .== eachSy)
  rawX1 = rawX1.replacing(with: eachEx, where: y1 .== eachEy)

  let qY0 = fastRoundInt32x4((y0 - rows) * SBIR_FP_SCALE)
  let qY1 = fastRoundInt32x4((y1 - rows) * SBIR_FP_SCALE)
  let rowIntStride = SBIR_ROW_VEC_STRIDE * SBIR_BLOCK_W

  for r in 0..<rowCount {
    var Ya = qY0[r]
    var Yb = qY1[r]
    if Ya == Yb { continue }

    let xa = rawX0[r]
    let xb = rawX1[r]
    let ya = y0[r] - Float(r)
    let yb = y1[r] - Float(r)

    var xL: Float
    var xR: Float
    var yAtL: Float
    var yAtR: Float
    let dirLR = xa <= xb
    if dirLR {
      xL = xa
      xR = xb
      yAtL = ya
      yAtR = yb
    } else {
      xL = xb
      xR = xa
      yAtL = yb
      yAtR = ya
    }

    if xL >= lastVisEndX { continue }
    if xR <= firstVisX {
      wInit[r] &+= (Yb &- Ya)
      continue
    }

    if xL < firstVisX {
      let t = (firstVisX - xL) / (xR - xL)
      let yCross = (yAtL + t * (yAtR - yAtL)).clamped(from: 0, to: 1)
      let YCross = fastRoundInt32(yCross * SBIR_FP_SCALE)
      if dirLR {
        wInit[r] &+= (YCross &- Ya)
        Ya = YCross
      } else {
        wInit[r] &+= (Yb &- YCross)
        Yb = YCross
      }
      xL = firstVisX
      yAtL = yCross
    }

    if xR > lastVisEndX {
      let t = (lastVisEndX - xL) / (xR - xL)
      let yCross = (yAtL + t * (yAtR - yAtL)).clamped(from: 0, to: 1)
      let YCross = fastRoundInt32(yCross * SBIR_FP_SCALE)
      if dirLR {
        Yb = YCross
      } else {
        Ya = YCross
      }
      xR = lastVisEndX
    }

    let dY = Yb &- Ya
    if dY == 0 { continue }

    let c0 = Int(xL)
    if c0 >= SBIR_WIDE_W { continue }
    let c1 = Int(xR)

    let fL = xL - Float(c0)
    let fR = xR - Float(c1)
    let rowPtr = rawD2Base + r * rowIntStride

    if c0 == c1 {
      let fMid = 0.5 * (fL + fR)
      let a0 = fastRoundInt32(Float(dY) * (1.0 - fMid))
      let a2 = a0 &- dY
      let a1 = -a0 &- a2
      addImpulse3(at: c0, rowBase: rowPtr, a0: a0, a1: a1, a2: a2)

      let bLo = c0 >> 3
      let bHi = (c0 &+ 2) >> 3
      impulseMask |= UInt64(1) &<< bLo
      if bHi < 64 { impulseMask |= UInt64(1) &<< bHi } else { guardDirty = true }
    } else if c1 == c0 &+ 1 {
      let d0 = 1.0 - fL
      let d1 = fR
      let dx = d0 + d1
      if dx <= 1e-6 {
        addImpulse3(at: c0, rowBase: rowPtr, a0: 0, a1: dY, a2: -dY)
      } else {
        let r0 = d0 / dx
        let r1 = 1.0 - r0
        let fdY = Float(dY)
        let t0 = fastRoundInt32(0.5 * fdY * r0 * d0)
        let t3 = -fastRoundInt32(0.5 * fdY * r1 * d1)
        let t2 = t0 &- 2 &* t3 &- dY
        let t1 = -t0 &- t2 &- t3
        addImpulse4(at: c0, rowBase: rowPtr, t0: t0, t1: t1, t2: t2, t3: t3)
      }

      let bLo = c0 >> 3
      let bHi = (c0 &+ 3) >> 3
      impulseMask |= UInt64(1) &<< bLo
      if bHi < 64 { impulseMask |= UInt64(1) &<< bHi } else { guardDirty = true }
    } else {
      let dx = xR - xL
      let m = Float(dY) / dx
      let M = fastRoundInt32(m)
      let omfL = 1.0 - fL
      let omfR = 1.0 - fR

      let a0 = fastRoundInt32(0.5 * m * omfL * omfL)
      let a2 = fastRoundInt32(0.5 * m * fL * fL)
      let a1 = M &- a0 &- a2

      let b0 = -fastRoundInt32(0.5 * m * omfR * omfR)
      let b2 = Int32(c1 &- c0) &* M &+ a0 &- a2 &+ b0 &- dY
      let b1 = -M &- b0 &- b2

      addImpulse3(at: c0, rowBase: rowPtr, a0: a0, a1: a1, a2: a2)
      addImpulse3(at: c1, rowBase: rowPtr, a0: b0, a1: b1, a2: b2)

      let b0Lo = c0 >> 3
      let b0Hi = (c0 &+ 2) >> 3
      impulseMask |= UInt64(1) &<< b0Lo
      if b0Hi < 64 { impulseMask |= UInt64(1) &<< b0Hi } else { guardDirty = true }

      let b1Lo = c1 >> 3
      let b1Hi = (c1 &+ 2) >> 3
      if b1Lo < 64 { impulseMask |= UInt64(1) &<< b1Lo } else { guardDirty = true }
      if b1Hi < 64 { impulseMask |= UInt64(1) &<< b1Hi } else { guardDirty = true }
    }
  }
}

/// Evaluates a visible symbolic primitive directly in registers into `delta2Vecs` (zero `[Line]`
/// heap allocation), including closed-form single-pixel Archimedes / Cubic Green's impulses.
@inline(__always)
private func rasterizeSymbolicPrim(
  _ primPtr: UnsafePointer<SymbolicPrim>,
  tileStartX: Float,
  tileStartY: Float,
  rowCount: Int,
  firstVisX: Float,
  lastVisEndX: Float,
  rawD2Base: UnsafeMutablePointer<Int32>,
  wInit: inout SIMD4<Int32>,
  impulseMask: inout UInt64,
  guardDirty: inout Bool
) {
  let lxMin = primPtr.pointee.xMin - tileStartX
  if lxMin >= lastVisEndX { return }
  let lxMax = primPtr.pointee.xMax - tileStartX
  if lxMax <= firstVisX {
    wInit &+= quantizedRowDy(
      yStart: primPtr.pointee.p0.y, yEnd: primPtr.pointee.endPoint.y, yBand0: tileStartY)
    return
  }

  let tileEndY = tileStartY + Float(rowCount)
  let kind = primPtr.pointee.kind

  if kind == .line {
    let p0 = primPtr.pointee.p0
    let p1 = primPtr.pointee.p1
    emitLineImpulses4(
      sx: p0.x - tileStartX, sy: p0.y,
      ex: p1.x - tileStartX, ey: p1.y,
      tileStartY: tileStartY, rowCount: rowCount,
      firstVisX: firstVisX, lastVisEndX: lastVisEndX,
      rawD2Base: rawD2Base, wInit: &wInit,
      impulseMask: &impulseMask, guardDirty: &guardDirty
    )
    return
  }

  if kind == .quad {
    let p0 = primPtr.pointee.p0
    let p1 = primPtr.pointee.p1
    let p2 = primPtr.pointee.p2
    let q0 = Point(p0.x - tileStartX, p0.y)
    let q1 = Point(p1.x - tileStartX, p1.y)
    let q2 = Point(p2.x - tileStartX, p2.y)

    // Closed-form Archimedes Parabolic Green's Impulse when control hull fits inside 1 pixel cell
    let ryMin = primPtr.pointee.yMin - tileStartY
    let ryMax = primPtr.pointee.yMax - tileStartY
    if lxMin >= firstVisX && lxMax < lastVisEndX && ryMin >= 0 && ryMax < Float(rowCount) {
      let cx0 = Int(lxMin)
      let cy0 = Int(ryMin)
      if cx0 == Int(lxMax) && cy0 == Int(ryMax) && cx0 < SBIR_WIDE_W {
        emitLineImpulses4(
          sx: q0.x, sy: q0.y, ex: q2.x, ey: q2.y,
          tileStartY: tileStartY, rowCount: rowCount,
          firstVisX: firstVisX, lastVisEndX: lastVisEndX,
          rawD2Base: rawD2Base, wInit: &wInit,
          impulseMask: &impulseMask, guardDirty: &guardDirty
        )
        let arch = -(1.0 / 3.0) * ((q1.x - q0.x) * (q2.y - q0.y) - (q2.x - q0.x) * (q1.y - q0.y))
        let dA = fastRoundInt32(arch * SBIR_FP_SCALE)
        if dA != 0 {
          let rowPtr = rawD2Base + cy0 * (SBIR_ROW_VEC_STRIDE * SBIR_BLOCK_W)
          addImpulse3(at: cx0, rowBase: rowPtr, a0: dA, a1: -2 &* dA, a2: dA)
          let bHi = (cx0 &+ 2) >> 3
          impulseMask |= UInt64(1) &<< (cx0 >> 3)
          if bHi < 64 { impulseMask |= UInt64(1) &<< bHi } else { guardDirty = true }
        }
        return
      }
    }

    let n = Int(primPtr.pointee.steps)
    let h = 1.0 / Float(n)
    let A = q0 - 2.0 * q1 + q2
    let B = 2.0 * (q1 - q0)
    var p = q0
    var d1 = (A * h + B) * h
    let d2 = 2.0 * A * (h * h)

    if n > 1 {
      for _ in 1..<n {
        let next = p + d1
        d1 += d2
        if !((p.y <= tileStartY && next.y <= tileStartY) || (p.y >= tileEndY && next.y >= tileEndY)) {
          emitLineImpulses4(
            sx: p.x, sy: p.y, ex: next.x, ey: next.y,
            tileStartY: tileStartY, rowCount: rowCount,
            firstVisX: firstVisX, lastVisEndX: lastVisEndX,
            rawD2Base: rawD2Base, wInit: &wInit,
            impulseMask: &impulseMask, guardDirty: &guardDirty
          )
        }
        p = next
      }
    }
    if !((p.y <= tileStartY && q2.y <= tileStartY) || (p.y >= tileEndY && q2.y >= tileEndY)) {
      emitLineImpulses4(
        sx: p.x, sy: p.y, ex: q2.x, ey: q2.y,
        tileStartY: tileStartY, rowCount: rowCount,
        firstVisX: firstVisX, lastVisEndX: lastVisEndX,
        rawD2Base: rawD2Base, wInit: &wInit,
        impulseMask: &impulseMask, guardDirty: &guardDirty
      )
    }
    return
  }

  // .cubic
  let p0 = primPtr.pointee.p0
  let p1 = primPtr.pointee.p1
  let p2 = primPtr.pointee.p2
  let p3 = primPtr.pointee.p3
  let c0 = Point(p0.x - tileStartX, p0.y)
  let c1 = Point(p1.x - tileStartX, p1.y)
  let c2 = Point(p2.x - tileStartX, p2.y)
  let c3 = Point(p3.x - tileStartX, p3.y)

  let ryMin = primPtr.pointee.yMin - tileStartY
  let ryMax = primPtr.pointee.yMax - tileStartY
  if lxMin >= firstVisX && lxMax < lastVisEndX && ryMin >= 0 && ryMax < Float(rowCount) {
    let cx0 = Int(lxMin)
    let cy0 = Int(ryMin)
    if cx0 == Int(lxMax) && cy0 == Int(ryMax) && cx0 < SBIR_WIDE_W {
      emitLineImpulses4(
        sx: c0.x, sy: c0.y, ex: c3.x, ey: c3.y,
        tileStartY: tileStartY, rowCount: rowCount,
        firstVisX: firstVisX, lastVisEndX: lastVisEndX,
        rawD2Base: rawD2Base, wInit: &wInit,
        impulseMask: &impulseMask, guardDirty: &guardDirty
      )
      let v1 = c1 - c0
      let v2 = c2 - c0
      let v3 = c3 - c0
      let arch = -(3.0 / 20.0) * (2.0 * v1.cross(v2) + v1.cross(v3) + 2.0 * v2.cross(v3))
      let dA = fastRoundInt32(arch * SBIR_FP_SCALE)
      if dA != 0 {
        let rowPtr = rawD2Base + cy0 * (SBIR_ROW_VEC_STRIDE * SBIR_BLOCK_W)
        addImpulse3(at: cx0, rowBase: rowPtr, a0: dA, a1: -2 &* dA, a2: dA)
        let bHi = (cx0 &+ 2) >> 3
        impulseMask |= UInt64(1) &<< (cx0 >> 3)
        if bHi < 64 { impulseMask |= UInt64(1) &<< bHi } else { guardDirty = true }
      }
      return
    }
  }

  let n = Int(primPtr.pointee.steps)
  let h = 1.0 / Float(n)
  let h2 = h * h
  let C = 3.0 * (c1 - c0)
  let B = 3.0 * (c0 - 2.0 * c1 + c2)
  let A = c3 - c0 + 3.0 * (c1 - c2)

  var p = c0
  var d1 = ((A * h + B) * h + C) * h
  var d2 = (6.0 * A * h + 2.0 * B) * h2
  let d3 = 6.0 * A * (h2 * h)

  if n > 1 {
    for _ in 1..<n {
      let next = p + d1
      d1 += d2
      d2 += d3
      if !((p.y <= tileStartY && next.y <= tileStartY) || (p.y >= tileEndY && next.y >= tileEndY)) {
        emitLineImpulses4(
          sx: p.x, sy: p.y, ex: next.x, ey: next.y,
          tileStartY: tileStartY, rowCount: rowCount,
          firstVisX: firstVisX, lastVisEndX: lastVisEndX,
          rawD2Base: rawD2Base, wInit: &wInit,
          impulseMask: &impulseMask, guardDirty: &guardDirty
        )
      }
      p = next
    }
  }
  if !((p.y <= tileStartY && c3.y <= tileStartY) || (p.y >= tileEndY && c3.y >= tileEndY)) {
    emitLineImpulses4(
      sx: p.x, sy: p.y, ex: c3.x, ey: c3.y,
      tileStartY: tileStartY, rowCount: rowCount,
      firstVisX: firstVisX, lastVisEndX: lastVisEndX,
      rawD2Base: rawD2Base, wInit: &wInit,
      impulseMask: &impulseMask, guardDirty: &guardDirty
    )
  }
}

// MARK: - Row-Major SIMD Prefix Sum, Fill-Rule Resolution & Planar ST-FTB Compositing

@inline(__always)
private func prefixSum8(_ v: SIMD8<Int32>, carry: inout Int32) -> SIMD8<Int32> {
  let s1 = SIMD8<Int32>(0, v[0], v[1], v[2], v[3], v[4], v[5], v[6])
  let a1 = v &+ s1
  let s2 = SIMD8<Int32>(0, 0, a1[0], a1[1], a1[2], a1[3], a1[4], a1[5])
  let a2 = a1 &+ s2
  let s4 = SIMD8<Int32>(0, 0, 0, 0, a2[0], a2[1], a2[2], a2[3])
  let a3 = a2 &+ s4 &+ SIMD8<Int32>(repeating: carry)
  carry = a3[7]
  return a3
}

@inline(__always)
private func resolveCoverage8(_ wVec: SIMD8<Int32>, fillRule: FillRule) -> SIMD8<Float> {
  switch fillRule {
  case .nonZero:
    let neg = .zero &- wVec
    let mag = wVec.replacing(with: neg, where: wVec .< .zero)
    let one = SIMD8<Int32>(repeating: SBIR_FP_ONE)
    let clamped = mag.replacing(with: one, where: mag .> one)
    return SIMD8<Float>(clamped) * SBIR_FP_INV
  case .evenOdd:
    let u = wVec & SIMD8<Int32>(repeating: SBIR_FP_MOD2_MASK)
    let comp = SIMD8<Int32>(repeating: SBIR_FP_TWO) &- u
    let folded = u.replacing(with: comp, where: comp .< u)
    return SIMD8<Float>(folded) * SBIR_FP_INV
  }
}

@inline(__always)
private func resolveScalarCoverage(_ w: Int32, fillRule: FillRule) -> Float {
  switch fillRule {
  case .nonZero:
    let mag = w < 0 ? (w == .min ? SBIR_FP_ONE : -w) : w
    return Float(min(mag, SBIR_FP_ONE)) * SBIR_FP_INV
  case .evenOdd:
    let u = w & SBIR_FP_MOD2_MASK
    let folded = min(u, SBIR_FP_TWO &- u)
    return Float(folded) * SBIR_FP_INV
  }
}

/// Blends 4 rows of an 8x4 micro-block in Planar Signed-Transmittance Front-to-Back (`ST-FTB`)
/// format using pure `mul + add` (zero `fmaf@PLT` calls on baseline x86-64; LLVM auto-fuses to
/// hardware FMA on ARM64 NEON & AVX2+FMA). Returns true if block sealed (`max(T) <= eps`).
@inline(__always)
private func blendBlockPlanarFTB(
  block: Int,
  rowCount: Int,
  cov0: SIMD8<Float>,
  cov1: SIMD8<Float>,
  cov2: SIMD8<Float>,
  cov3: SIMD8<Float>,
  meta: OpMeta,
  firstTouch: Bool,
  planarAcc: UnsafeMutablePointer<SIMD8<Float>>
) -> Bool {
  let base = planarAcc + block * 16
  let sR = SIMD8<Float>(repeating: meta.sR)
  let sG = SIMD8<Float>(repeating: meta.sG)
  let sB = SIMD8<Float>(repeating: meta.sB)
  let negSA = SIMD8<Float>(repeating: meta.negSA)
  let ones = SIMD8<Float>(repeating: 1.0)
  let sealEps = SIMD8<Float>(repeating: SBIR_TRANSMITTANCE_SEAL_EPS)

  let covs: [4 of SIMD8<Float>] = [cov0, cov1, cov2, cov3]
  var maxTVec = SIMD8<Float>.zero

  if firstTouch {
    for r in 0..<rowCount {
      let c = covs[r]
      let rp = base + r * 4
      let t = ones + c * negSA
      rp[0] = c * sR
      rp[1] = c * sG
      rp[2] = c * sB
      rp[3] = t
      maxTVec = maxTVec.replacing(with: t, where: t .> maxTVec)
    }
  } else {
    for r in 0..<rowCount {
      let c = covs[r]
      let rp = base + r * 4
      let curT = rp[3]
      let w = curT * c
      rp[0] += w * sR
      rp[1] += w * sG
      rp[2] += w * sB
      let newT = curT + w * negSA
      rp[3] = newT
      maxTVec = maxTVec.replacing(with: newT, where: newT .> maxTVec)
    }
  }

  return all(maxTVec .<= sealEps)
}

@inline(__always)
private func writeDirectOpaqueRuns(
  directMask: UInt64,
  solidPixel: Pixel,
  tileStartX: Int,
  tileStartY: Int,
  rowCount: Int,
  width: Int,
  stride: Int,
  pixels: UnsafeMutablePointer<Pixel>
) {
  var m = directMask
  while m != 0 {
    let startB = m.trailingZeroBitCount
    let shifted = m >> startB
    let runLen = (~shifted).trailingZeroBitCount
    let startX = tileStartX + startB * SBIR_BLOCK_W
    let endX = min(startX + runLen * SBIR_BLOCK_W, width)
    if startX < endX {
      let count = endX - startX
      for r in 0..<rowCount {
        UnsafeMutableBufferPointer(start: pixels + (tileStartY + r) * stride + startX, count: count)
          .update(repeating: solidPixel)
      }
    }
    if startB + runLen >= 64 {
      break
    }
    m &= ~(((UInt64(1) &<< runLen) &- 1) &<< startB)
  }
}

@inline(__always)
private func quantizeChannel8(_ v: SIMD8<Float>) -> SIMD8<UInt32> {
  let zero = SIMD8<Float>.zero
  let max255 = SIMD8<Float>(repeating: 255.0)
  let bias = SIMD8<Float>(repeating: 0x1p23)
  let clamped =
    v
    .replacing(with: zero, where: v .< zero)
    .replacing(with: max255, where: v .> max255)
  return unsafeBitCast(clamped + bias, to: SIMD8<UInt32>.self) & SIMD8<UInt32>(repeating: 0xFF)
}

@inline(__always)
private func packPlanar8(
  r: SIMD8<Float>, g: SIMD8<Float>, b: SIMD8<Float>, a: SIMD8<Float>
) -> SIMD8<UInt32> {
  let qr = quantizeChannel8(r)
  let qg = quantizeChannel8(g) &<< 8
  let qb = quantizeChannel8(b) &<< 16
  let qa = quantizeChannel8(a) &<< 24
  return qr | qg | qb | qa
}

private func executeWideTileFTB(
  wx: Int,
  wy: Int,
  entryStart: Int,
  entryCount: Int,
  bandArena: inout BinBandArena,
  opMetas: UnsafePointer<OpMeta>,
  stage1Workers: UnsafePointer<Stage1WorkerArena>,
  scratch: inout TileWorkerScratch,
  pixels: UnsafeMutablePointer<Pixel>,
  width: Int,
  height: Int,
  stride: Int
) {
  let tileStartX = wx * SBIR_WIDE_W
  let tileStartY = wy * SBIR_TILE_H
  let tileWidth = min(SBIR_WIDE_W, width - tileStartX)
  let rowCount = min(SBIR_TILE_H, height - tileStartY)
  guard tileWidth > 0, rowCount > 0 else { return }

  let blockCount = (tileWidth + SBIR_BLOCK_W - 1) >> 3
  let validBlocksMask: UInt64 =
    blockCount >= 64 ? UInt64.max : ((UInt64(1) &<< blockCount) &- 1)

  var opaqueMask: UInt64 = ~validBlocksMask
  var touchedMask: UInt64 = 0
  var directWrittenMask: UInt64 = 0

  let entriesPtr = bandArena.entries.ptr
  let primRefsPtr = bandArena.primRefs.ptr
  let d2Vecs = scratch.delta2Vecs
  let rawD2Base = UnsafeMutableRawPointer(d2Vecs).assumingMemoryBound(to: Int32.self)
  let planarAcc = scratch.planarAcc
  let fTileStartX = Float(tileStartX)
  let fTileStartY = Float(tileStartY)
  let covEps = SIMD8<Float>(repeating: 1.0 / 4096.0)

  var idx = entryStart + entryCount - 1
  while idx >= entryStart {
    defer { idx -= 1 }

    if opaqueMask == UInt64.max { break }

    let entry = entriesPtr[idx]
    let visibleMask = ~opaqueMask
    if (entry.footprintMask & visibleMask) == 0 { continue }

    let meta = opMetas[Int(entry.opIndex)]

    if entry.primCount == 0 {
      var cRow: [4 of Float] = [0, 0, 0, 0]
      var allFull = true
      var anyNonZero = false
      for r in 0..<rowCount {
        let c = resolveScalarCoverage(entry.wLeft[r], fillRule: meta.fillRule)
        cRow[r] = c
        if c < (1.0 - 1.0 / 1024.0) { allFull = false }
        if c > 1.0 / 4096.0 { anyNonZero = true }
      }
      guard anyNonZero else { continue }

      if allFull && meta.isOpaque {
        let directBlocks = visibleMask & ~touchedMask
        if directBlocks != 0 {
          writeDirectOpaqueRuns(
            directMask: directBlocks, solidPixel: meta.packedSolid,
            tileStartX: tileStartX, tileStartY: tileStartY,
            rowCount: rowCount, width: width, stride: stride, pixels: pixels
          )
          touchedMask |= directBlocks
          directWrittenMask |= directBlocks
        }
        var blendBlocks = visibleMask & ~directBlocks
        let vOnes = SIMD8<Float>(repeating: 1.0)
        while blendBlocks != 0 {
          let b = blendBlocks.trailingZeroBitCount
          blendBlocks &= blendBlocks &- 1
          _ = blendBlockPlanarFTB(
            block: b, rowCount: rowCount,
            cov0: vOnes, cov1: vOnes, cov2: vOnes, cov3: vOnes,
            meta: meta, firstTouch: false, planarAcc: planarAcc
          )
        }
        opaqueMask = UInt64.max
        break
      }

      let v0 = SIMD8<Float>(repeating: cRow[0])
      let v1 = SIMD8<Float>(repeating: cRow[1])
      let v2 = SIMD8<Float>(repeating: cRow[2])
      let v3 = SIMD8<Float>(repeating: cRow[3])
      var m = visibleMask
      while m != 0 {
        let b = m.trailingZeroBitCount
        m &= m &- 1
        let bit = UInt64(1) &<< b
        let firstTouch = (touchedMask & bit) == 0
        touchedMask |= bit
        if blendBlockPlanarFTB(
          block: b, rowCount: rowCount,
          cov0: v0, cov1: v1, cov2: v2, cov3: v3,
          meta: meta, firstTouch: firstTouch, planarAcc: planarAcc
        ) {
          opaqueMask |= bit
        }
      }
      continue
    }

    let firstVis = visibleMask.trailingZeroBitCount
    let lastVis = 63 - visibleMask.leadingZeroBitCount
    let firstVisX = Float(firstVis &* SBIR_BLOCK_W)
    let lastVisEndX = Float((lastVis &+ 1) &* SBIR_BLOCK_W)

    var wInit = entry.wLeft
    var impulseMask: UInt64 = 0
    var guardDirty = false

    let workerPrims = stage1Workers[Int(meta.worker)].prims.ptr
    let pStart = Int(entry.primOffset)
    let pEnd = pStart + Int(entry.primCount)
    for k in pStart..<pEnd {
      rasterizeSymbolicPrim(
        workerPrims + Int(primRefsPtr[k]),
        tileStartX: fTileStartX,
        tileStartY: fTileStartY,
        rowCount: rowCount,
        firstVisX: firstVisX,
        lastVisEndX: lastVisEndX,
        rawD2Base: rawD2Base,
        wInit: &wInit,
        impulseMask: &impulseMask,
        guardDirty: &guardDirty
      )
    }

    var deltaCarry = SIMD4<Int32>.zero
    var wCarry = wInit
    var curBlock = firstVis

    while curBlock <= lastVis {
      let remImpulses = impulseMask >> curBlock
      if (remImpulses & 1) == 0 {
        let maxSpan = lastVis - curBlock + 1
        let gapBlocks =
          remImpulses == 0 ? maxSpan : min(remImpulses.trailingZeroBitCount, maxSpan)
        let gapEndBlock = curBlock + gapBlocks - 1
        let gapMask = bitRangeMask(from: curBlock, through: gapEndBlock)

        if deltaCarry == .zero {
          if wCarry == .zero {
            curBlock += gapBlocks
            continue
          }

          let visGap = gapMask & ~opaqueMask
          if visGap != 0 {
            var cRow: [4 of Float] = [0, 0, 0, 0]
            var allFull = true
            var anyNonZero = false
            for r in 0..<rowCount {
              let c = resolveScalarCoverage(wCarry[r], fillRule: meta.fillRule)
              cRow[r] = c
              if c < (1.0 - 1.0 / 1024.0) { allFull = false }
              if c > 1.0 / 4096.0 { anyNonZero = true }
            }

            if allFull && meta.isOpaque {
              let directBlocks = visGap & ~touchedMask
              if directBlocks != 0 {
                writeDirectOpaqueRuns(
                  directMask: directBlocks, solidPixel: meta.packedSolid,
                  tileStartX: tileStartX, tileStartY: tileStartY,
                  rowCount: rowCount, width: width, stride: stride, pixels: pixels
                )
                touchedMask |= directBlocks
                directWrittenMask |= directBlocks
              }
              var blendBlocks = visGap & ~directBlocks
              let vOnes = SIMD8<Float>(repeating: 1.0)
              while blendBlocks != 0 {
                let b = blendBlocks.trailingZeroBitCount
                blendBlocks &= blendBlocks &- 1
                _ = blendBlockPlanarFTB(
                  block: b, rowCount: rowCount,
                  cov0: vOnes, cov1: vOnes, cov2: vOnes, cov3: vOnes,
                  meta: meta, firstTouch: false, planarAcc: planarAcc
                )
              }
              opaqueMask |= visGap
            } else if anyNonZero {
              let v0 = SIMD8<Float>(repeating: cRow[0])
              let v1 = SIMD8<Float>(repeating: cRow[1])
              let v2 = SIMD8<Float>(repeating: cRow[2])
              let v3 = SIMD8<Float>(repeating: cRow[3])
              var m = visGap
              while m != 0 {
                let b = m.trailingZeroBitCount
                m &= m &- 1
                let bit = UInt64(1) &<< b
                let firstTouch = (touchedMask & bit) == 0
                touchedMask |= bit
                if blendBlockPlanarFTB(
                  block: b, rowCount: rowCount,
                  cov0: v0, cov1: v1, cov2: v2, cov3: v3,
                  meta: meta, firstTouch: firstTouch, planarAcc: planarAcc
                ) {
                  opaqueMask |= bit
                }
              }
            }
          }
          curBlock += gapBlocks
          continue
        }

        let iota = SIMD8<Int32>(1, 2, 3, 4, 5, 6, 7, 8)
        for b in curBlock...gapEndBlock {
          let bit = UInt64(1) &<< b
          if (opaqueMask & bit) != 0 {
            wCarry &+= SIMD4<Int32>(repeating: 8) &* deltaCarry
            continue
          }
          var covs: [4 of SIMD8<Float>] = .init(repeating: .zero)
          var covOr = SIMD8<Float>.zero
          for r in 0..<rowCount {
            let d = deltaCarry[r]
            let w0 = wCarry[r]
            let wVec = SIMD8<Int32>(repeating: w0) &+ iota &* SIMD8<Int32>(repeating: d)
            wCarry[r] = w0 &+ 8 &* d
            let c = resolveCoverage8(wVec, fillRule: meta.fillRule)
            covs[r] = c
            covOr = covOr.replacing(with: c, where: c .> covOr)
          }
          if any(covOr .> covEps) {
            let firstTouch = (touchedMask & bit) == 0
            touchedMask |= bit
            if blendBlockPlanarFTB(
              block: b, rowCount: rowCount,
              cov0: covs[0], cov1: covs[1], cov2: covs[2], cov3: covs[3],
              meta: meta, firstTouch: firstTouch, planarAcc: planarAcc
            ) {
              opaqueMask |= bit
            }
          }
        }
        curBlock += gapBlocks
        continue
      }

      let b = curBlock
      let bit = UInt64(1) &<< b
      let isOccluded = (opaqueMask & bit) != 0

      if isOccluded {
        for r in 0..<rowCount {
          let slot = r * SBIR_ROW_VEC_STRIDE + b
          let d2 = d2Vecs[slot]
          d2Vecs[slot] = .zero
          var dc = deltaCarry[r]
          let d = prefixSum8(d2, carry: &dc)
          deltaCarry[r] = dc
          var wc = wCarry[r]
          _ = prefixSum8(d, carry: &wc)
          wCarry[r] = wc
        }
      } else {
        var covs: [4 of SIMD8<Float>] = .init(repeating: .zero)
        var covOr = SIMD8<Float>.zero
        for r in 0..<rowCount {
          let slot = r * SBIR_ROW_VEC_STRIDE + b
          let d2 = d2Vecs[slot]
          d2Vecs[slot] = .zero
          var dc = deltaCarry[r]
          let d = prefixSum8(d2, carry: &dc)
          deltaCarry[r] = dc
          var wc = wCarry[r]
          let w = prefixSum8(d, carry: &wc)
          wCarry[r] = wc
          let c = resolveCoverage8(w, fillRule: meta.fillRule)
          covs[r] = c
          covOr = covOr.replacing(with: c, where: c .> covOr)
        }
        if any(covOr .> covEps) {
          let firstTouch = (touchedMask & bit) == 0
          touchedMask |= bit
          if blendBlockPlanarFTB(
            block: b, rowCount: rowCount,
            cov0: covs[0], cov1: covs[1], cov2: covs[2], cov3: covs[3],
            meta: meta, firstTouch: firstTouch, planarAcc: planarAcc
          ) {
            opaqueMask |= bit
          }
        }
      }
      curBlock += 1
    }

    if lastVis < 63 {
      var spill = impulseMask & ~bitRangeMask(from: 0, through: lastVis)
      while spill != 0 {
        let sb = spill.trailingZeroBitCount
        spill &= spill &- 1
        for r in 0..<rowCount {
          d2Vecs[r * SBIR_ROW_VEC_STRIDE + sb] = .zero
        }
      }
    }
    if guardDirty {
      for r in 0..<rowCount {
        d2Vecs[r * SBIR_ROW_VEC_STRIDE + 64] = .zero
        d2Vecs[r * SBIR_ROW_VEC_STRIDE + 65] = .zero
      }
    }
  }

  // 5. Epilogue Flush
  var flushMask = touchedMask & ~directWrittenMask
  let v255 = SIMD8<Float>(repeating: 255.0)
  let vOnes = SIMD8<Float>(repeating: 1.0)

  while flushMask != 0 {
    let b = flushMask.trailingZeroBitCount
    flushMask &= flushMask &- 1
    let bit = UInt64(1) &<< b
    let isSealed = (opaqueMask & bit) != 0
    let startX = tileStartX + b * SBIR_BLOCK_W
    let validCols = min(SBIR_BLOCK_W, width - startX)
    guard validCols > 0 else { continue }

    let base = planarAcc + b * 16

    #if PixelF32
      for r in 0..<rowCount {
        let rp = base + r * 4
        let accR = rp[0]
        let accG = rp[1]
        let accB = rp[2]
        let accT = rp[3]
        let accA = (vOnes - accT) * v255
        let dstRow = pixels + (tileStartY + r) * stride + startX
        if isSealed {
          for k in 0..<validCols {
            dstRow[k] = PixelF(accR[k], accG[k], accB[k], accA[k])
          }
        } else {
          for k in 0..<validCols {
            let d = dstRow[k]
            let t = accT[k]
            dstRow[k] = PixelF(
              accR[k] + t * d.x,
              accG[k] + t * d.y,
              accB[k] + t * d.z,
              accA[k] + t * d.w
            )
          }
        }
      }
    #else
      if validCols == 8 {
        for r in 0..<rowCount {
          let rp = base + r * 4
          var outR = rp[0]
          var outG = rp[1]
          var outB = rp[2]
          let accT = rp[3]
          var outA = (vOnes - accT) * v255
          let dstRaw = UnsafeMutableRawPointer(pixels + (tileStartY + r) * stride + startX)

          if !isSealed {
            let dstPacked = dstRaw.loadUnaligned(as: SIMD8<UInt32>.self)
            if dstPacked != .zero {
              let maskFF = SIMD8<UInt32>(repeating: 0xFF)
              let dR = SIMD8<Float>(dstPacked & maskFF)
              let dG = SIMD8<Float>((dstPacked &>> 8) & maskFF)
              let dB = SIMD8<Float>((dstPacked &>> 16) & maskFF)
              let dA = SIMD8<Float>((dstPacked &>> 24) & maskFF)
              outR += accT * dR
              outG += accT * dG
              outB += accT * dB
              outA += accT * dA
            }
          }

          let packed8 = packPlanar8(r: outR, g: outG, b: outB, a: outA)
          withUnsafeBytes(of: packed8) { src in
            dstRaw.copyMemory(from: src.baseAddress!, byteCount: 32)
          }
        }
      } else {
        for r in 0..<rowCount {
          let rp = base + r * 4
          var outR = rp[0]
          var outG = rp[1]
          var outB = rp[2]
          let accT = rp[3]
          var outA = (vOnes - accT) * v255
          let dstRow = pixels + (tileStartY + r) * stride + startX

          if !isSealed {
            for k in 0..<validCols {
              let d = dstRow[k]
              if d != .zero {
                let t = accT[k]
                outR[k] += t * Float(d.x)
                outG[k] += t * Float(d.y)
                outB[k] += t * Float(d.z)
                outA[k] += t * Float(d.w)
              }
            }
          }
          let packed8 = packPlanar8(r: outR, g: outG, b: outB, a: outA)
          for k in 0..<validCols {
            dstRow[k] = unsafeBitCast(packed8[k], to: SIMD4<UInt8>.self)
          }
        }
      }
    #endif
  }
}
