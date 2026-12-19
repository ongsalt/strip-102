import Foundation

let TILE_SIZE: Int = 4
let WIDE_TILE_WIDTH: Int = 256

struct StripSlice: Sendable {
  static let empty = StripSlice(worker: 0, start: 0, count: 0)

  var worker: UInt16
  var start: Int32
  var count: Int32
}

/// Per-worker reusable scratch and per-frame strip storage (avoids per-op malloc/free and ARC).
/// Each thread exclusively mutates its own instance during the parallel rasterize pass;
/// the render thread resets all of them once `rasterize` completes.
struct WorkerContext: ~Copyable, Sendable {
  // per-op scratch (rewound in O(1) at the start of each op, chunks stay warm in L1/L2)
  var scratchArena: BumpAllocator
  var rowBackgrounds: UniqueArray<Int>
  /// Per-row tile counts for bucket-by-y sorting (kept zeroed outside `generateTiles`).
  var rowCounts: UniqueArray<UInt32>

  // per-frame storage (cleared at the end of `rasterize`, keeping capacity)
  var strips: UniqueArray<Strip>
  var coverageArena: BumpAllocator

  init(coverageChunkBytes: Int = 256 * 1024, scratchChunkBytes: Int = 64 * 1024) {
    self.scratchArena = BumpAllocator(initialChunkBytes: scratchChunkBytes)
    self.rowBackgrounds = UniqueArray(capacity: 256)
    self.rowCounts = UniqueArray(capacity: 256)
    self.strips = UniqueArray(capacity: 1024)
    self.coverageArena = BumpAllocator(initialChunkBytes: coverageChunkBytes)
  }

  mutating func resetOp(yTileCount: Int) {
    scratchArena.reset()
    guard yTileCount > 0 else { return }
    if rowBackgrounds.count < yTileCount {
      rowBackgrounds.append(copying: repeatElement(0, count: yTileCount - rowBackgrounds.count))
    }
    if rowCounts.count < yTileCount {
      rowCounts.append(copying: repeatElement(0, count: yTileCount - rowCounts.count))
    }
    var full = rowBackgrounds.mutableSpan
    var span = full._mutatingExtracting(0..<yTileCount)
    span.update(repeating: 0)
  }

  mutating func resetFrame() {
    strips.removeAll()
    coverageArena.reset()
  }

  /// Rasterizes a single draw op into this worker's strip list and returns its slice.
  mutating func rasterize(
    _ op: borrowing DrawOp, workerIndex: Int, width: Int, height: Int, yTileCount: Int
  ) -> StripSlice {
    resetOp(yTileCount: yTileCount)

    let lines = scratchArena.buildArray(Line.self, capacity: 256) { writer in
      op.shape.writeLines(style: op.style, transform: op.transform, tolerance: 0.1, into: &writer)
    }
    var tiles = BumpArray<Tile>(capacity: 512, in: &scratchArena)
    let sortedTiles = generateTiles(
      lines: lines.span, width: width, height: height,
      tiles: &tiles, arena: &scratchArena,
      rowBackgrounds: &rowBackgrounds, rowCounts: &rowCounts)

    let start = strips.count
    generateStrips(
      tiles: sortedTiles.span, lines: lines.span, rowBackgrounds: rowBackgrounds.span,
      coverageArena: &coverageArena, into: &strips)
    return StripSlice(
      worker: UInt16(workerIndex),
      start: Int32(start),
      count: Int32(strips.count - start)
    )
  }
}

/// Reused per-frame scratch buffers for sparse-strip rasterization.
struct SparseStripCache: ~Copyable {
  var workers: UniqueArray<WorkerContext>
  /// Reused per-frame index mapping each op `i` to its slice in `workers[slice.worker].strips`.
  var opStrips: [StripSlice] = []
  /// Reused per-frame arena for wide-tile command binning (`counts`, `offsets`, `writeCursor`, `commands`).
  var wideTileArena = BumpAllocator(initialChunkBytes: 256 * 1024)

  init(threads: Int) {
    var workers = UniqueArray<WorkerContext>(capacity: threads)
    for _ in 0..<threads {
      workers.append(WorkerContext())
    }
    self.workers = workers
  }

  mutating func resetFrame() {
    for t in 0..<workers.count {
      workers[t].resetFrame()
    }
    wideTileArena.reset()
  }
}

func fillSparseStrips(
  ops: Span<DrawOp>,
  into target: inout SurfaceView,
  cache: inout SparseStripCache,
  background: Color? = nil
) {
  let width = target.width
  let height = target.height
  guard width > 0, height > 0, ops.count > 0 else { return }
  // TODO: load background into 256x8 per worker scratch in target colorspace
  let clearPixel: Pixel? = background?.storage(in: target.colorSpace)
  defer { cache.resetFrame() }

  let threads = cache.workers.count

  // 1. path -> lines -> tiles -> strips (parallel, per-worker storage)
  let yTileCount = (height + TILE_SIZE - 1) / TILE_SIZE
  if cache.opStrips.count < ops.count {
    cache.opStrips = [StripSlice](repeating: .empty, count: ops.count)
  }

  do {
    var workersSpan = cache.workers.mutableSpan
    workersSpan.withUnsafeMutableBufferPointer { workersBuf in
      nonisolated(unsafe) let workersBuf = workersBuf
      cache.opStrips.parallelFill(count: ops.count, threads: threads) { i, thread in
        workersBuf[thread].rasterize(
          ops[unchecked: i], workerIndex: thread, width: width, height: height,
          yTileCount: yTileCount)
      }
    }
  }

  // 2 & 3. bin strips into wide tiles and composite
  compositeWideTiles(
    ops: ops,
    stripSlices: cache.opStrips.span.extracting(0..<ops.count),
    workers: cache.workers.span,
    wideTileArena: &cache.wideTileArena,
    into: &target,
    threads: threads,
    clearPixel: clearPixel
  )
}

private func compositeWideTiles(
  ops: Span<DrawOp>,
  stripSlices: Span<StripSlice>,
  workers: Span<WorkerContext>,
  wideTileArena: inout BumpAllocator,
  into target: inout SurfaceView,
  threads: Int,
  clearPixel: Pixel?
) {
  let width = target.width
  let height = target.height
  let stride = target.stride
  let colorSpace = target.colorSpace
  let wideTileXCount = (width + WIDE_TILE_WIDTH - 1) / WIDE_TILE_WIDTH
  let wideTileCommands = generateWideTileCommands(
    width: width,
    height: height,
    stripSlices: stripSlices,
    workers: workers,
    ops: ops,
    tileSize: TILE_SIZE,
    colorSpace: colorSpace,
    threads: threads,
    arena: &wideTileArena
  )

  let tileCount = wideTileCommands.tileCount
  let allCommands = wideTileCommands.commands.span
  let offsets = wideTileCommands.offsets.span
  target.pixels.withUnsafeMutableBufferPointer { buffer in
    nonisolated(unsafe) let buffer = buffer
    parallelFor(count: tileCount, threads: threads) { i, _ in
      let x = i % wideTileXCount
      let y = i / wideTileXCount
      drawWideTile(
        x: x, y: y,
        ops: allCommands.extracting(offsets[unchecked: i]..<offsets[unchecked: i + 1]),
        pixels: buffer.baseAddress!, width: width, height: height, stride: stride,
        clearPixel: clearPixel)
    }
  }
}

struct Tile: BitwiseCopyable {
  /// `(UInt32(y) << 16) | UInt32(x)` so a single `<` orders by `(y, x)`.
  let key: UInt32
  /// Bit 31: `hasWinding`; bits 0..<31: index into `lines`.
  private let lineAndWinding: UInt32

  init(x: UInt16, y: UInt16, lineIndex: Int, hasWinding: Bool) {
    self.key = (UInt32(y) &<< 16) | UInt32(x)
    self.lineAndWinding = UInt32(truncatingIfNeeded: lineIndex) | (hasWinding ? 0x8000_0000 : 0)
  }

  var x: UInt16 { UInt16(truncatingIfNeeded: key) }
  var y: UInt16 { UInt16(truncatingIfNeeded: key &>> 16) }
  var lineIndex: Int { Int(lineAndWinding & 0x7FFF_FFFF) }
  var hasWinding: Bool { (lineAndWinding & 0x8000_0000) != 0 }
}

struct Strip: @unchecked Sendable, BitwiseCopyable {
  var x: UInt16
  var y: UInt16
  /// strip width in tiles (`width * TILE_SIZE * TILE_SIZE` floats)
  var width: UInt16
  var shouldFillLeft: Bool
  /// pointer into the owning worker's `coverageArena` (`width * TILE_SIZE * TILE_SIZE` floats)
  var coverage: UnsafePointer<Float>
}

/// Branchless floor division by `TILE_SIZE`, so negative coordinates bin into negative tiles
/// instead of truncating into tile 0 (and avoids `libm`'s `floorf@plt` on portable x86-64).
@inline(__always)
private func tileIndex(_ v: Float) -> Int {
  let s = v * (1.0 / Float(TILE_SIZE))
  let i = Int(s)
  return Float(i) > s ? i &- 1 : i
}

@inline(__always)
private func insertionSortTiles(_ ptr: UnsafeMutablePointer<Tile>, count: Int) {
  for i in 1..<count {
    let val = ptr[i]
    let key = val.key
    var j = i
    while j > 0 && ptr[j - 1].key > key {
      ptr[j] = ptr[j - 1]
      j -= 1
    }
    ptr[j] = val
  }
}

private func generateTiles(
  lines: Span<Line>,
  width: Int,
  height: Int,
  tiles: inout BumpArray<Tile>,
  arena: inout BumpAllocator,
  rowBackgrounds: inout UniqueArray<Int>,
  rowCounts: inout UniqueArray<UInt32>
) -> UnsafeBufferPointer<Tile> {
  let xTileCount = (width + TILE_SIZE - 1) / TILE_SIZE
  let yTileCount = (height + TILE_SIZE - 1) / TILE_SIZE

  var minY = Int.max
  var maxY = -1

  for i in lines.indices {
    let line = lines[unchecked: i]
    if line.isPoint { continue }

    let yStart = tileIndex(line.start.y)
    let yEnd = tileIndex(line.end.y)
    let yLo = max(0, min(yStart, yEnd))
    let yHi = min(yTileCount - 1, max(yStart, yEnd))

    // skip offscreen line
    guard yLo <= yHi else { continue }

    for y in yLo...yHi {
      let yTop = Float(TILE_SIZE * y)
      let yBinnedLine = yStart == yEnd ? line : line.crop(y: yTop...(yTop + Float(TILE_SIZE)))
      if yBinnedLine.isPoint { continue }

      let xStart = yBinnedLine.start.x
      let xEnd = yBinnedLine.end.x
      let minX = min(xStart, xEnd)
      let maxX = max(xStart, xEnd)

      var xLo = tileIndex(minX)
      var xHi = tileIndex(maxX)
      // Exclude a right-boundary tile that a non-vertical segment only touches at a single corner.
      if xStart != xEnd && maxX == Float(TILE_SIZE * xHi) {
        xHi -= 1
      }

      let startsAtTop = yBinnedLine.start.y <= yBinnedLine.end.y
      let lineMinY = min(line.start.y, line.end.y)
      let lineMaxY = max(line.start.y, line.end.y)
      let rowTouchesTop = lineMinY <= yTop && lineMaxY > yTop
      var topTileX = Int.min
      if rowTouchesTop {
        let topX = startsAtTop ? xStart : xEnd
        let otherX = startsAtTop ? xEnd : xStart
        topTileX = tileIndex(topX)
        if topX == Float(TILE_SIZE * topTileX) && otherX < topX {
          topTileX -= 1
        }
        if topTileX < 0 {
          // offscreen left still decides the winding the visible part of the row starts with
          rowBackgrounds[y] += line.direction > 0 ? 1 : -1
        }
      }

      xLo = max(0, xLo)
      xHi = min(xTileCount - 1, xHi)
      guard xLo <= xHi else { continue }

      if y < minY { minY = y }
      if y > maxY { maxY = y }
      rowCounts[y] &+= UInt32(xHi - xLo + 1)

      let uy = UInt16(y)
      for x in xLo...xHi {
        tiles.append(
          Tile(x: UInt16(x), y: uy, lineIndex: i, hasWinding: x == topTileX),
          in: &arena
        )
      }
    }
  }

  let n = tiles.count
  guard n > 1 else {
    if minY <= maxY {
      for y in minY...maxY { rowCounts[y] = 0 }
    }
    return UnsafeBufferPointer(tiles.buffer)
  }

  if n <= 64 {
    for y in minY...maxY { rowCounts[y] = 0 }
    insertionSortTiles(tiles.buffer.baseAddress!, count: n)
    return UnsafeBufferPointer(tiles.buffer)
  }

  let rowSpan = maxY - minY + 1
  if rowSpan > n * 4 {
    for y in minY...maxY { rowCounts[y] = 0 }
    tiles.sort { $0.key < $1.key }
    return UnsafeBufferPointer(tiles.buffer)
  }

  // 2-pass counting bucket-by-y into an exact-sized flat buffer, then L1-local per-row x sort.
  let rowOffsets = arena.allocate(Int.self, count: rowSpan + 1)
  let dst = arena.allocate(Tile.self, count: n)
  let srcBase = tiles.buffer.baseAddress!
  let dstBase = dst.baseAddress!

  var sum = 0
  for r in 0..<rowSpan {
    let y = minY + r
    let c = Int(rowCounts[y])
    rowOffsets[r] = sum
    rowCounts[y] = UInt32(sum)
    sum += c
  }
  rowOffsets[rowSpan] = sum

  for i in 0..<n {
    let t = srcBase[i]
    let y = Int(t.y)
    let pos = Int(rowCounts[y])
    rowCounts[y] = UInt32(pos + 1)
    dstBase[pos] = t
  }

  for r in 0..<rowSpan {
    rowCounts[minY + r] = 0
    let start = rowOffsets[r]
    let count = rowOffsets[r + 1] - start
    if count <= 1 { continue }
    if count == 2 {
      if dstBase[start].key > dstBase[start + 1].key {
        let tmp = dstBase[start]
        dstBase[start] = dstBase[start + 1]
        dstBase[start + 1] = tmp
      }
    } else if count <= 32 {
      insertionSortTiles(dstBase + start, count: count)
    } else {
      var slice = UnsafeMutableBufferPointer(start: dstBase + start, count: count)
      slice.sort { $0.key < $1.key }
    }
  }

  return UnsafeBufferPointer(dst)
}

private func generateStrips(
  tiles: Span<Tile>,
  lines: Span<Line>,
  rowBackgrounds: Span<Int>,
  coverageArena: inout BumpAllocator,
  into strips: inout UniqueArray<Strip>
) {
  var winding = 0
  // sentinel, so the first tile's row picks up its background even when it is row 0
  var lastY = -1

  var i = 0
  while i < tiles.count {
    if lastY != tiles[unchecked: i].y {
      winding = rowBackgrounds[Int(tiles[unchecked: i].y)]
    }
    lastY = Int(tiles[unchecked: i].y)

    let start = i
    let w = winding
    let x = tiles[unchecked: i].x
    let y = tiles[unchecked: i].y

    // print("Start tile at \(start) \(tiles[start])")
    while i < tiles.count - 1 {
      if tiles[unchecked: i].hasWinding {
        winding += lines[unchecked: tiles[unchecked: i].lineIndex].direction > 0 ? 1 : -1
        // print("winding=\(winding)")
      }

      // TODO: bounds check here
      let next = tiles[unchecked: i + 1]
      if next.y == tiles[unchecked: i].y && next.x - tiles[unchecked: i].x <= 1 {
        i += 1
      } else {
        break
      }
    }

    let range = tiles.extracting(start...i)
    let stripWidth = Int(tiles[unchecked: i].x - tiles[unchecked: start].x + 1)
    let coverageBuf = coverageArena.allocate(
      Float.self, count: stripWidth * TILE_SIZE * TILE_SIZE)
    var coverageSpan = coverageBuf.mutableSpan
    computeCoverage4(
      ofContinousTiles: range,
      lines: lines,
      into: &coverageSpan,
      background: w
    )

    // TODO: fill rule
    strips.append(
      Strip(
        x: x, y: y, width: UInt16(stripWidth),
        shouldFillLeft: w != 0,
        coverage: UnsafePointer(coverageBuf.baseAddress!)))
    i += 1
  }
}

// NON simd, work for any tile size
// of continous tiles
private func computeCoverage(
  tiles: borrowing Span<Tile>,
  lines: Span<Line>,
  // inclusive
  tileSize: Int,
  buffer: inout MutableSpan<Float>,  // fill
  scratchBuffer: inout MutableSpan<Float>,  // coverage
  background: Int,
  stripWidth: Int
) {
  // in pixel
  let stripStartY = Float(tiles[unchecked: 0].y) * Float(TILE_SIZE)

  for tile in tiles {
    let line = lines[unchecked: tile.lineIndex]
    // hoisted
    let invDy = 1 / (line.end.y - line.start.y)
    guard invDy.isFinite else { continue }

    let tileStartX = Float(tile.x) * Float(TILE_SIZE)

    // literally just binning the line into 16 (TILE_SIZE^2) pixel
    for ly in 0..<TILE_SIZE {
      let y0 = stripStartY + Float(ly)
      guard let yBinnedLine = line.clipY(from: y0, to: y0 + 1, invDy: invDy) else { continue }
      let invDx = 1 / (yBinnedLine.end.x - yBinnedLine.start.x)
      // print(yBinnedLine, ly + Int(stripStartY) * TILE_SIZE)

      for lx in 0..<TILE_SIZE {
        let x0 = tileStartX + Float(lx)
        guard let line = yBinnedLine.clipX(from: x0, to: x0 + 1, invDx: invDx) else { continue }
        // exclude the right boundary so vertical lines on a pixel edge aren't counted twice
        if min(line.start.x, line.end.x) >= x0 + 1 { continue }
        if line.isPoint { continue }
        // print("> [\(Int(tileStartX) + lx), \(Int(stripStartY) + ly)] \(line)")

        // actual coverage computation
        // crop line into; math in f32, f16 only at the store
        let dy = line.end.y - line.start.y
        let xMid = (line.start.x + line.end.x) / 2 - (tileStartX + Float(lx))

        let offset =
          Int(tile.x - tiles[unchecked: 0].x) * tileSize * tileSize + lx * tileSize
          + ly
        // coverage
        // print(" - \(offset), \(buffer.count)")
        scratchBuffer[offset] += dy
        // trapezoid, see https://www.youtube.com/watch?v=B9bztU1sTFA
        // fill
        buffer[offset] += dy * (1 - xMid)
      }
    }
  }

  var acc: SIMD4<Float> = SIMD4(repeating: Float(background))

  for x in 0..<stripWidth * TILE_SIZE {
    let base = x * 4
    let fillCol = SIMD4(
      buffer[unchecked: base + 0], buffer[unchecked: base + 1],
      buffer[unchecked: base + 2], buffer[unchecked: base + 3])
    let covCol = SIMD4(
      scratchBuffer[unchecked: base + 0], scratchBuffer[unchecked: base + 1],
      scratchBuffer[unchecked: base + 2], scratchBuffer[unchecked: base + 3])
    let f = fillCol + acc
    buffer[unchecked: base + 0] = f[0]
    buffer[unchecked: base + 1] = f[1]
    buffer[unchecked: base + 2] = f[2]
    buffer[unchecked: base + 3] = f[3]
    acc += covCol
  }
}

@inline(__always)
private func clamp(_ v: SIMD4<Float>, _ lo: SIMD4<Float>, _ hi: SIMD4<Float>) -> SIMD4<Float> {
  v.replacing(with: lo, where: v .< lo).replacing(with: hi, where: v .> hi)
}

// simd, work only for tile size 4x4
private func computeCoverage4(
  ofContinousTiles tiles: borrowing Span<Tile>,
  lines: Span<Line>,
  into output: inout MutableSpan<Float>,
  background: Int,
) {
  guard !tiles.isEmpty else { return }

  // in pixel
  let stripStartX = tiles[unchecked: 0].x
  let stripStartY = Float(tiles[unchecked: 0].y) * Float(TILE_SIZE)

  // tile-local row bounds (0...4) to avoid float cancellation at large canvas coordinates
  let eachRows = SIMD4<Float>(0, 1, 2, 3)
  let eachRowEnds = eachRows + .one
  var acc = SIMD4<Float>(repeating: Float(background))

  var i = 0
  while i < tiles.count {
    let tileX = tiles[unchecked: i].x
    let tileStartX = Float(tileX) * Float(TILE_SIZE)
    var tileFill: [4 of SIMD4<Float>] = .init(repeating: .zero)
    var tileCov: [4 of SIMD4<Float>] = .init(repeating: .zero)

    // while on the same tile
    while i < tiles.count && tiles[unchecked: i].x == tileX {
      let tile = tiles[unchecked: i]
      i += 1

      let line = lines[unchecked: tile.lineIndex]
      let dy = line.end.y - line.start.y
      let invDy = 1 / dy
      // skip horizontal (dy around 0)
      guard invDy.isFinite else { continue }

      let dx = line.end.x - line.start.x
      let slope = dy / dx
      let isVertical = !slope.isFinite || abs(slope) > 1024
      let invSlope = dx * invDy

      // to tile-local coordinates (0...4) to reduce loss
      let relSx = line.start.x - tileStartX
      let relSy = line.start.y - stripStartY
      let relEy = line.end.y - stripStartY

      // bin line horizontally, but 4 time
      let eachSy = SIMD4(repeating: relSy)
      let eachEy = SIMD4(repeating: relEy)
      let eachY0 = clamp(eachSy, eachRows, eachRowEnds)
      let eachY1 = clamp(eachEy, eachRows, eachRowEnds)
      // will be 0 if the row dont contain the line
      let eachDy = eachY1 - eachY0

      // the loop below cant handle this cuz slope will be infinity (or huge)
      // and we dont need to actually loop becuase the line is at most 1 pixel wide
      if isVertical {
        // Evaluate x at the tile-clipped vertical midpoint since `line` is uncropped.
        let yLo = max(min(relSy, relEy), 0)
        let yHi = min(max(relSy, relEy), Float(TILE_SIZE))
        let localX = relSx + (0.5 * (yLo + yHi) - relSy) * invSlope
        if localX >= 0 && localX < 4 {
          let lx = Int(localX)
          let xMid = localX - Float(lx)
          tileCov[lx] += eachDy
          tileFill[lx] += eachDy * (1 - xMid)
        }
        continue
      }

      // still bin horizontally
      let eachX0 = relSx + (eachY0 - eachSy) * invSlope
      let eachX1 = relSx + (eachY1 - eachSy) * invSlope

      for lx in 0..<4 {
        let x = SIMD4<Float>(repeating: Float(lx))
        // to pixel-local coordinate + clamp in 0...1
        let eachLocalX0 = clamp(eachX0 - x, .zero, .one)
        let eachLocalX1 = clamp(eachX1 - x, .zero, .one)

        // dy/dx = slope -> dx*slope = dy
        let dy = (eachLocalX1 - eachLocalX0) * slope
        let xMid = (eachLocalX0 + eachLocalX1) * 0.5
        tileCov[lx] += dy
        tileFill[lx] += dy * (1 - xMid)
      }
    }

    // resolve after done with current tile
    let baseOffset = Int(tileX - stripStartX) * 16
    for lx in 0..<4 {
      let col = tileFill[lx] + acc
      let colOffset = baseOffset + lx * 4
      output[unchecked: colOffset + 0] = col[0]
      output[unchecked: colOffset + 1] = col[1]
      output[unchecked: colOffset + 2] = col[2]
      output[unchecked: colOffset + 3] = col[3]
      acc += tileCov[lx]
    }
  }
}
