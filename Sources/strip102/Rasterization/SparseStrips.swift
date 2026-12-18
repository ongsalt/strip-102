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
  // per-op scratch (cleared at the start of each op, keeping capacity)
  var tiles: [Tile] = []
  var rowBackgrounds: UniqueArray<Int>

  // per-frame storage (cleared at the end of `rasterize`, keeping capacity)
  var strips: UniqueArray<Strip>
  var coverage: UniqueArray<Float>
  /// active float count in `coverage`; reset to 0 each frame so we never re-zero on reuse
  var coverageCount: Int = 0

  init(tileCapacity: Int = 1024 * 128) {
    self.rowBackgrounds = UniqueArray(capacity: 256)
    self.strips = UniqueArray(capacity: 1024)
    self.coverage = UniqueArray(repeating: 0, count: tileCapacity * TILE_SIZE * TILE_SIZE)
    self.tiles.reserveCapacity(1024)
  }

  mutating func resetOp(yTileCount: Int) {
    tiles.removeAll(keepingCapacity: true)
    guard yTileCount > 0 else { return }
    if rowBackgrounds.count < yTileCount {
      rowBackgrounds.append(copying: repeatElement(0, count: yTileCount - rowBackgrounds.count))
    }
    var full = rowBackgrounds.mutableSpan
    var span = full._mutatingExtracting(0..<yTileCount)
    span.update(repeating: 0)
  }

  mutating func resetFrame() {
    strips.removeAll()
    coverageCount = 0
  }

  /// Rasterizes a single draw op into this worker's strip list and returns its slice.
  mutating func rasterize(
    _ op: borrowing DrawOp, workerIndex: Int, width: Int, height: Int, yTileCount: Int
  ) -> StripSlice {
    resetOp(yTileCount: yTileCount)

    let lines = op.path.breakIntoLines(transform: op.transform, tolerance: 0.1)
    generateTiles(
      lines: lines, width: width, height: height, tiles: &tiles, rowBackgrounds: &rowBackgrounds)

    let start = strips.count
    generateStrips(
      tiles: tiles, rowBackgrounds: rowBackgrounds.span,
      coverage: &coverage, coverageCount: &coverageCount, into: &strips)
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
  }
}

func fillSparseStrips(
  ops: Span<DrawOp>,
  into pixels: inout MutableSpan<Pixel>,
  width: Int,
  height: Int,
  stride: Int,
  cache: inout SparseStripCache
) {
  guard width > 0, height > 0, ops.count > 0 else { return }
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
    into: &pixels,
    width: width,
    height: height,
    stride: stride,
    threads: threads
  )
}

private func compositeWideTiles(
  ops: Span<DrawOp>,
  stripSlices: Span<StripSlice>,
  workers: Span<WorkerContext>,
  into pixels: inout MutableSpan<Pixel>,
  width: Int,
  height: Int,
  stride: Int,
  threads: Int
) {
  let wideTileXCount = (width + WIDE_TILE_WIDTH - 1) / WIDE_TILE_WIDTH
  let wideTileCommands = generateWideTileCommands(
    width: width,
    height: height,
    stripSlices: stripSlices,
    workers: workers,
    ops: ops,
    tileSize: TILE_SIZE,
    threads: threads
  )

  let tileCount = wideTileCommands.tileCount
  let allCommands = wideTileCommands.commands.span
  let offsets = wideTileCommands.offsets
  pixels.withUnsafeMutableBufferPointer { buffer in
    nonisolated(unsafe) let buffer = buffer
    parallelFor(count: tileCount, threads: threads) { i, _ in
      let x = i % wideTileXCount
      let y = i / wideTileXCount
      drawWideTile(
        x: x, y: y, ops: allCommands.extracting(offsets[i]..<offsets[i + 1]),
        workers: workers, pixels: buffer.baseAddress!, width: width, height: height,
        stride: stride)
    }
  }
}

struct Tile {
  let x: UInt16
  let y: UInt16
  let line: Line
  let hasWinding: Bool
}

struct Strip: Sendable {
  var x: UInt16
  var y: UInt16
  /// strip width in tiles (`width * TILE_SIZE * TILE_SIZE` floats)
  var width: UInt16
  /// start index in the owning worker's `coverage` array (in floats)
  var coverageOffset: Int32
  var shouldFillLeft: Bool
}

/// floor division, so negative coordinates bin into negative tiles instead of
/// truncating into tile 0
@inline(__always)
private func tileIndex(_ v: Float) -> Int {
  Int((v / Float(TILE_SIZE)).rounded(.down))
}

private func generateTiles(
  lines: borrowing [Line],
  width: Int,
  height: Int,
  tiles: inout [Tile],
  rowBackgrounds: inout UniqueArray<Int>
) {
  let xTileCount = (width + TILE_SIZE - 1) / TILE_SIZE
  let yTileCount = (height + TILE_SIZE - 1) / TILE_SIZE

  let l = lines.span
  for line in l {
    // print(line)
    let yStart = tileIndex(line.start.y)
    let yEnd = tileIndex(line.end.y)

    // first bin line by y
    // for each segment: bin by x
    let dy = line.end.y - line.start.y
    let dir = if dy > 0 { 1 } else { -1 }
    // print("new dy=\(dy) yStart=\(yStart) yEnd=\(yEnd)")
    for y in stride(from: yStart, through: yEnd, by: dir) {
      // row outside of viewport: skip
      guard y >= 0 && y < yTileCount else { continue }

      let yBinnedLine = line.crop(y: Float(TILE_SIZE * y)...(Float(TILE_SIZE * (y + 1))))

      let xStart = tileIndex(yBinnedLine.start.x)
      let xEnd = tileIndex(yBinnedLine.end.x)
      let dx = yBinnedLine.end.x - yBinnedLine.start.x

      let dir = if dx > 0 { 1 } else { -1 }
      for x in stride(from: xStart, through: xEnd, by: dir) {
        let xBinnedLine = yBinnedLine.crop(x: Float(TILE_SIZE * x)...(Float(TILE_SIZE * (x + 1))))
        if xBinnedLine.isPoint { continue }

        let hasWinding =
          abs(min(xBinnedLine.start.y, xBinnedLine.end.y) - Float(y * TILE_SIZE)) < 0.00001

        if x < 0 {
          // offscreen left still decides the winding the visible part of the row starts with
          if hasWinding {
            rowBackgrounds[y] += xBinnedLine.direction > 0 ? 1 : -1
          }
          continue
        }
        // offscreen right: skip
        if x >= xTileCount { continue }

        let tile = Tile(
          x: UInt16(x),
          y: UInt16(y),
          line: xBinnedLine,
          hasWinding: hasWinding
        )
        tiles.append(tile)
        // print(" > \(tile)")
      }
    }
  }

  tiles.sort { a, b in
    if a.y == b.y {
      return a.x < b.x
    }
    return a.y < b.y
  }
}

/// Bumps `cursor` by `tileCount` tiles (growing `coverage` geometrically on demand) and returns
/// the reserved float range. Newly allocated floats are zeroed once; reused slots are overwritten.
@inline(__always)
private func allocateCoverage(
  tiles tileCount: Int,
  in coverage: inout UniqueArray<Float>,
  cursor: inout Int
) -> Range<Int> {
  let start = cursor
  let end = start + tileCount * TILE_SIZE * TILE_SIZE
  if end > coverage.count {
    var newCount = max(coverage.count, TILE_SIZE * TILE_SIZE * 1024)
    while newCount < end { newCount *= 2 }
    coverage.append(copying: repeatElement(0, count: newCount - coverage.count))
  }
  cursor = end
  return start..<end
}

private func generateStrips(
  tiles: borrowing [Tile],
  rowBackgrounds: Span<Int>,
  coverage: inout UniqueArray<Float>,
  coverageCount: inout Int,
  into strips: inout UniqueArray<Strip>
) {
  let tiles = tiles.span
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
        winding += tiles[unchecked: i].line.direction > 0 ? 1 : -1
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
    let coverageRange = allocateCoverage(tiles: stripWidth, in: &coverage, cursor: &coverageCount)

    var fullSpan = coverage.mutableSpan
    var coverageSpan = fullSpan._mutatingExtracting(coverageRange)
    computeCoverage4(
      ofContinousTiles: range,
      into: &coverageSpan,
      background: w
    )

    // TODO: fill rule
    strips.append(
      Strip(
        x: x, y: y, width: UInt16(stripWidth), coverageOffset: Int32(coverageRange.lowerBound),
        shouldFillLeft: w != 0))
    i += 1
  }
}

// NON simd, work for any tile size
// of continous tiles
private func computeCoverage(
  tiles: borrowing Span<Tile>,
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
    let line = tile.line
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

      let line = tile.line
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
        let localX = relSx + dx * 0.5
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

