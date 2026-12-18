import Foundation

let TILE_SIZE: Int = 4
let WIDE_TILE_WIDTH: Int = 256

struct StripSlice: Sendable {
  static let empty = StripSlice(worker: 0, start: 0, count: 0)

  var worker: UInt16
  var start: Int32
  var count: Int32
}

/// Per-worker reusable scratch and per-frame strip storage (avoids per-op malloc/free).
/// Each thread exclusively accesses its own instance during the parallel rasterize pass;
/// the render thread resets all of them in `defer` once `push` completes.
final class WorkerContext: @unchecked Sendable {
  // per-op scratch (cleared at the start of each op, keeping capacity)
  var tiles: [Tile] = []
  var rowBackgrounds: [Int] = []

  // per-frame storage (cleared at the end of `push`, keeping capacity)
  var strips: [Strip] = []
  let coverageArena: CoverageArena

  init(tileCapacity: Int = 1024 * 128) {
    self.coverageArena = CoverageArena(tileCount: tileCapacity)
    self.tiles.reserveCapacity(1024)
    self.strips.reserveCapacity(1024)
  }

  func resetOp(yTileCount: Int) {
    tiles.removeAll(keepingCapacity: true)
    guard yTileCount > 0 else { return }
    if rowBackgrounds.count < yTileCount {
      rowBackgrounds = [Int](repeating: 0, count: yTileCount)
    } else {
      rowBackgrounds.withUnsafeMutableBufferPointer { buf in
        buf.extracting(0..<yTileCount).update(repeating: 0)
      }
    }
  }

  func resetFrame() {
    strips.removeAll(keepingCapacity: true)
    coverageArena.reset()
  }

  /// Rasterizes a single draw op into this worker's strip list and returns its slice.
  func rasterize(
    _ op: borrowing DrawOp, workerIndex: Int, width: Int, height: Int, yTileCount: Int
  ) -> StripSlice {
    resetOp(yTileCount: yTileCount)

    let lines = op.path.breakIntoLines(transform: op.transform, tolerance: 0.1)
    generateTiles(lines: lines, width: width, height: height, into: self)

    let start = strips.count
    generateStrips(
      tiles: tiles, rowBackgrounds: rowBackgrounds, arena: coverageArena, into: &strips)
    return StripSlice(
      worker: UInt16(workerIndex),
      start: Int32(start),
      count: Int32(strips.count - start)
    )
  }
}

final class SparseStripRenderer {
  let coreCount: Int
  let workers: [WorkerContext]
  /// reused per-frame index mapping each op `i` to its slice in `workers[slice.worker].strips`
  private var opStrips: [StripSlice] = []

  init(threads: Int) {
    coreCount = threads
    workers = (0..<coreCount).map { _ in WorkerContext() }
  }

  func rasterize(
    ops: Span<DrawOp>,
    into pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int,
    stride: Int
  ) {
    guard width > 0, height > 0, ops.count > 0 else { return }
    defer {
      for worker in workers {
        worker.resetFrame()
      }
    }

    // 1. path -> lines -> tiles -> strips (parallel, per-worker storage)
    let yTileCount = (height + TILE_SIZE - 1) / TILE_SIZE
    if opStrips.count < ops.count {
      opStrips = [StripSlice](repeating: .empty, count: ops.count)
    }

    let workers = self.workers
    opStrips.withUnsafeMutableBufferPointer { slices in
      nonisolated(unsafe) let slices = slices
      parallelFor(count: ops.count, threads: coreCount) { i, thread in
        slices[i] = workers[thread].rasterize(
          ops[unchecked: i], workerIndex: thread, width: width, height: height,
          yTileCount: yTileCount)
      }
    }

    // 2. bin strips into per-wide-tile command lists (row-major)
    let wideTileXCount = (width + WIDE_TILE_WIDTH - 1) / WIDE_TILE_WIDTH
    let wideTileCommands = generateWideTileCommands(
      width: width,
      height: height,
      stripSlices: opStrips.span.extracting(0..<ops.count),
      workers: workers,
      ops: ops,
      tileSize: TILE_SIZE,
      threads: coreCount
    )

    // 3. composite each wide tile into the pixel buffer (parallel)
    let tileCount = wideTileCommands.tileCount
    let allCommands = wideTileCommands.commands.span
    let offsets = wideTileCommands.offsets
    pixels.withUnsafeMutableBufferPointer { buffer in
      nonisolated(unsafe) let buffer = buffer
      parallelFor(count: tileCount, threads: coreCount) { i, _ in
        let x = i % wideTileXCount
        let y = i / wideTileXCount
        drawWideTile(
          x: x, y: y, ops: allCommands.extracting(offsets[i]..<offsets[i + 1]),
          pixels: buffer.baseAddress!, width: width, height: height, stride: stride)
      }
    }
  }
}

extension SparseStripRenderer: Rasterizer {}

struct Tile {
  let x: UInt16
  let y: UInt16
  let line: Line
  let hasWinding: Bool
}

struct Strip: @unchecked Sendable {
  var x: UInt16
  var y: UInt16
  var coverageBuffer: UnsafeBufferPointer<Float>
  var shouldFillLeft: Bool
}

/// floor division, so negative coordinates bin into negative tiles instead of
/// truncating into tile 0
@inline(__always)
private func tileIndex(_ v: Float) -> Int {
  Int((v / Float(TILE_SIZE)).rounded(.down))
}

private func generateTiles(lines: borrowing [Line], width: Int, height: Int, into worker: WorkerContext) {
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
            worker.rowBackgrounds[y] += xBinnedLine.direction > 0 ? 1 : -1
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
        worker.tiles.append(tile)
        // print(" > \(tile)")
      }
    }
  }

  worker.tiles.sort { a, b in
    if a.y == b.y {
      return a.x < b.x
    }
    return a.y < b.y
  }
}

/// Per-worker bump arena for coverage storage. Regions are carved sequentially from
/// slabs without zeroing (`computeCoverage4` overwrites every column), and `reset()`
/// rewinds the cursor in O(1) at the end of the frame.
final class CoverageArena {
  private var slabs: [UnsafeMutableBufferPointer<Float>] = []
  private var slabIndex = 0
  private var cursor = 0
  /// tile capacity of the next slab; doubles on every grow to amortize
  private var nextSlabTileCount: Int

  init(tileCount: Int = 1024 * 32) {
    nextSlabTileCount = tileCount
    grow(minimumCount: 0)
  }

  deinit {
    for slab in slabs {
      slab.deallocate()
    }
  }

  private func grow(minimumCount: Int) {
    while nextSlabTileCount * TILE_SIZE * TILE_SIZE < minimumCount {
      nextSlabTileCount *= 2
    }

    let slab = UnsafeMutableBufferPointer<Float>.allocate(
      capacity: nextSlabTileCount * TILE_SIZE * TILE_SIZE)
    nextSlabTileCount *= 2
    slabs.append(slab)
  }

  // each coverage is column major for simd4; caller must overwrite all elements
  func allocate(_ width: Int) -> UnsafeMutableBufferPointer<Float> {
    let count = width * TILE_SIZE * TILE_SIZE
    while slabIndex < slabs.count {
      let slab = slabs[slabIndex]
      if cursor + count <= slab.count {
        let start = slab.baseAddress! + cursor
        cursor += count
        return UnsafeMutableBufferPointer(start: start, count: count)
      }
      slabIndex += 1
      cursor = 0
    }

    grow(minimumCount: count)
    let slab = slabs[slabIndex]
    cursor = count
    return UnsafeMutableBufferPointer(start: slab.baseAddress!, count: count)
  }

  func reset() {
    slabIndex = 0
    cursor = 0
  }
}

private func generateStrips(
  tiles: borrowing [Tile],
  rowBackgrounds: borrowing [Int],
  arena: CoverageArena,
  into strips: inout [Strip]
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
    let coverage = arena.allocate(stripWidth)

    computeCoverage4(
      ofContinousTiles: range,
      into: coverage,
      background: w
    )

    // TODO: fill rule
    strips.append(
      Strip(x: x, y: y, coverageBuffer: UnsafeBufferPointer(coverage), shouldFillLeft: w != 0))
    i += 1
  }
}

// NON simd, work for any tile size
// of continous tiles
private func computeCoverage(
  tiles: borrowing Span<Tile>,
  // inclusive
  tileSize: Int,
  buffer: UnsafeMutableBufferPointer<Float>,  // fill
  scratchBuffer: UnsafeMutableBufferPointer<Float>,  // coverage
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

  let fill: UnsafeMutablePointer<SIMD4<Float>> = UnsafeMutablePointer<SIMD4<Float>>(
    OpaquePointer(buffer.baseAddress))!
  let coverage = UnsafeMutablePointer<SIMD4<Float>>(OpaquePointer(scratchBuffer.baseAddress))!
  var acc: SIMD4<Float> = SIMD4(repeating: Float(background))

  for x in 0..<stripWidth * TILE_SIZE {
    let f = fill[Int(x)] + acc
    fill[Int(x)] = f
    acc += coverage[Int(x)]
  }
}

@inline(__always)
private func clamp(_ v: SIMD4<Float>, _ lo: SIMD4<Float>, _ hi: SIMD4<Float>) -> SIMD4<Float> {
  v.replacing(with: lo, where: v .< lo).replacing(with: hi, where: v .> hi)
}

// simd, work only for tile size 4x4
private func computeCoverage4(
  ofContinousTiles tiles: borrowing Span<Tile>,
  into output: UnsafeMutableBufferPointer<Float>,
  background: Int,
) {
  guard !tiles.isEmpty else { return }

  // in pixel
  let stripStartX = tiles[unchecked: 0].x
  let stripStartY = Float(tiles[unchecked: 0].y) * Float(TILE_SIZE)

  // tile-local row bounds (0...4) to avoid float cancellation at large canvas coordinates
  let eachRows = SIMD4<Float>(0, 1, 2, 3)
  let eachRowEnds = eachRows + .one
  let out = UnsafeMutablePointer<SIMD4<Float>>(OpaquePointer(output.baseAddress))!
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
    let baseOffset = Int(tileX - stripStartX) * 4
    for lx in 0..<4 {
      out[baseOffset + lx] = tileFill[lx] + acc
      acc += tileCov[lx]
    }
  }
}

