import Foundation
import Synchronization

let TILE_SIZE: Int = 4
let WIDE_TILE_WIDTH: Int = 256

class SparseStripRenderer {
  let coreCount: Int

  /// one arena per worker thread: allocation is single-threaded by construction, and all
  /// frees happen on the render thread while workers are idle, so no locking anywhere
  let coverageArenas: [CoverageArena]

  /// per-worker scratch, allocated once and reused every frame; kept out of the arenas so
  /// it is never zeroed on handout — generateStrips zeroes the slice it needs per strip
  let scratchBuffers: [UnsafeMutableBufferPointer<Float>]

  init(threads: Int) {
    coreCount = threads
    coverageArenas = (0..<coreCount).map { _ in
      CoverageArena(tileCount: 1024 * 128)
    }
    scratchBuffers = (0..<coreCount).map { _ in
      .allocate(capacity: TILE_SIZE * TILE_SIZE * 1024)
    }
  }

  deinit {
    for buffer in scratchBuffers {
      buffer.deallocate()
    }
  }

  // the renderer should also own pixels storage tho
  func push(
    ops: Span<DrawOp>,
    pixels: inout MutableSpan<Pixel>,
    width: Int,
    height: Int
  ) {
    defer {
      for arena in coverageArenas {
        arena.reset()
      }
    }

    // 1 path -> many line -> = tile -> less strip

    // parallel: rasterize every op, each worker allocating from its own arena
    let entries = (0..<ops.count).parallelMap(threads: coreCount) { [self] i, thread in
      let arena = coverageArenas[thread]
      let scratchBuffer = scratchBuffers[thread]

      let lines = ops[unchecked: i].path.breakIntoLines(
        transform: ops[unchecked: i].transform, tolerance: 0.1)
      // tiles with line on it
      let tileSet = generateTiles(lines: lines, width: width, height: height)

      return generateStrips(
        tiles: tileSet.tiles.span,
        rowBackgrounds: tileSet.rowBackgrounds,
        arena: arena,
        scratchBuffer: scratchBuffer
      )
    }

    // generate per WideTile (screen space) draw commands ??
    let wideTileXCount = Int((Float(width) / 256).rounded(.up))

    // wide tile is in row major for conveniece
    let wideTileCommands = generateWideTileCommands(
      width: width,
      height: height,
      strips: entries.span,
      ops: ops,
      tileSize: TILE_SIZE,
      threads: coreCount
    )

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
          pixels: buffer.baseAddress!,
          width: width, height: height
        )
      }
    }
  }
}

struct Tile {
  let x: UInt16
  let y: UInt16
  let line: Line
  let hasWinding: Bool

  func sameTile(as other: Tile) -> Bool {
    other.x == x && other.y == y
  }
}

struct Strip: @unchecked Sendable {
  var x: UInt16
  var y: UInt16
  var coverageBuffer: UnsafeBufferPointer<Float>
  var shouldFillLeft: Bool
}

struct TileSet {
  var tiles: [Tile]
  /// winding each visible tile row starts with, accumulated from the row-top crossings
  /// that happen left of the viewport, keyed by y (tile unit)
  var rowBackgrounds: [Int]
}

/// floor division, so negative coordinates bin into negative tiles instead of
/// truncating into tile 0
@inline(__always)
private func tileIndex(_ v: Float) -> Int {
  Int((v / Float(TILE_SIZE)).rounded(.down))
}

func generateTiles(lines: consuming [Line], width: Int, height: Int) -> TileSet {
  var tiles: [Tile] = []
  let xTileCount = (width + TILE_SIZE - 1) / TILE_SIZE
  let yTileCount = (height + TILE_SIZE - 1) / TILE_SIZE
  var rowBackgrounds = [Int](repeating: 0, count: yTileCount)

  for line in lines {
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

  return TileSet(tiles: tiles, rowBackgrounds: rowBackgrounds)
}

/// Long-lived coverage storage behaving like a real allocator: regions are carved from
/// slabs via a first-fit free list and handed back with `free`. When nothing fits, a new
/// (bigger) slab is chained instead of reallocating, so handed-out regions never move.
/// Deliberately not thread-safe — each worker owns one arena for allocation, and frees
/// only happen on the render thread while the workers are idle.
final class CoverageArena {
  private var slabs: [UnsafeMutableBufferPointer<Float>] = []
  /// tile capacity of the next slab; doubles on every grow to amortize
  private var nextSlabTileCount: Int
  /// disjoint free regions, sorted by address, adjacent ones coalesced
  private var freeRegions: [UnsafeMutableBufferPointer<Float>] = []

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
    free(UnsafeBufferPointer(slab))
  }

  // each coverage is column major for simd4
  func allocate(_ width: Int) -> UnsafeMutableBufferPointer<Float> {
    let count = width * TILE_SIZE * TILE_SIZE

    // first fit
    for (i, region) in freeRegions.enumerated() where region.count >= count {
      if region.count == count {
        freeRegions.remove(at: i)
      } else {
        freeRegions[i] = UnsafeMutableBufferPointer(
          start: region.baseAddress! + count, count: region.count - count)
      }

      let newBuffer = UnsafeMutableBufferPointer(start: region.baseAddress!, count: count)
      // zero on handout — computeCoverage relies on this since it does `buffer[x] += ...`
      newBuffer.update(repeating: 0.0)
      return newBuffer
    }

    // nothing fits: chain another slab and retry
    grow(minimumCount: count)
    return allocate(width)
  }

  func free(_ region: UnsafeBufferPointer<Float>) {
    guard region.count > 0, let base = region.baseAddress else { return }
    var start = UnsafeMutablePointer(mutating: base)
    var count = region.count

    let i = freeRegions.firstIndex { $0.baseAddress! > start } ?? freeRegions.count
    var insertAt = i
    // coalesce with the predecessor and successor when adjacent
    if i > 0, freeRegions[i - 1].baseAddress! + freeRegions[i - 1].count == start {
      start = freeRegions[i - 1].baseAddress!
      count += freeRegions[i - 1].count
      freeRegions.remove(at: i - 1)
      insertAt = i - 1
    }
    if insertAt < freeRegions.count, start + count == freeRegions[insertAt].baseAddress! {
      count += freeRegions[insertAt].count
      freeRegions.remove(at: insertAt)
    }
    freeRegions.insert(UnsafeMutableBufferPointer(start: start, count: count), at: insertAt)
  }
  func reset() {
    freeRegions = slabs.sorted { $0.baseAddress! < $1.baseAddress! }
  }
}

func generateStrips(
  tiles: borrowing Span<Tile>,
  rowBackgrounds: [Int],
  arena: CoverageArena,
  scratchBuffer: UnsafeMutableBufferPointer<Float>
) -> [Strip] {
  var strips: [Strip] = []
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

    computeCoverage4_2(
      ofContinousTiles: tiles.extracting(start...i),
      into: coverage,
      background: w
    )
    
    // zeroing only needed
    // if stripWidth == 1 {
    //   print("> break tile at \(i)  \(tiles[i])")
    // }
    // scratchBuffer.extracting(0..<stripWidth * TILE_SIZE * TILE_SIZE)
    //   .update(repeating: 0.0)
    // allocate buffer, known size
    // computeCoverage(
    //   tiles: range,
    //   tileSize: TILE_SIZE,
    //   buffer: coverage,
    //   scratchBuffer: scratchBuffer,
    //   background: w,
    //   stripWidth: stripWidth
    // )
    // coverageBuffer.print(index: coverage.index)

    // TODO: fill rule
    strips.append(
      Strip(x: x, y: y, coverageBuffer: UnsafeBufferPointer(coverage), shouldFillLeft: w != 0))
    i += 1
  }
  return strips
}

// of continous tiles
func computeCoverage(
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

// work only for tile size 4x4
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

private func computeCoverage4_2(
  ofContinousTiles tiles: borrowing Span<Tile>,
  into output: UnsafeMutableBufferPointer<Float>,
  background: Int
) {
  guard !tiles.isEmpty else { return }

  let out = UnsafeMutablePointer<SIMD4<Float>>(OpaquePointer(output.baseAddress))!
  let stripStartX = tiles[unchecked: 0].x
  let stripStartY = Float(tiles[unchecked: 0].y) * Float(TILE_SIZE)

  let eachRows = SIMD4<Float>(stripStartY, stripStartY + 1, stripStartY + 2, stripStartY + 3)
  let eachRowsEnd = eachRows + 1
  var acc = SIMD4<Float>(repeating: Float(background))

  var i = 0
  while i < tiles.count {
    let tileX = tiles[unchecked: i].x
    let tileStartX = Float(tileX) * Float(TILE_SIZE)
    let colBase = Int(tileX - stripStartX) * 4

    var tileFill: [4 of SIMD4<Float>] = .init(repeating: .zero)
    var tileCov: [4 of SIMD4<Float>] = .init(repeating: .zero)

    while i < tiles.count && tiles[unchecked: i].x == tileX {
      let line = tiles[unchecked: i].line
      i += 1

      let dy = line.end.y - line.start.y
      let invDy = 1 / dy
      guard invDy.isFinite else { continue }

      // Clip vertically against all 4 rows [y, y + 1] at once
      let eachSy = SIMD4(repeating: line.start.y)
      let eachEy = SIMD4(repeating: line.end.y)
      let eachY0 = clamp(eachSy, eachRows, eachRowsEnd)
      let eachY1 = clamp(eachEy, eachRows, eachRowsEnd)
      let eachDy = eachY1 - eachY0

      let dx = line.end.x - line.start.x
      let slope = dy / dx  // dy / dx
      if !slope.isFinite {
        let relX = line.start.x - tileStartX
        if relX >= 0 && relX < 4 {
          let lx = Int(relX)
          let xMid = relX - Float(lx)
          tileCov[lx] += eachDy
          tileFill[lx] += eachDy * (1 - xMid)
        }
        continue
      }

      let invSlope = dx * invDy  // dx / dy
      let eachX0 = line.start.x + (eachY0 - eachSy) * invSlope
      let eachX1 = line.start.x + (eachY1 - eachSy) * invSlope

      for lx in 0..<4 {
        let cx = tileStartX + Float(lx)
        let eachLocalX0 = clamp(eachX0 - cx, .zero, .one)
        let eachLocalX1 = clamp(eachX1 - cx, .zero, .one)

        // Missed rows have eachX0 == eachX1 -> colDy == 0 automatically
        let colDy = (eachLocalX1 - eachLocalX0) * slope
        let xMid = (eachLocalX0 + eachLocalX1) * 0.5
        tileCov[lx] += colDy
        tileFill[lx] += colDy * (1 - xMid)
      }
    }

    // Resolve this tile straight into `out` and carry `acc` to the next tile
    for lx in 0..<4 {
      out[colBase + lx] = tileFill[lx] + acc
      acc += tileCov[lx]
    }
  }
}
