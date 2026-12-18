enum WideTileDrawOp: @unchecked Sendable, BitwiseCopyable {
  case solid(x: UInt16, w: UInt16, PixelF)
  case aa(x: UInt16, w: UInt16, PixelF, coverage: UnsafePointer<Float>)
}

/// nested array, flatten, with offset table (arena-backed, valid until frame arena reset)
struct WideTileCommands {
  var commands: UnsafeBufferPointer<WideTileDrawOp>
  var offsets: UnsafeBufferPointer<Int>

  var tileCount: Int { max(0, offsets.count - 1) }
}

func generateWideTileCommands(
  width: Int,
  height: Int,
  stripSlices: Span<StripSlice>,
  workers: Span<WorkerContext>,
  ops: Span<DrawOp>,
  tileSize: Int,
  colorSpace: ColorSpace,
  threads: Int,
  arena: inout BumpAllocator
) -> WideTileCommands {
  let wideTileXCount = Int((Float(width) / Float(WIDE_TILE_WIDTH)).rounded(.up))
  let wideTileYCount = Int((Float(height) / Float(TILE_SIZE)).rounded(.up))
  let tileCount = wideTileXCount * wideTileYCount

  // Pre-convert each DrawOp's color into the target colorSpace once (instead of per wide tile).
  let opColors = arena.allocate(PixelF.self, count: ops.count)
  for i in ops.indices {
    opColors[i] = ops[unchecked: i].color.pixel(in: colorSpace)
  }
  let opColorsRO = UnsafeBufferPointer(opColors)

  let threadCount = max(1, min(threads, wideTileYCount))
  let rowChunk = (wideTileYCount + threadCount - 1) / threadCount

  // Pass 1: count commands per wide tile (same splitting logic as pass 3, tallying only), so
  // the flat buffer's per-tile slices can be sized exactly via a prefix sum below.
  let counts = arena.allocateZeroed(Int.self, count: tileCount)
  do {
    nonisolated(unsafe) let countsBuffer = counts
    parallelFor(count: threadCount, threads: threadCount) { task, _ in
      let yStart = task * rowChunk
      let yEnd = min(yStart + rowChunk, wideTileYCount)
      guard yStart < yEnd else { return }
      walkStrips(
        opColors: opColorsRO.span, stripSlices: stripSlices, workers: workers, tileSize: tileSize,
        wideTileXCount: wideTileXCount, tileCount: tileCount, yStart: yStart, yEnd: yEnd
      ) { index, _ in
        countsBuffer[index] += 1
      }
    }
  }

  // Pass 2: prefix sum -> offsets. tile i's slice is offsets[i]..<offsets[i + 1].
  let offsets = arena.allocate(Int.self, count: tileCount + 1)
  var running = 0
  for i in 0..<tileCount {
    offsets[i] = running
    running += counts[i]
  }
  offsets[tileCount] = running
  let totalCommands = running

  guard totalCommands > 0 else {
    return WideTileCommands(
      commands: UnsafeBufferPointer(start: nil, count: 0),
      offsets: UnsafeBufferPointer(offsets)
    )
  }

  // Pass 3: same walk again, now actually emitting into the flat buffer. Each tile gets a
  // write cursor starting at its offset; since tiles are still partitioned by row band (one
  // thread per band, same as pass 1), no two threads ever touch the same cursor or the same
  // flat-buffer position, so plain (non-atomic) increments are safe.
  let writeCursor = arena.allocate(Int.self, count: tileCount)
  if tileCount > 0 {
    writeCursor.baseAddress!.initialize(from: offsets.baseAddress!, count: tileCount)
  }

  let commands = arena.allocate(WideTileDrawOp.self, count: totalCommands)
  do {
    nonisolated(unsafe) let out = commands
    nonisolated(unsafe) let cursorBuffer = writeCursor
    parallelFor(count: threadCount, threads: threadCount) { task, _ in
      let yStart = task * rowChunk
      let yEnd = min(yStart + rowChunk, wideTileYCount)
      guard yStart < yEnd else { return }
      walkStrips(
        opColors: opColorsRO.span, stripSlices: stripSlices, workers: workers, tileSize: tileSize,
        wideTileXCount: wideTileXCount, tileCount: tileCount, yStart: yStart, yEnd: yEnd
      ) { index, op in
        let position = cursorBuffer[index]
        out.initializeElement(at: position, to: op)
        cursorBuffer[index] = position + 1
      }
    }
  }

  return WideTileCommands(
    commands: UnsafeBufferPointer(commands),
    offsets: UnsafeBufferPointer(offsets)
  )
}

// shared splitting/geometry logic between the counting and filling passes, so they can't drift
@inline(__always)
private func walkStrips(
  opColors: Span<PixelF>,
  stripSlices: Span<StripSlice>,
  workers: Span<WorkerContext>,
  tileSize: Int,
  wideTileXCount: Int,
  tileCount: Int,
  yStart: Int,
  yEnd: Int,
  emit: (Int, WideTileDrawOp) -> Void
) {
  for i in opColors.indices {
    let slice = stripSlices[unchecked: i]
    let stripStart = Int(slice.start)
    let stripEnd = stripStart + Int(slice.count)
    guard stripStart < stripEnd else { continue }
    let workerStrips = workers[unchecked: Int(slice.worker)].strips.span
    let source = opColors[unchecked: i]
    // in tile unit (x, y), end of the last strip emitted on this row
    var lastStripEnd: (x: Int, y: Int)?
    for s in stripStart..<stripEnd {
      let strip = workerStrips[unchecked: s]
      let wideTileY = Int(strip.y)
      guard wideTileY >= yStart && wideTileY < yEnd else { continue }

      // strip is ordered by x anyway, so by the time we generate .solid it gonna be well form

      // in tile unit (w)
      let coverageWidth = Int(strip.width)
      // in tile size

      // strip may got split
      // in wideTile index
      let wideTileXStart = Int(strip.x) * TILE_SIZE / WIDE_TILE_WIDTH
      // wideTileX where this end; same scale as wideTileXStart (wideTile-column units), computed
      // from the strip's last covered tile index rather than mixing tile-index and column scales
      let wideTileXEnd = (Int(strip.x) + coverageWidth - 1) * TILE_SIZE / WIDE_TILE_WIDTH

      // 1 widetile is 64 4x4 tile, tile unit, relative to wideTile start
      let WIDTH = WIDE_TILE_WIDTH / TILE_SIZE
      let x: UInt16 = UInt16(Int(strip.x) - wideTileXStart * (WIDTH))

      if strip.shouldFillLeft, let lastStripEnd, wideTileY == lastStripEnd.y {
        // fill the gap between the end of the previous strip and the start of
        // this one with the winding number carried over (background), splitting
        // at wide tile boundaries since a draw command only lives in one wide tile
        var fillX = lastStripEnd.x
        let fillEnd = Int(strip.x)
        while fillX < fillEnd {
          let fillWideTileX = fillX / WIDTH
          let localX = fillX % WIDTH
          let filledWidth = min(fillEnd - fillX, WIDTH - localX)
          let fillWideTileIndex = fillWideTileX + wideTileY * wideTileXCount
          if fillWideTileIndex < tileCount {
            emit(
              fillWideTileIndex,
              WideTileDrawOp.solid(
                x: UInt16(localX),
                w: UInt16(filledWidth),
                source
              )
            )
          }
          fillX += filledWidth
        }
      }

      // in tile unit
      var areaLeft = coverageWidth
      var currentX = x  // relative to widetile
      var currentOffset = 0
      for wideTileX in wideTileXStart...wideTileXEnd {
        let wideTileIndex = wideTileX + wideTileY * wideTileXCount
        // in tile unit (w); only the first chunk starts mid-widetile (at currentX), so only it
        // has less than the full 64 tiles of room left before this widetile's right edge
        let consumed = min(areaLeft, WIDTH - Int(currentX))

        if wideTileIndex >= tileCount {
          break
        }

        emit(
          wideTileIndex,
          WideTileDrawOp.aa(
            x: currentX,
            w: UInt16(consumed),  // it tile unit, should not overflow
            source,
            coverage: strip.coverage + currentOffset * TILE_SIZE * TILE_SIZE
          )
        )
        // x will always be 0 in later iteration

        currentOffset += consumed
        areaLeft -= consumed
        currentX = 0
      }

      lastStripEnd = (x: Int(strip.x) + coverageWidth, y: wideTileY)
    }
  }
}

/// Blends a wide tile's op list straight into the pixel buffer.
///
/// The canvas stores premultiplied float, so a blend is one multiply and one fused multiply-add
/// with no conversion, and an opaque solid span is a plain memset. Staging the tile through a
/// planar scratch buffer was tried and measured slower on every threshold: once compositing
/// costs this little, there is nothing left for the extra passes to amortize.
func drawWideTile(
  x: Int,
  y: Int,
  ops: Span<WideTileDrawOp>,
  pixels: UnsafeMutablePointer<Pixel>,  // row major tho
  width: Int,
  height: Int,
  stride: Int
) {
  let tileStartX = x * WIDE_TILE_WIDTH
  let tileStartY = y * TILE_SIZE
  let rowCount = min(TILE_SIZE, height - tileStartY)
  guard rowCount > 0, ops.count > 0 else { return }
  // print("Drawing wide tile at (\(tileStartX) \(tileStartY))")

  for i in ops.indices {
    switch ops[unchecked: i] {
    case .solid(let x, let w, let source):
      let startX = tileStartX + Int(x) * TILE_SIZE
      let endX = min(startX + Int(w) * TILE_SIZE, width)
      guard startX < endX else { continue }

      if source.w >= 255.0 {
        let solidPixel = pack(source)
        for row in 0..<rowCount {
          let rowStart = (tileStartY + row) * stride
          UnsafeMutableBufferPointer(start: pixels + rowStart + startX, count: endX - startX)
            .update(repeating: solidPixel)
        }
      } else {
        for row in 0..<rowCount {
          let rowStart = (tileStartY + row) * stride
          for px in startX..<endX {
            blend(source, &pixels[rowStart + px], 1.0)
          }
        }
      }

    case .aa(let x, let w, let source, let coverage):
      let startX = tileStartX + Int(x) * TILE_SIZE  // actual pixel
      let endX = min(startX + Int(w) * TILE_SIZE, width)
      // print(" - Executing aa at x=\(startX)...\(endX)")
      guard startX < endX else { continue }

      for column in 0..<(endX - startX) {
        // column major, 4 rows per pixel column
        let columnStart = column * TILE_SIZE
        for row in 0..<rowCount {
          // TODO: fill rule, this is nonzero
          let opacity = min(abs(coverage[columnStart + row]), 1.0)
          blend(source, &pixels[(tileStartY + row) * stride + startX + column], opacity)
        }
      }
    }
  }
}
