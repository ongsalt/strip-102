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

@inline(__always)
private func tileRangeMask(x: Int, w: Int) -> UInt64 {
  guard w > 0, x < 64 else { return 0 }
  let count = min(w, 64 - x)
  let bits = count >= 64 ? UInt64.max : ((UInt64(1) &<< count) &- 1)
  return bits &<< x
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
  stride: Int,
  clearPixel: Pixel? = nil
) {
  let tileStartX = x * WIDE_TILE_WIDTH
  let tileStartY = y * TILE_SIZE
  let tileWidth = min(WIDE_TILE_WIDTH, width - tileStartX)
  let rowCount = min(TILE_SIZE, height - tileStartY)
  guard tileWidth > 0, rowCount > 0 else { return }

  let row0Base = pixels + tileStartY * stride
  let fullHeight = rowCount == TILE_SIZE

  if ops.count == 0 {
    if let clearPixel {
      let r0 = row0Base + tileStartX
      if fullHeight {
        r0.update(repeating: clearPixel, count: tileWidth)
        (r0 + stride).update(repeating: clearPixel, count: tileWidth)
        (r0 + stride * 2).update(repeating: clearPixel, count: tileWidth)
        (r0 + stride * 3).update(repeating: clearPixel, count: tileWidth)
      } else {
        for row in 0..<rowCount {
          (r0 + row * stride).update(repeating: clearPixel, count: tileWidth)
        }
      }
    }
    return
  }

  // Backward pass: track covered 4x4 tiles with a UInt64 mask (64 * 4 = 256 px = WIDE_TILE_WIDTH)
  // to skip ops wholly hidden under later opaque `.solid` spans and stop once all valid tiles are sealed.
  let validTiles = (tileWidth + TILE_SIZE - 1) / TILE_SIZE
  var opaqueMask: UInt64 = ~tileRangeMask(x: 0, w: validTiles)
  var alive: [16 of UInt64] = .init(repeating: 0)  // up to 1024 ops on stack
  let trackAlive = ops.count <= 1024
  var startIndex = 0
  var k = ops.count - 1
  while k >= 0 {
    let mask: UInt64
    let isOpaqueSolid: Bool
    switch ops[unchecked: k] {
    case .solid(let ox, let ow, let source):
      mask = tileRangeMask(x: Int(ox), w: Int(ow))
      isOpaqueSolid = source.w >= 255.0
    case .aa(let ox, let ow, _, _):
      mask = tileRangeMask(x: Int(ox), w: Int(ow))
      isOpaqueSolid = false
    }
    if (mask & ~opaqueMask) != 0 {
      if trackAlive {
        alive[k >> 6] |= UInt64(1) &<< (k & 63)
      }
      if isOpaqueSolid {
        opaqueMask |= mask
        if opaqueMask == UInt64.max {
          startIndex = k
          break
        }
      }
    }
    k -= 1
  }

  // Skip clearing when later opaque `.solid` spans already overwrite every valid tile in this
  // wide tile; otherwise initialize the tile in place while it is hot in L1/L2.
  if let clearPixel, opaqueMask != UInt64.max {
    let r0 = row0Base + tileStartX
    if fullHeight {
      r0.update(repeating: clearPixel, count: tileWidth)
      (r0 + stride).update(repeating: clearPixel, count: tileWidth)
      (r0 + stride * 2).update(repeating: clearPixel, count: tileWidth)
      (r0 + stride * 3).update(repeating: clearPixel, count: tileWidth)
    } else {
      for row in 0..<rowCount {
        (r0 + row * stride).update(repeating: clearPixel, count: tileWidth)
      }
    }
  }

  let inv255: Float = 1.0 / 255.0

  for i in startIndex..<ops.count {
    if trackAlive && (alive[i >> 6] & (UInt64(1) &<< (i & 63))) == 0 { continue }
    switch ops[unchecked: i] {
    case .solid(let x, let w, let source):
      let startX = tileStartX + Int(x) * TILE_SIZE
      let endX = min(startX + Int(w) * TILE_SIZE, width)
      let count = endX - startX
      guard count > 0 else { continue }

      if source.w >= 255.0 {
        let solidPixel = pack(source)
        let r0 = row0Base + startX
        if fullHeight {
          r0.update(repeating: solidPixel, count: count)
          (r0 + stride).update(repeating: solidPixel, count: count)
          (r0 + stride * 2).update(repeating: solidPixel, count: count)
          (r0 + stride * 3).update(repeating: solidPixel, count: count)
        } else {
          for row in 0..<rowCount {
            (r0 + row * stride).update(repeating: solidPixel, count: count)
          }
        }
      } else {
        let inverse = 1.0 - source.w * inv255
        let r0 = row0Base + startX
        if fullHeight {
          let r1 = r0 + stride
          let r2 = r1 + stride
          let r3 = r2 + stride
          for col in 0..<count {
            r0[col] = pack(source + unpack(r0[col]) * inverse)
            r1[col] = pack(source + unpack(r1[col]) * inverse)
            r2[col] = pack(source + unpack(r2[col]) * inverse)
            r3[col] = pack(source + unpack(r3[col]) * inverse)
          }
        } else {
          for row in 0..<rowCount {
            let rp = r0 + row * stride
            for col in 0..<count {
              rp[col] = pack(source + unpack(rp[col]) * inverse)
            }
          }
        }
      }

    case .aa(let x, let w, let source, let coverage):
      let startX = tileStartX + Int(x) * TILE_SIZE  // actual pixel
      let endX = min(startX + Int(w) * TILE_SIZE, width)
      let count = endX - startX
      guard count > 0 else { continue }

      let srcAlpha = source.w * inv255
      let r0 = row0Base + startX
      if fullHeight {
        let r1 = r0 + stride
        let r2 = r1 + stride
        let r3 = r2 + stride
        let covRaw = UnsafeRawPointer(coverage)
        let ones = SIMD4<Float>.one
        let zeros = SIMD4<Float>.zero
        for col in 0..<count {
          // TODO: fill rule, this is nonzero
          let raw = covRaw.loadUnaligned(fromByteOffset: col * 16, as: SIMD4<Float>.self)
          let mag = raw.replacing(with: -raw, where: raw .< zeros)
          let op = mag.replacing(with: ones, where: mag .> ones)
          if all(op .== zeros) { continue }
          let inv = ones - op * srcAlpha
          r0[col] = pack(source * op[0] + unpack(r0[col]) * inv[0])
          r1[col] = pack(source * op[1] + unpack(r1[col]) * inv[1])
          r2[col] = pack(source * op[2] + unpack(r2[col]) * inv[2])
          r3[col] = pack(source * op[3] + unpack(r3[col]) * inv[3])
        }
      } else {
        for col in 0..<count {
          let columnStart = col * TILE_SIZE
          for row in 0..<rowCount {
            // TODO: fill rule, this is nonzero
            let opacity = min(abs(coverage[columnStart + row]), 1.0)
            let inverse = 1.0 - opacity * srcAlpha
            let rp = r0 + row * stride
            rp[col] = pack(source * opacity + unpack(rp[col]) * inverse)
          }
        }
      }
    }
  }
}
