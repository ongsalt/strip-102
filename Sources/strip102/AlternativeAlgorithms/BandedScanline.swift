/// Rows per band. 16 so one column of a band's accumulator is exactly one `SIMD16<Float>`:
/// the resolve pass then carries the winding across all 16 rows in a single sweep.
let BAND_HEIGHT = 16

/// one column of a band's accumulator, one lane per row
typealias Band = SIMD16<Float>

/// A path's flattened lines, clipped into bands and packed CSR-style inside a worker's frame arena:
/// band `b` owns `lines[offsets[b]..<offsets[b + 1]]`. A line crossing a band boundary is stored
/// once per band it touches, already cut to that band, so a band render never looks outside its
/// own rows.
struct BandedLines: @unchecked Sendable, BitwiseCopyable {
  var lines: UnsafeBufferPointer<Line>
  /// `bandCount + 1` long
  var offsets: UnsafeBufferPointer<Int>

  @inline(__always)
  func range(inBand band: Int) -> Range<Int> {
    offsets[band]..<offsets[band + 1]
  }
}

/// Everything a band needs from one draw op.
private struct BandJob: @unchecked Sendable, BitwiseCopyable {
  var source: PixelF
  var fillRule: FillRule
  var lines: BandedLines
}

private struct BandPiece: BitwiseCopyable {
  var band: Int
  var line: Line
}

/// floor division, so a line above the canvas bins into a negative band instead of band 0
@inline(__always)
private func bandIndex(_ y: Int) -> Int {
  // BAND_HEIGHT == 16; arithmetic shift matches floor division for signed Int without floorf
  y >> 4
}

/// Cuts `lines` into bands, dropping whatever falls outside the canvas vertically.
/// Output slices live in `frameArena`; temporary buffers are reclaimed via `scratchArena.withScope`.
private func bandLines(
  _ lines: Span<Line>,
  height: Int,
  frameArena: inout BumpAllocator,
  scratchArena: inout BumpAllocator
) -> BandedLines {
  let bandCount = (height + BAND_HEIGHT - 1) / BAND_HEIGHT

  return scratchArena.withScope { scratch in
    // one pass to cut and tally, so the counts can never disagree with what gets placed
    let counts = scratch.allocateZeroed(Int.self, count: bandCount)
    var pieces = BumpArray<BandPiece>(capacity: max(lines.count * 2, 16), in: &scratch)

    for i in lines.indices {
      let line = lines[unchecked: i]
      let (y0, y1) = line.yBounds
      let first = max(bandIndex(y0), 0)
      let last = min(bandIndex(y1), bandCount - 1)
      guard first <= last else { continue }

      let invDy = 1 / (line.end.y - line.start.y)
      for band in first...last {
        guard
          let piece = line.clipY(
            from: Float(band * BAND_HEIGHT), to: Float((band + 1) * BAND_HEIGHT), invDy: invDy)
        else { continue }

        counts[band] += 1
        pieces.append(BandPiece(band: band, line: piece), in: &scratch)
      }
    }

    let offsets = frameArena.allocate(Int.self, count: bandCount + 1)
    var running = 0
    for band in 0..<bandCount {
      offsets[band] = running
      running += counts[band]
    }
    offsets[bandCount] = running

    let packed = frameArena.allocate(Line.self, count: running)
    if running > 0 {
      let cursor = scratch.allocate(Int.self, count: bandCount)
      cursor.baseAddress!.initialize(from: offsets.baseAddress!, count: bandCount)
      let pSpan = pieces.span
      for i in pSpan.indices {
        let piece = pSpan[unchecked: i]
        let pos = cursor[piece.band]
        packed[pos] = piece.line
        cursor[piece.band] = pos + 1
      }
    }

    return BandedLines(
      lines: UnsafeBufferPointer(packed),
      offsets: UnsafeBufferPointer(offsets)
    )
  }
}

private struct BandedWorkerArenas: ~Copyable {
  var frame = BumpAllocator(initialChunkBytes: 256 * 1024)
  var scratch = BumpAllocator(initialChunkBytes: 64 * 1024)
}

/// Scanline coverage, but with the screen cut into 16-row bands.
///
/// Two things it buys over `fillScanline`:
/// - bands own disjoint rows, so they render in parallel with no coordination
/// - a band's accumulator is column-major `SIMD16<Float>`, one lane per row, so the winding
///   prefix sum advances 16 rows at a time
///
/// Coverage semantics match `fillScanline` exactly, including its handling of geometry that runs
/// off the left edge: a line left of x = 0 contributes no winding to the visible columns.
final class BandedScanlineRenderer: @unchecked Sendable {
  let coreCount: Int

  private var workers: UnsafeMutableBufferPointer<BandedWorkerArenas>
  private var jobArena = BumpAllocator(initialChunkBytes: 64 * 1024)

  init(threads: Int) {
    let t = max(1, threads)
    coreCount = t
    workers = .allocate(capacity: t)
    for i in 0..<t {
      (workers.baseAddress! + i).initialize(to: BandedWorkerArenas())
    }
  }

  /// per worker, `fill` then `coverage`, `scratchWidth` columns each. Reused across bands and
  /// frames; every band hands it back zeroed, so it is only cleared over columns actually touched
  private var scratch: [UnsafeMutableBufferPointer<Band>] = []
  private var scratchWidth = 0

  deinit {
    workers.deinitialize()
    workers.deallocate()
    for buffer in scratch {
      buffer.deallocate()
    }
  }

  private func ensureScratch(width: Int) {
    guard width > scratchWidth else { return }

    for buffer in scratch {
      buffer.deallocate()
    }
    scratch = (0..<coreCount).map { _ in
      let buffer = UnsafeMutableBufferPointer<Band>.allocate(capacity: width * 2)
      buffer.initialize(repeating: .zero)
      return buffer
    }
    scratchWidth = width
  }

  func rasterize(
    ops: Span<DrawOp>,
    into target: inout SurfaceView,
    background: Color? = nil
  ) {
    let width = target.width
    let height = target.height
    let stride = target.stride
    let colorSpace = target.colorSpace
    guard width > 0, height > 0, ops.count > 0 else { return }

    let clearPixel: Pixel? = background?.storage(in: colorSpace)
    let bandCount = (height + BAND_HEIGHT - 1) / BAND_HEIGHT
    ensureScratch(width: width)

    for t in 0..<coreCount {
      workers[t].frame.reset()
    }
    jobArena.reset()

    let jobs = jobArena.allocate(BandJob.self, count: ops.count)

    // flatten and bin every op in parallel straight into per-worker frame arenas (zero heap allocs)
    do {
      nonisolated(unsafe) let workersPtr = workers.baseAddress!
      nonisolated(unsafe) let jobsBuf = jobs
      parallelFor(count: ops.count, threads: coreCount) { i, thread in
        workersPtr[thread].scratch.reset()
        let lines = workersPtr[thread].scratch.buildArray(Line.self, capacity: 256) { writer in
          ops[unchecked: i].shape.writeLines(
            style: ops[unchecked: i].style,
            transform: ops[unchecked: i].transform,
            tolerance: defaultFlattenTolerance,
            into: &writer)
        }
        let banded = bandLines(
          lines.span,
          height: height,
          frameArena: &workersPtr[thread].frame,
          scratchArena: &workersPtr[thread].scratch)
        jobsBuf[i] = BandJob(
          source: ops[unchecked: i].color.pixel(in: colorSpace),
          fillRule: ops[unchecked: i].fillRule,
          lines: banded)
      }
    }

    nonisolated(unsafe) let scratch = scratch
    nonisolated(unsafe) let jobsRO = UnsafeBufferPointer(jobs)
    target.pixels.withUnsafeMutableBufferPointer { buffer in
      nonisolated(unsafe) let pixels = buffer.baseAddress!

      // bands own disjoint row ranges, so no two workers ever write the same pixel, and
      // looping the ops inside a band keeps painter order intact for every pixel in it
      parallelFor(count: bandCount, threads: coreCount) { band, thread in
        let bandTop = band * BAND_HEIGHT
        let rowCount = min(BAND_HEIGHT, height - bandTop)
        guard rowCount > 0 else { return }

        if let clearPixel {
          for r in 0..<rowCount {
            (pixels + (bandTop + r) * stride).update(repeating: clearPixel, count: width)
          }
        }

        let base = scratch[thread].baseAddress!
        let fill = base
        let coverage = base + self.scratchWidth

        for j in 0..<jobsRO.count {
          let job = jobsRO[j]
          let range = job.lines.range(inBand: band)
          guard !range.isEmpty else { continue }

          var dirtyStart = width
          var dirtyEnd = -1
          var background = Band.zero
          var overflowsRight = false

          accumulate(
            lines: job.lines.lines.span.extracting(range),
            bandTop: bandTop, rowCount: rowCount, width: width,
            fill: fill, coverage: coverage, dirtyStart: &dirtyStart, dirtyEnd: &dirtyEnd,
            background: &background, overflowsRight: &overflowsRight)

          // a row carrying winding in from the left is covered from column 0, and one whose
          // shape runs off the right edge stays covered all the way to the last column
          if any(background .!= .zero) { dirtyStart = min(dirtyStart, 0) }
          if overflowsRight && dirtyEnd >= 0 { dirtyEnd = width - 1 }

          guard dirtyStart <= dirtyEnd else { continue }

          resolve(
            fill: fill, coverage: coverage, from: dirtyStart, to: dirtyEnd,
            bandTop: bandTop, rowCount: rowCount, stride: stride,
            source: job.source, fillRule: job.fillRule, background: background,
            pixels: pixels)

          // hand the scratch back zeroed for the next op, over just the columns touched
          let dirtyCount = dirtyEnd - dirtyStart + 1
          (fill + dirtyStart).update(repeating: .zero, count: dirtyCount)
          (coverage + dirtyStart).update(repeating: .zero, count: dirtyCount)
        }
      }
    }
  }
}


/// Trapezoid coverage for one op's lines within one band, scattered into the column-major
/// accumulator: row `y` lands in lane `y - bandTop`.
@inline(__always)
private func accumulate(
  lines: Span<Line>,
  bandTop: Int,
  rowCount: Int,
  width: Int,
  fill: UnsafeMutablePointer<Band>,
  coverage: UnsafeMutablePointer<Band>,
  dirtyStart: inout Int,
  dirtyEnd: inout Int,
  background: inout Band,
  overflowsRight: inout Bool
) {

  for i in lines.indices {
    let line = lines[unchecked: i]

    let (y0, y1) = line.yBounds
    // the line is already cut to the band; the clamp only trims the last band's overhang
    let yStart = max(y0, bandTop)
    let yEnd = min(y1, bandTop + rowCount - 1)
    guard yStart <= yEnd else { continue }

    let invDy = 1 / (line.end.y - line.start.y)
    guard invDy.isFinite else { continue }

    for y in yStart...yEnd {
      guard let row = line.clipY(from: Float(y), to: Float(y + 1), invDy: invDy) else { continue }

      let (x0, x1) = row.xBounds
      let lane = y - bandTop
      let invDx = 1 / (row.end.x - row.start.x)

      // a crossing left of the viewport still decides the winding this row starts with, so
      // its dy goes into the row's background instead of into a column
      if x0 < 0 {
        let leftmost = min(row.start.x, row.end.x)
        if let left = row.clipX(from: leftmost - 1, to: 0, invDx: invDx) {
          background[lane] += left.end.y - left.start.y
        }
      }
      // the winding it carries does not come back to zero inside the viewport, so the sweep
      // has to run to the right edge rather than stopping at the last column written
      if x1 >= width {
        overflowsRight = true
      }

      let xStart = max(x0, 0)
      let xEnd = min(x1, width - 1)
      guard xStart <= xEnd else { continue }

      dirtyStart = min(dirtyStart, xStart)
      dirtyEnd = max(dirtyEnd, xEnd)

      for x in xStart...xEnd {
        guard let cell = row.clipX(from: Float(x), to: Float(x + 1), invDx: invDx) else { continue }

        let dy = cell.end.y - cell.start.y
        let xMid = (cell.start.x + cell.end.x) / 2 - Float(x)

        // x is clamped to 0..<width and lane to 0..<rowCount, both inside the accumulator
        coverage[x][lane] += dy
        // trapezoid, see https://www.youtube.com/watch?v=B9bztU1sTFA
        fill[x][lane] += dy * (1 - xMid)
      }
    }
  }
}

/// Sweeps the dirty columns once, carrying the winding of all 16 rows in a single SIMD
/// accumulator, and blends what comes out.
@inline(__always)
private func resolve(
  fill: UnsafeMutablePointer<Band>,
  coverage: UnsafeMutablePointer<Band>,
  from dirtyStart: Int,
  to dirtyEnd: Int,
  bandTop: Int,
  rowCount: Int,
  stride: Int,
  source: PixelF,
  fillRule: FillRule,
  background: Band,
  pixels: UnsafeMutablePointer<Pixel>
) {
  // every column left of dirtyStart is untouched, so the sweep starts with only the winding
  // carried in from the geometry left of the viewport
  var acc = background
  let ones = Band(repeating: 1)
  let evenOdd = fillRule == .evenOdd

  // lanes past the last band's short row count never hold real coverage, so they must not
  // hold a run back from being solid
  var active = SIMDMask<SIMD16<Int32>>(repeating: false)
  for lane in 0..<rowCount {
    active[lane] = true
  }
  let inactive = .!active

  // a run of columns where every row is fully inside the shape. Only worth taking when the
  // source is opaque: then the run is a straight overwrite, one memset per row, and the
  // per-pixel blend (and its per-column SIMD tail) is skipped entirely
  let opaqueSource = source.w >= 255
  let solidPixel = pack(source)
  var runStart = -1

  @inline(__always)
  func flushRun(through end: Int) {
    guard runStart >= 0 else { return }
    let count = end - runStart + 1
    for lane in 0..<rowCount {
      // bandTop + lane < height and the run stays inside dirtyStart...dirtyEnd < width
      let start = (bandTop + lane) * stride + runStart
      UnsafeMutableBufferPointer(start: pixels + start, count: count)
        .update(repeating: solidPixel)
    }
    runStart = -1
  }

  for x in dirtyStart...dirtyEnd {
    let winding = acc + fill[x]
    acc += coverage[x]

    var opacity: Band
    if evenOdd {
      opacity = .zero
      for lane in 0..<rowCount {
        opacity[lane] = evenOddOpacity(winding[lane])
      }
    } else {
      // min(abs(winding), 1), branchlessly across all 16 rows
      let magnitude = winding.replacing(with: -winding, where: winding .< .zero)
      opacity = magnitude.replacing(with: ones, where: magnitude .> ones)
    }

    if opaqueSource && all((opacity .>= ones) .| inactive) {
      if runStart < 0 { runStart = x }
      continue
    }
    flushRun(through: x - 1)

    let covered = opacity .>= Band(repeating: .ulpOfOne)
    if !any(covered) { continue }

    for lane in 0..<rowCount where covered[lane] {
      // bandTop + lane < height and x < width, so this is inside the image
      blend(source, &pixels[(bandTop + lane) * stride + x], opacity[lane])
    }
  }

  flushRun(through: dirtyEnd)
}
