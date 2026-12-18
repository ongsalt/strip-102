import Testing
@testable import strip102

private struct EmptyTrivial: BitwiseCopyable, Equatable {}

@Test func bumpAllocatorBasicAndZeroedAllocations() {
  var arena = BumpAllocator(initialChunkBytes: 256, maxChunkBytes: 1024)
  #expect(arena.chunksAllocated == 0)
  #expect(arena.capacityBytes == 0)
  #expect(arena.allocatedBytes == 0)

  // Zero-count allocation should not allocate a chunk.
  let empty = arena.allocate(Int32.self, count: 0)
  #expect(empty.count == 0)
  #expect(empty.baseAddress == nil)
  #expect(arena.chunksAllocated == 0)

  // Basic typed allocation
  let ints = arena.allocate(Int32.self, count: 16)
  #expect(ints.count == 16)
  #expect(arena.chunksAllocated == 1)
  for i in 0..<16 { ints[i] = Int32(i * 3 + 1) }

  // Zeroed allocation (dirty memory first, rewind, then verify allocateZeroed clears it)
  let mark = arena.mark()
  let dirty = arena.allocate(repeating: UInt8(0xAA), count: 32)
  #expect(dirty[0] == 0xAA && dirty[31] == 0xAA)
  arena.rewind(to: mark)

  let zeroed = arena.allocateZeroed(UInt8.self, count: 32)
  for i in 0..<32 {
    #expect(zeroed[i] == 0)
  }

  // Repeating allocation
  let repeated = arena.allocate(repeating: Float(42.5), count: 8)
  for i in 0..<8 {
    #expect(repeated[i] == 42.5)
  }

  // Earlier slice is untouched
  for i in 0..<16 {
    #expect(ints[i] == Int32(i * 3 + 1))
  }
}

@Test func bumpAllocatorAlignmentAndSIMD() {
  var arena = BumpAllocator(initialChunkBytes: 512, maxChunkBytes: 2048)

  // Misalign cursor with 1 byte, then request progressively stricter alignments.
  _ = arena.allocate(UInt8.self, count: 1)

  let a4 = arena.allocate(Int32.self, count: 3)
  #expect(UInt(bitPattern: a4.baseAddress!) % 4 == 0)

  _ = arena.allocate(UInt8.self, count: 1)
  let s8 = arena.allocate(SIMD8<Float>.self, count: 4)
  #expect(UInt(bitPattern: s8.baseAddress!) % UInt(MemoryLayout<SIMD8<Float>>.alignment) == 0)

  _ = arena.allocate(UInt8.self, count: 1)
  let s16 = arena.allocate(SIMD16<Float>.self, count: 2)
  #expect(UInt(bitPattern: s16.baseAddress!) % UInt(MemoryLayout<SIMD16<Float>>.alignment) == 0)

  // Explicit over-alignment (128 bytes, larger than default 64B chunk alignment)
  _ = arena.allocate(UInt8.self, count: 1)
  let over = arena.allocate(Float.self, count: 16, alignment: 128)
  #expect(UInt(bitPattern: over.baseAddress!) % 128 == 0)

  // Force a brand new chunk with over-alignment > 64B
  let bigOver = arena.allocate(Float.self, count: 256, alignment: 256)
  #expect(UInt(bitPattern: bigOver.baseAddress!) % 256 == 0)
}

@Test func bumpAllocatorPointerStabilityAndOversizedChunks() {
  var arena = BumpAllocator(initialChunkBytes: 128, maxChunkBytes: 512)

  let first = arena.allocate(Int.self, count: 8)
  let firstAddr = first.baseAddress!
  for i in 0..<8 { first[i] = 1000 + i }

  // Force multiple geometric chunks + one oversized allocation larger than maxChunkBytes
  let second = arena.allocate(Int.self, count: 32)
  for i in 0..<32 { second[i] = 2000 + i }

  let huge = arena.allocate(Int.self, count: 256)  // 2048 bytes > maxChunkBytes (512)
  for i in 0..<256 { huge[i] = 3000 + i }

  #expect(arena.chunksAllocated >= 3)
  #expect(first.baseAddress == firstAddr)

  for i in 0..<8 { #expect(first[i] == 1000 + i) }
  for i in 0..<32 { #expect(second[i] == 2000 + i) }
  for i in 0..<256 { #expect(huge[i] == 3000 + i) }
}

@Test func bumpAllocatorWarmReuseAndResetModes() {
  var arena = BumpAllocator(initialChunkBytes: 128, maxChunkBytes: 512)

  // Frame 1: spill into 3 chunks
  let f1a = arena.allocate(UInt64.self, count: 16)  // 128B -> chunk 0
  let f1b = arena.allocate(UInt64.self, count: 32)  // 256B -> chunk 1
  let f1c = arena.allocate(UInt64.self, count: 64)  // 512B -> chunk 2
  let chunksAfterFrame1 = arena.chunksAllocated
  let capAfterFrame1 = arena.capacityBytes
  let addr0 = f1a.baseAddress!
  let addr1 = f1b.baseAddress!
  let addr2 = f1c.baseAddress!
  #expect(chunksAfterFrame1 == 3)

  // Frame 2: reset(keepingCapacity: true) should reuse the exact same chunks with zero new allocs
  arena.reset()
  #expect(arena.allocatedBytes == 0)
  #expect(arena.chunksAllocated == chunksAfterFrame1)
  #expect(arena.capacityBytes == capAfterFrame1)

  let f2a = arena.allocate(UInt64.self, count: 16)
  let f2b = arena.allocate(UInt64.self, count: 32)
  let f2c = arena.allocate(UInt64.self, count: 64)
  #expect(f2a.baseAddress == addr0)
  #expect(f2b.baseAddress == addr1)
  #expect(f2c.baseAddress == addr2)
  #expect(arena.chunksAllocated == chunksAfterFrame1)

  // Trim excess chunks beyond 400 bytes -> keeps chunk 0 (128B) + chunk 1 (256B) = 384B, frees chunk 2
  arena.reset(maxRetainedBytes: 400)
  #expect(arena.chunksAllocated == 2)
  #expect(arena.capacityBytes == 384)
  #expect(arena.allocatedBytes == 0)

  // Full release
  arena.reset(keepingCapacity: false)
  #expect(arena.chunksAllocated == 0)
  #expect(arena.capacityBytes == 0)
  #expect(arena.allocatedBytes == 0)

  // Still usable after full release
  let after = arena.allocate(Int32.self, count: 4)
  after[0] = 99
  #expect(after[0] == 99)
  #expect(arena.chunksAllocated == 1)
}

@Test func bumpAllocatorMarkRewindAndNestedScopes() {
  var arena = BumpAllocator(initialChunkBytes: 128, maxChunkBytes: 512)

  // Scope starting from completely empty allocator
  arena.withScope { a in
    let tmp = a.allocate(UInt64.self, count: 32)  // allocates chunk 0 (256B)
    tmp[0] = 7
    #expect(a.allocatedBytes == 256)
  }
  // Chunk stays warm, offset rewound to 0
  #expect(arena.chunksAllocated == 1)
  #expect(arena.allocatedBytes == 0)

  // Outer permanent allocation
  let perm = arena.allocate(Int32.self, count: 8)
  for i in 0..<8 { perm[i] = Int32(i) }
  let bytesBeforeScopes = arena.allocatedBytes

  // Nested scopes spanning multiple chunks
  arena.withScope { a in
    let s1 = a.allocate(UInt8.self, count: 200)
    s1[0] = 1
    let midBytes = a.allocatedBytes
    a.withScope { b in
      let s2 = b.allocate(UInt8.self, count: 600)
      s2[599] = 2
      #expect(b.chunksAllocated >= 2)
    }
    #expect(a.allocatedBytes == midBytes)
  }
  #expect(arena.allocatedBytes == bytesBeforeScopes)

  // Throwing inside withScope still rewinds
  struct DummyError: Error {}
  do {
    try arena.withScope { a throws(DummyError) in
      _ = a.allocate(UInt8.self, count: 300)
      throw DummyError()
    }
    Issue.record("expected DummyError")
  } catch {}
  #expect(arena.allocatedBytes == bytesBeforeScopes)

  // Permanent data intact
  for i in 0..<8 { #expect(perm[i] == Int32(i)) }
}

@Test func bumpArrayInPlaceGrowthAndFallbackCopy() {
  var arena = BumpAllocator(initialChunkBytes: 4096, maxChunkBytes: 8192)

  // 1. Growing while at tip of current chunk should expand IN PLACE (same base pointer!)
  var arr = BumpArray<Int32>(capacity: 8, in: &arena)
  let initialBase = arr.base!
  for i in 0..<100 {
    arr.append(Int32(i), in: &arena)
  }
  #expect(arr.count == 100)
  #expect(arr.base == initialBase, "expected zero-copy in-place growth while at chunk tip")
  for i in 0..<100 {
    #expect(arr[i] == Int32(i))
  }

  // 2. Pin something after `arr` so it cannot grow in place; verify fallback copies cleanly
  let blocker = arena.allocate(repeating: Int64(0x1234_5678), count: 4)
  let oldCap = arr.capacity
  for i in 100..<(oldCap + 50) {
    arr.append(Int32(i), in: &arena)
  }
  #expect(arr.base != initialBase, "expected relocation when blocked by another allocation")
  #expect(arr.count == oldCap + 50)
  for i in 0..<arr.count {
    #expect(arr[i] == Int32(i))
  }
  for i in 0..<4 {
    #expect(blocker[i] == 0x1234_5678)
  }
}

@Test func bumpArrayOperationsAndChunkBoundaryGrowth() {
  // Small chunks so growth crosses chunk boundaries multiple times
  var arena = BumpAllocator(initialChunkBytes: 64, maxChunkBytes: 256)
  var arr = BumpArray<Int32>()
  #expect(arr.isEmpty)

  for i in stride(from: 99, through: 0, by: -1) {
    arr.append(Int32(i), in: &arena)
  }
  #expect(arr.count == 100)
  #expect(arena.chunksAllocated >= 2)

  // Sort in place
  arr.sort { $0 < $1 }
  for i in 0..<100 {
    #expect(arr[unchecked: i] == Int32(i))
  }

  // Span & MutableSpan properties (plus withSpan / withMutableSpan helpers)
  let s = arr.span
  #expect(s.count == 100)
  #expect(s[0] == 0 && s[99] == 99)

  do {
    var ms = arr.mutableSpan
    ms[0] = 777
  }
  #expect(arr[0] == 777)

  arr.withSpan { span in
    #expect(span.count == 100)
    #expect(span[50] == 50)
  }

  arr.withMutableSpan { ms in
    ms[1] = 888
  }
  #expect(arr[1] == 888)

  // reserveRange & append(contentsOf:)
  let start = arr.reserveRange(3, in: &arena)
  arr[start] = 1000
  arr[start + 1] = 1001
  arr[start + 2] = 1002

  let extra: [Int32] = [2000, 2001, 2002]
  arr.append(contentsOf: extra.span, in: &arena)
  #expect(arr.count == 106)
  #expect(arr[100] == 1000 && arr[102] == 1002 && arr[105] == 2002)

  // removeAll keeps capacity
  let capBefore = arr.capacity
  arr.removeAll()
  #expect(arr.isEmpty)
  #expect(arr.capacity == capBefore)
}

@Test func bumpAllocatorZeroByteAndZeroSizeStruct() {
  var arena = BumpAllocator(initialChunkBytes: 64, maxChunkBytes: 256)

  // Zero-byte raw allocation does not allocate a chunk and stays aligned.
  let raw0 = arena.allocateRaw(byteCount: 0, alignment: 32)
  #expect(UInt(bitPattern: raw0) % 32 == 0)
  #expect(arena.chunksAllocated == 0)

  // Empty struct in Swift has size == 0, stride == 1; ensure allocation & BumpArray handle it cleanly.
  let buf = arena.allocate(EmptyTrivial.self, count: 10)
  #expect(buf.count == 10)

  var arr = BumpArray<EmptyTrivial>()
  for _ in 0..<32 {
    arr.append(EmptyTrivial(), in: &arena)
  }
  #expect(arr.count == 32)
  #expect(arr[0] == EmptyTrivial() && arr[31] == EmptyTrivial())
}

@Test func bumpAllocatorPerWorkerParallelUsage() {
  let threads = 4
  let tasks = 64

  var arenas = UniqueArray<BumpAllocator>(capacity: threads)
  for _ in 0..<threads {
    arenas.append(BumpAllocator(initialChunkBytes: 1024, maxChunkBytes: 4096))
  }

  struct SliceRef: BitwiseCopyable, @unchecked Sendable {
    var ptr: UnsafeBufferPointer<Int32>
  }
  var results = [SliceRef](repeating: SliceRef(ptr: UnsafeBufferPointer(start: nil, count: 0)), count: tasks)

  var arenasSpan = arenas.mutableSpan
  arenasSpan.withUnsafeMutableBufferPointer { arenaBuf in
    nonisolated(unsafe) let arenaBuf = arenaBuf
    results.parallelFill(count: tasks, threads: threads) { task, thread in
      let len = (task + 1) * 5
      let buf = arenaBuf[thread].allocate(Int32.self, count: len)
      for k in 0..<len {
        buf[k] = Int32(task * 1000 + k)
      }
      return SliceRef(ptr: UnsafeBufferPointer(buf))
    }
  }

  // Verify every slice produced across all workers is intact and stable
  for task in 0..<tasks {
    let slice = results[task].ptr
    #expect(slice.count == (task + 1) * 5)
    for k in 0..<slice.count {
      #expect(slice[k] == Int32(task * 1000 + k))
    }
  }

  // Reset all worker arenas for next frame
  for t in 0..<arenas.count {
    arenas[t].reset()
    #expect(arenas[t].allocatedBytes == 0)
  }
}

@Test func writerWorksWithArrayUniqueArrayAndBumpArray() {
  let path = Path { p in
    p.move(to: Point(10, 20))
    p.line(to: Point(80, 25))
    p.quad(to: Point(120, 90), control: Point(110, 40))
    p.cubic(
      to: Point(30, 110),
      control1: Point(100, 130),
      control2: Point(50, 140))
    p.arc(center: Point(40, 60), radius: 25, startAngle: .radians(0), endAngle: .pi(1.5))
    p.close()

    // Second subpath without explicit close
    p.move(to: Point(200, 10))
    p.line(to: Point(240, 10))
    p.line(to: Point(220, 50))
  }
  let transform = Affine.identity.translated(x: 5, y: -3).scaled(x: 1.5, y: 1.5)

  // 1. Path.writeLines into Array, UniqueArray, and BumpArray should match bit-for-bit
  let expected = path.breakIntoLines(transform: transform, tolerance: 0.1)
  #expect(!expected.isEmpty)

  var uniqueLines = UniqueArray<Line>(capacity: 64)
  path.writeLines(transform: transform, tolerance: 0.1, into: &uniqueLines)
  #expect(uniqueLines.count == expected.count)
  for i in 0..<expected.count {
    #expect(uniqueLines[i] == expected[i])
  }

  var arena = BumpAllocator(initialChunkBytes: 512, maxChunkBytes: 4096)
  let bumpLines = arena.buildArray(Line.self, capacity: 32) { writer in
    path.writeLines(transform: transform, tolerance: 0.1, into: &writer)
  }
  #expect(bumpLines.count == expected.count)
  for i in 0..<expected.count {
    #expect(bumpLines[i] == expected[i])
  }

  // 2. SubPath.writeLines into Array vs BumpArray
  var subArrayLines: [Line] = []
  var subBumpLines = BumpArray<Line>(capacity: 16, in: &arena)
  for sub in path.subPaths(transform: transform) {
    sub.writeLines(tolerance: 0.1, into: &subArrayLines)
    subBumpLines.withWriter(in: &arena) { writer in
      sub.writeLines(tolerance: 0.1, into: &writer)
    }
  }
  #expect(subArrayLines == expected)
  #expect(subBumpLines.count == expected.count)
  for i in 0..<expected.count {
    #expect(subBumpLines[i] == expected[i])
  }

  // 3. Curve.flatten into Array vs BumpArray
  let cubic = CubicBezierCurve(
    start: Point(0, 0), control1: Point(20, 80), control2: Point(60, -20), end: Point(100, 50))
  var arrayPts: [Point] = [cubic.start]
  cubic.flatten(into: &arrayPts, tolerance: 0.1)

  let bumpPts = arena.buildArray(Point.self, capacity: 16) { writer in
    writer.append(cubic.start)
    cubic.flatten(into: &writer, tolerance: 0.1)
  }
  #expect(bumpPts.count == arrayPts.count)
  for i in 0..<arrayPts.count {
    #expect(bumpPts[i] == arrayPts[i])
  }
}
