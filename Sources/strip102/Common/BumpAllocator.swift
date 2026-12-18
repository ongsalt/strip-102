// MARK: - Writer

/// Append-only sink for streaming output into either a standard `Array`, a `BumpArray`, or any
/// custom `~Copyable` buffer without allocating intermediate storage.
public protocol Writer<Element>: ~Copyable {
  associatedtype Element
  mutating func append(_ value: Element)
}

extension Array: Writer {}

extension UniqueArray: Writer where Element: Copyable {}

/// Chunked, pointer-stable bump allocator for trivial (`BitwiseCopyable`) frame and scratch data.
///
/// Memory is handed out sequentially from geometrically growing 64-byte-aligned chunks:
/// - Fast path is a single alignment + pointer bump (~3-4 ALU instructions).
/// - Earlier slices stay valid when the allocator grows (a new chunk is appended instead of moving).
/// - `reset()` rewinds to chunk 0 in O(1) while keeping allocated chunks warm across frames.
/// - `mark()` / `rewind(to:)` / `withScope` provide O(1) nested lifetimes for temporary scratch.
/// - Constraining allocations to `BitwiseCopyable` guarantees at compile time that nothing with
///   ARC references or a non-trivial `deinit` can leak when memory is reclaimed in bulk.
///
/// Single-owner per thread (no atomics on the hot path). Marked `@unchecked Sendable` so worker
/// pools can own one instance per thread; callers must not mutate the same allocator concurrently.
struct BumpAllocator: ~Copyable, @unchecked Sendable {
  static let defaultChunkAlignment = 64

  private struct Chunk {
    var base: UnsafeMutableRawPointer
    var capacity: Int
  }

  /// Saved position within a `BumpAllocator` for O(1) LIFO rewind.
  struct Mark: BitwiseCopyable, Equatable {
    fileprivate var chunkIndex: Int
    fileprivate var offset: Int
  }

  private var chunks: UnsafeMutablePointer<Chunk>? = nil
  private var chunkCount: Int = 0
  private var chunkCapacity: Int = 0
  private var currentChunk: Int = 0
  private var cursor: UInt = 0
  private var end: UInt = 0

  private let initialChunkBytes: Int
  private let maxChunkBytes: Int
  private var nextChunkBytes: Int

  init(initialChunkBytes: Int = 64 * 1024, maxChunkBytes: Int = 4 * 1024 * 1024) {
    precondition(initialChunkBytes > 0, "initialChunkBytes must be positive")
    precondition(maxChunkBytes >= initialChunkBytes, "maxChunkBytes must be >= initialChunkBytes")
    self.initialChunkBytes = initialChunkBytes
    self.maxChunkBytes = maxChunkBytes
    self.nextChunkBytes = initialChunkBytes
  }

  deinit {
    if let chunks {
      for i in 0..<chunkCount {
        chunks[i].base.deallocate()
      }
      chunks.deallocate()
    }
  }

  // MARK: - Diagnostics

  /// Number of backing chunks currently held by this allocator.
  var chunksAllocated: Int { chunkCount }

  /// Total capacity across all backing chunks, in bytes.
  var capacityBytes: Int {
    guard let chunks else { return 0 }
    var total = 0
    for i in 0..<chunkCount {
      total += chunks[i].capacity
    }
    return total
  }

  /// Approximate bytes currently in use (including alignment padding and tail slack of earlier chunks).
  var allocatedBytes: Int {
    guard let chunks, chunkCount > 0 else { return 0 }
    var total = 0
    for i in 0..<currentChunk {
      total += chunks[i].capacity
    }
    total += Int(cursor &- UInt(bitPattern: chunks[currentChunk].base))
    return total
  }

  // MARK: - Raw Allocation

  /// Allocates `byteCount` uninitialized bytes aligned to `alignment` (must be a power of 2).
  @inline(__always)
  mutating func allocateRaw(byteCount: Int, alignment: Int = 16) -> UnsafeMutableRawPointer {
    precondition(byteCount >= 0, "byteCount must be non-negative")
    precondition(
      alignment > 0 && (alignment & (alignment - 1)) == 0,
      "alignment must be a positive power of 2"
    )
    if byteCount == 0 {
      return UnsafeMutableRawPointer(bitPattern: alignment)!
    }

    let mask = UInt(alignment &- 1)
    let aligned = (cursor &+ mask) & ~mask
    let next = aligned &+ UInt(byteCount)
    if aligned >= cursor && next >= aligned && next <= end {
      cursor = next
      return UnsafeMutableRawPointer(bitPattern: aligned)!
    }

    return allocateSlow(byteCount: byteCount, alignment: alignment)
  }

  @inline(never)
  private mutating func allocateSlow(byteCount: Int, alignment: Int) -> UnsafeMutableRawPointer {
    let mask = UInt(alignment &- 1)

    // 1. Try reusing an already-allocated warm chunk after `currentChunk`.
    if let chunks, chunkCount > 0 {
      var idx = currentChunk + 1
      while idx < chunkCount {
        let base = UInt(bitPattern: chunks[idx].base)
        let chunkEnd = base &+ UInt(chunks[idx].capacity)
        let aligned = (base &+ mask) & ~mask
        let next = aligned &+ UInt(byteCount)
        if aligned >= base && next >= aligned && next <= chunkEnd {
          currentChunk = idx
          cursor = next
          end = chunkEnd
          return UnsafeMutableRawPointer(bitPattern: aligned)!
        }
        idx += 1
      }
    }

    // 2. Allocate a new chunk large enough for `byteCount` at `alignment`.
    let chunkAlign = max(Self.defaultChunkAlignment, alignment)
    let cap = max(nextChunkBytes, byteCount)
    nextChunkBytes =
      nextChunkBytes <= maxChunkBytes / 2 ? nextChunkBytes * 2 : maxChunkBytes

    let raw = UnsafeMutableRawPointer.allocate(byteCount: cap, alignment: chunkAlign)
    appendChunk(Chunk(base: raw, capacity: cap))

    let newIndex = chunkCount - 1
    let base = UInt(bitPattern: raw)
    currentChunk = newIndex
    cursor = base &+ UInt(byteCount)
    end = base &+ UInt(cap)
    return raw
  }

  private mutating func appendChunk(_ chunk: Chunk) {
    if chunkCount >= chunkCapacity {
      let newCap = max(chunkCapacity * 2, 8)
      let newPtr = UnsafeMutablePointer<Chunk>.allocate(capacity: newCap)
      if let old = chunks {
        if chunkCount > 0 {
          newPtr.moveInitialize(from: old, count: chunkCount)
        }
        old.deallocate()
      }
      chunks = newPtr
      chunkCapacity = newCap
    }
    (chunks! + chunkCount).initialize(to: chunk)
    chunkCount += 1
  }

  /// Attempts to extend an allocation in-place if it sits at the very tip of the current chunk.
  @inline(__always)
  mutating func tryGrowInPlace(
    base: UnsafeMutableRawPointer,
    oldByteCount: Int,
    newByteCount: Int
  ) -> Bool {
    guard let chunks, chunkCount > 0 else { return false }
    let chunkBase = UInt(bitPattern: chunks[currentChunk].base)
    let baseAddr = UInt(bitPattern: base)
    guard baseAddr >= chunkBase && baseAddr &+ UInt(oldByteCount) == cursor else {
      return false
    }
    let newEnd = baseAddr &+ UInt(newByteCount)
    guard newEnd >= baseAddr && newEnd <= end else { return false }
    cursor = newEnd
    return true
  }

  // MARK: - Typed Allocation

  /// Allocates an uninitialized buffer of `count` trivial elements.
  @inline(__always)
  mutating func allocate<T: BitwiseCopyable>(
    _ type: T.Type = T.self,
    count: Int,
    alignment: Int = MemoryLayout<T>.alignment
  ) -> UnsafeMutableBufferPointer<T> {
    precondition(count >= 0, "count must be non-negative")
    precondition(
      alignment >= MemoryLayout<T>.alignment,
      "alignment must be at least MemoryLayout<T>.alignment"
    )
    if count == 0 {
      return UnsafeMutableBufferPointer(start: nil, count: 0)
    }
    let (byteCount, overflow) = count.multipliedReportingOverflow(by: MemoryLayout<T>.stride)
    precondition(!overflow, "allocation byte count overflow")
    let raw = allocateRaw(byteCount: byteCount, alignment: alignment)
    let typed = raw.bindMemory(to: T.self, capacity: count)
    return UnsafeMutableBufferPointer(start: typed, count: count)
  }

  /// Allocates a zero-filled buffer of `count` trivial elements.
  @inline(__always)
  mutating func allocateZeroed<T: BitwiseCopyable>(
    _ type: T.Type = T.self,
    count: Int,
    alignment: Int = MemoryLayout<T>.alignment
  ) -> UnsafeMutableBufferPointer<T> {
    let buf = allocate(T.self, count: count, alignment: alignment)
    let byteCount = count * MemoryLayout<T>.stride
    if byteCount > 0, let base = buf.baseAddress {
      UnsafeMutableRawPointer(base).initializeMemory(as: UInt8.self, repeating: 0, count: byteCount)
    }
    return buf
  }

  /// Allocates a buffer of `count` elements initialized to `value`.
  @inline(__always)
  mutating func allocate<T: BitwiseCopyable>(
    repeating value: T,
    count: Int,
    alignment: Int = MemoryLayout<T>.alignment
  ) -> UnsafeMutableBufferPointer<T> {
    let buf = allocate(T.self, count: count, alignment: alignment)
    if count > 0 {
      buf.initialize(repeating: value)
    }
    return buf
  }

  /// Allocates a `BumpArray` backed by this allocator, fills it through a scoped `Writer`, and
  /// returns the finished array.
  @inline(__always)
  mutating func buildArray<Element: BitwiseCopyable, E: Error>(
    _ type: Element.Type = Element.self,
    capacity: Int = 0,
    _ body: (inout BumpArrayWriter<Element>) throws(E) -> Void
  ) throws(E) -> BumpArray<Element> {
    var array = BumpArray<Element>(capacity: capacity, in: &self)
    try array.withWriter(in: &self, body)
    return array
  }

  // MARK: - Scoped Rewind & Frame Reset

  /// Saves the current bump position so temporary allocations can be reclaimed via `rewind(to:)`.
  @inline(__always)
  func mark() -> Mark {
    guard let chunks, chunkCount > 0 else {
      return Mark(chunkIndex: 0, offset: 0)
    }
    let offset = Int(cursor &- UInt(bitPattern: chunks[currentChunk].base))
    return Mark(chunkIndex: currentChunk, offset: offset)
  }

  /// Rewinds the allocator to an earlier `Mark` in O(1), keeping allocated chunks warm.
  /// Any pointers allocated after `mark` are invalidated.
  @inline(__always)
  mutating func rewind(to mark: Mark) {
    guard let chunks, chunkCount > 0 else {
      precondition(mark.chunkIndex == 0 && mark.offset == 0, "invalid rewind mark")
      return
    }
    precondition(
      mark.chunkIndex >= 0 && mark.chunkIndex <= currentChunk,
      "cannot rewind forward or to an out-of-range chunk"
    )
    let chunk = chunks[mark.chunkIndex]
    let base = UInt(bitPattern: chunk.base)
    if mark.chunkIndex == currentChunk {
      let currentOffset = Int(cursor &- base)
      precondition(mark.offset >= 0 && mark.offset <= currentOffset, "cannot rewind forward")
    } else {
      precondition(mark.offset >= 0 && mark.offset <= chunk.capacity, "invalid rewind offset")
    }
    currentChunk = mark.chunkIndex
    cursor = base &+ UInt(mark.offset)
    end = base &+ UInt(chunk.capacity)
  }

  /// Runs `body` and rewinds all allocations made inside it when `body` exits.
  @inline(__always)
  mutating func withScope<R, E: Error>(
    _ body: (inout BumpAllocator) throws(E) -> R
  ) throws(E) -> R {
    let saved = mark()
    defer { rewind(to: saved) }
    return try body(&self)
  }

  /// Reclaims all allocations in O(1).
  /// When `keepingCapacity` is true (default), backing chunks stay allocated for the next frame.
  mutating func reset(keepingCapacity: Bool = true) {
    guard let chunks, chunkCount > 0 else { return }
    if keepingCapacity {
      currentChunk = 0
      let base = UInt(bitPattern: chunks[0].base)
      cursor = base
      end = base &+ UInt(chunks[0].capacity)
    } else {
      for i in 0..<chunkCount {
        chunks[i].base.deallocate()
      }
      chunkCount = 0
      currentChunk = 0
      cursor = 0
      end = 0
      nextChunkBytes = initialChunkBytes
    }
  }

  /// Reclaims all allocations and frees trailing excess chunks beyond `maxRetainedBytes`,
  /// always keeping at least chunk 0 (if allocated) warm.
  mutating func reset(maxRetainedBytes: Int) {
    precondition(maxRetainedBytes >= 0, "maxRetainedBytes must be non-negative")
    guard let chunks, chunkCount > 0 else { return }

    var kept = 0
    var retainedBytes = 0
    while kept < chunkCount {
      let cap = chunks[kept].capacity
      if kept > 0 && retainedBytes + cap > maxRetainedBytes {
        break
      }
      retainedBytes += cap
      kept += 1
    }

    for i in kept..<chunkCount {
      chunks[i].base.deallocate()
    }
    chunkCount = kept

    // Recompute next geometric chunk size from the retained chunks.
    var nextSize = initialChunkBytes
    for _ in 0..<kept {
      nextSize = nextSize <= maxChunkBytes / 2 ? nextSize * 2 : maxChunkBytes
    }
    nextChunkBytes = nextSize

    currentChunk = 0
    let base = UInt(bitPattern: chunks[0].base)
    cursor = base
    end = base &+ UInt(chunks[0].capacity)
  }
}

// MARK: - BumpArray

/// Non-owning growable contiguous array backed by a `BumpAllocator`.
///
/// Zero ARC overhead and `BitwiseCopyable`. When growing while sitting at the tip of the
/// allocator's current chunk, storage expands in-place with zero copying; otherwise it allocates
/// a new doubled slice from the allocator and copies elements over.
///
/// The array's storage is valid until the backing `BumpAllocator` is reset or rewound past it.
struct BumpArray<Element: BitwiseCopyable>: BitwiseCopyable {
  private(set) var base: UnsafeMutablePointer<Element>?
  private(set) var count: Int
  private(set) var capacity: Int

  @inline(__always)
  init() {
    self.base = nil
    self.count = 0
    self.capacity = 0
  }

  @inline(__always)
  init(capacity: Int, in arena: inout BumpAllocator) {
    if capacity > 0 {
      let buf = arena.allocate(Element.self, count: capacity)
      self.base = buf.baseAddress
      self.count = 0
      self.capacity = capacity
    } else {
      self.base = nil
      self.count = 0
      self.capacity = 0
    }
  }

  @inline(__always)
  var isEmpty: Bool { count == 0 }

  @inline(__always)
  var indices: Range<Int> { 0..<count }

  @inline(__always)
  var buffer: UnsafeMutableBufferPointer<Element> {
    UnsafeMutableBufferPointer(start: base, count: count)
  }

  @inline(__always)
  var immutableBuffer: UnsafeBufferPointer<Element> {
    UnsafeBufferPointer(start: base, count: count)
  }

  @inline(__always)
  var span: Span<Element> {
    @_lifetime(borrow self)
    borrowing get {
      let s = Span(_unsafeElements: UnsafeBufferPointer(start: base, count: count))
      return _overrideLifetime(s, borrowing: self)
    }
  }

  @inline(__always)
  var mutableSpan: MutableSpan<Element> {
    @_lifetime(&self)
    mutating get {
      let s = MutableSpan(_unsafeElements: UnsafeMutableBufferPointer(start: base, count: count))
      return _overrideLifetime(s, mutating: &self)
    }
  }

  @inline(__always)
  func withSpan<R, E: Error>(_ body: (Span<Element>) throws(E) -> R) throws(E) -> R {
    try body(span)
  }

  @inline(__always)
  mutating func withMutableSpan<R, E: Error>(
    _ body: (inout MutableSpan<Element>) throws(E) -> R
  ) throws(E) -> R {
    var ms = mutableSpan
    return try body(&ms)
  }

  @inline(__always)
  subscript(index: Int) -> Element {
    unsafeAddress {
      precondition(index >= 0 && index < count, "BumpArray index out of bounds")
      return UnsafePointer(base! + index)
    }
    unsafeMutableAddress {
      precondition(index >= 0 && index < count, "BumpArray index out of bounds")
      return base! + index
    }
  }

  @inline(__always)
  subscript(unchecked index: Int) -> Element {
    unsafeAddress { UnsafePointer(base! + index) }
    unsafeMutableAddress { base! + index }
  }

  @inline(__always)
  mutating func append(_ value: Element, in arena: inout BumpAllocator) {
    if count >= capacity {
      grow(toAtLeast: count + 1, in: &arena)
    }
    (base! + count).initialize(to: value)
    count += 1
  }

  @inline(__always)
  mutating func append(contentsOf source: Span<Element>, in arena: inout BumpAllocator) {
    let n = source.count
    guard n > 0 else { return }
    let start = reserveRange(n, in: &arena)
    source.withUnsafeBufferPointer { srcBuf in
      if let src = srcBuf.baseAddress {
        (base! + start).initialize(from: src, count: n)
      }
    }
  }

  @inline(__always)
  mutating func append(
    contentsOf source: UnsafeBufferPointer<Element>,
    in arena: inout BumpAllocator
  ) {
    let n = source.count
    guard n > 0, let src = source.baseAddress else { return }
    let start = reserveRange(n, in: &arena)
    (base! + start).initialize(from: src, count: n)
  }

  @inline(__always)
  mutating func reserveCapacity(_ minimumCapacity: Int, in arena: inout BumpAllocator) {
    if minimumCapacity > capacity {
      grow(toAtLeast: minimumCapacity, in: &arena)
    }
  }

  /// Advances `count` by `length` (growing if needed) and returns the start index of the
  /// newly reserved uninitialized range `start..<(start + length)`.
  @inline(__always)
  mutating func reserveRange(_ length: Int, in arena: inout BumpAllocator) -> Int {
    precondition(length >= 0, "length must be non-negative")
    let start = count
    let end = start + length
    if end > capacity {
      grow(toAtLeast: end, in: &arena)
    }
    count = end
    return start
  }

  /// Clears elements while keeping the current backing slice for reuse within the same arena scope.
  @inline(__always)
  mutating func removeAll() {
    count = 0
  }

  /// Shrinks `count` to `newCount` without releasing backing capacity.
  @inline(__always)
  mutating func truncate(to newCount: Int) {
    precondition(newCount >= 0 && newCount <= count, "truncate count out of bounds")
    count = newCount
  }

  /// Borrows `arena` for the duration of `body` so `self` can be passed to any API accepting
  /// `inout some Writer<Element> & ~Copyable`.
  @inline(__always)
  mutating func withWriter<R, E: Error>(
    in arena: inout BumpAllocator,
    _ body: (inout BumpArrayWriter<Element>) throws(E) -> R
  ) throws(E) -> R {
    try withUnsafeMutablePointer(to: &arena) { arenaPtr throws(E) in
      var writer = BumpArrayWriter(array: self, arena: arenaPtr)
      defer { self = writer.array }
      return try body(&writer)
    }
  }

  /// Sorts elements in place.
  @inline(__always)
  mutating func sort(by areInIncreasingOrder: (Element, Element) throws -> Bool) rethrows {
    var buf = buffer
    try buf.sort(by: areInIncreasingOrder)
  }

  @inline(never)
  private mutating func grow(toAtLeast needed: Int, in arena: inout BumpAllocator) {
    var newCap = capacity == 0 ? 16 : capacity * 2
    while newCap < needed { newCap *= 2 }

    let stride = MemoryLayout<Element>.stride
    if stride == 0 {
      let buf = arena.allocate(Element.self, count: newCap)
      base = buf.baseAddress
      capacity = newCap
      return
    }

    if let oldBase = base, capacity > 0 {
      let (oldBytes, oldOverflow) = capacity.multipliedReportingOverflow(by: stride)
      let (newBytes, newOverflow) = newCap.multipliedReportingOverflow(by: stride)
      if !oldOverflow && !newOverflow
        && arena.tryGrowInPlace(
          base: UnsafeMutableRawPointer(oldBase),
          oldByteCount: oldBytes,
          newByteCount: newBytes
        )
      {
        capacity = newCap
        return
      }
    }

    let newBuf = arena.allocate(Element.self, count: newCap)
    if let oldBase = base, count > 0 {
      newBuf.baseAddress!.initialize(from: oldBase, count: count)
    }
    base = newBuf.baseAddress
    capacity = newCap
  }
}

/// Scoped `Writer` adapter pairing a `BumpArray` with its backing `BumpAllocator`.
struct BumpArrayWriter<Element: BitwiseCopyable>: ~Copyable, Writer {
  fileprivate var array: BumpArray<Element>
  private let arena: UnsafeMutablePointer<BumpAllocator>

  @inline(__always)
  fileprivate init(array: BumpArray<Element>, arena: UnsafeMutablePointer<BumpAllocator>) {
    self.array = array
    self.arena = arena
  }

  @inline(__always)
  mutating func append(_ value: Element) {
    array.append(value, in: &arena.pointee)
  }
}
