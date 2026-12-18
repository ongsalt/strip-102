import Foundation
import Testing
@testable import strip102

@Test func surfaceIntoImageZeroCopyAndSnapshotIndependence() {
  var surface = Surface(width: 8, height: 6, stride: 12)
  surface.clear(to: .red)
  let redPixel = Color.red.storage(in: surface.colorSpace)
  let bluePixel = Color.blue.storage(in: surface.colorSpace)

  // Snapshot copies pixels and stays unchanged when surface is mutated later.
  let snap = surface.snapshot()
  #expect(snap.width == 8 && snap.height == 6 && snap.stride == 8)
  #expect(snap.colorSpace == .srgb)
  #expect(snap.isOpaque)
  #expect(snap[0, 0] == redPixel && snap[7, 5] == redPixel)

  surface.clear(to: .blue)
  #expect(snap[0, 0] == redPixel)

  // intoImage moves the exact backing pointer with zero copy.
  let originalPtr = UnsafePointer(surface.pixels.baseAddress!)
  let moved = surface.intoImage()
  #expect(moved.baseAddress == originalPtr)
  #expect(moved.width == 8 && moved.height == 6 && moved.stride == 12)
  #expect(moved.colorSpace == .srgb)
  #expect(moved.isOpaque)
  #expect(moved[3, 2] == bluePixel)
}

@Test func imageRgba8PremultiplyAndOpacityDetection() {
  // 2x2 image with padded strideBytes (12 bytes per row instead of 8):
  // (0,0): opaque white      (255, 255, 255, 255)
  // (1,0): half-alpha red    (255,   0,   0, 128) -> premul ~(128, 0, 0, 128)
  // (0,1): transparent green (  0, 255,   0,   0) -> premul (0, 0, 0, 0)
  // (1,1): opaque blue       (  0,   0, 255, 255)
  let bytes: [UInt8] = [
    255, 255, 255, 255,   255, 0, 0, 128,   99, 99, 99, 99,
      0, 255,   0,   0,     0, 0, 255, 255, 88, 88, 88, 88,
  ]

  let straight = Image(rgba8: bytes.span, width: 2, height: 2, strideBytes: 12, alphaMode: .straight)
  #expect(!straight.isOpaque)
  #expect(unpack(straight[0, 0]) == PixelF(255, 255, 255, 255))
  #expect(abs(unpack(straight[1, 0]).x - 128) <= 0.5)
  #expect(unpack(straight[1, 0]).y == 0)
  #expect(unpack(straight[1, 0]).w == 128)
  #expect(unpack(straight[0, 1]) == .zero)
  #expect(unpack(straight[1, 1]) == PixelF(0, 0, 255, 255))

  // Premultiplied mode preserves RGB as-is
  let premulBytes: [UInt8] = [
    100, 50, 25, 255,  200, 100, 50, 255,
  ]
  let premul = Image(rgba8: premulBytes.span, width: 2, height: 1, alphaMode: .premultiplied)
  #expect(premul.isOpaque)
  #expect(unpack(premul[0, 0]) == PixelF(100, 50, 25, 255))
  #expect(unpack(premul[1, 0]) == PixelF(200, 100, 50, 255))
}

@Test func imageZeroCopyCroppingAndCopyToSurface() {
  // 4x4 image: left half transparent, right half opaque colors
  let surface = Surface(width: 4, height: 4)
  let c0 = Color.orange.storage
  let c1 = Color.teal.storage
  for y in 0..<4 {
    for x in 2..<4 {
      surface.pixels[y * 4 + x] = (x + y) % 2 == 0 ? c0 : c1
    }
  }

  let full = surface.intoImage()
  #expect(!full.isOpaque)

  // Crop to the opaque right half (x=2, y=1, 2x3)
  let crop = full.cropped(x: 2, y: 1, width: 2, height: 3)
  #expect(crop.baseAddress == full.baseAddress + 1 * full.stride + 2)
  #expect(crop.width == 2 && crop.height == 3 && crop.stride == 4)
  #expect(crop.isOpaque)

  for y in 0..<3 {
    let r = crop.row(y)
    #expect(r.count == 2)
    for x in 0..<2 {
      #expect(r[x] == full[x + 2, y + 1])
      #expect(crop[x, y] == full[x + 2, y + 1])
    }
  }

  // Nested crop inherits isOpaque == true
  let nested = crop.cropped(x: 1, y: 1, width: 1, height: 2)
  #expect(nested.isOpaque)
  #expect(nested[0, 0] == full[3, 2])
  #expect(nested[0, 1] == full[3, 3])

  // copyToSurface packs tightly (stride == width)
  let copiedSurf = crop.copyToSurface()
  #expect(copiedSurf.width == 2 && copiedSurf.height == 3 && copiedSurf.stride == 2)
  for y in 0..<3 {
    for x in 0..<2 {
      #expect(copiedSurf.pixels[y * 2 + x] == crop[x, y])
    }
  }
}

#if ImageIO
@Test func imagePngSaveAndLoadRoundTrip() throws {
  let tmpDir = FileManager.default.temporaryDirectory
  let tmpPath = tmpDir.appendingPathComponent("strip102_image_roundtrip_\(UUID().uuidString).png").path

  // Build a 6x6 image, crop 4x3 out of the middle, save, then reload from file & memory.
  let surface = Surface(width: 6, height: 6)
  for y in 0..<6 {
    for x in 0..<6 {
      let c = Color(
        red: Float(x) / 5.0,
        green: Float(y) / 5.0,
        blue: 0.4,
        alpha: (x == 1 && y == 1) ? 0.5 : 1.0)
      surface.pixels[y * 6 + x] = c.storage
    }
  }
  let full = surface.intoImage()
  let crop = full.cropped(x: 1, y: 1, width: 4, height: 3)
  try crop.save(to: tmpPath)
  defer { try? FileManager.default.removeItem(atPath: tmpPath) }

  let loaded = try Image(contentsOfFile: tmpPath)
  #expect(loaded.width == 4 && loaded.height == 3)
  #expect(!loaded.isOpaque)

  for y in 0..<3 {
    for x in 0..<4 {
      let a = unpack(crop[x, y])
      let b = unpack(loaded[x, y])
      #expect(abs(a.x - b.x) <= 2.0)
      #expect(abs(a.y - b.y) <= 2.0)
      #expect(abs(a.z - b.z) <= 2.0)
      #expect(abs(a.w - b.w) <= 1.0)
    }
  }

  // Also test decoding from memory
  let fileBytes = Array(try Data(contentsOf: URL(fileURLWithPath: tmpPath)))
  let fromMem = try Image(encodedBytes: fileBytes.span)
  #expect(fromMem.width == 4 && fromMem.height == 3)
  for y in 0..<3 {
    for x in 0..<4 {
      #expect(fromMem[x, y] == loaded[x, y])
    }
  }

  // Non-existent path throws ImageReadError
  let missingPath = tmpDir.appendingPathComponent("strip102_missing_\(UUID().uuidString).png").path
  #expect(throws: ImageReadError.self) {
    _ = try Image(contentsOfFile: missingPath)
  }
}
#endif

@Test func imageConcurrentReadAcrossWorkers() {
  var surface = Surface(width: 16, height: 16, colorSpace: .displayP3)
  surface.clear(to: .purple)
  let image = surface.intoImage()
  #expect(image.colorSpace == .displayP3)
  let expected = Color.purple.storage(in: .displayP3)

  var mismatches = [Int](repeating: 0, count: 4)
  mismatches.parallelFill(count: 4, threads: 4) { _, _ in
    var bad = 0
    for y in 0..<image.height {
      let row = image.row(y)
      for x in 0..<row.count {
        if row[x] != expected { bad += 1 }
      }
    }
    return bad
  }
  #expect(mismatches == [0, 0, 0, 0])
}
