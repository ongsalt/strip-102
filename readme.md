## What is this
me want 2d renderer.

The algorithm is basically [vello cpu](https://github.com/linebender/vello/blob/main/sparse_strips/vello_cpu/) sparse strips.


## Benchmark
`tiger.svg` (`900×900` at 1×, `3600×3600` at 4×), 1000 iterations, portable release build (`make compile`), clear + render per frame, **all 227 fills + 78 strokes** (304 `nanosvg` ops).

### 1× (`900×900`)

| Renderer | Threads | avg | p50 | min | vs Cairo |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **sparse-strip** | MT (8) | **1.118 ms** | 1.110 ms | 0.944 ms | **9.7×** |
| **banded-scanline** | MT (8) | 1.612 ms | 1.528 ms | 1.290 ms | 6.7× |
| **sbir** | MT (8) | 1.669 ms | 1.658 ms | 1.321 ms | 6.5× |
| **sparse-strip** | ST (1) | **5.045 ms** | 4.981 ms | 4.852 ms | **2.16×** |
| **sbir** | ST (1) | 7.077 ms | 6.963 ms | 6.765 ms | 1.54× |
| **banded-scanline** | ST (1) | 8.422 ms | 8.388 ms | 8.209 ms | 1.29× |
| **Cairo** (`bench_cairo.c`, C `-O3` + `nanosvg`) | ST (1) | 10.876 ms | 10.740 ms | 10.306 ms | 1.0× |

### 4× (`3600×3600`, 52 MB RGBA8)

| Renderer | Threads | avg | p50 | min | vs Cairo |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **sparse-strip** | MT (8) | **10.151 ms** | 9.981 ms | 9.422 ms | **5.0×** |
| **sbir** | MT (8) | 10.397 ms | 10.120 ms | 8.854 ms | 4.8× |
| **banded-scanline** | MT (8) | 10.560 ms | 10.483 ms | 9.082 ms | 4.8× |
| **sparse-strip** | ST (1) | **21.251 ms** | 21.235 ms | 20.082 ms | **2.37×** |
| **sbir** | ST (1) | 31.905 ms | 31.400 ms | 28.287 ms | 1.58× |
| **Cairo** (`bench_cairo.c`, C `-O3` + `nanosvg`, ×200) | ST (1) | 50.371 ms | 49.817 ms | 47.352 ms | 1.0× |
| **banded-scanline** | ST (1) | 52.532 ms | 52.381 ms | 50.327 ms | 0.96× |

*Caveats: Cairo's image backend is single-threaded and resolves stroke self-intersections (for translucent strokes), while `strip102` currently feeds polyline-offset outlines directly into `nonZero` fill and doesn't yet support gradients/clips/blend modes in the rasterizer. On the flip side, Cairo/pixman uses runtime AVX2/SSE assembly while `make compile` targets portable SSE2.*

### Spec

```
CPU: AMD Ryzen 7 7730U (8 cores / 16 threads)
RAM: 16 GiB
OS: Fedora Linux 45 (Workstation Edition), kernel 7.3.6-300.fc45.x86_64
Swift version 6.4.3 (swift-6.4.3-RELEASE)
Target: x86_64-unknown-linux-gnu
```

## References
- [Spare strips](https://ethz.ch/content/dam/ethz/special-interest/infk/inst-pls/plf-dam/documents/StudentProjects/MasterTheses/2025-Laurenz-Thesis.pdf)
- [Flattening quadratic Béziers](https://raphlinus.github.io/graphics/curves/2019/12/23/flatten-quadbez.html)
- [Parallel vector graphics rasterization on CPU](https://gasiulis.name/parallel-rasterization-on-cpu/)
- [Fast cubic Bézier curve offsetting.
](https://gasiulis.name/cubic-curve-offsetting/)
- [The Scanline Sweeper: A Glyph Rendering Algorithm](https://www.youtube.com/watch?v=B9bztU1sTFA)


## Todo
- better stroke expansion
- better curve flattening
- lazy tile coverage computation?
- handle fill rule
- fast path for common shape
- blend mode: item/layer
- clip/mask/opacity/blend layer
