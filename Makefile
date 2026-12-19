compile:
	swift build --package-path Demo -c release -Xswiftc -g

compile_unchecked:
	swift build --package-path Demo -c release -Xswiftc -g -Xswiftc -Ounchecked

# tuned for the host CPU (e.g. AVX2 + FMA on x86-64, full NEON/RDMA on arm64); not portable
NATIVE_FLAGS = -Xswiftc -target-cpu -Xswiftc native -Xcc -march=native

compile_native:
	swift build --package-path Demo -c release -Xswiftc -g $(NATIVE_FLAGS)

ALGOS = sbir sparse-strip banded-scanline

bench_compare: compile
	@for f in $(ALGOS); do echo "== $$f MT 1x"; Demo/.build/release/Demo tiger.svg --bench --fill $$f | head -n 2; done
	@for f in $(ALGOS); do echo "== $$f ST 1x"; Demo/.build/release/Demo tiger.svg --bench --fill $$f --threads 1 | head -n 2; done

bench_compare_native: compile_native
	@for f in $(ALGOS); do echo "== $$f MT 1x"; Demo/.build/release/Demo tiger.svg --bench --fill $$f | head -n 2; done
	@for f in $(ALGOS); do echo "== $$f ST 1x"; Demo/.build/release/Demo tiger.svg --bench --fill $$f --threads 1 | head -n 2; done

compile_cairo:
	@mkdir -p .build
	gcc -O3 bench_cairo.c -o .build/bench_cairo $$(pkg-config --cflags --libs cairo) -lm

bench_cairo: compile_cairo
	.build/bench_cairo tiger.svg 1.0 1000

bench: compile
	perf record -o perf/sparse-strip.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill sparse-strip
	perf record -o perf/banded.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill banded-scanline
	perf record -o perf/scanline.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench

bench_st: compile
	perf record -o perf/sparse-strip_st.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill sparse-strip --threads 1
	perf record -o perf/banded_st.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill banded-scanline --threads 1
