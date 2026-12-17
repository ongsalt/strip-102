compile:
	swift build --package-path Demo -c release -Xswiftc -g

compile_unchecked:
	swift build --package-path Demo -c release -Xswiftc -g -Xswiftc -Ounchecked

bench: compile
	perf record -o perf/sparse-strip.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill sparse-strip
	perf record -o perf/banded.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill banded-scanline
	perf record -o perf/scanline.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench

bench_st_nc: compile
	perf record -o perf/sparse-strip_st-nc.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill sparse-strip --threads 1 --no-cache
	perf record -o perf/banded_st-nc.data --call-graph dwarf Demo/.build/release/Demo tiger.svg --bench --fill banded-scanline --threads 1 --no-cache
