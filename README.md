# CUDA Allocator Benchmarks

This suite compares `cudaMalloc`, `cudaMallocAsync`, and explicit CUDA memory pools. Its 15 microbenchmarks measure allocation latency, memory retention and fragmentation, and throughput across CUDA streams and host threads.

Research artifacts for [Quantitative Characterization of Host-Initiated CUDA Memory Allocators: Performance, Fragmentation, and Concurrency Trade-offs](https://doi.org/10.1109/IPDPSW71298.2026.00026) by Xun Jia and Shuangshuang Jin, IEEE IPDPSW 2026, pp. 157–166.

## Build and run

Use Linux with Bash, CMake 3.20 or newer, the CUDA Toolkit (`nvcc`), and a compatible host compiler. Checks 09 and 10 build in C++20 mode. Check 09 uses `std::barrier`. Running the suite requires an NVIDIA GPU and driver with CUDA memory pool support.

The following commands build all targets and run a small first test. The build and first test were verified on an NVIDIA RTX A4000 with CUDA 12.9, GCC 13.3, and CMake 4.1.2.

```bash
git clone https://github.com/goodPJ/cuda-allocator-benchmarks.git
cd cuda-allocator-benchmarks
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
./build/check01_lazy_vs_eager
```

Check 01 prints the time to write 64 MiB for the first time after each type of allocation. Look for `Legacy Kernel Time` and `Async Kernel Time` in milliseconds. These timings cover the kernel, excluding the preceding allocation call.

- **GPU architecture.** [CMakeLists.txt](CMakeLists.txt) sets `CMAKE_CUDA_ARCHITECTURES` to `86` (compute capability 8.6). To target a different architecture, edit that line before configuring. The current setting overrides a command-line `-D` value.
- **CUDA installation.** If CMake cannot find `nvcc`, add `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc` to the first CMake command, adjusting the path for your installation.
- **GPU selection.** The tests use the first visible GPU. For example, run `CUDA_VISIBLE_DEVICES=1 ./build/check01_lazy_vs_eager` to select GPU 1.

## Choose a benchmark

Run commands from the repository root. Each executable has the same name as its CUDA source file without the `.cu` extension. To build just one target after configuring, use `cmake --build build --target check06_pool_efficiency`.

**Run the memory pressure tests on an idle GPU.** Checks 03 and 05 increase allocation sizes until a request fails. The check 08 variants deliberately exhaust available memory before probing which requests still fit.

| Executable in `build/` | What it measures |
| --- | --- |
| `check01_lazy_vs_eager` | First write to a buffer after legacy or pool allocation |
| `check02_memory_safety` | Whether a subsequent allocation reuses an address or retains a previously written marker |
| `check03_host` | Host allocation latency across request sizes |
| `check03_baseline_device` | CUDA event timing for pool allocations across request sizes |
| `check04_jitter` | Variation in latency across repeated allocations |
| `check05_batch_perf` | Throughput for batches of allocations followed by frees |
| `check06_pool_efficiency` | Reserved and used memory as default and custom pools fill and drain |
| `check07_hostage_pinning` | Memory retained after trimming a pool with one 1 MiB allocation still live |
| `check08_hole_drill` | Allocation success after freeing large blocks interleaved with small live blocks |
| `check08_hole_drill_extreme` | The same pattern with 64 KiB requests rounded up to the allocation granularity |
| `check08_hole_drill_legacy` | The fragmentation experiment with legacy `cudaMalloc` |
| `check08_hypo` | The pool experiment with a zero release threshold |
| `check09_cross_stream` | Address reuse after another stream frees an allocation |
| `check10_mt_overlap` | One host thread submitting allocations across several streams |
| `check11_scalability_isolation` | One stream per host thread, using a shared pool or a separate pool per thread |

The included `./make build` script also builds the suite. Use `./make run check06_pool_efficiency` for a check without arguments. For a complete run, invoke the binaries individually. The current `./make run all` skips checks 04 and 08 extreme and omits required arguments for checks 10 and 11.

## Inspect pool memory

```bash
./build/check06_pool_efficiency
head -n 5 data/check06.csv
```

Check 06 writes its results directly to CSV. Compare `reserved_after_op_bytes` with `used_after_op_bytes` during the drain phase. Their difference gives the bytes the pool still holds beyond its live allocations. The `pool_type` column distinguishes the default pool with a zero release threshold from a custom pool configured to retain memory.

## Compare concurrency modes

The following small runs each submit 64 allocations of 1 MiB. Check 10 uses one host thread and two streams. Check 11 uses two host threads in one process, each with its own stream.

```bash
# Streams, allocations per stream, size in MiB, optional warm-up iterations
./build/check10_mt_overlap 2 32 1

# Threads, pool mode, allocations per thread, size in MiB
./build/check11_scalability_isolation 2 shared 32 1
./build/check11_scalability_isolation 2 distinct 32 1
```

Compare host submission time with end-to-end time, which includes waiting for the GPU to finish. The two check 11 runs change only whether the threads share a CUDA memory pool.

For a sweep over 1, 2, 4, and 8 streams or threads, choose one script. The largest default case requests 15,680 MiB before runtime and pool overhead. Adjust `THREADS`, `ALLOCS_PER_STREAM`, `ALLOCS_PER_THREAD`, and `ALLOC_MB` in the script to fit your GPU.

```bash
# Collect timings without a profiler
./run_concurrency_pure.sh

# Collect CUDA and OS runtime traces with NVIDIA Nsight Systems (requires nsys)
./run_concurrency_tests.sh
```

## Output files

| Run | Output |
| --- | --- |
| Checks 01, 02, 04 | Terminal only |
| Checks 03, 05–09 | CSV files under `data/`, replaced on each run |
| Checks 10 and 11 run directly | Append to `check10_*.csv` and `check11_*.csv` in the working directory |
| Concurrency sweeps | CSV files in `data/check10/` and `data/check11/`. The profiled sweep also writes `data/nsys_reports/`. |

Save previous sweep results before rerunning either script. Both scripts use the same CSV destinations, and the profiler overwrites reports with matching names.

## License

[MIT](LICENSE)
