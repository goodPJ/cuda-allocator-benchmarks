// // check10_mt_overlap.cu
// // === Check 10: MT Alloc Overlap (Single Run) ===
// //
// // Purpose:
// //   Measure latency/overhead of cudaMallocFromPoolAsync under:
// //     1) Baseline: Single host thread dispatching to N streams.
// //     2) MT: N host threads dispatching to N streams (Parallel/Overlap).
// //
// // Build:
// //   nvcc -O3 -std=c++17 check10_mt_overlap.cu -o check10_mt_overlap -lpthread
// //
// // Usage:
// //   ./check10_mt_overlap <num_streams> <baseline|mt> [alloc_size_MB]
// //
// //   <mode> options:
// //     baseline : Single host thread loops over <num_streams> streams.
// //     mt       : <num_streams> host threads run in parallel (1 stream each).
// //   [alloc_size_MB]: Optional, default is 4 MB.
// //
// // Example for Profiling:
// //   ./check10_mt_overlap 16 mt 2  (16 threads, MT mode, 2MB allocs)

// #include <cuda_runtime.h>

// #include <atomic>
// #include <chrono>
// #include <cstdio>
// #include <cstdlib>
// #include <fstream>
// #include <iomanip>
// #include <iostream>
// #include <mutex>
// #include <string>
// #include <thread>
// #include <vector>

// static inline void ck(cudaError_t e, const char* msg) {
//   if (e != cudaSuccess) {
//     std::cerr << "[CUDA ERROR] " << msg << ": " << cudaGetErrorString(e) << "\n";
//     std::exit(1);
//   }
// }

// static inline uint64_t now_ns() {
//   return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
//              std::chrono::steady_clock::now().time_since_epoch())
//       .count();
// }

// void print_usage(const char* prog) {
//   std::cerr << "Usage: " << prog << " <num_streams> <baseline|mt> [alloc_size_MB]\n";
//   std::cerr << "Example: " << prog << " 16 mt 4\n";
// }

// int main(int argc, char** argv) {
//   if (argc < 3) {
//     print_usage(argv[0]);
//     return 1;
//   }

//   // --- Parse Arguments ---
//   const int stream_count = std::atoi(argv[1]);
//   const std::string mode_arg = argv[2];
  
//   // Optional 3rd arg: Allocation size in MB (default 4)
//   const size_t alloc_mb = (argc >= 4) ? std::atoi(argv[3]) : 4;
//   const size_t alloc_size = alloc_mb << 20; 

//   bool is_mt_mode = false;
//   if (mode_arg == "mt" || mode_arg == "1") {
//     is_mt_mode = true;
//   } else if (mode_arg == "baseline" || mode_arg == "base" || mode_arg == "0") {
//     is_mt_mode = false;
//   } else {
//     std::cerr << "Error: mode must be 'baseline' or 'mt'\n";
//     return 1;
//   }

//   // --- Parameters ---
//   const int allocs_per_stream = 100;
//   // Reserve enough for all streams to avoid dynamic pool expansion noise
//   const size_t reserve_bytes = (size_t)stream_count * allocs_per_stream * alloc_size * 1.05; 

//   int dev = 0;
//   ck(cudaSetDevice(dev), "cudaSetDevice");

//   std::cout << "=== Check 10: MT Alloc Overlap ===\n";
//   std::cout << "Config: Streams=" << stream_count 
//             << ", Mode=" << (is_mt_mode ? "MT (Parallel Threads)" : "Baseline (Single Thread)") 
//             << ", Size=" << alloc_mb << "MB"
//             << "\n";

//   // Create streams
//   std::vector<cudaStream_t> streams(stream_count);
//   for (int i = 0; i < stream_count; i++) {
//     ck(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking),
//        "cudaStreamCreateWithFlags");
//   }

//   // Create MemPool
//   cudaMemPool_t pool{};
//   cudaMemPoolProps props{};
//   props.allocType = cudaMemAllocationTypePinned;
//   props.handleTypes = cudaMemHandleTypeNone;
//   props.location.type = cudaMemLocationTypeDevice;
//   props.location.id = dev;
//   ck(cudaMemPoolCreate(&pool, &props), "cudaMemPoolCreate");
//   ck(cudaDeviceSetMemPool(dev, pool), "cudaDeviceSetMemPool");

//   // --- Prime the Pool ---
//   // Important to avoid allocation latency spikes during the measured phase
//   {
//     void* prime_ptr = nullptr;
//     // We try to reserve the rough working set size
//     ck(cudaMallocFromPoolAsync(&prime_ptr, reserve_bytes, pool, streams[0]),
//        "cudaMallocFromPoolAsync(prime)");
//     ck(cudaFreeAsync(prime_ptr, streams[0]), "cudaFreeAsync(prime)");
//     ck(cudaStreamSynchronize(streams[0]), "cudaStreamSynchronize(prime)");
//   }
//   std::cout << "Pool primed: " << (reserve_bytes >> 20) << " MB reserved.\n";

//   // --- Execution Data ---
//   std::vector<std::vector<void*>> ptrs(stream_count, std::vector<void*>(allocs_per_stream, nullptr));
//   double wall_ms = 0.0;
//   uint64_t t0 = 0, t1 = 0;

//   // ----------------------------------------------------------------
//   // CASE 1: Baseline (Single Thread -> N Streams)
//   // ----------------------------------------------------------------
//   if (!is_mt_mode) {
//     ck(cudaDeviceSynchronize(), "cudaDeviceSync(pre-base)");

//     t0 = now_ns();
    
//     // Single thread loops over all streams
//     for (int s = 0; s < stream_count; s++) {
//       for (int i = 0; i < allocs_per_stream; i++) {
//         ck(cudaMallocFromPoolAsync(&ptrs[s][i], alloc_size, pool, streams[s]),
//            "cudaMallocAsync(base)");
//       }
//     }
    
//     // Wait for all to finish
//     for (int s = 0; s < stream_count; s++) {
//       ck(cudaStreamSynchronize(streams[s]), "cudaStreamSync(base)");
//     }
//     t1 = now_ns();
//   }
//   // ----------------------------------------------------------------
//   // CASE 2: MT (N Threads -> N Streams)
//   // ----------------------------------------------------------------
//   else {
//     std::atomic<int> ready{0};
//     std::atomic<bool> go{false};
//     std::vector<std::thread> workers;
//     workers.reserve(stream_count);

//     for (int t = 0; t < stream_count; t++) {
//       workers.emplace_back([&, t]() {
//         ck(cudaSetDevice(dev), "cudaSetDevice(worker)");
        
//         ready.fetch_add(1, std::memory_order_release);
//         while (!go.load(std::memory_order_acquire)) {} // spin

//         // Thread t uses Stream t
//         for (int i = 0; i < allocs_per_stream; i++) {
//           ck(cudaMallocFromPoolAsync(&ptrs[t][i], alloc_size, pool, streams[t]),
//              "cudaMallocAsync(mt)");
//         }
//       });
//     }

//     while (ready.load(std::memory_order_acquire) != stream_count) {}
    
//     t0 = now_ns();
//     go.store(true, std::memory_order_release);

//     for (auto& th : workers) th.join();

//     // Wait for all to finish
//     for (int s = 0; s < stream_count; s++) {
//       ck(cudaStreamSynchronize(streams[s]), "cudaStreamSync(mt)");
//     }
//     t1 = now_ns();
//   }

//   wall_ms = double(t1 - t0) / 1e6;

//   // --- Cleanup (Free & Destroy) ---
//   for (int s = 0; s < stream_count; s++) {
//     for (int i = 0; i < allocs_per_stream; i++) {
//       ck(cudaFreeAsync(ptrs[s][i], streams[s]), "cudaFreeAsync");
//     }
//   }
//   for (int s = 0; s < stream_count; s++) {
//     ck(cudaStreamSynchronize(streams[s]), "cudaStreamSync(free)");
//   }

//   for (int s = 0; s < stream_count; s++) {
//     ck(cudaStreamDestroy(streams[s]), "cudaStreamDestroy");
//   }
//   ck(cudaMemPoolDestroy(pool), "cudaMemPoolDestroy");

//   // --- Stats & CSV ---
//   const int total_allocs = stream_count * allocs_per_stream;
//   const double avg_us = (wall_ms * 1000.0) / total_allocs;
//   const double ops_s = total_allocs / (wall_ms / 1000.0);

//   std::cout << "Results:\n"
//             << "  Mode: " << (is_mt_mode ? "MT" : "Baseline") << "\n"
//             << "  Wall Time: " << wall_ms << " ms\n"
//             << "  Avg Latency: " << avg_us << " us/alloc\n"
//             << "  Throughput: " << ops_s << " allocs/sec\n";

//   // Append to CSV
//   const std::string csv_name = "check10_results.csv";
//   bool file_exists = std::ifstream(csv_name).good();

//   std::ofstream ofs(csv_name, std::ios::app);
//   if (!file_exists) {
//     ofs << "mode,streams,alloc_mb,allocs_per_stream,total_allocs,wall_ms,avg_us_per_alloc,ops_per_s\n";
//   }

//   ofs << (is_mt_mode ? "mt" : "baseline") << ","
//       << stream_count << ","
//       << alloc_mb << ","
//       << allocs_per_stream << ","
//       << total_allocs << ","
//       << std::fixed << std::setprecision(6) << wall_ms << ","
//       << avg_us << ","
//       << ops_s << "\n";

//   std::cout << ">> Appended results to " << csv_name << "\n";

//   return 0;
// }
// check10_mt_overlap.cu
// === Check 10: Baseline Launch Throughput vs Device Completion ===
//
// Updates:
// 1) REMOVED internal GPU event timing (polluted by host).
// 2) Measures purely Host CPU Submission time (throughput) and End-to-End Sync time.
// 3) Uses ROUND-ROBIN submission across streams to create overlap pressure.
//
// Build:
//   nvcc -O3 -std=c++17 check10_mt_overlap.cu -o check10_mt_overlap
//
// Usage:
//   ./check10_mt_overlap <num_streams> [allocs_per_stream=100] [alloc_mb=4] [prime_iters=2]

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static inline void ck(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    std::cerr << "[CUDA ERROR] " << msg << ": " << cudaGetErrorString(e) << "\n";
    std::exit(1);
  }
}

static inline uint64_t now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0]
              << " <num_streams> [allocs_per_stream=100] [alloc_mb=4] [prime_iters=2]\n";
    return 1;
  }

  const int stream_count = std::atoi(argv[1]);
  const int allocs_per_stream = (argc >= 3) ? std::atoi(argv[2]) : 100;
  const size_t alloc_mb = (argc >= 4) ? (size_t)std::atoi(argv[3]) : 4;
  const int prime_iters = (argc >= 5) ? std::atoi(argv[4]) : 2;

  if (stream_count <= 0 || allocs_per_stream <= 0 || alloc_mb == 0) {
    std::cerr << "Invalid args.\n";
    return 1;
  }

  const size_t alloc_size = alloc_mb * 1024ull * 1024ull;
  const int total_allocs = stream_count * allocs_per_stream;

  const int dev = 0;
  ck(cudaSetDevice(dev), "cudaSetDevice");
  // Force context creation on main thread
  ck(cudaFree(0), "cudaFree(0)");

  std::cout << "=== Check 10: Host-Side Baseline Launch Throughput ===\n";
  std::cout << "Config: 1 CPU Thread -> " << stream_count << " Streams\n";
  std::cout << "Size: " << alloc_mb << " MB, allocs/stream=" << allocs_per_stream
            << " (total=" << total_allocs << ")\n";
  std::cout << "Prime iters: " << prime_iters << "\n";

  // Create streams
  std::vector<cudaStream_t> streams(stream_count);
  for (int i = 0; i < stream_count; i++) {
    ck(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking), "streamCreate");
  }

  // --- Priming: representative pattern (alloc/free chunks) ---
  {
    std::vector<void*> tmp(stream_count * 4, nullptr);
    for (int it = 0; it < prime_iters; it++) {
      // small burst per stream
      for (int s = 0; s < stream_count; s++) {
        for (int k = 0; k < 4; k++) {
          ck(cudaMallocAsync(&tmp[s * 4 + k], alloc_size, streams[s]), "prime mallocAsync");
        }
      }
      for (int s = 0; s < stream_count; s++) {
        for (int k = 0; k < 4; k++) {
          ck(cudaFreeAsync(tmp[s * 4 + k], streams[s]), "prime freeAsync");
        }
      }
      // Ensure prime completes before measurement
      for (int s = 0; s < stream_count; s++) {
        ck(cudaStreamSynchronize(streams[s]), "prime streamSync");
      }
    }
  }

  // Prepare ptr storage
  std::vector<std::vector<void*>> ptrs(stream_count,
                                       std::vector<void*>(allocs_per_stream, nullptr));

  // Global quiescence before timing
  ck(cudaDeviceSynchronize(), "sync_pre");

  // --- HOST submit timing window (no sync inside) ---
  const uint64_t t_submit0 = now_ns();

  // ROUND-ROBIN submission
  for (int i = 0; i < allocs_per_stream; i++) {
    for (int s = 0; s < stream_count; s++) {
      ck(cudaMallocAsync(&ptrs[s][i], alloc_size, streams[s]), "cudaMallocAsync");
    }
  }

  const uint64_t t_submit1 = now_ns();
  const double host_submit_ms = (t_submit1 - t_submit0) / 1e6;

  // End-to-end completion barrier (wait for GPU to actually finish)
  const uint64_t t_e2e0 = now_ns(); // Start waiting
  for (int s = 0; s < stream_count; s++) {
    ck(cudaStreamSynchronize(streams[s]), "streamSync");
  }
  const uint64_t t_e2e1 = now_ns(); // Finish waiting

  const double e2e_ms = (t_e2e1 - t_submit0) / 1e6;        // submit start -> completion
  const double sync_only_ms = (t_e2e1 - t_e2e0) / 1e6;     // just waiting part

  // --- Cleanup: free everything ---
  for (int i = 0; i < allocs_per_stream; i++) {
    for (int s = 0; s < stream_count; s++) {
      ck(cudaFreeAsync(ptrs[s][i], streams[s]), "cudaFreeAsync");
    }
  }
  ck(cudaDeviceSynchronize(), "sync_post");

  for (int s = 0; s < stream_count; s++) {
    ck(cudaStreamDestroy(streams[s]), "streamDestroy");
  }

  // --- Stats ---
  const double host_submit_us_per_alloc = (host_submit_ms * 1000.0) / total_allocs;
  const double e2e_us_per_alloc = (e2e_ms * 1000.0) / total_allocs;

  const double ops_s_submit = total_allocs / (host_submit_ms / 1000.0);
  const double ops_s_e2e = total_allocs / (e2e_ms / 1000.0);

  std::cout << "Results:\n"
            << "  Host submit:   " << host_submit_ms << " ms  ("
            << host_submit_us_per_alloc << " us/alloc), throughput=" << ops_s_submit << " alloc/s\n"
            << "  End-to-end:    " << e2e_ms << " ms  ("
            << e2e_us_per_alloc << " us/alloc), throughput=" << ops_s_e2e << " alloc/s\n"
            << "  Wait-only:     " << sync_only_ms << " ms\n";

  // CSV
  std::string csv_name = "check10_baseline_" + std::to_string(stream_count) + "streams.csv";
  const bool exists = std::ifstream(csv_name).good();
  std::ofstream ofs(csv_name, std::ios::app);
  if (!exists) {
    ofs << "streams,alloc_mb,allocs_per_stream,total_allocs,"
           "host_submit_ms,host_submit_us_per_alloc,ops_s_submit,"
           "e2e_ms,e2e_us_per_alloc,ops_s_e2e,wait_only_ms\n";
  }
  ofs << stream_count << "," << alloc_mb << "," << allocs_per_stream << "," << total_allocs << ","
      << host_submit_ms << "," << host_submit_us_per_alloc << "," << ops_s_submit << ","
      << e2e_ms << "," << e2e_us_per_alloc << "," << ops_s_e2e << ","
      << sync_only_ms << "\n";

  std::cout << ">> Saved to " << csv_name << "\n";
  return 0;
}