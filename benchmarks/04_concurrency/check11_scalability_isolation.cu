// // check11_scalability_isolation.cu
// // === Check 11: Scalability & Isolation (Single Run) ===
// //
// // Build:
// //   nvcc -O3 -std=c++17 check11_scalability_isolation.cu -o check11_scalability_isolation -lpthread
// //
// // Usage:
// //   ./check11_scalability_isolation <num_threads> <mode> [alloc_size_MB]
// //
// //   <mode> options:
// //     shared   : All threads use the same default cudaMemPool (contention expected).
// //     distinct : Each thread creates and uses its own cudaMemPool (isolation expected).
// //   [alloc_size_MB]: Optional, default is 4 MB.
// //
// // Example:
// //   ./check11_scalability_isolation 16 shared 4

// #include <cuda_runtime.h>

// #include <atomic>
// #include <chrono>
// #include <cstdio>
// #include <cstdlib>
// #include <fstream>
// #include <iomanip>
// #include <iostream>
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

// struct Row {
//   std::string mode;
//   int threads = 0;
//   int allocs_per_thread = 0;
//   size_t alloc_size_bytes = 0;
//   int total_allocs = 0;
//   double wall_ms = 0.0;
//   double avg_us_per_alloc = 0.0;
//   double ops_per_s = 0.0;
// };

// void print_usage(const char* prog) {
//   std::cerr << "Usage: " << prog << " <num_threads> <shared|distinct> [alloc_size_MB]\n";
//   std::cerr << "Example: " << prog << " 16 shared 4\n";
// }

// int main(int argc, char** argv) {
//   if (argc < 3) {
//     print_usage(argv[0]);
//     return 1;
//   }

//   // --- Parse Arguments ---
//   const int threads = std::atoi(argv[1]);
//   const std::string mode_arg = argv[2];
  
//   // Optional 3rd arg: Allocation size in MB (default 4)
//   const size_t alloc_mb = (argc >= 4) ? std::atoi(argv[3]) : 4;
//   const size_t alloc_size = alloc_mb << 20; 

//   bool distinct_pool = false;
//   if (mode_arg == "distinct" || mode_arg == "1") {
//     distinct_pool = true;
//   } else if (mode_arg == "shared" || mode_arg == "0") {
//     distinct_pool = false;
//   } else {
//     std::cerr << "Error: mode must be 'shared' or 'distinct'\n";
//     return 1;
//   }

//   // --- Parameters ---
//   const int allocs_per_thread = 100;
//   const bool do_free = true;
//   const int dev = 0;

//   ck(cudaSetDevice(dev), "cudaSetDevice");

//   // Output header info
//   std::cout << "=== Check 11: Scalability & Isolation ===\n";
//   std::cout << "Configuration: Threads=" << threads 
//             << ", Mode=" << (distinct_pool ? "Distinct (Isolated)" : "Shared (Contended)") 
//             << ", Size=" << alloc_mb << "MB"
//             << "\n";

//   // Create Streams (one per thread)
//   std::vector<cudaStream_t> streams(threads);
//   for (int i = 0; i < threads; i++) {
//     ck(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking),
//        "cudaStreamCreateWithFlags");
//   }

//   // Pool Properties
//   cudaMemPoolProps props{};
//   props.allocType = cudaMemAllocationTypePinned;
//   props.handleTypes = cudaMemHandleTypeNone;
//   props.location.type = cudaMemLocationTypeDevice;
//   props.location.id = dev;

//   // --- Setup Pools ---
//   // If distinct: create 'threads' pools.
//   std::vector<cudaMemPool_t> pools;
//   if (distinct_pool) {
//     pools.resize(threads, nullptr);
//     for (int t = 0; t < threads; t++) {
//       ck(cudaMemPoolCreate(&pools[t], &props), "cudaMemPoolCreate(per-thread)");
//     }
//   }

//   // --- Run Test ---
//   std::vector<std::vector<void*>> ptrs(threads, std::vector<void*>(allocs_per_thread, nullptr));
  
//   std::atomic<int> ready{0};
//   std::atomic<bool> go{false};
  
//   std::vector<std::thread> workers;
//   workers.reserve(threads);

//   uint64_t t0 = 0, t1 = 0;

//   for (int t = 0; t < threads; t++) {
//     workers.emplace_back([&, t]() {
//       ck(cudaSetDevice(dev), "cudaSetDevice(worker)");
      
//       // Sync point 1: Ready
//       ready.fetch_add(1, std::memory_order_release);
//       while (!go.load(std::memory_order_acquire)) {}

//       if (!distinct_pool) {
//         // Shared: cudaMallocAsync on default pool (stream-ordered)
//         for (int i = 0; i < allocs_per_thread; i++) {
//           ck(cudaMallocAsync(&ptrs[t][i], alloc_size, streams[t]),
//              "cudaMallocAsync(shared)");
//         }
//       } else {
//         // Distinct: cudaMallocFromPoolAsync using thread-local pool
//         for (int i = 0; i < allocs_per_thread; i++) {
//           ck(cudaMallocFromPoolAsync(&ptrs[t][i], alloc_size, pools[t], streams[t]),
//              "cudaMallocFromPoolAsync(distinct)");
//         }
//       }
//     });
//   }

//   // Main thread trigger
//   while (ready.load(std::memory_order_acquire) != threads) {}
  
//   t0 = now_ns();
//   go.store(true, std::memory_order_release);

//   for (auto& th : workers) th.join();

//   // Wait for allocations to actually happen on GPU
//   for (int t = 0; t < threads; t++) {
//     ck(cudaStreamSynchronize(streams[t]), "cudaStreamSynchronize(alloc)");
//   }

//   // --- Free Phase ---
//   if (do_free) {
//     for (int t = 0; t < threads; t++) {
//       for (int i = 0; i < allocs_per_thread; i++) {
//         ck(cudaFreeAsync(ptrs[t][i], streams[t]), "cudaFreeAsync");
//       }
//     }
//     for (int t = 0; t < threads; t++) {
//       ck(cudaStreamSynchronize(streams[t]), "cudaStreamSynchronize(free)");
//     }
//   }

//   t1 = now_ns();

//   // --- Cleanup ---
//   if (distinct_pool) {
//     for (int t = 0; t < threads; t++) {
//       ck(cudaMemPoolDestroy(pools[t]), "cudaMemPoolDestroy");
//     }
//   }
//   for (auto& s : streams) {
//     ck(cudaStreamDestroy(s), "cudaStreamDestroy");
//   }

//   // --- Calculate Metrics ---
//   const int total_allocs = threads * allocs_per_thread;
//   const double wall_ms = double(t1 - t0) / 1e6;
//   const double avg_us = (wall_ms * 1000.0) / double(total_allocs);
//   const double ops_s = double(total_allocs) / (wall_ms / 1000.0);

//   // --- Report ---
//   std::cout << "Results:\n"
//             << "  Wall Time: " << wall_ms << " ms\n"
//             << "  Avg Latency: " << avg_us << " us/alloc\n"
//             << "  Throughput: " << ops_s << " allocs/sec\n";

//   // --- Append to CSV ---
//   const std::string csv_name = "check11_results.csv";
//   bool file_exists = std::ifstream(csv_name).good();
  
//   std::ofstream ofs(csv_name, std::ios::app);
//   if (!file_exists) {
//     ofs << "mode,threads,alloc_mb,allocs_per_thread,total_allocs,wall_ms,avg_us_per_alloc,ops_per_s\n";
//   }
  
//   ofs << (distinct_pool ? "distinct_pool" : "shared_pool") << ","
//       << threads << ","
//       << alloc_mb << ","
//       << allocs_per_thread << ","
//       << total_allocs << ","
//       << std::fixed << std::setprecision(6) << wall_ms << ","
//       << avg_us << ","
//       << ops_s << "\n";

//   std::cout << ">> Appended results to " << csv_name << "\n";

//   return 0;
// }
// check11_scalability_isolation.cu
// === Check 11: Scalability & Isolation (Shared vs Distinct Pools) ===
//
// Updates:
// 1) REMOVED all GPU-side events (ev_start/stop) to eliminate overhead.
// 2) METRICS:
//    - Host Submit Wall: Time from (Go) to (Last Thread Finished Submit).
//      Measures pure Driver-side Contention.
//    - E2E Sync Wall: Time from (Go) to (Last Thread StreamSync).
//      Measures System Throughput (Driver + GPU Exec).
//
// Build:
//   nvcc -O3 -std=c++17 check11_scalability_isolation.cu -o check11_scalability_isolation -lpthread
//
// Usage:
//   ./check11_scalability_isolation <num_threads> <shared|distinct> [allocs_per_thread=50] [alloc_mb=4]

#include <cuda_runtime.h>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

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

struct alignas(64) ThreadResult {
  uint64_t submit_done_ns = 0; // Timestamp immediately after alloc loop
  uint64_t sync_done_ns   = 0; // Timestamp immediately after stream synchronize
};

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0]
              << " <num_threads> <shared|distinct> [allocs_per_thread=50] [alloc_mb=4]\n";
    return 1;
  }

  const int threads = std::atoi(argv[1]);
  const std::string mode_arg = argv[2];
  const bool distinct_mode = (mode_arg == "distinct" || mode_arg == "1");

  const int allocs_per_thread = (argc >= 4) ? std::atoi(argv[3]) : 50;
  const size_t alloc_mb = (argc >= 5) ? (size_t)std::atoi(argv[4]) : 4;

  if (threads <= 0 || allocs_per_thread <= 0 || alloc_mb == 0) {
    std::cerr << "Invalid args.\n";
    return 1;
  }

  const size_t alloc_size = alloc_mb * 1024ull * 1024ull;
  const int dev = 0;

  // Global Setup
  ck(cudaSetDevice(dev), "cudaSetDevice(main)");
  ck(cudaFree(0), "cudaFree(0) main"); 

  std::cout << "=== Check 11: Scalability & Isolation (No GPU Events) ===\n";
  std::cout << "Config: Threads=" << threads
            << ", Mode=" << (distinct_mode ? "Distinct" : "Shared")
            << ", Size=" << alloc_mb << "MB"
            << ", Allocs/thread=" << allocs_per_thread << "\n";

  // Shared pool setup (if applicable)
  cudaMemPool_t shared_pool = nullptr;
  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.handleTypes = cudaMemHandleTypeNone;
  props.location.type = cudaMemLocationTypeDevice;
  props.location.id = dev;

  if (!distinct_mode) {
    ck(cudaMemPoolCreate(&shared_pool, &props), "cudaMemPoolCreate(shared)");
    // Prime shared pool
    cudaStream_t s_prime;
    ck(cudaStreamCreateWithFlags(&s_prime, cudaStreamNonBlocking), "streamCreate prime");
    void* p = nullptr;
    ck(cudaMallocFromPoolAsync(&p, alloc_size, shared_pool, s_prime), "prime shared alloc");
    ck(cudaFreeAsync(p, s_prime), "prime shared free");
    ck(cudaStreamSynchronize(s_prime), "prime shared sync");
    ck(cudaStreamDestroy(s_prime), "streamDestroy prime");
  }

  std::vector<ThreadResult> results((size_t)threads);

  // Synchronization primitives
  std::mutex m;
  std::condition_variable cv;
  int ready = 0;
  bool go = false;
  uint64_t t0_ns = 0; // The "Gunshot" start time

  auto thread_func = [&](int tid) {
    ck(cudaSetDevice(dev), "cudaSetDevice(thread)");

    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "streamCreate");

    cudaMemPool_t my_pool = nullptr;
    if (distinct_mode) {
      ck(cudaMemPoolCreate(&my_pool, &props), "cudaMemPoolCreate(local)");
      // Prime local pool
      void* p = nullptr;
      ck(cudaMallocFromPoolAsync(&p, alloc_size, my_pool, stream), "prime local alloc");
      ck(cudaFreeAsync(p, stream), "prime local free");
      ck(cudaStreamSynchronize(stream), "prime local sync");
    } else {
      my_pool = shared_pool;
    }

    std::vector<void*> my_ptrs((size_t)allocs_per_thread, nullptr);

    // BARRIER: Wait for everyone to be ready
    {
      std::unique_lock<std::mutex> lk(m);
      ready++;
      cv.notify_all();
      cv.wait(lk, [&] { return go; });
    }

    // --- MEASUREMENT PHASE START ---

    // 1. Submit Loop (Driver Contention)
    for (int i = 0; i < allocs_per_thread; i++) {
      ck(cudaMallocFromPoolAsync(&my_ptrs[i], alloc_size, my_pool, stream), "mallocFromPoolAsync");
    }
    // Record timestamp immediately after last submit
    results[tid].submit_done_ns = now_ns();

    // 2. Execution Wait (Hardware/System Throughput)
    ck(cudaStreamSynchronize(stream), "streamSync alloc");
    // Record timestamp after sync
    results[tid].sync_done_ns = now_ns();

    // --- MEASUREMENT PHASE END ---

    // Cleanup
    for (int i = 0; i < allocs_per_thread; i++) {
      ck(cudaFreeAsync(my_ptrs[i], stream), "freeAsync");
    }
    ck(cudaStreamSynchronize(stream), "streamSync free");

    if (distinct_mode) {
      ck(cudaMemPoolDestroy(my_pool), "poolDestroy(local)");
    }
    ck(cudaStreamDestroy(stream), "streamDestroy");
  };

  // Launch Threads
  std::vector<std::thread> workers;
  workers.reserve((size_t)threads);
  for (int t = 0; t < threads; t++) workers.emplace_back(thread_func, t);

  // Main Thread Barrier Control
  {
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&] { return ready == threads; });
    // All threads ready, set start time
    t0_ns = now_ns(); 
    go = true;
  }
  cv.notify_all();

  // Join
  for (auto& th : workers) th.join();

  if (!distinct_mode) ck(cudaMemPoolDestroy(shared_pool), "poolDestroy(shared)");

  // --- Process Results ---
  // We look for the "Last Thread to Finish" to determine the Wall Time of the batch.
  
  uint64_t max_submit_ns = 0;
  uint64_t max_sync_ns = 0;

  for (int t = 0; t < threads; t++) {
    if (results[t].submit_done_ns > max_submit_ns) max_submit_ns = results[t].submit_done_ns;
    if (results[t].sync_done_ns > max_sync_ns)     max_sync_ns = results[t].sync_done_ns;
  }

  const double submit_wall_ms = (max_submit_ns - t0_ns) / 1e6;
  const double e2e_wall_ms    = (max_sync_ns - t0_ns) / 1e6;
  
  const size_t total_allocs = (size_t)threads * (size_t)allocs_per_thread;
  
  // Calculate throughputs
  const double ops_s_submit = (submit_wall_ms > 0) ? (total_allocs / (submit_wall_ms / 1000.0)) : 0.0;
  const double ops_s_e2e    = (e2e_wall_ms > 0)    ? (total_allocs / (e2e_wall_ms / 1000.0))    : 0.0;

  // Per-alloc latency averages (derived from throughput)
  const double us_per_alloc_submit = (submit_wall_ms * 1000.0) / total_allocs;
  const double us_per_alloc_e2e    = (e2e_wall_ms * 1000.0) / total_allocs;

  std::cout << "Results:\n"
            << "  [Submit Phase] Driver Scalability:\n"
            << "    Wall Time:    " << submit_wall_ms << " ms\n"
            << "    Throughput:   " << ops_s_submit << " allocs/sec\n"
            << "    Avg Latency:  " << us_per_alloc_submit << " us/alloc (amortized)\n\n"
            << "  [E2E Phase] System Completion:\n"
            << "    Wall Time:    " << e2e_wall_ms << " ms\n"
            << "    Throughput:   " << ops_s_e2e << " allocs/sec\n"
            << "    Avg Latency:  " << us_per_alloc_e2e << " us/alloc (amortized)\n";

  // CSV
  std::string csv_name = "check11_" + mode_arg + "_" + std::to_string(threads) + "threads.csv";
  const bool exists = std::ifstream(csv_name).good();
  std::ofstream ofs(csv_name, std::ios::app);

  if (!exists) {
    ofs << "mode,threads,alloc_mb,allocs_per_thread,total_allocs,"
           "submit_wall_ms,ops_s_submit,"
           "e2e_wall_ms,ops_s_e2e\n";
  }

  ofs << mode_arg << "," << threads << "," << alloc_mb << "," << allocs_per_thread << "," << total_allocs << ","
      << submit_wall_ms << "," << ops_s_submit << ","
      << e2e_wall_ms << "," << ops_s_e2e << "\n";

  std::cout << ">> Saved to " << csv_name << "\n";
  return 0;
}