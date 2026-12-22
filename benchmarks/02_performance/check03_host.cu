// check03_host.cu
// Purpose: Check if allocation time grows linearly with size or stays constant.

#include "common.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
constexpr size_t kWarmupSize = 32 * 1024 * 1024;
constexpr size_t kWarmupLargeSize = 256 * 1024 * 1024;
constexpr int kWarmupIters = 10;

struct Stats {
    double mean{};
    double p25{};
    double p50{};
    double p75{};
    double p99{};
    double max{};
};

Stats compute_stats(std::vector<double> samples) {
    Stats out{};
    if (samples.empty()) {
        return out;
    }
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    auto idx = [&](double q) {
        return static_cast<size_t>(q * static_cast<double>(n - 1));
    };
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    out.mean = sum / static_cast<double>(n);
    out.p25 = samples[idx(0.25)];
    out.p50 = samples[idx(0.50)];
    out.p75 = samples[idx(0.75)];
    out.p99 = samples[idx(0.99)];
    out.max = samples.back();
    return out;
}

bool test_size_pool(size_t alloc_size,
                    int device,
                    cudaStream_t stream,
                    int iterations,
                    Stats& stats,
                    size_t& reserved_bytes) {
    cudaMemPool_t pool = nullptr;
    cudaMemPoolProps props = {};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device;
    CHECK_CUDA(cudaMemPoolCreate(&pool, &props));

    uint64_t threshold = UINT64_MAX;
    CHECK_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        void* ptr = nullptr;
        auto start = std::chrono::steady_clock::now();
        cudaError_t st = cudaMallocFromPoolAsync(&ptr, alloc_size, pool, stream);
        auto stop = std::chrono::steady_clock::now();

        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            CHECK_CUDA(cudaMemPoolDestroy(pool));
            return false;
        }

        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count());

        CHECK_CUDA(cudaFreeAsync(ptr, stream));
        // CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    CHECK_CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved_bytes));
    stats = compute_stats(std::move(samples));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemPoolDestroy(pool));
    return true;
}

bool test_size_legacy(size_t alloc_size,
                      int iterations,
                      Stats& stats) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        void* ptr = nullptr;
        auto start = std::chrono::steady_clock::now();
        cudaError_t st = cudaMalloc(&ptr, alloc_size);
        auto stop = std::chrono::steady_clock::now();
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
        CHECK_CUDA(cudaFree(ptr));
    }
    stats = compute_stats(std::move(samples));
    return true;
}

void warmup_legacy() {
    for (int i = 0; i < kWarmupIters; ++i) {
        void* ptr = nullptr;
        CHECK_CUDA(cudaMalloc(&ptr, kWarmupSize));
        CHECK_CUDA(cudaFree(ptr));
    }

    static bool did_large = false;
    if (!did_large) {
        void* ptr = nullptr;
        CHECK_CUDA(cudaMalloc(&ptr, kWarmupLargeSize));
        CHECK_CUDA(cudaFree(ptr));
        did_large = true;
    }
}

void warmup_async(cudaStream_t stream) {
    for (int i = 0; i < kWarmupIters; ++i) {
        void* ptr = nullptr;
        CHECK_CUDA(cudaMallocAsync(&ptr, kWarmupSize, stream));
        CHECK_CUDA(cudaFreeAsync(ptr, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    static bool did_large = false;
    if (!did_large) {
        void* ptr = nullptr;
        CHECK_CUDA(cudaMallocAsync(&ptr, kWarmupLargeSize, stream));
        CHECK_CUDA(cudaFreeAsync(ptr, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        did_large = true;
    }
}
}  // namespace

int main() {
    try {
        const int device = 0;
        const int iterations = 100;
        CHECK_CUDA(cudaSetDevice(device));
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));

        std::cout << "[Warmup] Initializing driver context... (Ignore this line)\n";
        warmup_legacy();
        warmup_async(stream);
        std::cout << "------------------------------------------------------\n";

        std::cout << "=== Check 3: Allocation size vs Host side time consumption ===\n";


        std::cout << "Iterations per size: " << iterations << "\n";
        std::cout << "Request(MB) | PoolReserved(MB) | PoolMean(us) | LegacyMean(us)\n";

        CsvWriter csv(csv_path("check03_host.csv"),
                      "request_bytes,pool_reserved_bytes,"
                      "pool_mean_us,pool_p25_us,pool_p50_us,pool_p75_us,pool_p99_us,pool_max_us,"
                      "legacy_mean_us,legacy_p25_us,legacy_p50_us,legacy_p75_us,legacy_p99_us,"
                      "legacy_max_us");

        std::vector<size_t> ok_sizes;
        size_t size = 64ULL * 1024ULL;
        while (true) {
            Stats pool_stats{};
            Stats legacy_stats{};
            size_t reserved = 0;

            bool ok_pool = test_size_pool(size, device, stream, iterations, pool_stats, reserved);
            bool ok_legacy = test_size_legacy(size, iterations, legacy_stats);

            if (!ok_pool || !ok_legacy) {
                std::cout << "  OOM at " << static_cast<size_t>(to_mb(size)) << " MB\n";
                break;
            }

            std::cout << "  " << std::setw(9) << std::fixed << std::setprecision(3)
                      << to_mb(size) << " | "
                      << std::setw(16) << std::fixed << std::setprecision(3)
                      << to_mb(reserved) << " | "
                      << std::setw(12) << std::fixed << std::setprecision(3) << pool_stats.mean << " | "
                      << std::setw(12) << std::fixed << std::setprecision(3) << legacy_stats.mean << "\n";

            csv.log(std::vector<std::string>{
                std::to_string(size),
                std::to_string(reserved),
                std::to_string(pool_stats.mean),
                std::to_string(pool_stats.p25),
                std::to_string(pool_stats.p50),
                std::to_string(pool_stats.p75),
                std::to_string(pool_stats.p99),
                std::to_string(pool_stats.max),
                std::to_string(legacy_stats.mean),
                std::to_string(legacy_stats.p25),
                std::to_string(legacy_stats.p50),
                std::to_string(legacy_stats.p75),
                std::to_string(legacy_stats.p99),
                std::to_string(legacy_stats.max),
            });
            ok_sizes.push_back(size);
            if (size > (std::numeric_limits<size_t>::max() / 2)) {
                break;
            }
            size *= 2;
        }

        CHECK_CUDA(cudaStreamDestroy(stream));
        CHECK_CUDA(cudaDeviceReset());

        CHECK_CUDA(cudaSetDevice(device));
        CHECK_CUDA(cudaStreamCreate(&stream));
        std::cout << "\n[Warmup] Re-initializing driver context for down sweep...\n";
        warmup_legacy();
        warmup_async(stream);
        std::cout << "=== Check 3: Down Sweep ===\n";

        for (size_t idx = ok_sizes.size(); idx-- > 0; ) {
            size_t size = ok_sizes[idx];
            Stats pool_stats{};
            Stats legacy_stats{};
            size_t reserved = 0;

            bool ok_pool = test_size_pool(size, device, stream, iterations, pool_stats, reserved);
            bool ok_legacy = test_size_legacy(size, iterations, legacy_stats);

            if (!ok_pool || !ok_legacy) {
                std::cout << "  OOM at " << static_cast<size_t>(to_mb(size)) << " MB\n";
                continue;
            }

            std::cout << "  " << std::setw(9) << std::fixed << std::setprecision(3)
                      << to_mb(size) << " | "
                      << std::setw(16) << std::fixed << std::setprecision(3)
                      << to_mb(reserved) << " | "
                      << std::setw(12) << std::fixed << std::setprecision(3) << pool_stats.mean << " | "
                      << std::setw(12) << std::fixed << std::setprecision(3) << legacy_stats.mean << "\n";

            csv.log(std::vector<std::string>{
                std::to_string(size),
                std::to_string(reserved),
                std::to_string(pool_stats.mean),
                std::to_string(pool_stats.p25),
                std::to_string(pool_stats.p50),
                std::to_string(pool_stats.p75),
                std::to_string(pool_stats.p99),
                std::to_string(pool_stats.max),
                std::to_string(legacy_stats.mean),
                std::to_string(legacy_stats.p25),
                std::to_string(legacy_stats.p50),
                std::to_string(legacy_stats.p75),
                std::to_string(legacy_stats.p99),
                std::to_string(legacy_stats.max),
            });
        }

        CHECK_CUDA(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
