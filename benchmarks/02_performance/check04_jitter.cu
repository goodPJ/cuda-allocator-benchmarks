// check04_jitter.cu
// Purpose: Stability / jitter analysis for legacy vs async allocation latency.

#include "common.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
constexpr size_t kWarmupSize = 32 * 1024 * 1024;
constexpr size_t kWarmupLargeSize = 256 * 1024 * 1024;
constexpr int kWarmupIters = 10;

struct Stats {
    double p50{};
    double p90{};
    double p99{};
    double max{};
    double stddev{};
};

Stats compute_stats(std::vector<double> samples) {
    if (samples.empty()) {
        return Stats{};
    }
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    auto idx = [&](double q) {
        return static_cast<size_t>(q * static_cast<double>(n - 1));
    };
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) /
                        static_cast<double>(n);
    double var = 0.0;
    for (double v : samples) {
        const double d = v - mean;
        var += d * d;
    }
    var /= static_cast<double>(n);

    Stats s{};
    s.p50 = samples[idx(0.50)];
    s.p90 = samples[idx(0.90)];
    s.p99 = samples[idx(0.99)];
    s.max = samples.back();
    s.stddev = std::sqrt(var);
    return s;
}

double elapsed_us(std::chrono::steady_clock::time_point start,
                  std::chrono::steady_clock::time_point stop) {
    return std::chrono::duration<double, std::micro>(stop - start).count();
}

bool run_legacy(size_t bytes, int iterations, Stats& out_stats) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        void* ptr = nullptr;
        auto start = std::chrono::steady_clock::now();
        cudaError_t st = cudaMalloc(&ptr, bytes);
        auto stop = std::chrono::steady_clock::now();
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        samples.push_back(elapsed_us(start, stop));
        CHECK_CUDA(cudaFree(ptr));
    }
    out_stats = compute_stats(std::move(samples));
    return true;
}

void warmup_legacy(size_t bytes, int iterations) {
    for (int i = 0; i < iterations; ++i) {
        void* ptr = nullptr;
        cudaError_t st = cudaMalloc(&ptr, bytes);
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            std::cout << "[Warmup] legacy alloc failed at iter " << i << "\n";
            break;
        }
        CHECK_CUDA(cudaFree(ptr));
    }

    static bool did_large = false;
    if (!did_large) {
        void* ptr = nullptr;
        cudaError_t st = cudaMalloc(&ptr, kWarmupLargeSize);
        if (st == cudaSuccess) {
            CHECK_CUDA(cudaFree(ptr));
            did_large = true;
        } else {
            (void)cudaGetLastError();
            std::cout << "[Warmup] legacy alloc failed for large block\n";
        }
    }
}

bool run_async(size_t bytes, int iterations, cudaMemPool_t pool, cudaStream_t stream,
               Stats& out_stats) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    for (int i = 0; i < iterations; ++i) {
        void* ptr = nullptr;
        CHECK_CUDA(cudaEventRecord(start, stream));
        cudaError_t st = cudaSuccess;
        if (pool) {
            st = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
        } else {
            st = cudaMallocAsync(&ptr, bytes, stream);
        }
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            CHECK_CUDA(cudaEventDestroy(start));
            CHECK_CUDA(cudaEventDestroy(stop));
            return false;
        }
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(static_cast<double>(ms) * 1000.0);
        CHECK_CUDA(cudaFreeAsync(ptr, stream));
        if (i % 100 == 0) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    out_stats = compute_stats(std::move(samples));
    return true;
}

void warmup_async(size_t bytes, int iterations, cudaStream_t stream) {
    for (int i = 0; i < iterations; ++i) {
        void* ptr = nullptr;
        cudaError_t st = cudaMallocAsync(&ptr, bytes, stream);
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            std::cout << "[Warmup] async alloc failed at iter " << i << "\n";
            break;
        }
        CHECK_CUDA(cudaFreeAsync(ptr, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    static bool did_large = false;
    if (!did_large) {
        void* ptr = nullptr;
        cudaError_t st = cudaMallocAsync(&ptr, kWarmupLargeSize, stream);
        if (st == cudaSuccess) {
            CHECK_CUDA(cudaFreeAsync(ptr, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            did_large = true;
        } else {
            (void)cudaGetLastError();
            std::cout << "[Warmup] async alloc failed for large block\n";
        }
    }
}

void print_stats(const std::string& label, const Stats& s) {
    std::cout << label << "\n"
              << "  p50: " << s.p50 << " us\n"
              << "  p90: " << s.p90 << " us\n"
              << "  p99: " << s.p99 << " us\n"
              << "  max: " << s.max << " us\n"
              << "  std: " << s.stddev << " us\n"
              << std::endl;
}
}  // namespace

int main() {
    try {
        const int device = 0;
        const int warmup_iters = kWarmupIters;
        const double budget_frac = 0.7;

        CHECK_CUDA(cudaSetDevice(device));

        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        cudaMemPool_t default_pool = nullptr;
        CHECK_CUDA(cudaDeviceGetDefaultMemPool(&default_pool, device));
        uint64_t no_release = UINT64_MAX;
        CHECK_CUDA(cudaMemPoolSetAttribute(default_pool,
                                           cudaMemPoolAttrReleaseThreshold,
                                           &no_release));

        size_t warm_bytes = kWarmupSize;

        std::cout << "=== Check 04: Latency Distribution (Jitter Analysis) ===\n";
        std::cout << "Warmup bytes: " << warm_bytes << " (" << to_mb(warm_bytes) << " MB)\n";
        std::cout << "Warmup iterations: " << warmup_iters << "\n";

        warmup_legacy(warm_bytes, warmup_iters);
        warmup_async(warm_bytes, warmup_iters, stream);

        std::cout << "\nIterations per size: adaptive\n";
        std::cout << "Fixed sizes: 64 KiB, 1 MiB, 32 MiB, 128 MiB\n";
        std::cout << "Capacity guard: budget = " << budget_frac << " * free\n\n";

        struct SizePlan {
            size_t bytes;
            int iterations;
        };
        const std::vector<SizePlan> plans = {
            {64ULL * 1024ULL, 10000},
            {1ULL * 1024ULL * 1024ULL, 10000},
            {32ULL * 1024ULL * 1024ULL, 500},
            {128ULL * 1024ULL * 1024ULL, 500},
        };

        for (const auto& plan : plans) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
            const size_t budget = static_cast<size_t>(static_cast<double>(free_bytes) * budget_frac);
            if (plan.bytes > budget) {
                std::cout << "[SKIP] size=" << to_mb(plan.bytes) << " MB, "
                          << "budget=" << to_mb(budget) << " MB (budget guard)\n";
                continue;
            }

            Stats legacy{};
            Stats async_default{};
            bool ok_legacy = run_legacy(plan.bytes, plan.iterations, legacy);
            bool ok_async = run_async(plan.bytes, plan.iterations, nullptr, stream, async_default);

            if (!ok_legacy || !ok_async) {
                std::cout << "  OOM at " << static_cast<size_t>(to_mb(plan.bytes))
                          << " MB\n";
                break;
            }

            std::cout << "Size: " << plan.bytes << " bytes"
                      << " (iters=" << plan.iterations << ")\n";
            print_stats("cudaMalloc (legacy)", legacy);
            print_stats("cudaMallocAsync (default pool)", async_default);
        }

        CHECK_CUDA(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
