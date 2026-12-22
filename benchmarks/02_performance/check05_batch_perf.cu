// check05_batch_perf.cu
// Purpose: Burst submission throughput (alloc x N, free x N).

#include "common.cuh"

#include <chrono>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr size_t kWarmupSize = 32 * 1024 * 1024;
constexpr size_t kWarmupLargeSize = 256 * 1024 * 1024;
constexpr int kWarmupIters = 10;

struct Result {
    std::string label;
    size_t bytes{};
    int batch_size{};
    double total_us{};
    double mops{};
};

double elapsed_us(std::chrono::steady_clock::time_point start,
                  std::chrono::steady_clock::time_point stop) {
    return std::chrono::duration<double, std::micro>(stop - start).count();
}

bool run_legacy(size_t bytes, int batch_size, Result& out) {
    std::vector<void*> ptrs(batch_size, nullptr);

    int i = 0;
    auto start = std::chrono::steady_clock::now();
    for (; i < batch_size; ++i) {
        cudaError_t st = cudaMalloc(&ptrs[i], bytes);
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            for (int j = 0; j < i; ++j) {
                if (ptrs[j]) {
                    CHECK_CUDA(cudaFree(ptrs[j]));
                }
            }
            return false;
        }
    }
    auto stop = std::chrono::steady_clock::now();

    const double total_us = elapsed_us(start, stop);
    const double total_ops = static_cast<double>(batch_size) * 2.0;
    const double mops = total_ops / total_us;

    out = Result{"cudaMalloc (legacy, alloc-only)", bytes, batch_size, total_us, mops};
    for (int j = 0; j < batch_size; ++j) {
        CHECK_CUDA(cudaFree(ptrs[j]));
        ptrs[j] = nullptr;
    }
    return true;
}

bool run_async_default(size_t bytes, int batch_size, cudaStream_t stream, Result& out) {
    std::vector<void*> ptrs(batch_size, nullptr);

    int i = 0;
    auto start = std::chrono::steady_clock::now();
    for (; i < batch_size; ++i) {
        cudaError_t st = cudaMallocAsync(&ptrs[i], bytes, stream);
        if (st != cudaSuccess) {
            (void)cudaGetLastError();
            break;
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    auto stop = std::chrono::steady_clock::now();

    if (i < batch_size) {
        return false;
    }

    const double total_us = elapsed_us(start, stop);
    const double total_ops = static_cast<double>(batch_size) * 2.0;
    const double mops = total_ops / total_us;

    out = Result{"cudaMallocAsync (default pool, alloc-only)", bytes, batch_size, total_us, mops};
    for (int j = 0; j < i; ++j) {
        if (ptrs[j]) {
            CHECK_CUDA(cudaFreeAsync(ptrs[j], stream));
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return true;
}


void print_result(const Result& r) {
    std::cout << r.label << " | size " << r.bytes << " B, batch " << r.batch_size << "\n"
              << "  total: " << r.total_us << " us\n"
              << "  throughput: " << r.mops << " Mops\n"
              << std::endl;
}

void warmup_legacy() {
    for (int i = 0; i < kWarmupIters; ++i) {
        void* ptr = nullptr;
        cudaError_t st = cudaMalloc(&ptr, kWarmupSize);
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

void warmup_async(cudaStream_t stream) {
    for (int i = 0; i < kWarmupIters; ++i) {
        void* ptr = nullptr;
        cudaError_t st = cudaMallocAsync(&ptr, kWarmupSize, stream);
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
}  // namespace

int main() {
    try {
        const int device = 0;
        const int batch_size = 1000;
        CHECK_CUDA(cudaSetDevice(device));

        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        std::cout << "=== Check 05: Batch Throughput (Burst Submission Rate) ===\n";
        std::cout << "Warmup bytes: " << kWarmupSize << " (" << to_mb(kWarmupSize) << " MB)\n";
        std::cout << "Warmup iterations: " << kWarmupIters << "\n";
        std::cout << "Batch size: " << batch_size << "\n\n";

        warmup_legacy();
        warmup_async(stream);

        CsvWriter csv(csv_path("check05.csv"),
                      "label,bytes,batch_size,total_us,mops");

        size_t size = 64 * 1024;
        while (true) {
            Result legacy{};
            Result async_default{};
            bool ok_legacy = run_legacy(size, batch_size, legacy);
            bool ok_default = run_async_default(size, batch_size, stream, async_default);

            if (!ok_legacy || !ok_default) {
                std::cout << "  OOM at " << static_cast<size_t>(to_mb(size)) << " MB\n";
                break;
            }

            print_result(legacy);
            print_result(async_default);
            csv.log(std::vector<std::string>{
                legacy.label,
                std::to_string(legacy.bytes),
                std::to_string(legacy.batch_size),
                std::to_string(legacy.total_us),
                std::to_string(legacy.mops),
            });
            csv.log(std::vector<std::string>{
                async_default.label,
                std::to_string(async_default.bytes),
                std::to_string(async_default.batch_size),
                std::to_string(async_default.total_us),
                std::to_string(async_default.mops),
            });

            size_t next = size + 64 * 1024;
            size_t grow = size + size / 4;  // 1.25x
            size = std::max(next, grow);
        }

        CHECK_CUDA(cudaStreamDestroy(stream));
        return 0;
} catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
