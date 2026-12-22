// check01_lazy_vs_eager.cu
// Purpose: Compare first-touch kernel time for cudaMalloc vs cudaMallocAsync (fresh pool).

#include "common.cuh"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>

namespace {
constexpr size_t kWarmupSize = 32 * 1024 * 1024;
constexpr size_t kWarmupLargeSize = 256 * 1024 * 1024;
constexpr int kWarmupIters = 10;

__global__ void touch_kernel(int* ptr, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = static_cast<int>(idx);
    }
}

void warmup_legacy() {
    for (int i = 0; i < kWarmupIters; ++i) {
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, kWarmupSize));
        CHECK_CUDA(cudaFree(p));
    }

    static bool did_large = false;
    if (!did_large) {
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, kWarmupLargeSize));
        CHECK_CUDA(cudaFree(p));
        did_large = true;
    }
}

void warmup_async(cudaStream_t stream) {
    for (int i = 0; i < kWarmupIters; ++i) {
        void* p = nullptr;
        CHECK_CUDA(cudaMallocAsync(&p, kWarmupSize, stream));
        CHECK_CUDA(cudaFreeAsync(p, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    static bool did_large = false;
    if (!did_large) {
        void* p = nullptr;
        CHECK_CUDA(cudaMallocAsync(&p, kWarmupLargeSize, stream));
        CHECK_CUDA(cudaFreeAsync(p, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        did_large = true;
    }
}

float time_first_touch(int device, bool use_async_pool, size_t bytes, cudaStream_t stream) {
    int* d_ptr = nullptr;
    cudaMemPool_t pool = nullptr;

    if (use_async_pool) {
        cudaMemPoolProps props = {};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;
        CHECK_CUDA(cudaMemPoolCreate(&pool, &props));
        CHECK_CUDA(cudaMallocFromPoolAsync(&d_ptr, bytes, pool, stream));
    } else {
        CHECK_CUDA(cudaMalloc(&d_ptr, bytes));
    }

    const size_t n_elements = bytes / sizeof(int);
    const int threads = 256;
    const int blocks = static_cast<int>((n_elements + threads - 1) / threads);

    GpuTimer timer;
    timer.tic(stream);
    touch_kernel<<<blocks, threads, 0, stream>>>(d_ptr, n_elements);
    float ms = timer.toc(stream);

    if (use_async_pool) {
        CHECK_CUDA(cudaFreeAsync(d_ptr, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemPoolDestroy(pool));
    } else {
        CHECK_CUDA(cudaFree(d_ptr));
    }

    return ms;
}
}  // namespace

int main() {
    try {
        const int device = 0;
        CHECK_CUDA(cudaSetDevice(device));

        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));

        warmup_legacy();
        warmup_async(stream);

        const size_t bytes = 64UL * 1024UL * 1024UL;

        std::cout << "=== Check 1: Lazy vs Eager Allocation ===\n";
        const float legacy_ms = time_first_touch(device, false, bytes, stream);
        const float async_ms = time_first_touch(device, true, bytes, stream);

        std::cout << "  Legacy Kernel Time: " << std::fixed << std::setprecision(3) << legacy_ms << " ms\n";
        std::cout << "  Async  Kernel Time: " << std::fixed << std::setprecision(3) << async_ms << " ms\n";

        if (std::abs(async_ms - legacy_ms) < 0.2f) {
            std::cout << "  -> RESULT: [EAGER] Speed is real. No kernel penalty.\n";
        } else {
            std::cout << "  -> RESULT: [LAZY] Penalty detected in kernel execution.\n";
        }

        CHECK_CUDA(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
