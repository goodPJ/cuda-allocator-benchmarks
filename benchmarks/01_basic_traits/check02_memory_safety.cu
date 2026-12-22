// check02_memory_safety.cu
// Purpose: Compare memory reuse behavior (Dirty vs Clean) between cudaMalloc and cudaMallocAsync.

#include "common.cuh"

#include <cstdint>
#include <exception>
#include <iostream>

namespace {
// inject the dirty byte "DEADBEEF"
__global__ void pollute_kernel(int* ptr, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = 0xDEADBEEF;
    }
}

// check if the memory contains the dirty byte
__global__ void check_dirty_kernel(int* ptr, size_t n, int* dirty_count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (ptr[idx] == 0xDEADBEEF) {
            atomicAdd(dirty_count, 1);
        }
    }
}

void test_legacy_malloc(size_t size_bytes, int blocks, int threads, cudaStream_t stream) {
    std::cout << "\n--- [Baseline] Testing Legacy cudaMalloc ---\n";
    size_t n_elements = size_bytes / sizeof(int);

    int* ptr1 = nullptr;
    CHECK_CUDA(cudaMalloc(&ptr1, size_bytes));
    pollute_kernel<<<blocks, threads, 0, stream>>>(ptr1, n_elements);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaFree(ptr1));

    int* ptr2 = nullptr;
    CHECK_CUDA(cudaMalloc(&ptr2, size_bytes));
    std::cout << "  VA reuse: " << (ptr1 == ptr2 ? "yes" : "no")
              << " (ptr1=" << ptr1 << ", ptr2=" << ptr2 << ")\n";

    int* d_dirty = nullptr;
    int h_dirty = 0;
    CHECK_CUDA(cudaMalloc(&d_dirty, sizeof(int)));
    CHECK_CUDA(cudaMemcpyAsync(d_dirty, &h_dirty, sizeof(int), cudaMemcpyHostToDevice, stream));

    check_dirty_kernel<<<blocks, threads, 0, stream>>>(ptr2, n_elements, d_dirty);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(&h_dirty, d_dirty, sizeof(int), cudaMemcpyDeviceToHost));

    if (h_dirty > 0) {
        std::cout << "  -> RESULT: [DIRTY] Found " << h_dirty << " elements retaining old data.\n";
    } else {
        std::cout << "  -> RESULT: [CLEAN] Memory was zeroed out (or fresh page).\n";
    }

    CHECK_CUDA(cudaFree(ptr2));
    CHECK_CUDA(cudaFree(d_dirty));
}

void test_async_pool(size_t size_bytes, int blocks, int threads, cudaStream_t stream, int device) {
    std::cout << "\n--- [Target] Testing cudaMallocAsync (Pool) ---\n";
    size_t n_elements = size_bytes / sizeof(int);

    cudaMemPool_t pool = nullptr;
    cudaMemPoolProps props = {};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device;
    CHECK_CUDA(cudaMemPoolCreate(&pool, &props));
    uint64_t threshold = UINT64_MAX;
    CHECK_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));

    int* ptr1 = nullptr;
    CHECK_CUDA(cudaMallocFromPoolAsync(&ptr1, size_bytes, pool, stream));
    pollute_kernel<<<blocks, threads, 0, stream>>>(ptr1, n_elements);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaFreeAsync(ptr1, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int* ptr2 = nullptr;
    CHECK_CUDA(cudaMallocFromPoolAsync(&ptr2, size_bytes, pool, stream));
    std::cout << "  VA reuse: " << (ptr1 == ptr2 ? "yes" : "no")
              << " (ptr1=" << ptr1 << ", ptr2=" << ptr2 << ")\n";

    int* d_dirty = nullptr;
    int h_dirty = 0;
    CHECK_CUDA(cudaMalloc(&d_dirty, sizeof(int)));
    CHECK_CUDA(cudaMemcpyAsync(d_dirty, &h_dirty, sizeof(int), cudaMemcpyHostToDevice, stream));

    check_dirty_kernel<<<blocks, threads, 0, stream>>>(ptr2, n_elements, d_dirty);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(&h_dirty, d_dirty, sizeof(int), cudaMemcpyDeviceToHost));

    if (h_dirty > 0) {
        std::cout << "  -> RESULT: [DIRTY] Found " << h_dirty << " elements retaining old data.\n";
    } else {
        std::cout << "  -> RESULT: [CLEAN] Memory was zeroed out.\n";
    }

    CHECK_CUDA(cudaFreeAsync(ptr2, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemPoolDestroy(pool));
    CHECK_CUDA(cudaFree(d_dirty));
}
}  // namespace

int main() {
    try {
        const int device = 0;
        CHECK_CUDA(cudaSetDevice(device));
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));

        const size_t size_bytes = 64UL * 1024UL * 1024UL;
        const int threads = 256;
        const int blocks = static_cast<int>((size_bytes / sizeof(int) + threads - 1) / threads);

        std::cout << "=== Check 2: Memory Reuse Safety Comparison ===\n";
        std::cout << "Allocation Size: " << (size_bytes / 1024 / 1024) << " MB\n";

        test_legacy_malloc(size_bytes, blocks, threads, stream);
        test_async_pool(size_bytes, blocks, threads, stream, device);

        CHECK_CUDA(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
