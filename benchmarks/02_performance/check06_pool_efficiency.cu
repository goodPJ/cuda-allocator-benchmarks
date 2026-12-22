// check06_pool_efficiency.cu
// Purpose: Track pool fill/drain behavior for default vs custom pools.

#include "common.cuh"

#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
constexpr size_t kWarmupSize = 32 * 1024 * 1024;
constexpr size_t kWarmupLargeSize = 256 * 1024 * 1024;
constexpr int kWarmupIters = 10;
constexpr size_t kMaxReservedBytes = 256 * 1024 * 1024;
constexpr int kTraceStride = 1;
constexpr int kMaxQuanta = 8;

struct Config {
    size_t warm_bytes = kWarmupSize;
    size_t fill_bytes = 1 * 1024 * 1024;
};

void log_row(CsvWriter& csv,
             size_t warm_bytes,
             size_t fill_bytes,
             const std::string& pool_type,
             const std::string& phase,
             int iteration,
             size_t size_bytes,
             double alloc_us,
             double free_us,
             size_t reserved_after_op,
             size_t used_after_op) {
    csv.log(std::vector<std::string>{
        std::to_string(warm_bytes),
        std::to_string(fill_bytes),
        pool_type,
        phase,
        std::to_string(iteration),
        std::to_string(size_bytes),
        std::to_string(alloc_us),
        std::to_string(free_us),
        std::to_string(reserved_after_op),
        std::to_string(used_after_op),
    });
}

float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    return ms;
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

void run_fill_drain(const Config& cfg,
                    const std::string& pool_type,
                    cudaMemPool_t pool,
                    bool use_custom_api,
                    CsvWriter& csv) {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaEvent_t start_alloc = nullptr;
    cudaEvent_t stop_alloc = nullptr;
    cudaEvent_t start_free = nullptr;
    cudaEvent_t stop_free = nullptr;
    CHECK_CUDA(cudaEventCreate(&start_alloc));
    CHECK_CUDA(cudaEventCreate(&stop_alloc));
    CHECK_CUDA(cudaEventCreate(&start_free));
    CHECK_CUDA(cudaEventCreate(&stop_free));

    std::vector<void*> ptrs;
    size_t reserved_after_alloc = 0;
    size_t used_after_alloc = 0;
    size_t reserved_after_free = 0;
    size_t used_after_free = 0;
    size_t prev_reserved = 0;
    int quanta = 0;
    for (int i = 0; ; ++i) {
        void* ptr = nullptr;
        CHECK_CUDA(cudaEventRecord(start_alloc, stream));
        if (use_custom_api) {
            CHECK_CUDA(cudaMallocFromPoolAsync(&ptr, cfg.fill_bytes, pool, stream));
        } else {
            CHECK_CUDA(cudaMallocAsync(&ptr, cfg.fill_bytes, stream));
        }
        CHECK_CUDA(cudaEventRecord(stop_alloc, stream));
        CHECK_CUDA(cudaEventSynchronize(stop_alloc));
        ptrs.push_back(ptr);

        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved_after_alloc));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrUsedMemCurrent,
                                           &used_after_alloc));

        double alloc_us = static_cast<double>(elapsed_ms(start_alloc, stop_alloc)) * 1000.0;

        if (reserved_after_alloc > prev_reserved) {
            ++quanta;
            prev_reserved = reserved_after_alloc;
        }

        if (i % kTraceStride == 0) {
            log_row(csv, cfg.warm_bytes, cfg.fill_bytes, pool_type, "fill", i,
                    cfg.fill_bytes, alloc_us, 0.0,
                    reserved_after_alloc, used_after_alloc);
        }

        if (reserved_after_alloc >= kMaxReservedBytes || quanta >= kMaxQuanta) {
            break;
        }
    }

    for (size_t i = 0; i < ptrs.size(); ++i) {
        CHECK_CUDA(cudaEventRecord(start_free, stream));
        CHECK_CUDA(cudaFreeAsync(ptrs[i], stream));
        CHECK_CUDA(cudaEventRecord(stop_free, stream));
        CHECK_CUDA(cudaEventSynchronize(stop_free));

        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved_after_free));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrUsedMemCurrent,
                                           &used_after_free));

        double free_us = static_cast<double>(elapsed_ms(start_free, stop_free)) * 1000.0;

        log_row(csv, cfg.warm_bytes, cfg.fill_bytes, pool_type, "drain",
                static_cast<int>(i),
                cfg.fill_bytes, 0.0, free_us,
                reserved_after_free, used_after_free);
    }

    CHECK_CUDA(cudaEventDestroy(start_alloc));
    CHECK_CUDA(cudaEventDestroy(stop_alloc));
    CHECK_CUDA(cudaEventDestroy(start_free));
    CHECK_CUDA(cudaEventDestroy(stop_free));
    CHECK_CUDA(cudaStreamDestroy(stream));
}
}  // namespace

int main() {
    try {
        const int device = 0;
        CHECK_CUDA(cudaSetDevice(device));

        const std::vector<size_t> sizes = {
            1024ULL * 1024ULL,
        };

        CsvWriter csv(csv_path("check06.csv"),
                      "warm_bytes,fill_bytes,pool_type,phase,iteration,size_bytes,"
                      "alloc_us,free_us,reserved_after_op_bytes,used_after_op_bytes");

        cudaMemPoolProps props = {};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;

        cudaMemPool_t default_pool = nullptr;
        CHECK_CUDA(cudaDeviceGetDefaultMemPool(&default_pool, device));
        uint64_t release_default = 0;
        CHECK_CUDA(cudaMemPoolSetAttribute(default_pool,
                                           cudaMemPoolAttrReleaseThreshold,
                                           &release_default));

        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        warmup_legacy();
        warmup_async(stream);

        uint64_t no_release = std::numeric_limits<uint64_t>::max();

        for (const auto& size : sizes) {
            Config cfg{};
            cfg.fill_bytes = size;

            run_fill_drain(cfg, "default", default_pool, false, csv);
            CHECK_CUDA(cudaMemPoolTrimTo(default_pool, 0));

            cudaMemPool_t custom_pool = nullptr;
            CHECK_CUDA(cudaMemPoolCreate(&custom_pool, &props));
            CHECK_CUDA(cudaMemPoolSetAttribute(custom_pool,
                                               cudaMemPoolAttrReleaseThreshold,
                                               &no_release));

            run_fill_drain(cfg, "custom-no-release", custom_pool, true, csv);

            CHECK_CUDA(cudaMemPoolTrimTo(custom_pool, 0));
            CHECK_CUDA(cudaMemPoolDestroy(custom_pool));
        }
        CHECK_CUDA(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
