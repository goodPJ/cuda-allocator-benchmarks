// check08_hypo.cu
// Purpose: Drill 1MB/31MB holes without pre-reserving; let pool grow organically.

#include "common.cuh"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
struct ProbeResult {
    size_t max_chunk_bytes{0};
    double latency_us{0.0};
};

void csv_log(CsvWriter& csv,
             const std::string& phase,
             size_t iteration,
             size_t alloc_bytes,
             double alloc_mb,
             double latency_us,
             double reserved_before,
             double used_before,
             double reserved_after,
             double used_after,
             double max_chunk_mb) {
    csv.log(std::vector<std::string>{
        phase,
        std::to_string(iteration),
        std::to_string(alloc_bytes),
        std::to_string(alloc_mb),
        std::to_string(latency_us),
        std::to_string(reserved_before),
        std::to_string(used_before),
        std::to_string(reserved_after),
        std::to_string(used_after),
        std::to_string(max_chunk_mb),
    });
}

ProbeResult probe_max_chunk_linear(cudaMemPool_t pool,
                                   cudaStream_t stream,
                                   size_t step_align,
                                   size_t hi_limit_bytes,
                                   bool verbose,
                                   CsvWriter& csv) {
    ProbeResult res{};
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    size_t aligned_hi = align_down(hi_limit_bytes, step_align);
    for (size_t req = step_align; req <= aligned_hi; req += step_align) {
        size_t reserved_before = 0;
        size_t used_before = 0;
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved_before));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrUsedMemCurrent,
                                           &used_before));

        void* ptr = nullptr;
        CHECK_CUDA(cudaEventRecord(start, stream));
        cudaError_t st = cudaMallocFromPoolAsync(&ptr, req, pool, stream);
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        double us = ms * 1000.0;

        size_t reserved_after = 0;
        size_t used_after = 0;
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved_after));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrUsedMemCurrent,
                                           &used_after));

        if (st == cudaSuccess) {
            res.max_chunk_bytes = req;
            res.latency_us = us;
            if (verbose) {
                std::cout << "[Probe OK] size=" << to_mb(req)
                          << " MB, lat=" << us << " us"
                          << ", reserved " << to_mb(reserved_before) << "->"
                          << to_mb(reserved_after) << " MB"
                          << ", used " << to_mb(used_before) << "->"
                          << to_mb(used_after) << " MB\n";
            }
            csv_log(csv, "probe_step_ok", req, req, to_mb(req), us,
                    to_mb(reserved_before), to_mb(used_before),
                    to_mb(reserved_after), to_mb(used_after),
                    to_mb(res.max_chunk_bytes));
            CHECK_CUDA(cudaFreeAsync(ptr, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        } else {
            if (verbose) {
                std::cout << "[Probe FAIL] size=" << to_mb(req)
                          << " MB, err=" << cudaGetErrorString(st)
                          << ", reserved " << to_mb(reserved_before) << " MB"
                          << ", used " << to_mb(used_before) << " MB\n";
            }
            (void)cudaGetLastError();
            csv_log(csv, "probe_step_fail", req, req, to_mb(req), us,
                    to_mb(reserved_before), to_mb(used_before),
                    to_mb(reserved_before), to_mb(used_before),
                    to_mb(res.max_chunk_bytes));
            break;
        }
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return res;
}
}  // namespace

int main() {
    try {
        const int device = 0;
        CHECK_CUDA(cudaSetDevice(device));

        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        CsvWriter csv(csv_path("check08_hypo.csv"),
                      "phase,iteration,alloc_bytes,alloc_mb,latency_us,"
                      "pool_reserved_mb_before,pool_used_mb_before,"
                      "pool_reserved_mb_after,pool_used_mb_after,"
                      "max_chunk_mb");

        cudaMemPoolProps props = {};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;

        cudaMemPool_t pool = nullptr;
        CHECK_CUDA(cudaMemPoolCreate(&pool, &props));
        uint64_t release_threshold = 0;
        CHECK_CUDA(cudaMemPoolSetAttribute(pool,
                                           cudaMemPoolAttrReleaseThreshold,
                                           &release_threshold));

        size_t granularity = 0;
#ifdef cudaMemPoolAttrAllocGranularity
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrAllocGranularity,
                                           &granularity));
#endif
        if (granularity == 0) {
            granularity = 256 * 1024;
        }

        const size_t one_mb = align_up(1 * 1024 * 1024, granularity);
        const size_t thirty_one_mb = align_up(31 * 1024 * 1024, granularity);
        const size_t step_align = align_up(64 * 1024, granularity);

        std::cout << "Using chunk sizes: small=" << to_mb(one_mb)
                  << " MB, large=" << to_mb(thirty_one_mb) << " MB\n";

        std::vector<void*> hostages;
        std::vector<void*> large_blocks;

        cudaEvent_t alloc_start = nullptr;
        cudaEvent_t alloc_stop = nullptr;
        cudaEvent_t free_start = nullptr;
        cudaEvent_t free_stop = nullptr;
        CHECK_CUDA(cudaEventCreate(&alloc_start));
        CHECK_CUDA(cudaEventCreate(&alloc_stop));
        CHECK_CUDA(cudaEventCreate(&free_start));
        CHECK_CUDA(cudaEventCreate(&free_stop));

        size_t reserved = 0;
        size_t used = 0;
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrUsedMemCurrent,
                                           &used));

        size_t i = 0;
        while (true) {
            void* small = nullptr;
            void* large = nullptr;

            size_t reserved_before = 0;
            size_t used_before = 0;
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrReservedMemCurrent,
                                               &reserved_before));
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrUsedMemCurrent,
                                               &used_before));

            CHECK_CUDA(cudaEventRecord(alloc_start, stream));
            cudaError_t st_small = cudaMallocFromPoolAsync(&small, one_mb, pool, stream);
            CHECK_CUDA(cudaEventRecord(alloc_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(alloc_stop));
            float small_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&small_ms, alloc_start, alloc_stop));
            if (st_small != cudaSuccess) {
                std::cerr << "[OOM] small alloc failed at iter " << i
                          << ": " << cudaGetErrorString(st_small) << "\n";
                (void)cudaGetLastError();
                csv_log(csv, "fill_small_fail", i, one_mb, to_mb(one_mb), small_ms * 1000.0,
                        to_mb(reserved_before), to_mb(used_before),
                        to_mb(reserved_before), to_mb(used_before), 0.0);
                break;
            }
            size_t reserved_after_small = 0;
            size_t used_after_small = 0;
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrReservedMemCurrent,
                                               &reserved_after_small));
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrUsedMemCurrent,
                                               &used_after_small));
            csv_log(csv, "fill_small", i, one_mb, to_mb(one_mb), small_ms * 1000.0,
                    to_mb(reserved_before), to_mb(used_before),
                    to_mb(reserved_after_small), to_mb(used_after_small), 0.0);

            CHECK_CUDA(cudaEventRecord(alloc_start, stream));
            cudaError_t st_large = cudaMallocFromPoolAsync(&large, thirty_one_mb, pool, stream);
            CHECK_CUDA(cudaEventRecord(alloc_stop, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            float large_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&large_ms, alloc_start, alloc_stop));
            if (st_large != cudaSuccess) {
                std::cerr << "[OOM] large alloc failed at iter " << i
                          << ": " << cudaGetErrorString(st_large) << "\n";
                (void)cudaGetLastError();
                csv_log(csv, "fill_large_fail", i, thirty_one_mb, to_mb(thirty_one_mb),
                        large_ms * 1000.0,
                        to_mb(reserved_after_small), to_mb(used_after_small),
                        to_mb(reserved_after_small), to_mb(used_after_small), 0.0);
                hostages.push_back(small);
                break;
            }

            size_t reserved_after_large = 0;
            size_t used_after_large = 0;
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrReservedMemCurrent,
                                               &reserved_after_large));
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrUsedMemCurrent,
                                               &used_after_large));
            csv_log(csv, "fill_large", i, thirty_one_mb, to_mb(thirty_one_mb),
                    large_ms * 1000.0,
                    to_mb(reserved_after_small), to_mb(used_after_small),
                    to_mb(reserved_after_large), to_mb(used_after_large), 0.0);

            hostages.push_back(small);
            large_blocks.push_back(large);

            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrReservedMemCurrent,
                                               &reserved));
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrUsedMemCurrent,
                                               &used));
            ++i;
        }

        for (size_t i = 0; i < large_blocks.size(); ++i) {
            size_t reserved_before = 0;
            size_t used_before = 0;
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrReservedMemCurrent,
                                               &reserved_before));
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrUsedMemCurrent,
                                               &used_before));
            CHECK_CUDA(cudaEventRecord(free_start, stream));
            CHECK_CUDA(cudaFreeAsync(large_blocks[i], stream));
            CHECK_CUDA(cudaEventRecord(free_stop, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            float free_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&free_ms, free_start, free_stop));

            size_t reserved_after = 0;
            size_t used_after = 0;
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrReservedMemCurrent,
                                               &reserved_after));
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrUsedMemCurrent,
                                               &used_after));
            csv_log(csv, "free_large", i, thirty_one_mb, to_mb(thirty_one_mb),
                    free_ms * 1000.0,
                    to_mb(reserved_before), to_mb(used_before),
                    to_mb(reserved_after), to_mb(used_after), 0.0);
        }

        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrUsedMemCurrent,
                                           &used));

        std::cout << "Hole drill complete: hostages=" << hostages.size()
                  << ", freed large blocks=" << large_blocks.size()
                  << ", reserved=" << to_mb(reserved)
                  << " MB, used=" << to_mb(used) << " MB\n";

        // Allow the pool to release unused segments before the big allocation probe.
        std::cout << "Calling cudaMemPoolTrimTo(pool, 0)...\n";
        CHECK_CUDA(cudaMemPoolTrimTo(pool, 0));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved));
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrUsedMemCurrent,
                                           &used));
        std::cout << "After trim: reserved=" << to_mb(reserved)
                  << " MB, used=" << to_mb(used) << " MB\n";

        size_t available_free = (reserved > used) ? (reserved - used) : 0;

        size_t big_req = align_down(available_free, step_align);
        if (big_req == 0) {
            std::cout << "[SKIP] No available free space for big alloc.\n";
            csv_log(csv, "skip_big_alloc", 0, 0, 0.0, 0.0,
                    to_mb(reserved), to_mb(used),
                    to_mb(reserved), to_mb(used),
                    0.0);
        } else {
            size_t reserved_before_big = reserved;
            size_t used_before_big = used;
            double big_us = 0.0;
            cudaError_t big_status = cudaErrorInvalidValue;
            void* big_ptr = nullptr;

            cudaEvent_t big_start = nullptr;
            cudaEvent_t big_stop = nullptr;
            CHECK_CUDA(cudaEventCreate(&big_start));
            CHECK_CUDA(cudaEventCreate(&big_stop));

            CHECK_CUDA(cudaEventRecord(big_start, stream));
            big_status = cudaMallocFromPoolAsync(&big_ptr, big_req, pool, stream);
            CHECK_CUDA(cudaEventRecord(big_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(big_stop));

            float big_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&big_ms, big_start, big_stop));
            big_us = big_ms * 1000.0;

            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrReservedMemCurrent,
                                               &reserved));
            CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                               cudaMemPoolAttrUsedMemCurrent,
                                               &used));

            const char* phase = (big_status == cudaSuccess) ? "big_alloc_ok"
                                                            : "big_alloc_fail";
            csv_log(csv, phase, 0, big_req, to_mb(big_req), big_us,
                    to_mb(reserved_before_big), to_mb(used_before_big),
                    to_mb(reserved), to_mb(used),
                    0.0);

            std::cout << "[Big alloc] size=" << to_mb(big_req) << " MB"
                      << " status=" << cudaGetErrorString(big_status)
                      << " lat=" << big_us << " us"
                      << " reserved " << to_mb(reserved_before_big) << "->"
                      << to_mb(reserved) << " MB"
                      << " used " << to_mb(used_before_big) << "->"
                      << to_mb(used) << " MB\n";

            if (big_status == cudaSuccess) {
                CHECK_CUDA(cudaFreeAsync(big_ptr, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                                   cudaMemPoolAttrReservedMemCurrent,
                                                   &reserved));
                CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                                   cudaMemPoolAttrUsedMemCurrent,
                                                   &used));
            } else {
                (void)cudaGetLastError();
            }
            CHECK_CUDA(cudaEventDestroy(big_start));
            CHECK_CUDA(cudaEventDestroy(big_stop));
        }

        size_t available_after = (reserved > used) ? (reserved - used) : 0;
        ProbeResult probe_after = probe_max_chunk_linear(
            pool, stream, step_align, available_after, true, csv);
        csv_log(csv, "probe_post_big", 0, 0, 0.0, probe_after.latency_us,
                to_mb(reserved), to_mb(used),
                to_mb(reserved), to_mb(used),
                to_mb(probe_after.max_chunk_bytes));

        for (void* ptr : hostages) {
            CHECK_CUDA(cudaFreeAsync(ptr, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventDestroy(alloc_start));
        CHECK_CUDA(cudaEventDestroy(alloc_stop));
        CHECK_CUDA(cudaEventDestroy(free_start));
        CHECK_CUDA(cudaEventDestroy(free_stop));
        CHECK_CUDA(cudaMemPoolDestroy(pool));
        CHECK_CUDA(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
