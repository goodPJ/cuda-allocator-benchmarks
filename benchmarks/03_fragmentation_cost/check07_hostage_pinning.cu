// check07_hostage_pinning.cu
// Purpose: Show that tiny allocations can pin large physical regions (hostage effect).

#include "common.cuh"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
struct Snapshot {
    double used_mb{};
    double reserved_mb{};
};

Snapshot get_pool_snapshot(cudaMemPool_t pool) {
    size_t reserved = 0;
    size_t used = 0;
    CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                       cudaMemPoolAttrReservedMemCurrent,
                                       &reserved));
    CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                       cudaMemPoolAttrUsedMemCurrent,
                                       &used));
    return Snapshot{to_mb(used), to_mb(reserved)};
}
}  // namespace

int main() {
    try {
        const int device = 0;
        const size_t chunk_size = 1 * 1024 * 1024;  // 1 MB
        const int num_chunks = 1024;                // 1 GB total

        CHECK_CUDA(cudaSetDevice(device));

        std::cout << "=== Check 7: Hostage Pinning Demo ===\n";
        std::cout << "Allocating " << num_chunks << " chunks of "
                  << to_mb(chunk_size) << " MB each...\n";

        cudaMemPoolProps poolProps = {};
        poolProps.allocType = cudaMemAllocationTypePinned;
        poolProps.location.type = cudaMemLocationTypeDevice;
        poolProps.location.id = device;

        cudaMemPool_t pool = nullptr;
        CHECK_CUDA(cudaMemPoolCreate(&pool, &poolProps));

        uint64_t threshold = 0;
        CHECK_CUDA(cudaMemPoolSetAttribute(pool,
                                           cudaMemPoolAttrReleaseThreshold,
                                           &threshold));

        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));

        std::vector<void*> ptrs(num_chunks, nullptr);
        for (int i = 0; i < num_chunks; ++i) {
            CHECK_CUDA(cudaMallocFromPoolAsync(&ptrs[i], chunk_size, pool, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        Snapshot full = get_pool_snapshot(pool);
        std::cout << "[Phase 1] Full Allocation:\n"
                  << "  Used:     " << full.used_mb << " MB\n"
                  << "  Reserved: " << full.reserved_mb << " MB\n";

        int hostage_idx = num_chunks / 2;
        std::cout << "\n[Phase 2] Freeing 99.9% of chunks, keeping Chunk #"
                  << hostage_idx << " alive...\n";

        for (int i = 0; i < num_chunks; ++i) {
            if (i == hostage_idx) continue;
            CHECK_CUDA(cudaFreeAsync(ptrs[i], stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::cout << "[Phase 3] Trimming pool to 0...\n";
        CHECK_CUDA(cudaMemPoolTrimTo(pool, 0));

        Snapshot final = get_pool_snapshot(pool);
        std::cout << "\n=== RESULTS ===\n";
        std::cout << "  Actual Used:     " << final.used_mb << " MB (The Hostage)\n";
        std::cout << "  System Reserved: " << final.reserved_mb << " MB (The Bill)\n";

        double wasted = final.reserved_mb - final.used_mb;
        double amplification = (final.used_mb > 0.0)
                                   ? (final.reserved_mb / final.used_mb)
                                   : 0.0;

        std::cout << "  ----------------------------\n";
        std::cout << "  Wasted Memory:   " << wasted << " MB\n";
        std::cout << "  Pinning Factor:  " << amplification << "x\n";

        CsvWriter csv(csv_path("check07.csv"),
                      "phase,used_mb,reserved_mb,wasted_mb,pinning_factor");
        csv.log(std::vector<std::string>{
            "full_alloc",
            std::to_string(full.used_mb),
            std::to_string(full.reserved_mb),
            std::to_string(full.reserved_mb - full.used_mb),
            std::to_string(full.used_mb > 0.0 ? full.reserved_mb / full.used_mb : 0.0),
        });
        csv.log(std::vector<std::string>{
            "post_trim",
            std::to_string(final.used_mb),
            std::to_string(final.reserved_mb),
            std::to_string(wasted),
            std::to_string(amplification),
        });

        if (amplification > 1.1) {
            std::cout << ">> INSIGHT: PINNING DETECTED!\n"
                      << "   One small object pinned a much larger physical region.\n";
        } else {
            std::cout << ">> INSIGHT: PERFECT RECLAMATION.\n";
        }

        CHECK_CUDA(cudaFreeAsync(ptrs[hostage_idx], stream));
        CHECK_CUDA(cudaStreamDestroy(stream));
        CHECK_CUDA(cudaMemPoolDestroy(pool));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
