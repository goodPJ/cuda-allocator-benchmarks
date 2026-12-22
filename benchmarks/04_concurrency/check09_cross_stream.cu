// check08_cross_stream.cu
// Purpose: Cross-stream reuse test (producer/consumer) with CSV output.

#include "common.cuh"

#include <atomic>
#include <barrier>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
struct ResultRow {
    int iteration;
    void* ptr1;
    void* ptr2;
    bool reused;
    double reserved_mb;
};

struct SharedState {
    std::atomic<void*> ptr_handoff{nullptr};
};

std::barrier<> g_sync_point(2);

void producer_thread(int device,
                     cudaStream_t stream,
                     cudaMemPool_t pool,
                     size_t alloc_size,
                     int iterations,
                     SharedState& shared,
                     cudaEvent_t& event_alloc_done,
                     cudaEvent_t& event_remote_free_done,
                     std::vector<ResultRow>& results) {
    CHECK_CUDA(cudaSetDevice(device));

    for (int i = 0; i < iterations; ++i) {
        void* p1 = nullptr;
        CHECK_CUDA(cudaMallocFromPoolAsync(&p1, alloc_size, pool, stream));
        shared.ptr_handoff.store(p1, std::memory_order_release);

        CHECK_CUDA(cudaEventRecord(event_alloc_done, stream));

        g_sync_point.arrive_and_wait();
        g_sync_point.arrive_and_wait();

        CHECK_CUDA(cudaStreamWaitEvent(stream, event_remote_free_done));

        void* p2 = nullptr;
        CHECK_CUDA(cudaMallocFromPoolAsync(&p2, alloc_size, pool, stream));

        size_t reserved = 0;
        CHECK_CUDA(cudaMemPoolGetAttribute(pool,
                                           cudaMemPoolAttrReservedMemCurrent,
                                           &reserved));
        results[i] = {i, p1, p2, (p1 == p2), to_mb(reserved)};

        CHECK_CUDA(cudaFreeAsync(p2, stream));

        g_sync_point.arrive_and_wait();
    }
}

void consumer_thread(int device,
                     cudaStream_t stream,
                     int iterations,
                     SharedState& shared,
                     cudaEvent_t& event_alloc_done,
                     cudaEvent_t& event_remote_free_done) {
    CHECK_CUDA(cudaSetDevice(device));

    for (int i = 0; i < iterations; ++i) {
        g_sync_point.arrive_and_wait();

        CHECK_CUDA(cudaStreamWaitEvent(stream, event_alloc_done));

        void* ptr_to_free = shared.ptr_handoff.load(std::memory_order_acquire);
        CHECK_CUDA(cudaFreeAsync(ptr_to_free, stream));
        CHECK_CUDA(cudaEventRecord(event_remote_free_done, stream));

        g_sync_point.arrive_and_wait();
        g_sync_point.arrive_and_wait();
    }
}
}  // namespace

int main() {
    try {
        const int device = 0;
        const int iterations = 100;
        const size_t alloc_size = 32 * 1024 * 1024;

        CHECK_CUDA(cudaSetDevice(device));

        std::cout << "=== Check 8: Cross-Stream Resource Sharing (The Hostage Test) ===\n";
        std::cout << "Testing if Stream B (Consumer) freeing memory makes it available to Stream A (Producer)\n";

        cudaMemPoolProps poolProps = {};
        poolProps.allocType = cudaMemAllocationTypePinned;
        poolProps.handleTypes = cudaMemHandleTypeNone;
        poolProps.location.type = cudaMemLocationTypeDevice;
        poolProps.location.id = device;

        cudaMemPool_t pool = nullptr;
        CHECK_CUDA(cudaMemPoolCreate(&pool, &poolProps));

        uint64_t release_threshold = UINT64_MAX;
        CHECK_CUDA(cudaMemPoolSetAttribute(pool,
                                           cudaMemPoolAttrReleaseThreshold,
                                           &release_threshold));

        void* temp = nullptr;
        cudaStream_t s_prime = nullptr;
        CHECK_CUDA(cudaStreamCreate(&s_prime));
        CHECK_CUDA(cudaMallocFromPoolAsync(&temp, alloc_size, pool, s_prime));
        CHECK_CUDA(cudaFreeAsync(temp, s_prime));
        CHECK_CUDA(cudaStreamSynchronize(s_prime));
        CHECK_CUDA(cudaStreamDestroy(s_prime));

        cudaStream_t stream_producer = nullptr;
        cudaStream_t stream_consumer = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream_producer));
        CHECK_CUDA(cudaStreamCreate(&stream_consumer));

        cudaEvent_t evt_alloc_done = nullptr;
        cudaEvent_t evt_free_done = nullptr;
        CHECK_CUDA(cudaEventCreate(&evt_alloc_done));
        CHECK_CUDA(cudaEventCreate(&evt_free_done));

        SharedState shared_state;
        std::vector<ResultRow> results(iterations);

        std::cout << "Launching Producer and Consumer threads...\n";
        std::thread t_prod(producer_thread,
                           device, stream_producer, pool, alloc_size, iterations,
                           std::ref(shared_state), std::ref(evt_alloc_done),
                           std::ref(evt_free_done), std::ref(results));
        std::thread t_cons(consumer_thread,
                           device, stream_consumer, iterations,
                           std::ref(shared_state), std::ref(evt_alloc_done),
                           std::ref(evt_free_done));

        t_prod.join();
        t_cons.join();

        CHECK_CUDA(cudaDeviceSynchronize());

        CsvWriter csv(csv_path("check09.csv"),
                      "iteration,ptr_A_1,ptr_A_2,reused,reserved_mb,overhead_factor");

        int fail_count = 0;
        double base_mb = to_mb(alloc_size);
        for (const auto& r : results) {
            double overhead = r.reserved_mb / base_mb;
            csv.log(std::vector<std::string>{
                std::to_string(r.iteration),
                std::to_string(reinterpret_cast<uintptr_t>(r.ptr1)),
                std::to_string(reinterpret_cast<uintptr_t>(r.ptr2)),
                r.reused ? "true" : "false",
                std::to_string(r.reserved_mb),
                std::to_string(overhead),
            });
            if (!r.reused) {
                fail_count++;
            }
        }

        std::cout << "Done. Reuse Failures: " << fail_count << "/" << iterations << "\n";
        if (fail_count > 0) {
            std::cout << ">> INSIGHT: Remote Free caused fragmentation! Memory was not immediately reused.\n";
        } else {
            std::cout << ">> INSIGHT: Perfect reuse. Allocator handles cross-stream synchronization well.\n";
        }

        CHECK_CUDA(cudaEventDestroy(evt_alloc_done));
        CHECK_CUDA(cudaEventDestroy(evt_free_done));
        CHECK_CUDA(cudaStreamDestroy(stream_producer));
        CHECK_CUDA(cudaStreamDestroy(stream_consumer));
        CHECK_CUDA(cudaMemPoolDestroy(pool));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
