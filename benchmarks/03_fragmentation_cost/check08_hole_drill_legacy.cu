// check08_hole_drill_legacy.cu
// Purpose: Legacy cudaMalloc version of hole drill (1MB/31MB) with OOM + probe.

#include "common.cuh"

#include <chrono>
#include <exception>
#include <iostream>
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
             double free_before_mb,
             double free_after_mb) {
    csv.log(std::vector<std::string>{
        phase,
        std::to_string(iteration),
        std::to_string(alloc_bytes),
        std::to_string(alloc_mb),
        std::to_string(latency_us),
        std::to_string(free_before_mb),
        std::to_string(free_after_mb),
    });
}

double elapsed_us(std::chrono::steady_clock::time_point start,
                  std::chrono::steady_clock::time_point stop) {
    return std::chrono::duration<double, std::micro>(stop - start).count();
}

ProbeResult probe_max_chunk_linear(size_t step_align,
                                   size_t start_bytes,
                                   CsvWriter& csv) {
    ProbeResult res{};
    size_t aligned_start = align_down(start_bytes, step_align);
    for (size_t req = aligned_start; req >= step_align; req -= step_align) {
        size_t free_before = 0;
        size_t total_before = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_before, &total_before));

        auto start = std::chrono::steady_clock::now();
        void* ptr = nullptr;
        cudaError_t st = cudaMalloc(&ptr, req);
        auto stop = std::chrono::steady_clock::now();
        double us = elapsed_us(start, stop);

        size_t free_after = 0;
        size_t total_after = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_after, &total_after));

        if (st == cudaSuccess) {
            res.max_chunk_bytes = req;
            res.latency_us = us;
            std::cout << "[Probe OK] size=" << to_mb(req)
                      << " MB, lat=" << us << " us"
                      << ", free " << to_mb(free_before) << "->"
                      << to_mb(free_after) << " MB\n";
            csv_log(csv, "probe_step_ok", req, req, to_mb(req), us,
                    to_mb(free_before), to_mb(free_after));
            CHECK_CUDA(cudaFree(ptr));
            break;
        } else {
            std::cout << "[Probe FAIL] size=" << to_mb(req)
                      << " MB, err=" << cudaGetErrorString(st)
                      << ", free " << to_mb(free_before) << " MB\n";
            (void)cudaGetLastError();
            csv_log(csv, "probe_step_fail", req, req, to_mb(req), us,
                    to_mb(free_before), to_mb(free_before));
            if (req == step_align) {
                break;
            }
        }
    }
    return res;
}

void probe_geometric_sweep(size_t max_ok_size,
                           size_t min_size,
                           int steps,
                           CsvWriter& csv) {
    std::cout << "[Probe] " << steps << "-step geometric sweep from "
              << static_cast<size_t>(to_mb(max_ok_size)) << " MB down to "
              << static_cast<size_t>(to_mb(min_size)) << " MB\n";
    const double ratio = std::pow(static_cast<double>(min_size) /
                                  static_cast<double>(max_ok_size),
                                  1.0 / static_cast<double>(steps - 1));

    for (int i = 0; i < steps; ++i) {
        double scale = std::pow(ratio, i);
        size_t probe_size = static_cast<size_t>(static_cast<double>(max_ok_size) * scale);
        if (probe_size < min_size) {
            probe_size = min_size;
        }

        size_t free_before = 0;
        size_t total_before = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_before, &total_before));

        auto start = std::chrono::steady_clock::now();
        void* ptr = nullptr;
        cudaError_t st = cudaMalloc(&ptr, probe_size);
        auto stop = std::chrono::steady_clock::now();
        double us = elapsed_us(start, stop);

        size_t free_after = 0;
        size_t total_after = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_after, &total_after));

        if (st != cudaSuccess) {
            std::cout << "[Probe FAIL] size=" << to_mb(probe_size)
                      << " MB, err=" << cudaGetErrorString(st)
                      << ", free " << to_mb(free_before) << " MB\n";
            (void)cudaGetLastError();
            csv_log(csv, "probe_geom_fail", i, probe_size, to_mb(probe_size), us,
                    to_mb(free_before), to_mb(free_before));
            break;
        }

        std::cout << "[Probe OK] size=" << to_mb(probe_size)
                  << " MB, lat=" << us << " us"
                  << ", free " << to_mb(free_before) << "->"
                  << to_mb(free_after) << " MB\n";
        csv_log(csv, "probe_geom_ok", i, probe_size, to_mb(probe_size), us,
                to_mb(free_before), to_mb(free_after));
        CHECK_CUDA(cudaFree(ptr));
    }
}
}  // namespace

int main() {
    try {
        const int device = 0;
        CHECK_CUDA(cudaSetDevice(device));

        const size_t one_mb = 1 * 1024 * 1024;
        const size_t thirty_one_mb = 31 * 1024 * 1024;
        const size_t step_align = 64 * 1024;

        CsvWriter csv(csv_path("check08_legacy.csv"),
                      "phase,iteration,alloc_bytes,alloc_mb,latency_us,"
                      "free_mb_before,free_mb_after");

        std::vector<void*> hostages;
        std::vector<void*> large_blocks;

        std::cout << "Using chunk sizes: small=" << to_mb(one_mb)
                  << " MB, large=" << to_mb(thirty_one_mb) << " MB\n";

        size_t iter = 0;
        while (true) {
            size_t free_before = 0;
            size_t total_before = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_before, &total_before));

            void* small = nullptr;
            auto small_start = std::chrono::steady_clock::now();
            cudaError_t st_small = cudaMalloc(&small, one_mb);
            auto small_stop = std::chrono::steady_clock::now();
            double small_us = elapsed_us(small_start, small_stop);

            size_t free_after_small = 0;
            size_t total_after_small = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_after_small, &total_after_small));

            if (st_small != cudaSuccess) {
                std::cout << "[OOM] small alloc failed at iter " << iter
                          << ": " << cudaGetErrorString(st_small) << "\n";
                (void)cudaGetLastError();
                csv_log(csv, "fill_small_fail", iter, one_mb, to_mb(one_mb), small_us,
                        to_mb(free_before), to_mb(free_before));
                break;
            }

            csv_log(csv, "fill_small", iter, one_mb, to_mb(one_mb), small_us,
                    to_mb(free_before), to_mb(free_after_small));

            void* large = nullptr;
            auto large_start = std::chrono::steady_clock::now();
            cudaError_t st_large = cudaMalloc(&large, thirty_one_mb);
            auto large_stop = std::chrono::steady_clock::now();
            double large_us = elapsed_us(large_start, large_stop);

            size_t free_after_large = 0;
            size_t total_after_large = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_after_large, &total_after_large));

            if (st_large != cudaSuccess) {
                std::cout << "[OOM] large alloc failed at iter " << iter
                          << ": " << cudaGetErrorString(st_large) << "\n";
                (void)cudaGetLastError();
                csv_log(csv, "fill_large_fail", iter, thirty_one_mb, to_mb(thirty_one_mb), large_us,
                        to_mb(free_after_small), to_mb(free_after_small));
                hostages.push_back(small);
                break;
            }

            csv_log(csv, "fill_large", iter, thirty_one_mb, to_mb(thirty_one_mb), large_us,
                    to_mb(free_after_small), to_mb(free_after_large));

            hostages.push_back(small);
            large_blocks.push_back(large);
            ++iter;
        }

        for (size_t i = 0; i < large_blocks.size(); ++i) {
            size_t free_before = 0;
            size_t total_before = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_before, &total_before));

            auto free_start = std::chrono::steady_clock::now();
            CHECK_CUDA(cudaFree(large_blocks[i]));
            auto free_stop = std::chrono::steady_clock::now();
            double free_us = elapsed_us(free_start, free_stop);

            size_t free_after = 0;
            size_t total_after = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_after, &total_after));

            csv_log(csv, "free_large", i, thirty_one_mb, to_mb(thirty_one_mb), free_us,
                    to_mb(free_before), to_mb(free_after));
        }

        size_t free_before_big = 0;
        size_t total_before_big = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_before_big, &total_before_big));

        size_t big_req = align_down(free_before_big, step_align);
        if (big_req == 0) {
            std::cout << "[SKIP] No available free space for big alloc.\n";
            csv_log(csv, "skip_big_alloc", 0, 0, 0.0, 0.0,
                    to_mb(free_before_big), to_mb(free_before_big));
        } else {
            void* big_ptr = nullptr;
            auto big_start = std::chrono::steady_clock::now();
            cudaError_t big_status = cudaMalloc(&big_ptr, big_req);
            auto big_stop = std::chrono::steady_clock::now();
            double big_us = elapsed_us(big_start, big_stop);

            size_t free_after_big = 0;
            size_t total_after_big = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_after_big, &total_after_big));

            const char* phase = (big_status == cudaSuccess) ? "big_alloc_ok"
                                                            : "big_alloc_fail";
            csv_log(csv, phase, 0, big_req, to_mb(big_req), big_us,
                    to_mb(free_before_big), to_mb(free_after_big));

            std::cout << "[Big alloc] size=" << to_mb(big_req) << " MB"
                      << " status=" << cudaGetErrorString(big_status)
                      << " lat=" << big_us << " us"
                      << " free " << to_mb(free_before_big) << "->"
                      << to_mb(free_after_big) << " MB\n";

            if (big_status == cudaSuccess) {
                CHECK_CUDA(cudaFree(big_ptr));
            } else {
                (void)cudaGetLastError();
                ProbeResult probe_after = probe_max_chunk_linear(step_align, big_req, csv);
                csv_log(csv, "probe_post_big", 0, 0, 0.0, probe_after.latency_us,
                        to_mb(free_before_big), to_mb(free_before_big));

                if (probe_after.max_chunk_bytes > 0) {
                    const size_t min_probe = 64 * 1024;
                    probe_geometric_sweep(probe_after.max_chunk_bytes, min_probe, 100, csv);
                }
            }
        }

        for (void* ptr : hostages) {
            CHECK_CUDA(cudaFree(ptr));
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
