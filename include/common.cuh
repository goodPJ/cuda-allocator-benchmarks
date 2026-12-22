// include/common.cuh
#pragma once
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <sstream>
#include <system_error>

//Error Checker
#define CHECK_CUDA(call)                                             \
    do {                                                             \
        cudaError_t _e = (call);                                     \
        if (_e != cudaSuccess) {                                     \
            std::ostringstream _oss;                                 \
            _oss << "CUDA error " << cudaGetErrorString(_e)          \
                 << " at " << __FILE__ << ":" << __LINE__;           \
            throw std::runtime_error(_oss.str());                    \
        }                                                            \
    } while (0)

//Unit conversions
inline double to_mb(size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

inline size_t align_up(size_t value, size_t alignment) {
    if (alignment == 0) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

inline size_t align_down(size_t value, size_t alignment) {
    if (alignment == 0) return value;
    return (value / alignment) * alignment;
}

//Unified GPU Timer
struct GpuTimer {
    cudaEvent_t start, stop;
    GpuTimer() {
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;
    GpuTimer(GpuTimer&& other) noexcept : start(other.start), stop(other.stop) {
        other.start = nullptr;
        other.stop = nullptr;
    }
    GpuTimer& operator=(GpuTimer&& other) noexcept {
        if (this != &other) {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            start = other.start;
            stop = other.stop;
            other.start = nullptr;
            other.stop = nullptr;
        }
        return *this;
    }
    ~GpuTimer() {
        if (start) {
            cudaEventDestroy(start);
        }
        if (stop) {
            cudaEventDestroy(stop);
        }
    }
    void tic(cudaStream_t stream = 0) {
        CHECK_CUDA(cudaEventRecord(start, stream));
    }
    float toc(cudaStream_t stream = 0) {
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        return ms; // returns ms
    }
};

inline constexpr const char* kDataDir = "data";

inline std::string csv_path(const std::string& filename) {
    return std::string(kDataDir) + "/" + filename;
}

//CSV Writer Helper
struct CsvWriter {
    std::ofstream ofs;
    CsvWriter(const std::string& path, const std::string& header) {
        std::filesystem::path p(path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
            if (ec) {
                std::ostringstream _oss;
                _oss << "Failed to create directories for CSV: " << path
                     << " (" << ec.message() << ")";
                throw std::runtime_error(_oss.str());
            }
        }
        ofs.open(path);
        if (!ofs.is_open()) {
            std::ostringstream _oss;
            _oss << "Failed to open CSV: " << path;
            throw std::runtime_error(_oss.str());
        }
        ofs << header << "\n";
    }
    
    template<typename T>
    void log(const std::vector<T>& values) {
        for (size_t i = 0; i < values.size(); ++i) {
            ofs << values[i] << (i == values.size() - 1 ? "" : ",");
        }
        ofs << "\n";
    }
};
