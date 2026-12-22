#!/bin/bash

# ==============================================================================
# Script: run_pure_tests.sh
# Purpose: Run Check 10 & 11 WITHOUT profiler overhead (Pure Execution).
#          Generates clean CSV data for throughput analysis.
#
# Usage:
#   chmod +x run_pure_tests.sh
#   ./run_pure_tests.sh
# ==============================================================================

set -e

# 1. Resolve Script Directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
BUILD_DIR="${SCRIPT_DIR}/build"
DATA_DIR_10="${SCRIPT_DIR}/data/check10"
DATA_DIR_11="${SCRIPT_DIR}/data/check11"

# 2. Prerequisites
if [ ! -d "$BUILD_DIR" ]; then
    echo "Error: 'build' directory not found at $BUILD_DIR"
    exit 1
fi

mkdir -p "$DATA_DIR_10"
mkdir -p "$DATA_DIR_11"

cd "$BUILD_DIR"

if [ ! -f "./check10_mt_overlap" ] || [ ! -f "./check11_scalability_isolation" ]; then
    echo "Error: Binaries not found in $BUILD_DIR"
    echo "Please compile 'check10_mt_overlap' and 'check11_scalability_isolation' first."
    exit 1
fi

# --- Configuration ---
# Threads/Streams sweep
THREADS=(1 2 4 8)

# Workload Parameters (High stats, no overhead)
ALLOC_MB=2
ALLOCS_PER_STREAM=980   # For Check 10
ALLOCS_PER_THREAD=980   # For Check 11

echo "========================================================"
echo "Starting PURE (No-Profiler) Test Suite"
echo "Allocation Size: ${ALLOC_MB} MB"
echo "Check 10 Allocs: ${ALLOCS_PER_STREAM} per stream"
echo "Check 11 Allocs: ${ALLOCS_PER_THREAD} per thread"
echo "========================================================"

# ==============================================================================
# 1. Run Check 10: Baseline CPU Launch Latency
#    Configuration: 1 CPU Thread -> N Streams
# ==============================================================================
echo ""
echo ">>> Running Check 10: Launch Latency (Pure)"
echo "--------------------------------------------------------"

for t in "${THREADS[@]}"; do
    echo "[Check 10] Baseline: 1 Thread -> $t Streams"
    
    # Run binary directly (No nsys)
    ./check10_mt_overlap "$t" "$ALLOCS_PER_STREAM" "$ALLOC_MB"
        
    # Give the system a moment to settle
    sleep 3
done

# MOVE RESULTS
echo "Moving Check 10 CSVs..."
mv check10_*.csv "$DATA_DIR_10/" 2>/dev/null || true

# ==============================================================================
# 2. Run Check 11: Scalability (Locking vs Sharding)
#    Configuration: N CPU Threads -> N Streams (1:1 mapping)
# ==============================================================================
echo ""
echo ">>> Running Check 11: Scalability (Pure)"
echo "--------------------------------------------------------"

for t in "${THREADS[@]}"; do
    # 2.1 Shared Pool Mode
    echo "[Check 11] Shared Pool: $t Threads"
    
    # Run binary directly
    ./check11_scalability_isolation "$t" shared "$ALLOCS_PER_THREAD" "$ALLOC_MB"
    
    sleep 3

    # 2.2 Distinct Pool Mode
    echo "[Check 11] Distinct Pools: $t Threads"
    
    # Run binary directly
    ./check11_scalability_isolation "$t" distinct "$ALLOCS_PER_THREAD" "$ALLOC_MB"
        
    sleep 3
done

# MOVE RESULTS
echo "Moving Check 11 CSVs..."
mv check11_*.csv "$DATA_DIR_11/" 2>/dev/null || true

echo ""
echo "========================================================"
echo "Pure experiments completed."
echo "Clean CSV data moved to data/check10/ and data/check11/"
echo "========================================================"