#!/bin/bash

# ==============================================================================
# Script: run_concurrent_tests.sh
# Purpose: Run Check 10 (Launch Latency) and Check 11 (Lock Contention).
# note: for H100, this script will run with less than 80 GB being used, change the allocs accordingly
#
# Usage:
#   chmod +x run_concurrent_tests.sh
#   ./run_concurrent_tests.sh
# ==============================================================================

set -e

# 1. Resolve Script Directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
BUILD_DIR="${SCRIPT_DIR}/build"
REPORT_DIR="${SCRIPT_DIR}/data/nsys_reports"
DATA_DIR_10="${SCRIPT_DIR}/data/check10"
DATA_DIR_11="${SCRIPT_DIR}/data/check11"

# 2. Prerequisites
if [ ! -d "$BUILD_DIR" ]; then
    echo "Error: 'build' directory not found at $BUILD_DIR"
    exit 1
fi

mkdir -p "$REPORT_DIR"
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

# Workload Parameters (Tune these here without recompiling)
ALLOC_MB=2
ALLOCS_PER_STREAM=980   # For Check 10
ALLOCS_PER_THREAD=980    # For Check 11

echo "========================================================"
echo "Starting Concurrent Test Suite"
echo "Allocation Size: ${ALLOC_MB} MB"
echo "========================================================"

# ==============================================================================
# 1. Run Check 10: Baseline CPU Launch Latency
#    Configuration: 1 CPU Thread -> N Streams
# ==============================================================================
echo ""
echo ">>> Running Check 10: Launch Latency (1 Thread -> N Streams)"
echo "--------------------------------------------------------"

for t in "${THREADS[@]}"; do
    echo "[Check 10] Baseline: 1 Thread -> $t Streams"
    nsys profile \
        --trace=cuda,osrt \
        --stats=true \
        --force-overwrite=true \
        --output="${REPORT_DIR}/check10_base_${t}streams" \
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
echo ">>> Running Check 11: Scalability (N Threads -> N Pools/Streams)"
echo "--------------------------------------------------------"

for t in "${THREADS[@]}"; do
    # 2.1 Shared Pool Mode (High Contention)
    echo "[Check 11] Shared Pool: $t Threads"
    nsys profile \
        --trace=cuda,osrt \
        --stats=true \
        --force-overwrite=true \
        --output="${REPORT_DIR}/check11_shared_${t}threads" \
        ./check11_scalability_isolation "$t" shared "$ALLOCS_PER_THREAD" "$ALLOC_MB"
        # Give the system a moment to settle
        sleep 3

    # 2.2 Distinct Pool Mode (No Contention)
    echo "[Check 11] Distinct Pools: $t Threads"
    nsys profile \
        --trace=cuda,osrt \
        --stats=true \
        --force-overwrite=true \
        --output="${REPORT_DIR}/check11_distinct_${t}threads" \
        ./check11_scalability_isolation "$t" distinct "$ALLOCS_PER_THREAD" "$ALLOC_MB"
        
        # Give the system a moment to settle
        sleep 3
done

# MOVE RESULTS
echo "Moving Check 11 CSVs..."
mv check11_*.csv "$DATA_DIR_11/" 2>/dev/null || true

echo ""
echo "========================================================"
echo "All experiments completed."
echo "Results moved to data/check10/ and data/check11/"
echo "========================================================"