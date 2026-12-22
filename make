#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BUILD_TYPE="${BUILD_TYPE:-Release}"

usage() {
  cat <<'EOF'
Usage:
  ./make build
  ./make run all
  ./make run <target>

Environment:
  BUILD_TYPE=Release|Debug|RelWithDebInfo|MinSizeRel
EOF
}

do_build() {
  cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
  cmake --build "${BUILD_DIR}" -j
}

all_targets=(
  check01_lazy_vs_eager
  check02_memory_safety
  check03_host
  check03_baseline_device
  check05_batch_perf
  check06_pool_efficiency
  check07_hostage_pinning
  check08_hole_drill
  check08_hole_drill_legacy
  check08_hypo
  check09_cross_stream
  check10_mt_overlap
  check11_scalability_isolation
)

do_run_all() {
  for t in "${all_targets[@]}"; do
    "${BUILD_DIR}/${t}"
  done
}

do_run_one() {
  local target="$1"
  "${BUILD_DIR}/${target}"
}

cmd="${1:-}"
case "${cmd}" in
  build)
    do_build
    ;;
  run)
    sub="${2:-}"
    if [[ -z "${sub}" ]]; then
      usage
      exit 2
    fi
    if [[ "${sub}" == "all" ]]; then
      do_run_all
    else
      do_run_one "${sub}"
    fi
    ;;
  -h|--help|"")
    usage
    ;;
  *)
    echo "Unknown command: ${cmd}" >&2
    usage
    exit 2
    ;;
esac
