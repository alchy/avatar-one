#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build/ui"
BIN="${BUILD_DIR}/avatar-one-gui"

if [[ ! -x "${BIN}" ]]; then
    echo "[run-gui] Building avatar-one-gui in ${BUILD_DIR}..."
    CMAKE_GEN_ARGS=()
    if command -v ninja >/dev/null 2>&1; then
        CMAKE_GEN_ARGS=(-G Ninja)
    fi
    cmake -S "${SCRIPT_DIR}/ui" -B "${BUILD_DIR}" "${CMAKE_GEN_ARGS[@]}"
    cmake --build "${BUILD_DIR}" -j 4
fi

export ITHACA_THREADS="${ITHACA_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="${SCRIPT_DIR}/python/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${BIN}" "$@"
