#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build/ui"
BIN="${BUILD_DIR}/avatar-fit-head-editor"

REBUILD=0
if [[ "${1:-}" == "--rebuild" ]]; then
    REBUILD=1
    shift
fi

NEED_BUILD=0
if [[ ! -x "${BIN}" || "${REBUILD}" -eq 1 ]]; then
    NEED_BUILD=1
elif [[ -d "${BUILD_DIR}" ]] && find "${SCRIPT_DIR}/ui/src" "${SCRIPT_DIR}/ui/include" "${SCRIPT_DIR}/ui/CMakeLists.txt" -newer "${BIN}" -print -quit 2>/dev/null | grep -q .; then
    NEED_BUILD=1
fi

if [[ "${NEED_BUILD}" -eq 1 ]]; then
    if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
        echo "[run-gui-head] Configuring avatar-fit-head-editor in ${BUILD_DIR}..."
        CMAKE_GEN_ARGS=()
        if command -v ninja >/dev/null 2>&1; then
            CMAKE_GEN_ARGS=(-G Ninja)
        fi
        cmake -S "${SCRIPT_DIR}/ui" -B "${BUILD_DIR}" "${CMAKE_GEN_ARGS[@]}"
    fi
    echo "[run-gui-head] Building avatar-fit-head-editor in ${BUILD_DIR}..."
    nice -n 10 cmake --build "${BUILD_DIR}" --target avatar-fit-head-editor -j 3
fi

export ITHACA_THREADS="${ITHACA_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="${SCRIPT_DIR}/python/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${BIN}" "$@"
