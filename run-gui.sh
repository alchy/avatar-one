#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build/ui"
BIN="${BUILD_DIR}/avatar-one-gui"

if [[ "${1:-}" == "cross-windows" || "${1:-}" == "--cross-windows" ]]; then
    WIN_BUILD_DIR="${SCRIPT_DIR}/build/ui-win64"
    ITHACA_DIR="${ITHACA_LIB_DIR:-}"
    if [[ -z "${ITHACA_DIR}" ]]; then
        for cand in "${SCRIPT_DIR}/../ithaca-lib" "${HOME}/Projects/ithaca-lib"; do
            if [[ -f "${cand}/cmake/toolchains/mingw-w64-x86_64.cmake" ]]; then
                ITHACA_DIR="$(cd "${cand}" && pwd)"
                break
            fi
        done
    fi
    if [[ -z "${ITHACA_DIR}" ]]; then
        echo "[run-gui] ERROR: ithaca-lib with cmake/toolchains/mingw-w64-x86_64.cmake not found." >&2
        exit 1
    fi
    CMAKE_GEN_ARGS=()
    if command -v ninja >/dev/null 2>&1; then
        CMAKE_GEN_ARGS=(-G Ninja)
    fi
    echo "[run-gui] Configuring Windows x86_64 cross-build in ${WIN_BUILD_DIR}..."
    cmake -S "${SCRIPT_DIR}/ui" -B "${WIN_BUILD_DIR}" "${CMAKE_GEN_ARGS[@]}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="${ITHACA_DIR}/cmake/toolchains/mingw-w64-x86_64.cmake"
    echo "[run-gui] Building Windows x86_64 targets in ${WIN_BUILD_DIR}..."
    nice -n 10 cmake --build "${WIN_BUILD_DIR}" -j 4
    echo "[run-gui] Windows x86_64 binaries ready in ${WIN_BUILD_DIR}:"
    ls -lh "${WIN_BUILD_DIR}"/*.exe
    exit 0
fi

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
        echo "[run-gui] Configuring avatar-one-gui in ${BUILD_DIR}..."
        CMAKE_GEN_ARGS=()
        if command -v ninja >/dev/null 2>&1; then
            CMAKE_GEN_ARGS=(-G Ninja)
        fi
        cmake -S "${SCRIPT_DIR}/ui" -B "${BUILD_DIR}" "${CMAKE_GEN_ARGS[@]}"
    fi
    echo "[run-gui] Building avatar-one-gui in ${BUILD_DIR}..."
    nice -n 10 cmake --build "${BUILD_DIR}" --target avatar-one-gui -j 3
fi

export ITHACA_THREADS="${ITHACA_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="${SCRIPT_DIR}/python/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${BIN}" "$@"
