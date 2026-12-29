# avatar-one C++ GUI over ithaca-lib (invokes avatar_one.sdk.workflow via ithaca-job-events/1).
# Build:
#   cmake -S ui -B build/ui -G Ninja && cmake --build build/ui && ctest --test-dir build/ui --output-on-failure
cmake_minimum_required(VERSION 3.22)
project(avatar_one_ui
    DESCRIPTION "Thin C++ GUI for avatar-one over ithaca-lib"
    LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(AVATAR_ONE_UI_BUILD_TESTS "Build C++ UI core tests (doctest/CTest)" ON)

get_filename_component(AVATAR_ONE_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

include(cmake/FindIthacaLibDir.cmake)
set(ITHACA_LIB_WITH_GUI    ON  CACHE BOOL "" FORCE)
set(ITHACA_LIB_WITH_VIEW3D ON  CACHE BOOL "" FORCE)
set(ITHACA_LIB_WITH_AUDIO  OFF CACHE BOOL "" FORCE)
set(ITHACA_LIB_WITH_MIDI   OFF CACHE BOOL "" FORCE)
set(ITHACA_LIB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${ITHACA_LIB_DIR}" "${CMAKE_BINARY_DIR}/ithaca-lib" EXCLUDE_FROM_ALL)
ithaca_lib_require(VERSION 0.1)

# Headless core: JSONL ithaca-job-events/1 & AvatarIntent/1 parser + workflow subprocess runner.
add_library(avatar_one_ui_core STATIC
    src/job_event.cpp
    src/editor_controls.cpp
    src/editor_ctl.cpp
    src/head_bank_registry.cpp
    src/mesh_clip.cpp
    src/pipeline_hash.cpp
    src/preview_data.cpp
    src/preview_data_loader.cpp
    src/workflow_runner.cpp)
ithaca_target_defaults(avatar_one_ui_core)
target_include_directories(avatar_one_ui_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(avatar_one_ui_core PUBLIC ithaca::process ithaca::io ithaca::core)
target_compile_definitions(avatar_one_ui_core PRIVATE
    AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")

# Thin GUI app over ithaca::gui + ithaca::view (no direct ImGui/SDL/OpenGL calls).
ithaca_add_executable(avatar-one-gui
    SOURCES
        src/avatar_one_app.cpp
        src/avatar_one_app_jobs.cpp
        src/avatar_one_app_monitor.cpp
        src/avatar_one_app_ui.cpp
        src/editor_panels.cpp
        src/editor_panels_studio.cpp
        src/head_module.cpp
        src/live_preview_watcher.cpp
        src/preview_3d.cpp
        src/scene_viewport_3d.cpp
        src/scene_viewport_3d_overlays.cpp
        src/main.cpp
    DEPS
        avatar_one_ui_core
        ithaca::gui
        ithaca::view
        ithaca::view3d
    OUTPUT_DIR "${CMAKE_BINARY_DIR}")

# Dedicated 60fps OpenGL Neck/Head Fit Editor (`./run-gui-head.sh`).
ithaca_add_executable(avatar-fit-head-editor
    SOURCES
        src/head_fit_app.cpp
        src/head_fit_deform.cpp
        src/head_fit_panels.cpp
    DEPS
        avatar_one_ui_core
        ithaca::gui
        ithaca::view
        ithaca::view3d
    OUTPUT_DIR "${CMAKE_BINARY_DIR}")
target_compile_definitions(avatar-fit-head-editor PRIVATE
    AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")

if(AVATAR_ONE_UI_BUILD_TESTS)
    enable_testing()
    ithaca_add_executable(test_avatar_one_ui
        SOURCES
            tests/test_avatar_one_ui.cpp
            tests/test_avatar_one_ui_extra.cpp
        DEPS avatar_one_ui_core ithaca::3p_doctest
        OUTPUT_DIR "${CMAKE_BINARY_DIR}")
    target_compile_definitions(test_avatar_one_ui PRIVATE
        AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")
    add_test(NAME test_avatar_one_ui COMMAND test_avatar_one_ui)
endif()
