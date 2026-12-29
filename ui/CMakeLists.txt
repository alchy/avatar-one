# avatar-one C++ GUI over ithaca-lib (invokes avatar_one.sdk.workflow via ithaca-job-events/1).
# Build:
#   cmake -S ui -B build/ui -G Ninja && cmake --build build/ui && ctest --test-dir build/ui --output-on-failure
# Cross-build Windows x86_64 (MinGW-w64):
#   cmake -S ui -B build/ui-win64 -G Ninja -DCMAKE_TOOLCHAIN_FILE=../ithaca-lib/cmake/toolchains/mingw-w64-x86_64.cmake && cmake --build build/ui-win64
cmake_minimum_required(VERSION 3.22)
project(avatar_one_ui
    DESCRIPTION "Thin C++ GUI for avatar-one over ithaca-lib"
    LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(AVATAR_ONE_UI_BUILD_TESTS "Build C++ UI core & EmbeddedView tests (doctest/CTest)" ON)

get_filename_component(AVATAR_ONE_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

include(cmake/FindIthacaLibDir.cmake)
set(ITHACA_LIB_WITH_GUI    ON  CACHE BOOL "" FORCE)
set(ITHACA_LIB_WITH_VIEW3D ON  CACHE BOOL "" FORCE)
set(ITHACA_LIB_WITH_AUDIO  OFF CACHE BOOL "" FORCE)
set(ITHACA_LIB_WITH_MIDI   OFF CACHE BOOL "" FORCE)
set(ITHACA_LIB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${ITHACA_LIB_DIR}" "${CMAKE_BINARY_DIR}/ithaca-lib" EXCLUDE_FROM_ALL)
ithaca_lib_require(VERSION 0.1)

# 1. Headless core: JSONL ithaca-job-events/1 & AvatarIntent/1 parser + workflow subprocess runner.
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
set_target_properties(avatar_one_ui_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(avatar_one_ui_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(avatar_one_ui_core PUBLIC ithaca::process ithaca::io ithaca::core)
target_compile_definitions(avatar_one_ui_core PRIVATE
    AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")

# 2. Shared view::IApp UI library over ithaca::gui_core + ithaca::render_api (0 SDL3 / 0 OpenGL symbols).
#    Hostable both in standalone windows (ithaca::gui) and in native NSView*/HWND plugins (ithaca::gui_embedded).
add_library(avatar_one_ui_views STATIC
    src/avatar_one_app.cpp
    src/avatar_one_app_jobs.cpp
    src/avatar_one_app_monitor.cpp
    src/avatar_one_app_ui.cpp
    src/editor_panels.cpp
    src/editor_panels_studio.cpp
    src/head_fit_app.cpp
    src/head_fit_deform.cpp
    src/head_fit_panels.cpp
    src/head_module.cpp
    src/live_preview_watcher.cpp
    src/preview_3d.cpp
    src/scene_viewport_3d.cpp
    src/scene_viewport_3d_overlays.cpp)
ithaca_target_defaults(avatar_one_ui_views)
set_target_properties(avatar_one_ui_views PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_dependencies(avatar_one_ui_views ithaca_view3d)
target_link_libraries(avatar_one_ui_views
    PUBLIC
        avatar_one_ui_core
        ithaca::gui_core
        ithaca::view
        ithaca::view3d_core
        ithaca::render_api
    PRIVATE
        "$<TARGET_FILE:ithaca_view3d>")
target_compile_definitions(avatar_one_ui_views PRIVATE
    AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")

# 3. Standalone SDL3 + OpenGL 3.3 applications over ithaca::gui.
ithaca_add_executable(avatar-one-gui
    SOURCES
        src/main.cpp
    DEPS
        avatar_one_ui_views
        ithaca::gui
    OUTPUT_DIR "${CMAKE_BINARY_DIR}")
target_compile_definitions(avatar-one-gui PRIVATE
    AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")

ithaca_add_executable(avatar-fit-head-editor
    SOURCES
        src/head_fit_main.cpp
    DEPS
        avatar_one_ui_views
        ithaca::gui
    OUTPUT_DIR "${CMAKE_BINARY_DIR}")
target_compile_definitions(avatar-fit-head-editor PRIVATE
    AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")

# 4. CTest suites: headless core + offscreen Metal/D3D11 EmbeddedView host test (0 SDL3 / 0 OpenGL).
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

    set(_embedded_extra_libs "")
    if(APPLE)
        set_source_files_properties(tests/test_avatar_one_embedded.cpp PROPERTIES
            LANGUAGE CXX
            COMPILE_OPTIONS "-xobjective-c++;-fobjc-arc")
        list(APPEND _embedded_extra_libs "-framework AppKit" "-framework Foundation")
    elseif(WIN32)
        list(APPEND _embedded_extra_libs user32)
    endif()

    ithaca_add_executable(test_avatar_one_embedded
        SOURCES
            tests/test_avatar_one_embedded.cpp
        DEPS
            avatar_one_ui_views
            ithaca::gui_embedded
            ithaca::3p_doctest
            ${_embedded_extra_libs}
        OUTPUT_DIR "${CMAKE_BINARY_DIR}")
    target_compile_definitions(test_avatar_one_embedded PRIVATE
        AVATAR_ONE_REPO_ROOT="${AVATAR_ONE_REPO_ROOT}")
    add_test(NAME test_avatar_one_embedded COMMAND test_avatar_one_embedded)
    set_tests_properties(test_avatar_one_embedded PROPERTIES SKIP_RETURN_CODE 77)
endif()
