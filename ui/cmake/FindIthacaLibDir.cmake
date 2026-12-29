# Locate shared ithaca-lib source tree (read-only dependency).
# Search order:
#   1. -DITHACA_LIB_DIR=<path>
#   2. $ENV{ITHACA_LIB_DIR}
#   3. Sibling ../../../ithaca-lib (next to avatar-one)
#   4. ~/Projects/ithaca-lib

function(_avatar_one_ithaca_valid dir out_var)
    if(EXISTS "${dir}/CMakeLists.txt" AND EXISTS "${dir}/include/ithaca/core/version.h")
        set(${out_var} TRUE PARENT_SCOPE)
    else()
        set(${out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()

set(_candidates "")
if(ITHACA_LIB_DIR)
    list(APPEND _candidates "${ITHACA_LIB_DIR}")
elseif(DEFINED ENV{ITHACA_LIB_DIR} AND NOT "$ENV{ITHACA_LIB_DIR}" STREQUAL "")
    list(APPEND _candidates "$ENV{ITHACA_LIB_DIR}")
else()
    list(APPEND _candidates "${CMAKE_CURRENT_LIST_DIR}/../../../ithaca-lib")
    if(WIN32)
        set(_home "$ENV{USERPROFILE}")
    else()
        set(_home "$ENV{HOME}")
    endif()
    list(APPEND _candidates "${_home}/Projects/ithaca-lib")
endif()

set(_found "")
foreach(_cand IN LISTS _candidates)
    file(TO_CMAKE_PATH "${_cand}" _cand)
    get_filename_component(_cand "${_cand}" ABSOLUTE)
    _avatar_one_ithaca_valid("${_cand}" _ok)
    if(_ok)
        set(_found "${_cand}")
        break()
    endif()
endforeach()

if(NOT _found)
    string(REPLACE ";" "\n    " _tried "${_candidates}")
    message(FATAL_ERROR
        "avatar-one ui: ithaca-lib not found. Tried:\n    ${_tried}\n"
        "Pass -DITHACA_LIB_DIR=<path-to-ithaca-lib> or clone into ~/Projects/ithaca-lib.")
endif()

set(ITHACA_LIB_DIR "${_found}" CACHE PATH "Path to ithaca-lib source tree" FORCE)
message(STATUS "avatar-one ui: ithaca-lib at ${ITHACA_LIB_DIR}")
