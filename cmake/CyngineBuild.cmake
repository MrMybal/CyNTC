# Build conditions of Cyngine (docs/BuildManifest.md). The engine compiles CyNTC's sources itself
# with its own options; these settings reproduce them in a standalone build:
#
#   CYNTC_CYNGINE_STRICT=ON   Clang only (clang-cl on Windows): /W4 /WX or -Wall -Wextra -Wpedantic
#                             -Werror, no floating-point contraction, /MD + _ITERATOR_DEBUG_LEVEL=0,
#                             position-independent code; CyNNL is built with CYNNL_CYNGINE_STRICT.
#   CYNTC_CYNGINE_TIER=<tier> Debug, Development, Test or Shipping: optimisation, NDEBUG and the
#                             CYNGINE_BUILD_<TIER> / CYNGINE_ASSERTS definitions of that tier, for
#                             CyNTC's targets and the CyNNL / third-party code they compile.
#                             Implies CYNTC_CYNGINE_STRICT.

option(CYNTC_CYNGINE_STRICT "Compile CyNTC targets with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CYNTC_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping (implies CYNTC_CYNGINE_STRICT)")
set_property(CACHE CYNTC_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)

if(NOT CYNTC_CYNGINE_TIER STREQUAL "")
    if(NOT CYNTC_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CYNTC_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CYNTC_CYNGINE_TIER}')")
    endif()
    set(CYNTC_CYNGINE_STRICT ON)
    # The tier alone decides optimisation and NDEBUG, whatever CMAKE_BUILD_TYPE says (also for the
    # CyNNL subproject, which inherits these variables; cyntc_apply_cyngine_tier() is applied to
    # its targets after add_subdirectory).
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_C_FLAGS_${_cfg} "")
        set(CMAKE_CXX_FLAGS_${_cfg} "")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "")
    endforeach()
endif()

if(CYNTC_CYNGINE_STRICT)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "CYNTC_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
    endif()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(CYNNL_CYNGINE_STRICT ON CACHE BOOL "" FORCE)
    set(CYNNL_WARNINGS_AS_ERRORS ON CACHE BOOL "" FORCE)
    message(STATUS "CyNTC: Cyngine strict build (tier: '${CYNTC_CYNGINE_TIER}')")
endif()

# Optimisation, NDEBUG and the engine's definitions of the tier (every target CyNTC compiles,
# CyNNL and third-party code included).
function(cyntc_apply_cyngine_tier target_name)
    if(CYNTC_CYNGINE_TIER STREQUAL "")
        return()
    endif()
    string(TOUPPER "${CYNTC_CYNGINE_TIER}" _tier)
    target_compile_definitions(${target_name} PRIVATE CYNGINE_BUILD_${_tier}=1)
    if(CYNTC_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=1)
    else()
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=0 NDEBUG)
    endif()
    if(CYNTC_CYNGINE_TIER STREQUAL "Debug")
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/Od,-O0>)
    elseif(CYNTC_CYNGINE_TIER STREQUAL "Shipping")
        # ThinLTO: the archiver must be llvm-lib / llvm-ar (the Cyngine toolchain file sets them).
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/clang:-O3,-O3> -flto=thin)
        if(NOT MSVC)
            target_link_options(${target_name} PRIVATE -flto=thin)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
    endif()
endfunction()

# Options of a Cyngine build that are not warnings (C runtime, floating point, debug info).
function(cyntc_apply_cyngine_strict target_name)
    if(NOT CYNTC_CYNGINE_STRICT)
        return()
    endif()
    if(MSVC)
        # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
        target_compile_options(${target_name} PRIVATE /utf-8 /Zi /clang:-ffp-contract=off /clang:-fno-fast-math
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
        target_compile_definitions(${target_name} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
        set_target_properties(${target_name} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
        target_link_options(${target_name} PRIVATE /DEBUG)
    else()
        target_compile_options(${target_name} PRIVATE -g -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math)
        target_link_options(${target_name} PRIVATE -fuse-ld=lld)
        # Cyngine links libstdc++ statically into the executable.
        get_target_property(_type ${target_name} TYPE)
        if(_type STREQUAL "EXECUTABLE")
            target_link_options(${target_name} PRIVATE -static-libstdc++ -static-libgcc)
        endif()
    endif()
    cyntc_apply_cyngine_tier(${target_name})
endfunction()

# Warnings of CyNTC's own code. In a strict build: exactly the engine's (/W4 /WX or
# -Wall -Wextra -Wpedantic -Werror), with no suppression, since the engine adds none.
function(cyntc_configure_target target_name)
    cyntc_apply_cyngine_strict(${target_name})
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CYNTC_CYNGINE_STRICT)
            target_compile_options(${target_name} PRIVATE /WX)
        elseif(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            # cl.exe only: C4324 (padding from alignas), C4100 (unused parameter), C4201 (anonymous struct)
            target_compile_options(${target_name} PRIVATE /wd4324 /wd4100 /wd4201)
            if(CMAKE_GENERATOR MATCHES "Visual Studio")
                target_compile_options(${target_name} PRIVATE /MP)
            endif()
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
        if(CYNTC_CYNGINE_STRICT)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# Third-party code CyNTC compiles itself (no warning flags of its own, but the engine's C runtime,
# floating-point model and tier).
function(cyntc_configure_third_party_target target_name)
    cyntc_apply_cyngine_strict(${target_name})
endfunction()
