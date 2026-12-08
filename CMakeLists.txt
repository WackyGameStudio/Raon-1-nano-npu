cmake_minimum_required(VERSION 3.22)
project(raon1_nano_npu LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    # Match FastFlowLM extension provider static CRT convention for tokenizers-cpp.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

set(FLM_REF_DIR "${CMAKE_CURRENT_SOURCE_DIR}/refs/FastFlowLM"
    CACHE PATH "Path to ROCm/FastFlowLM reference tree (for nlohmann/minja/tokenizers-cpp)")
set(FLM_TOKENIZERS_CPP_DIR "${FLM_REF_DIR}/third_party/tokenizers-cpp"
    CACHE PATH "Path to tokenizers-cpp source tree")

if(NOT EXISTS "${FLM_REF_DIR}/src/include/nlohmann/json.hpp")
    message(FATAL_ERROR "FLM_REF_DIR must point to an initialized ROCm/FastFlowLM checkout")
endif()

option(RAON_ENABLE_XRT "Enable AMD XDNA 2 NPU linear executor (XRT or HRX)" ON)
option(FLM_USE_HRX "Use the HRX amdxdna NPU runtime instead of XRT (0=XRT default, 1=HRX)" OFF)
set(RAON_XRT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/refs/xrt_win_deps/XRT/src/runtime_src/core/include"
    CACHE PATH "Path to XRT core runtime headers")
set(RAON_XRT_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/refs/xrt_win_deps/xrtNPUfromDLL"
    CACHE PATH "Path to xrt_coreutil import library directory")

set(RAON_HAVE_XRT FALSE)
if(RAON_ENABLE_XRT)
    if(FLM_USE_HRX)
        find_package(hrx CONFIG REQUIRED)
        set(RAON_HAVE_XRT TRUE)
    elseif(EXISTS "${RAON_XRT_INCLUDE_DIR}/xrt/xrt_bo.h"
       AND EXISTS "${RAON_XRT_LIB_DIR}/xrt_coreutil.lib"
       AND EXISTS "${FLM_REF_DIR}/src/lib/xrt/aiebu_static.lib")
        set(RAON_HAVE_XRT TRUE)
    endif()
endif()

# ---------------------------------------------------------------------------
# 1. Runtime-neutral core inference library
# ---------------------------------------------------------------------------
set(RAON_CORE_SOURCES
    src/core/prefix_cache.cpp
    src/core/raon_q4nx.cpp
    src/core/cpu_linear_executor.cpp
    src/core/raon_model.cpp
)
if(RAON_HAVE_XRT)
    list(APPEND RAON_CORE_SOURCES src/core/xrt_linear_executor.cpp)
    if(FLM_USE_HRX)
        message(STATUS "HRX NPU offload enabled (FLM_USE_HRX=ON)")
    else()
        message(STATUS "XRT NPU offload enabled (XRT headers: ${RAON_XRT_INCLUDE_DIR})")
    endif()
else()
    message(STATUS "XRT/HRX NPU offload disabled (CPU AVX-512 executor only)")
endif()

add_library(raon_core STATIC ${RAON_CORE_SOURCES})
target_include_directories(raon_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
    "${FLM_REF_DIR}/src/include"
)
if(RAON_HAVE_XRT)
    target_compile_definitions(raon_core PUBLIC RAON_HAS_XRT=1)
    if(WIN32)
        target_compile_definitions(raon_core PRIVATE __WINDOWS__=1)
    endif()
    if(FLM_USE_HRX)
        target_compile_definitions(raon_core PUBLIC FLM_USE_HRX=1)
        target_link_libraries(raon_core PUBLIC hrx::hrx)
    else()
        target_include_directories(raon_core PRIVATE
            "${RAON_XRT_INCLUDE_DIR}"
        )
        target_link_libraries(raon_core PUBLIC
            "${RAON_XRT_LIB_DIR}/xrt_coreutil.lib"
            "${FLM_REF_DIR}/src/lib/xrt/aiebu_static.lib"
        )
        if(MSVC)
            # Ensure XRT headers pick standard C++ <any> instead of Boost.
            target_compile_options(raon_core PRIVATE /Zc:__cplusplus)
        endif()
    endif()
endif()
if(MSVC)
    target_compile_definitions(raon_core PUBLIC
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
    )
    target_compile_options(raon_core PRIVATE /arch:AVX512)
else()
    target_compile_options(raon_core PRIVATE -O3 -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma)
endif()

# ---------------------------------------------------------------------------
# 2. Standalone C++ oracle & snapshot test
# ---------------------------------------------------------------------------
add_executable(raon_core_test
    tests/test_raon_core.cpp
)
target_link_libraries(raon_core_test PRIVATE raon_core)
if(MSVC)
    target_compile_options(raon_core_test PRIVATE /arch:AVX512)
endif()

# ---------------------------------------------------------------------------
# 3. FastFlowLM C ABI v1 model extension (optional if SDK package is present)
# ---------------------------------------------------------------------------
find_package(FastFlowLMModelExtension CONFIG QUIET)
if(NOT FastFlowLMModelExtension_FOUND AND EXISTS "${FLM_REF_DIR}/src/cmake/FastFlowLMModelExtension.cmake")
    include("${FLM_REF_DIR}/src/cmake/FastFlowLMModelExtension.cmake")
    flm_add_model_extension_interface(flm_model_extension_ref)
    add_library(FastFlowLM::ModelExtension ALIAS flm_model_extension_ref)
    set(FastFlowLMModelExtension_FOUND TRUE)
endif()
if(FastFlowLMModelExtension_FOUND AND EXISTS "${FLM_TOKENIZERS_CPP_DIR}/CMakeLists.txt")
    if(WIN32)
        set(TOKENIZERS_CPP_RUST_FLAGS "-C target-feature=+crt-static"
            CACHE STRING "Rust flags for static CRT" FORCE)
        set(CARGO_EXTRA_ENVS "CFLAGS_x86_64_pc_windows_msvc=/MT"
            CACHE STRING "C flags for Rust crate native dependencies" FORCE)
    endif()

    add_subdirectory("${FLM_TOKENIZERS_CPP_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}/tokenizers-cpp"
        EXCLUDE_FROM_ALL)

    add_library(raon_model_extension SHARED
        src/extension/raon_extension.cpp
        src/extension/raon_frontend.cpp
        "${FLM_REF_DIR}/src/common/chat/chat_continue.cpp"
    )
    target_include_directories(raon_model_extension PRIVATE
        "${FLM_REF_DIR}/src/include"
    )
    target_link_libraries(raon_model_extension PRIVATE
        raon_core
        FastFlowLM::ModelExtension
        tokenizers_cpp
    )
    if(WIN32)
        target_link_libraries(raon_model_extension PRIVATE synchronization)
    endif()
    set_target_properties(raon_model_extension PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bundle"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bundle"
    )
    add_custom_command(
        OUTPUT
            "${CMAKE_BINARY_DIR}/bundle/extension.json"
            "${CMAKE_BINARY_DIR}/bundle/catalog.json"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/bundle"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/src/extension/extension.json"
            "${CMAKE_BINARY_DIR}/bundle/extension.json"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/src/extension/catalog.json"
            "${CMAKE_BINARY_DIR}/bundle/catalog.json"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/extension/extension.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/extension/catalog.json"
        COMMENT "Staging FastFlowLM extension bundle manifests"
    )
    add_custom_target(raon_extension_manifests ALL DEPENDS
        "${CMAKE_BINARY_DIR}/bundle/extension.json"
        "${CMAKE_BINARY_DIR}/bundle/catalog.json"
    )
    add_dependencies(raon_model_extension raon_extension_manifests)
endif()
