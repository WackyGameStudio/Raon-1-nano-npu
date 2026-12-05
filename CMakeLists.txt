cmake_minimum_required(VERSION 3.22)
project(raon1_nano_npu LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(FastFlowLMModelExtension CONFIG REQUIRED)

if(NOT EXISTS "${FastFlowLMModelExtension_SCHEMA_DIR}/model-extension-manifest-v1.schema.json")
    message(FATAL_ERROR "FastFlowLM model-extension manifest schema not found")
endif()

add_library(raon_model_extension SHARED
    src/extension/raon_extension.cpp
)

target_link_libraries(raon_model_extension PRIVATE FastFlowLM::ModelExtension)
set_target_properties(raon_model_extension PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bundle"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bundle"
)

add_custom_command(TARGET raon_model_extension POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/bundle"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/src/extension/extension.json"
        "${CMAKE_BINARY_DIR}/bundle/extension.json"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/src/extension/catalog.json"
        "${CMAKE_BINARY_DIR}/bundle/catalog.json"
    COMMENT "Staging FastFlowLM extension bundle manifests"
)
