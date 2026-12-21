# RECONSTRUCTED AND UNVERIFIED: corrected main-target CMakeLists.
# The historical root cpp/CMakeLists.txt was corrupted at lines 25-26.
# This file was not compiled during Stage 2.
cmake_minimum_required(VERSION 3.20)

project(realtime_neural_decoder LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(onnxruntime CONFIG REQUIRED)

add_executable(
    neural_decoder
    src/main.cpp
)

target_include_directories(
    neural_decoder
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(
    neural_decoder
    PRIVATE
    onnxruntime::onnxruntime
)

target_compile_options(
    neural_decoder
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)
