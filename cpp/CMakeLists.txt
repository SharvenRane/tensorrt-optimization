cmake_minimum_required(VERSION 3.24)
project(trt_pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# 12.0 is Blackwell (RTX 50 series). Override with -DCMAKE_CUDA_ARCHITECTURES=... for other GPUs.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

find_package(CUDAToolkit REQUIRED)

# TensorRT: headers and libraries, from a TensorRT tarball or distro packages.
set(TENSORRT_INCLUDE_DIR "" CACHE PATH "Directory containing NvInfer.h")
set(TENSORRT_LIB_DIR "" CACHE PATH "Directory containing libnvinfer and libnvonnxparser")
option(BUILD_TRT "Build the TensorRT pipeline (needs TensorRT)" ON)

add_library(preprocess STATIC
  src/resample.cpp
  src/preprocess_cuda.cu
  src/image_io.cpp)
target_include_directories(preprocess PUBLIC src third_party)
target_link_libraries(preprocess PUBLIC CUDA::cudart)
target_compile_options(preprocess PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
set_source_files_properties(src/image_io.cpp PROPERTIES COMPILE_OPTIONS "-w")

add_executable(test_preprocess tests/test_preprocess.cpp)
target_link_libraries(test_preprocess PRIVATE preprocess)

enable_testing()
add_test(NAME preprocess_random COMMAND test_preprocess)

if(BUILD_TRT)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  find_path(NVINFER_INCLUDE NvInfer.h HINTS ${TENSORRT_INCLUDE_DIR} REQUIRED)
  find_library(NVINFER_LIB NAMES nvinfer libnvinfer.so.10 HINTS ${TENSORRT_LIB_DIR} REQUIRED)
  find_library(NVONNXPARSER_LIB NAMES nvonnxparser libnvonnxparser.so.10 HINTS ${TENSORRT_LIB_DIR} REQUIRED)

  add_executable(trt_pipeline src/main.cpp src/trt_engine.cpp)
  target_include_directories(trt_pipeline SYSTEM PRIVATE ${NVINFER_INCLUDE})
  target_link_libraries(trt_pipeline PRIVATE preprocess ${NVINFER_LIB} ${NVONNXPARSER_LIB} CUDA::nvtx3 OpenMP::OpenMP_CXX)
  target_compile_options(trt_pipeline PRIVATE -Wall -Wextra)
endif()
