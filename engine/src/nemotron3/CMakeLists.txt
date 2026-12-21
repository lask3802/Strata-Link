# strata-nemotron3: standalone Nemotron Cascade 3 (nemotron_h_moe) engine.
#
#   cmake -S engine/src/nemotron3 -B build-nemotron3 [-DNEMOTRON3_CUDA=ON]
#   cmake --build build-nemotron3 -j4 && ctest --test-dir build-nemotron3 --output-on-failure
#
# Reuses Strata's header-only GGUF reader (include/strata/artifact/gguf_reader.hpp) and Strata's own
# SIMD quantization layer (strata_quant, zero ggml dependency).
cmake_minimum_required(VERSION 3.24)
project(strata_nemotron3 LANGUAGES CXX)

set(NEMOTRON3_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT NEMOTRON3_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(NEMOTRON3_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT NEMOTRON3_VERSION)
  set(NEMOTRON3_VERSION "0.1.88")
endif()
message(STATUS "strata-nemotron3 version ${NEMOTRON3_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(NEMOTRON3_CUDA "Build the opt-in CUDA backend for strata-nemotron3" OFF)
set(NEMOTRON3_CUDA_ARCH "80;86;89;90" CACHE STRING "CUDA architectures (semicolon list)")

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(Threads REQUIRED)

if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")
  set(STRATA_CPU_X86 ON)
else()
  set(STRATA_CPU_X86 OFF)
endif()

# Reuse Strata's own quant layer (AVX2/FMA/F16C, AVX-512 VNNI, ARM NEON; no ggml).
set(STRATA_QUANT_ROOT "${engine_root}")
set(STRATA_QUANT_NO_GGML ON)
set(STRATA_BUILD_TESTS OFF)
include("${engine_root}/cmake/backends/quant.cmake")
strata_quant_layer()

option(NEMOTRON3_STAGE_TLS "Link OpenSSL for Nemotron3 remote-stage mutual TLS 1.3" ON)

add_library(nemotron3_core STATIC
  nemotron3_model.cpp
  nemotron3_engine.cpp
  nemotron3_remote.cpp)
target_include_directories(nemotron3_core PUBLIC "${engine_root}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(nemotron3_core PUBLIC strata_quant Threads::Threads)
if(WIN32)
  target_link_libraries(nemotron3_core PUBLIC ws2_32)
endif()
if(NEMOTRON3_STAGE_TLS)
  find_package(OpenSSL 1.1.1 QUIET)
  if(OPENSSL_FOUND)
    target_sources(nemotron3_core PRIVATE "${engine_root}/src/net/stage_tls.cpp")
    target_compile_definitions(nemotron3_core PRIVATE STRATA_HAVE_OPENSSL=1)
    target_link_libraries(nemotron3_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    if(WIN32)
      target_link_libraries(nemotron3_core PUBLIC crypt32 user32 advapi32)
    endif()
    message(STATUS "strata-nemotron3: remote-stage TLS 1.3 enabled (OpenSSL ${OPENSSL_VERSION})")
  else()
    message(STATUS "strata-nemotron3: OpenSSL not found; remote-stage built with --stage-plain-tcp only")
  endif()
endif()
if(NOT MSVC)
  target_compile_options(nemotron3_core PRIVATE -Wall -Wextra)
  if(STRATA_CPU_X86)
    set_source_files_properties(nemotron3_engine.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  endif()
endif()

if(NEMOTRON3_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES ${NEMOTRON3_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(nemotron3_cuda STATIC nemotron3_cuda.cu)
  target_include_directories(nemotron3_cuda PUBLIC "${engine_root}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(nemotron3_cuda PUBLIC strata_quant CUDA::cudart)
  target_compile_definitions(nemotron3_core PUBLIC STRATA_NEMOTRON3_CUDA=1)
  target_link_libraries(nemotron3_core PUBLIC nemotron3_cuda)
endif()

add_executable(strata-nemotron3 nemotron3_main.cpp)
target_compile_definitions(strata-nemotron3 PRIVATE NEMOTRON3_VERSION="${NEMOTRON3_VERSION}")
target_link_libraries(strata-nemotron3 PRIVATE nemotron3_core)

enable_testing()
set(_tests_dir "${engine_root}/tests/nemotron3")
if(EXISTS "${_tests_dir}/nemotron3_unit_test.cpp")
  add_executable(nemotron3_unit_test "${_tests_dir}/nemotron3_unit_test.cpp")
  target_link_libraries(nemotron3_unit_test PRIVATE nemotron3_core)
  add_test(NAME nemotron3_unit_test COMMAND nemotron3_unit_test)
endif()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND AND EXISTS "${_tests_dir}/nemotron3_pyref.py")
  add_test(
    NAME nemotron3_pyref_parity
    COMMAND ${Python3_EXECUTABLE} "${_tests_dir}/nemotron3_pyref.py"
            --exe $<TARGET_FILE:strata-nemotron3>
            --workdir "${CMAKE_BINARY_DIR}/pyref_work")
  set_tests_properties(nemotron3_pyref_parity PROPERTIES TIMEOUT 120)
endif()
