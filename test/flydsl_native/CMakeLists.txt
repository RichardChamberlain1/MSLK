# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Builds the native library's test against an installed copy of the library
# alone, as any program without MSLK's sources or PyTorch would use it:
#
#   cmake --install <mslk build> --component flydsl_native --prefix <dir>
#   cmake -S test/flydsl_native -B <test build> -DMSLK_FLYDSL_NATIVE_DIR=<dir>
#   cmake --build <test build>

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
project(mslk_flydsl_native_test LANGUAGES CXX)

set(MSLK_FLYDSL_NATIVE_DIR "" CACHE PATH
  "An installed flydsl_native component of MSLK")
if(NOT EXISTS "${MSLK_FLYDSL_NATIVE_DIR}/lib/libmslk_flydsl_native.a")
  message(FATAL_ERROR
    "MSLK_FLYDSL_NATIVE_DIR (${MSLK_FLYDSL_NATIVE_DIR}) holds no "
    "lib/libmslk_flydsl_native.a")
endif()

if(DEFINED ENV{ROCM_PATH})
  set(ROCM_PATH $ENV{ROCM_PATH})
else()
  set(ROCM_PATH /opt/rocm)
endif()
find_library(AMDHIP64 amdhip64 HINTS ${ROCM_PATH}/lib REQUIRED)

add_executable(mslk_flydsl_native_test fp8_rowwise_grouped_mm_test.cpp)
set_target_properties(mslk_flydsl_native_test PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON)
target_compile_definitions(mslk_flydsl_native_test PRIVATE __HIP_PLATFORM_AMD__)
target_include_directories(mslk_flydsl_native_test PRIVATE
  ${MSLK_FLYDSL_NATIVE_DIR}/include
  ${ROCM_PATH}/include)
target_link_libraries(mslk_flydsl_native_test PRIVATE
  ${MSLK_FLYDSL_NATIVE_DIR}/lib/libmslk_flydsl_native.a
  ${AMDHIP64}
  -pthread
  ${CMAKE_DL_LIBS})
