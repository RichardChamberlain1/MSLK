/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Plain-C entry points to MSLK's GEMM kernels, for callers that have no
 * PyTorch. They take raw device pointers and a stream, and come in a static
 * library, libmslk_flydsl_native.a, that needs only the HIP runtime: link it
 * with -lamdhip64 -pthread -ldl. Each call runs on the current HIP device.
 *
 * The interface is C so that a prebuilt library and its caller need not agree
 * on a C++ toolchain.
 */

#pragma once

#include <stdint.h>

#include <hip/hip_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  MSLK_STATUS_SUCCESS = 0,
  /* No kernel in this build serves the problem: the device's architecture,
     the layout, a dimension or an operand's size is outside what the built
     kernels cover. Nothing was launched, so the caller can run another
     implementation. */
  MSLK_STATUS_UNSUPPORTED = -1,
  /* The arguments do not describe a valid problem. Nothing was launched. */
  MSLK_STATUS_INVALID_ARGUMENT = -2,
  /* The HIP runtime failed to load or launch the kernel. */
  MSLK_STATUS_LAUNCH_FAILED = -3,
} mslk_status;

/* Which axis the groups divide, named by the ranks of XQ and WQ. */
typedef enum {
  /* Groups packed along M. XQ [M, K], WQ [G, N, K], x_scale [M],
     w_scale [G, N], out [M, N]. */
  MSLK_GROUPED_2D3D = 0,
  /* A batch. XQ [G, M, K], WQ [G, N, K], x_scale [G, M], w_scale [G, N],
     out [G, M, N]. */
  MSLK_GROUPED_3D3D = 1,
  /* Groups packed along N. XQ [G, M, K], WQ [N, K], x_scale [G, M],
     w_scale [N], out [M, N]. */
  MSLK_GROUPED_3D2D = 2,
  /* Groups packed along K. XQ [M, K], WQ [N, K], x_scale [G, M],
     w_scale [G, N], out [G, M, N]. */
  MSLK_GROUPED_2D2D = 3,
} mslk_grouped_layout;

/*
 * FP8 grouped GEMM with rowwise scales, the computation of PyTorch's
 * torch._scaled_grouped_mm with rowwise scaling. For MSLK_GROUPED_2D3D, each
 * row m of group g is
 *
 *   out[m, n] = sum_k XQ[m, k] * WQ[g, n, k] * x_scale[m] * w_scale[g, n]
 *
 * Every array is dense and row-major, with the shape its layout gives above.
 * XQ and WQ hold the device's native FP8 format: e4m3fn on gfx950, e4m3fnuz
 * on gfx942. The scales are float32 and out is bfloat16.
 *
 * M, N and K are the extents in those shapes, so where the groups are packed
 * along an axis, it is that axis's total. offsets holds G int32 cumulative
 * group ends along the packed axis: group g spans [offsets[g - 1], offsets[g])
 * with offsets[-1] taken as 0. It is NULL for MSLK_GROUPED_3D3D.
 */
typedef struct {
  mslk_grouped_layout layout;
  int64_t G;
  int64_t M;
  int64_t N;
  int64_t K;
  const void* xq;
  const void* wq;
  const float* x_scale;
  const float* w_scale;
  const int32_t* offsets;
  void* out;
} mslk_fp8_rowwise_grouped_mm_args;

/* Enqueue the GEMM on `stream` and return without waiting for it. */
int32_t mslk_fp8_rowwise_grouped_mm(
    const mslk_fp8_rowwise_grouped_mm_args* args,
    hipStream_t stream);

#ifdef __cplusplus
}
#endif
