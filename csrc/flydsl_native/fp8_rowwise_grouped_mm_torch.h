/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The at::Tensor side of the native FP8 rowwise grouped GEMM, over the plain-C
// mslk_fp8_rowwise_grouped_mm. Written against PyTorch's HIP headers, so that
// a ROCm build of PyTorch can compile it as it stands.

#pragma once

#include <optional>

#include <ATen/core/Tensor.h>

namespace mslk::gemm::flydsl_native {

// Rejects operands that are not in the current GPU's native FP8 format, which
// the kernels would read as if they were.
void check_native_fp8(const at::Tensor& XQ);

// Checks the operands as mslk::gemm::f8f8bf16_rowwise_grouped_mm documents
// them, then runs the problem on an exported FlyDSL kernel, on the operands'
// device. Returns false, having launched nothing, where no kernel in this
// build serves the problem.
bool f8f8bf16_rowwise_grouped_mm(
    const at::Tensor& XQ,
    const at::Tensor& WQ,
    const at::Tensor& x_scale,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& offsets,
    at::Tensor& out);

} // namespace mslk::gemm::flydsl_native
