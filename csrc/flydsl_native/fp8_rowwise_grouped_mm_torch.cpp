/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Built two ways. Within mslk.so (MSLK_FLYDSL_NATIVE) it provides the
// flydsl_native functions the CK implementation of
// mslk::gemm::f8f8bf16_rowwise_grouped_mm calls before falling back to CK.
// Built with MSLK_FLYDSL_NATIVE_STANDALONE, as a build that takes the native
// library in place of MSLK's CK sources does, it also defines that function
// itself, serving it with the exported kernels alone.

#include "fp8_rowwise_grouped_mm_torch.h"

#include <string_view>
#if defined(MSLK_ENABLE_MI45X_ATEN_GROUPED_GEMM_FALLBACK)
#include <string>
#include <vector>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#endif

#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <mslk/gemm/gemm_c.h>

#ifdef HIPIFY_V2
#define getCurrentHIPStream getCurrentCUDAStream
#endif

namespace mslk::gemm {
namespace {

enum class GroupedGemmInputType { _3D3D, _2D2D, _3D2D, _2D3D };

struct Problem {
  GroupedGemmInputType inputType;
  int64_t G;
  int64_t M;
  int64_t N;
  int64_t K;
};

// The operand checks of the CK implementation, with its messages.
Problem check_operands(
    const at::Tensor& XQ,
    const at::Tensor& WQ,
    const at::Tensor& x_scale,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& offsets,
    const at::Tensor& out) {
  TORCH_CHECK(XQ.is_cuda() && XQ.is_contiguous());
  TORCH_CHECK(WQ.is_cuda() && WQ.is_contiguous());
  TORCH_CHECK(x_scale.is_cuda());
  TORCH_CHECK(w_scale.is_cuda());
  TORCH_CHECK(
      XQ.dtype() == WQ.dtype(),
      "XQ and WQ dtypes must match, got ", XQ.dtype(), " vs ", WQ.dtype());
  TORCH_CHECK(x_scale.dtype() == at::kFloat, "Scales must be float32.");
  TORCH_CHECK(w_scale.dtype() == at::kFloat, "Scales must be float32.");

  Problem p;
  if (XQ.dim() == 2 && WQ.dim() == 3) {
    TORCH_CHECK(offsets.has_value(), "Must pass offsets for 2D input XQ.");
    TORCH_CHECK(offsets->dtype() == at::kInt, "offsets must be int32.");
    p = {GroupedGemmInputType::_2D3D, offsets->size(0), XQ.size(0), WQ.size(1), WQ.size(2)};
    TORCH_CHECK(XQ.size(1) == p.K && WQ.size(0) == p.G, "XQ shape must be (total_M, K) and WQ shape must be (G, N, K).");
    TORCH_CHECK(x_scale.size(0) == p.M, "x_scale shape must be (total_M).");
    TORCH_CHECK(w_scale.size(0) == p.G && w_scale.size(1) == p.N, "w_scale shape must be (G, N).");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == p.M && out.size(1) == p.N, "out shape must be (total_M, N).");
  } else if (XQ.dim() == 3 && WQ.dim() == 2) {
    TORCH_CHECK(offsets.has_value(), "Must pass offsets for 2D input WQ.");
    TORCH_CHECK(offsets->dtype() == at::kInt, "offsets must be int32.");
    p = {GroupedGemmInputType::_3D2D, offsets->size(0), XQ.size(1), WQ.size(0), WQ.size(1)};
    TORCH_CHECK(XQ.size(0) == p.G && XQ.size(2) == p.K, "XQ shape must be (G, M, K) and WQ shape must be (total_N, K).");
    TORCH_CHECK(x_scale.size(0) == p.G && x_scale.size(1) == p.M, "x_scale shape must be (G, M).");
    TORCH_CHECK(w_scale.size(0) == p.N, "w_scale shape must be (total_N).");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == p.M && out.size(1) == p.N, "out shape must be (M, total_N).");
  } else if (XQ.dim() == 3 && WQ.dim() == 3) {
    TORCH_CHECK(!offsets.has_value(), "Offsets should not be passed for 3D-3D inputs.");
    p = {GroupedGemmInputType::_3D3D, XQ.size(0), XQ.size(1), WQ.size(1), XQ.size(2)};
    TORCH_CHECK(WQ.size(0) == p.G && WQ.size(2) == p.K, "XQ shape must be (G, M, K) and WQ shape must be (G, N, K).");
    TORCH_CHECK(x_scale.size(0) == p.G && x_scale.size(1) == p.M, "x_scale shape must be (G, M).");
    TORCH_CHECK(w_scale.size(0) == p.G && w_scale.size(1) == p.N, "w_scale shape must be (G, N).");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == p.G && out.size(1) == p.M && out.size(2) == p.N, "out shape must be (G, M, N).");
  } else if (XQ.dim() == 2 && WQ.dim() == 2) {
    TORCH_CHECK(offsets.has_value(), "Must pass offsets for 2D inputs XQ and WQ.");
    TORCH_CHECK(offsets->dtype() == at::kInt, "offsets must be int32.");
    p = {GroupedGemmInputType::_2D2D, offsets->size(0), XQ.size(0), WQ.size(0), XQ.size(1)};
    TORCH_CHECK(XQ.dim() == 2 && WQ.dim() == 2 && WQ.size(1) == p.K, "XQ shape must be (M, total_K) and WQ shape must be (N, total_K).");
    TORCH_CHECK(x_scale.size(0) == p.G * p.M, "x_scale shape must be (G * M).");
    TORCH_CHECK(w_scale.size(0) == p.G * p.N, "w_scale shape must be (G * N).");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == p.G && out.size(1) == p.M && out.size(2) == p.N, "out shape must be (G, M, N).");
  } else {
    TORCH_CHECK(false, "Invalid input shapes. Must be one of 2D-2D, 3D-3D, 2D-3D, 3D-2D.");
  }
  if (p.inputType != GroupedGemmInputType::_3D2D) {
    TORCH_CHECK(p.N % 8 == 0, "N must be divisible by 8.");
  }
  return p;
}

#if defined(MSLK_FLYDSL_NATIVE_STANDALONE)
// The CK implementation's ATen fallback for gfx1250, which has no FP8 grouped
// kernels of either kind; kept identical to it.
#if defined(MSLK_ENABLE_MI45X_ATEN_GROUPED_GEMM_FALLBACK)
bool isGfx1250() {
  const std::string arch =
      at::cuda::getCurrentDeviceProperties()->gcnArchName;
  return arch.starts_with("gfx1250");
}

at::Tensor dequantizeRows(
    const at::Tensor& quantized,
    const at::Tensor& scale) {
  return quantized.to(at::kFloat) *
      scale.to(at::kFloat).reshape({-1}).unsqueeze(-1);
}

std::vector<int64_t> copyOffsetsToHost(const at::Tensor& offsets) {
  TORCH_CHECK(
      c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
          c10::cuda::CaptureStatus::None,
      "The MI450 ATen grouped GEMM fallback does not support CUDA graph "
      "capture when offsets are required.");
  const auto cpuOffsets = offsets.to(at::kCPU).contiguous();
  const auto* data = cpuOffsets.data_ptr<int32_t>();
  return {data, data + cpuOffsets.numel()};
}

void scaledMmOut(
    const at::Tensor& xq,
    const at::Tensor& wq,
    const at::Tensor& xScale,
    const at::Tensor& wScale,
    at::Tensor out) {
  const auto x = dequantizeRows(xq, xScale);
  const auto w = dequantizeRows(wq, wScale);
  out.copy_(at::matmul(x, w.transpose(-2, -1)).to(out.scalar_type()));
}

at::Tensor f8f8bf16RowwiseGroupedMmMi45x(
    const at::Tensor& XQ,
    const at::Tensor& WQ,
    const at::Tensor& xScale,
    const at::Tensor& wScale,
    const std::optional<at::Tensor>& offsets,
    at::Tensor& out,
    GroupedGemmInputType inputType,
    int64_t groupCount) {
  TORCH_WARN_ONCE(
      "FP8 rowwise grouped GEMM is using the ATen correctness fallback on MI450");
  if (inputType == GroupedGemmInputType::_3D3D) {
    for (int64_t group = 0; group < groupCount; ++group) {
      scaledMmOut(
          XQ.select(0, group),
          WQ.select(0, group),
          xScale.select(0, group),
          wScale.select(0, group),
          out.select(0, group));
    }
    return out;
  }

  const auto ends = copyOffsetsToHost(offsets.value());
  int64_t start = 0;
  for (int64_t group = 0; group < groupCount; ++group) {
    const int64_t end = ends[group];
    if (end == start) {
      continue;
    }
    if (inputType == GroupedGemmInputType::_2D3D) {
      scaledMmOut(
          XQ.slice(0, start, end),
          WQ.select(0, group),
          xScale.reshape({-1}).slice(0, start, end),
          wScale.select(0, group),
          out.slice(0, start, end));
    } else if (inputType == GroupedGemmInputType::_3D2D) {
      scaledMmOut(
          XQ.select(0, group),
          WQ.slice(0, start, end),
          xScale.select(0, group),
          wScale.reshape({-1}).slice(0, start, end),
          out.slice(1, start, end));
    } else {
      scaledMmOut(
          XQ.slice(1, start, end),
          WQ.slice(1, start, end),
          xScale.reshape({groupCount, -1}).select(0, group),
          wScale.reshape({groupCount, -1}).select(0, group),
          out.select(0, group));
    }
    start = end;
  }
  return out;
}
#endif
#endif

} // namespace

namespace flydsl_native {

void check_native_fp8(const at::Tensor& XQ) {
  const std::string_view arch =
      at::cuda::getCurrentDeviceProperties()->gcnArchName;
  const at::ScalarType native_fp8 = arch.starts_with("gfx94")
      ? at::kFloat8_e4m3fnuz
      : at::kFloat8_e4m3fn;
  TORCH_CHECK(
      XQ.scalar_type() == native_fp8,
      "XQ and WQ must be ",
      native_fp8,
      " on ",
      arch.substr(0, arch.find(':')),
      ", got ",
      XQ.scalar_type(),
      ".");
}

bool f8f8bf16_rowwise_grouped_mm(
    const at::Tensor& XQ,
    const at::Tensor& WQ,
    const at::Tensor& x_scale,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& offsets,
    at::Tensor& out) {
  const Problem p = check_operands(XQ, WQ, x_scale, w_scale, offsets, out);
  // The kernel and its stream are those of the current device, so make that
  // the operands'.
  const c10::DeviceGuard guard(XQ.device());
  check_native_fp8(XQ);
  const mslk_grouped_layout layout = [&] {
    switch (p.inputType) {
      case GroupedGemmInputType::_2D3D:
        return MSLK_GROUPED_2D3D;
      case GroupedGemmInputType::_3D3D:
        return MSLK_GROUPED_3D3D;
      case GroupedGemmInputType::_3D2D:
        return MSLK_GROUPED_3D2D;
      case GroupedGemmInputType::_2D2D:
        break;
    }
    return MSLK_GROUPED_2D2D;
  }();
  const mslk_fp8_rowwise_grouped_mm_args args{
      .layout = layout,
      .G = p.G,
      .M = p.M,
      .N = p.N,
      .K = p.K,
      .xq = XQ.data_ptr(),
      .wq = WQ.data_ptr(),
      .x_scale = x_scale.data_ptr<float>(),
      .w_scale = w_scale.data_ptr<float>(),
      .offsets = offsets.has_value() ? offsets->data_ptr<int32_t>() : nullptr,
      .out = out.data_ptr(),
  };
  const int32_t status = mslk_fp8_rowwise_grouped_mm(
      &args, at::cuda::getCurrentHIPStream().stream());
  TORCH_CHECK(
      status == MSLK_STATUS_SUCCESS || status == MSLK_STATUS_UNSUPPORTED,
      "FlyDSL rowwise grouped GEMM failed with status ",
      status,
      ".");
  return status == MSLK_STATUS_SUCCESS;
}

} // namespace flydsl_native

#if defined(MSLK_FLYDSL_NATIVE_STANDALONE)
at::Tensor f8f8bf16_rowwise_grouped_mm(
    at::Tensor XQ,
    at::Tensor WQ,
    at::Tensor x_scale,
    at::Tensor w_scale,
    std::optional<at::Tensor> offsets,
    at::Tensor& out) {
#if defined(MSLK_ENABLE_MI45X_ATEN_GROUPED_GEMM_FALLBACK)
  if (isGfx1250()) {
    const Problem p = check_operands(XQ, WQ, x_scale, w_scale, offsets, out);
    if (out.numel() == 0) {
      return out;
    }
    return f8f8bf16RowwiseGroupedMmMi45x(
        XQ, WQ, x_scale, w_scale, offsets, out, p.inputType, p.G);
  }
#endif
  TORCH_CHECK(
      flydsl_native::f8f8bf16_rowwise_grouped_mm(
          XQ, WQ, x_scale, w_scale, offsets, out),
      "No FlyDSL kernel in this build serves this problem (",
      XQ.scalar_type(),
      ", XQ ",
      XQ.sizes(),
      ", WQ ",
      WQ.sizes(),
      ").");
  return out;
}
#endif

} // namespace mslk::gemm
