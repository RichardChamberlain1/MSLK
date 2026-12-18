/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// mslk_fp8_rowwise_grouped_mm: picks one of the exported FlyDSL kernels for
// the problem and launches it. The host-side work here is what
// mslk/gemm/flydsl/grouped_dispatch.py's launch does for the Python path, and
// has to stay in step with it.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

#include <mslk/gemm/gemm_c.h>

#include "fp8_rowwise_grouped_mm_variants.h"

namespace mslk::flydsl_native::fp8_rowwise_grouped_mm {
namespace {

// What one AMD buffer descriptor can address: its num_records field, and the
// voffset a buffer_load adds, are 32 bits.
constexpr int64_t kBufferLimitBytes = int64_t{1} << 32;

constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

// The architecture of `device` as the exports name it, e.g. "gfx950", or empty
// if the runtime cannot say.
std::string_view device_arch(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, std::string> archs;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = archs.find(device);
  if (it == archs.end()) {
    hipDeviceProp_t props;
    std::string arch;
    if (hipGetDeviceProperties(&props, device) == hipSuccess) {
      // gcnArchName carries target features after the processor, as in
      // "gfx950:sramecc+:xnack-".
      arch = props.gcnArchName;
      arch = arch.substr(0, arch.find(':'));
    }
    it = archs.emplace(device, std::move(arch)).first;
  }
  // Map nodes are stable, so the view outlives the lock.
  return it->second;
}

struct Addressing {
  // False if some operand extent is beyond what any basing can reach.
  bool reachable;
  bool group_based_b;
  RowBasing row_basing;
};

// grouped_dispatch._addressing_plan for FP8 operands: each operand keeps
// addressing its whole self while that fits one descriptor, and is based per
// group, or per work tile where the groups are packed along M, once it does
// not. Products are taken in 128 bits, since they can pass 2**63 for extents
// that each fit 32.
Addressing addressing_plan(
    Layout layout,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t G,
    int64_t tile_m) {
  using Wide = __int128;
  const Wide limit = kBufferLimitBytes;
  const Wide d_rows = layout == Layout::n_offsets ? M / G : M;
  const Wide d_whole =
      d_rows * N * 2 * (layout == Layout::k_offsets ? Wide{G} : Wide{1});
  const Wide a_whole = Wide{M} * K;

  Addressing plan{true, false, RowBasing::whole};
  if (a_whole >= limit || d_whole >= limit) {
    plan.row_basing =
        layout == Layout::offsets ? RowBasing::tile : RowBasing::group;
  }

  // Where the groups divide N or K, B is one matrix every block reads whole.
  const bool b_stacked =
      layout != Layout::n_offsets && layout != Layout::k_offsets;
  const Wide b_whole = Wide{N} * K * (b_stacked ? Wide{G} : Wide{1});
  plan.group_based_b = b_stacked && b_whole >= limit;

  Wide extents[2] = {
      plan.group_based_b || !b_stacked ? Wide{N} * K : b_whole, 0};
  if (plan.row_basing == RowBasing::group) {
    if (layout == Layout::k_offsets) {
      // Each group writes a whole [M, N] of its own, but A cannot be based:
      // a group owns columns of [M, total_K], so its last row lies near the
      // end of the matrix whatever its base.
      extents[1] = std::max(Wide{M} * N * 2, a_whole);
    } else {
      // Every group owns a fixed slab of M / G rows.
      const Wide slab_m = M / G;
      extents[1] = std::max(slab_m * K, slab_m * N * 2);
    }
  } else if (plan.row_basing == RowBasing::tile) {
    extents[1] = std::max(Wide{tile_m} * K, Wide{tile_m} * N * 2);
  }
  for (Wide extent : extents) {
    if (extent >= limit) {
      plan.reachable = false;
    }
  }
  return plan;
}

// The grid's extent along M: one tile per row tile, plus, where the groups
// are packed along M, a partial tile per group. The kernel finds each tile's
// group on the device and skips tiles past the end, so this bound needs no
// group sizes from the device.
int64_t num_m_tiles(Layout layout, int64_t M, int64_t G, int64_t tile_m) {
  switch (layout) {
    case Layout::k_offsets:
      return (M + tile_m - 1) / tile_m;
    case Layout::batched:
    case Layout::n_offsets:
      return (M / G + tile_m - 1) / tile_m;
    case Layout::offsets:
      return M / tile_m + G;
  }
  return 0;
}

bool serves(
    const Variant& v,
    std::string_view arch,
    Layout layout,
    const Launch& l) {
  if (arch != v.arch || layout != v.layout) {
    return false;
  }
  // A variant that masks a partial tile could serve a whole one too, but more
  // slowly, so each problem takes the form that matches it exactly.
  if ((l.K % v.tile_k != 0) != v.k_padding ||
      (l.N % v.tile_n != 0) != v.n_padding) {
    return false;
  }
  if (l.K % v.k_align != 0 || l.N % v.n_align != 0) {
    return false;
  }
  const Addressing plan = addressing_plan(layout, l.M, l.N, l.K, l.G, v.tile_m);
  return plan.reachable && plan.group_based_b == v.group_based_b &&
      plan.row_basing == v.row_basing;
}

int32_t run(const mslk_fp8_rowwise_grouped_mm_args& args, hipStream_t stream) {
  if (args.G < 0 || args.M < 0 || args.N < 0 || args.K < 0) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }
  Layout layout;
  switch (args.layout) {
    case MSLK_GROUPED_2D3D:
      layout = Layout::offsets;
      break;
    case MSLK_GROUPED_3D3D:
    case MSLK_GROUPED_3D2D:
    case MSLK_GROUPED_2D2D:
      // No kernels are exported for these layouts yet.
      return MSLK_STATUS_UNSUPPORTED;
    default:
      return MSLK_STATUS_INVALID_ARGUMENT;
  }

  if (args.M == 0 || args.N == 0) {
    return MSLK_STATUS_SUCCESS;
  }
  if (args.out == nullptr) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }
  if (args.K == 0 || args.G == 0) {
    // Nothing to contract, or no group to take any row: every output is an
    // empty sum. The kernel would not launch, so write the zeros here.
    const size_t bytes = static_cast<size_t>(args.M) * args.N * 2;
    return hipMemsetAsync(args.out, 0, bytes, stream) == hipSuccess
        ? MSLK_STATUS_SUCCESS
        : MSLK_STATUS_LAUNCH_FAILED;
  }
  if (args.xq == nullptr || args.wq == nullptr || args.x_scale == nullptr ||
      args.w_scale == nullptr || args.offsets == nullptr) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }
  // The launcher takes each extent as an int32.
  if (args.M > kInt32Max || args.N > kInt32Max || args.K > kInt32Max ||
      args.G > kInt32Max) {
    return MSLK_STATUS_UNSUPPORTED;
  }

  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return MSLK_STATUS_LAUNCH_FAILED;
  }
  const std::string_view arch = device_arch(device);

  Launch launch{
      .out = args.out,
      .xq = args.xq,
      .wq = args.wq,
      .x_scale = args.x_scale,
      .w_scale = args.w_scale,
      .group_meta = args.offsets,
      .M = static_cast<int32_t>(args.M),
      .N = static_cast<int32_t>(args.N),
      .K = static_cast<int32_t>(args.K),
      .G = static_cast<int32_t>(args.G),
      .num_m_tiles = 0,
      .stream = stream,
  };
  for (const Variant& v : variants()) {
    if (!serves(v, arch, layout, launch)) {
      continue;
    }
    const int64_t m_tiles = num_m_tiles(layout, args.M, args.G, v.tile_m);
    if (m_tiles > kInt32Max) {
      continue;
    }
    launch.num_m_tiles = static_cast<int32_t>(m_tiles);
    return v.launch(launch) == 0 ? MSLK_STATUS_SUCCESS
                                 : MSLK_STATUS_LAUNCH_FAILED;
  }
  return MSLK_STATUS_UNSUPPORTED;
}

} // namespace
} // namespace mslk::flydsl_native::fp8_rowwise_grouped_mm

extern "C" int32_t mslk_fp8_rowwise_grouped_mm(
    const mslk_fp8_rowwise_grouped_mm_args* args,
    hipStream_t stream) {
  if (args == nullptr) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }
  return mslk::flydsl_native::fp8_rowwise_grouped_mm::run(*args, stream);
}
