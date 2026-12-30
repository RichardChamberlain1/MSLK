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
#include <cstdlib>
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

// What the tile table keys a device on: its architecture as the exports name
// it, e.g. "gfx950", and its compute-unit count.
struct DeviceInfo {
  std::string arch;
  int32_t cu_num = 0;
};

// `device`'s DeviceInfo; an empty arch if the runtime cannot say.
const DeviceInfo& device_info(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, DeviceInfo> infos;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = infos.find(device);
  if (it == infos.end()) {
    hipDeviceProp_t props;
    DeviceInfo info;
    if (hipGetDeviceProperties(&props, device) == hipSuccess) {
      // gcnArchName carries target features after the processor, as in
      // "gfx950:sramecc+:xnack-".
      info.arch = props.gcnArchName;
      info.arch = info.arch.substr(0, info.arch.find(':'));
      info.cu_num = props.multiProcessorCount;
    }
    it = infos.emplace(device, std::move(info)).first;
  }
  // Map nodes are stable, so the reference outlives the lock.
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

// rowwise_grouped_tiles.key_shape: a problem's (M, N, K) as the tile table keys
// them, the rows of A and one group's weight, from the kernel's extents.
struct GroupShape {
  int64_t m;
  int64_t n;
  int64_t k;
};

GroupShape key_shape(Layout layout, int64_t M, int64_t N, int64_t K, int64_t G) {
  G = std::max<int64_t>(G, 1);
  switch (layout) {
    case Layout::k_offsets:
      return {M, N, K / G};
    case Layout::n_offsets:
      return {M, N / G, K};
    case Layout::offsets:
    case Layout::batched:
      break;
  }
  return {M, N, K};
}

// The tile table's tile for a problem, as rowwise_grouped_tiles.choose has it:
// the row for the device, layout, group count and group weight with the
// smallest m_max at or above A's rows; else the same from the "*" rows; else
// the architecture's default. -1 where the architecture has none.
int32_t choose_tile(
    const DeviceInfo& device,
    Layout layout,
    int64_t g,
    const GroupShape& shape) {
  const int64_t m = std::max<int64_t>(shape.m, 1);
  for (const bool fallback : {false, true}) {
    const TileRow* best = nullptr;
    for (const TileRow& r : tile_rows()) {
      const bool key = fallback
          ? r.g == -1 && r.n == -1 && r.k == -1
          : r.g == g && r.n == shape.n && r.k == shape.k;
      if (key && device.arch == r.arch && device.cu_num == r.cu_num &&
          r.layout == layout && r.m_max >= m &&
          (best == nullptr || r.m_max < best->m_max)) {
        best = &r;
      }
    }
    if (best != nullptr) {
      return best->tile;
    }
  }
  for (const ArchDefault& d : arch_defaults()) {
    if (device.arch == d.arch) {
      return d.tile;
    }
  }
  return -1;
}

int32_t default_tile(std::string_view arch) {
  for (const ArchDefault& d : arch_defaults()) {
    if (arch == d.arch) {
      return d.tile;
    }
  }
  return -1;
}

// The exported variant of tile `tile` that serves the problem as the Python
// launch would compile it, or null.
const Variant* find_variant(
    std::string_view arch,
    Layout layout,
    int32_t tile,
    const Addressing& plan,
    const Launch& l) {
  const Tile& t = tiles()[tile];
  const bool k_padding = l.K % t.tile_k != 0;
  // A group's column end is a runtime value when the groups divide N, so that
  // layout is always masked along N.
  const bool n_padding = l.N % t.tile_n != 0 || layout == Layout::n_offsets;
  for (const Variant& v : variants()) {
    if (arch == v.arch && v.layout == layout && v.tile == tile &&
        v.k_padding == k_padding && v.n_padding == n_padding &&
        v.group_based_b == plan.group_based_b &&
        v.row_basing == plan.row_basing && l.K % v.k_align == 0 &&
        l.N % v.n_align == 0) {
      return &v;
    }
  }
  return nullptr;
}

// The variant to launch, chosen as grouped_dispatch.rowwise_tile chooses the
// Python path's tile: the table's tile, or the architecture's default where the
// table's tile is not built in the addressing form the problem needs. Null
// where nothing serves the problem.
const Variant* choose_variant(
    const DeviceInfo& device,
    Layout layout,
    const Launch& l) {
  const int32_t fallback = default_tile(device.arch);
  for (const int32_t tile :
       {choose_tile(device, layout, l.G, key_shape(layout, l.M, l.N, l.K, l.G)),
        fallback}) {
    if (tile < 0) {
      continue;
    }
    const Addressing plan =
        addressing_plan(layout, l.M, l.N, l.K, l.G, tiles()[tile].tile_m);
    if (!plan.reachable) {
      continue;
    }
    if (const Variant* v = find_variant(device.arch, layout, tile, plan, l)) {
      return v;
    }
  }
  return nullptr;
}

int32_t run(const mslk_fp8_rowwise_grouped_mm_args& args, hipStream_t stream) {
  if (args.G < 0 || args.M < 0 || args.N < 0 || args.K < 0) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }
  // The kernel's layout, its extents (A's rows, B's output columns, the
  // contraction) and the output's element count, from the API's.
  Layout layout;
  int64_t M = args.M;
  int64_t out_elems;
  switch (args.layout) {
    case MSLK_GROUPED_2D3D:
      layout = Layout::offsets;
      out_elems = args.M * args.N;
      break;
    case MSLK_GROUPED_3D3D:
      layout = Layout::batched;
      M = args.G * args.M;
      out_elems = args.G * args.M * args.N;
      break;
    case MSLK_GROUPED_3D2D:
      layout = Layout::n_offsets;
      M = args.G * args.M;
      out_elems = args.M * args.N;
      break;
    case MSLK_GROUPED_2D2D:
      layout = Layout::k_offsets;
      out_elems = args.G * args.M * args.N;
      break;
    default:
      return MSLK_STATUS_INVALID_ARGUMENT;
  }
  const bool has_offsets = layout != Layout::batched;
  if ((args.offsets != nullptr) != has_offsets && args.G > 0) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }

  if (out_elems == 0) {
    return MSLK_STATUS_SUCCESS;
  }
  if (args.out == nullptr) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }
  if (M == 0 || args.N == 0 || args.K == 0 || args.G == 0) {
    // Nothing to contract, or no group to take any row: every output is an
    // empty sum. The kernel would not launch, so write the zeros here.
    const size_t bytes = static_cast<size_t>(out_elems) * 2;
    return hipMemsetAsync(args.out, 0, bytes, stream) == hipSuccess
        ? MSLK_STATUS_SUCCESS
        : MSLK_STATUS_LAUNCH_FAILED;
  }
  if (args.xq == nullptr || args.wq == nullptr || args.x_scale == nullptr ||
      args.w_scale == nullptr) {
    return MSLK_STATUS_INVALID_ARGUMENT;
  }
  // The launcher takes each extent as an int32.
  if (M > kInt32Max || args.N > kInt32Max || args.K > kInt32Max ||
      args.G > kInt32Max) {
    return MSLK_STATUS_UNSUPPORTED;
  }

  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return MSLK_STATUS_LAUNCH_FAILED;
  }
  const DeviceInfo& info = device_info(device);

  Launch launch{
      .out = args.out,
      .xq = args.xq,
      .wq = args.wq,
      .x_scale = args.x_scale,
      .w_scale = args.w_scale,
      .group_meta = args.offsets,
      .M = static_cast<int32_t>(M),
      .N = static_cast<int32_t>(args.N),
      .K = static_cast<int32_t>(args.K),
      .G = static_cast<int32_t>(args.G),
      .num_m_tiles = 0,
      .stream = stream,
  };
  const Variant* v = choose_variant(info, layout, launch);
  if (v == nullptr) {
    return MSLK_STATUS_UNSUPPORTED;
  }
  const int64_t m_tiles = num_m_tiles(layout, M, args.G, v->tile_m);
  if (m_tiles > kInt32Max) {
    return MSLK_STATUS_UNSUPPORTED;
  }
  launch.num_m_tiles = static_cast<int32_t>(m_tiles);
  return v->launch(launch) == 0 ? MSLK_STATUS_SUCCESS
                                : MSLK_STATUS_LAUNCH_FAILED;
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
