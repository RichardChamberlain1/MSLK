/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The exported FlyDSL kernels behind mslk_fp8_rowwise_grouped_mm, as the
// generated table flydsl_native_variants.cpp lists them. mslk/flydsl/aot.py
// writes that table from the variants mslk/gemm/flydsl/grouped_dispatch.py
// declares, one row per kernel through its _native_row, which has to agree
// with Variant below.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include <hip/hip_runtime_api.h>

namespace mslk::flydsl_native::fp8_rowwise_grouped_mm {

// The kernel factory's group layouts, named as it names them.
enum class Layout { offsets, batched, n_offsets, k_offsets };

// Where the operands that hold rows are based, per grouped_dispatch's
// _addressing_plan: the whole operand, each group, or each work tile.
enum class RowBasing { whole, group, tile };

// One launch, in the terms of the kernel's launcher.
struct Launch {
  void* out;
  const void* xq;
  const void* wq;
  const float* x_scale;
  const float* w_scale;
  const int32_t* group_meta;
  int32_t M;
  int32_t N;
  int32_t K;
  int32_t G;
  int32_t num_m_tiles;
  hipStream_t stream;
};

// A tile the kernel is built in; rowwise_grouped_tiles names it.
struct Tile {
  int32_t tile_m;
  int32_t tile_n;
  int32_t tile_k;
  int32_t waves_m;
  int32_t waves_n;
  int32_t waves_per_eu;
};

// A row of the kernel's tile table (mslk/gemm/flydsl/tables/), keyed on the
// device, the layout, the group count, one group's weight [n, k], and A's rows
// up to m_max. -1 in g, n and k stands for the table's "*": the row serves any
// shape without a row of its own. Tiles are indices into tiles().
struct TileRow {
  const char* arch;
  int32_t cu_num;
  Layout layout;
  int64_t g;
  int64_t n;
  int64_t k;
  int64_t m_max;
  int32_t tile;
};

// The tile for whatever an architecture's rows do not place.
struct ArchDefault {
  const char* arch;
  int32_t tile;
};

struct Variant {
  const char* arch;
  Layout layout;
  // Index into tiles(); tile_m, tile_n and tile_k repeat that tile's.
  int32_t tile;
  int32_t tile_m;
  int32_t tile_n;
  int32_t tile_k;
  // Whether the kernel masks a partial last tile along K, or N.
  bool k_padding;
  bool n_padding;
  // The multiple K, and N, must be of for the kernel to cover them.
  int32_t k_align;
  int32_t n_align;
  bool group_based_b;
  RowBasing row_basing;
  // Returns the export's status: 0 once the kernel is enqueued.
  int32_t (*launch)(const Launch&);
};

// Defined in the generated table.
std::span<const Variant> variants();
std::span<const Tile> tiles();
std::span<const TileRow> tile_rows();
std::span<const ArchDefault> arch_defaults();

// The statuses an export's launch returns before its kernel is ready to run
// on the current GPU, as the export's header defines them
// (FLYDSL_AOT_ERR_NOT_INITIALIZED and FLYDSL_AOT_ERR_NOT_LOADED); the
// generated table checks that they agree.
constexpr int32_t kExportNotInitialized = -1;
constexpr int32_t kExportNotLoaded = -2;

// Runs `launch`, a call to an export's _call. An export has to be initialised
// once and loaded on each GPU before it launches there, and reports when it
// has not been rather than launching, so that is done on the first launch on
// each GPU and the launch retried. Every later launch costs only the kernel
// lookup the export makes anyway, as HIP does for its own kernels.
template <typename Launcher>
int32_t launch_loading(
    int32_t (*module_init)(),
    int32_t (*module_load)(int32_t),
    Launcher launch) {
  int32_t status = launch();
  if (status != kExportNotInitialized && status != kExportNotLoaded) {
    return status;
  }
  if ((status = module_init()) != 0 || (status = module_load(-1)) != 0) {
    return status;
  }
  return launch();
}

// An export's packed layout argument for a dense row-major operand of the
// given extents. The export takes each extent, and each stride but the
// innermost, which it compiled as 1.
template <typename L, typename... Extents>
L dense_layout(Extents... extents) {
  constexpr size_t rank = sizeof...(Extents);
  static_assert(
      std::extent_v<decltype(L::shape)> == rank,
      "the export takes a different number of extents for this operand");
  const int64_t dims[] = {static_cast<int64_t>(extents)...};
  L layout{};
  for (size_t i = 0; i < rank; ++i) {
    layout.shape[i] = static_cast<int32_t>(dims[i]);
  }
  if constexpr (rank > 1) {
    static_assert(
        std::extent_v<decltype(L::stride)> == rank - 1,
        "the export takes a different number of strides for this operand");
    int64_t stride = 1;
    for (size_t i = rank - 1; i-- > 0;) {
      stride *= dims[i + 1];
      layout.stride[i] = stride;
    }
  } else {
    static_assert(
        !requires { &L::stride; },
        "the export takes a stride for a one-dimensional operand");
  }
  return layout;
}

// The kernel's launcher signature, which every layout's export shares: out,
// A, B, A scales, B scales and group metadata, each a data pointer and its
// layout argument, then M, N, K, the group count and the grid's M extent, then
// the stream. The layout argument types come from each export's own header.
template <typename D, typename A, typename B, typename SA, typename SB, typename GM>
using ExportCall = int32_t (*)(
    void*, const D*, void*, const A*, void*, const B*, void*, const SA*, void*,
    const SB*, void*, const GM*, int32_t, int32_t, int32_t, int32_t, int32_t,
    void*);

// Launches an export with each operand's extents as
// mslk/gemm/flydsl/fp8_rowwise_grouped_gemm.py passes them for its layout.
// M, N and K are the kernel's: A's rows, B's output columns (the total where
// the groups divide N) and the contraction (the total where they divide K).
// `call` is the export's _call; `module_init` and `module_load` its lifecycle
// functions.
template <
    Layout layout,
    typename D,
    typename A,
    typename B,
    typename SA,
    typename SB,
    typename GM>
int32_t launch_layout(
    ExportCall<D, A, B, SA, SB, GM> call,
    int32_t (*module_init)(),
    int32_t (*module_load)(int32_t),
    const Launch& l) {
  const int64_t M = l.M, N = l.N, K = l.K, G = l.G;
  // Rows of one group's slab, where the groups own slabs of A.
  const int64_t slab_m = M / G;
  D d;
  A a;
  B b;
  SA sa;
  SB sb;
  GM gm = dense_layout<GM>(G);
  if constexpr (layout == Layout::offsets) {
    d = dense_layout<D>(M, N);
    a = dense_layout<A>(M, K);
    b = dense_layout<B>(G, N, K);
    sa = dense_layout<SA>(M);
    sb = dense_layout<SB>(G, N);
  } else if constexpr (layout == Layout::batched) {
    d = dense_layout<D>(M, N);
    a = dense_layout<A>(M, K);
    b = dense_layout<B>(G, N, K);
    sa = dense_layout<SA>(G, slab_m);
    sb = dense_layout<SB>(G, N);
  } else if constexpr (layout == Layout::n_offsets) {
    d = dense_layout<D>(slab_m, N);
    a = dense_layout<A>(M, K);
    b = dense_layout<B>(N, K);
    sa = dense_layout<SA>(G, slab_m);
    sb = dense_layout<SB>(N);
  } else {
    static_assert(layout == Layout::k_offsets);
    d = dense_layout<D>(G * M, N);
    a = dense_layout<A>(M, K);
    b = dense_layout<B>(N, K);
    sa = dense_layout<SA>(G * M);
    sb = dense_layout<SB>(G * N);
  }
  // The export's arguments are mutable pointers whatever the kernel does with
  // them; it only reads the inputs.
  return launch_loading(module_init, module_load, [&] {
    return call(
        l.out, &d, const_cast<void*>(l.xq), &a, const_cast<void*>(l.wq), &b,
        const_cast<float*>(l.x_scale), &sa, const_cast<float*>(l.w_scale), &sb,
        const_cast<int32_t*>(l.group_meta), &gm, l.M, l.N, l.K, l.G,
        l.num_m_tiles, l.stream);
  });
}

} // namespace mslk::flydsl_native::fp8_rowwise_grouped_mm
