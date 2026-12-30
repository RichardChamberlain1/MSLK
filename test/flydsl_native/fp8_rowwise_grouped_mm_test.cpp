/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Calls mslk_fp8_rowwise_grouped_mm from a program with no Python, PyTorch or
// FlyDSL in it, and checks the results against a reference computed on the
// host, for each layout. Built against the native library alone, by the
// CMakeLists.txt beside it; run it with a gfx942 or gfx950 device current, and
// a second device visible to cover loading on another GPU. Exits non-zero if
// any check fails.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <mslk/gemm/gemm_c.h>

namespace {

#define CHECK_HIP(expr)                                                  \
  do {                                                                   \
    hipError_t err_ = (expr);                                            \
    if (err_ != hipSuccess) {                                            \
      std::fprintf(                                                      \
          stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "[ OK ]" : "[FAIL]", what.c_str());
  failures += ok ? 0 : 1;
}

// The GPU's native FP8 format: 1 sign, 4 exponent and 3 mantissa bits, with
// exponent bias 7 (e4m3fn, gfx950) or 8 (e4m3fnuz, gfx942). Inputs here keep
// to exponent fields 4..9, clear of every special value of both.
float decode_fp8(uint8_t bits, int bias) {
  const int exponent = (bits >> 3) & 0xF;
  const float magnitude = std::ldexp(1.0f + (bits & 0x7) / 8.0f, exponent - bias);
  return (bits >> 7) ? -magnitude : magnitude;
}

float decode_bf16(uint16_t bits) {
  const uint32_t widened = uint32_t{bits} << 16;
  float value;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

template <typename T>
T* to_device(const std::vector<T>& host) {
  T* device = nullptr;
  CHECK_HIP(hipMalloc(&device, std::max<size_t>(host.size(), 1) * sizeof(T)));
  CHECK_HIP(hipMemcpy(
      device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
  return device;
}

// Python, PyTorch and FlyDSL's own libraries; FlyDSL's live in its Python
// package directory. Prints any it finds.
bool foreign_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  bool found = false;
  while (std::getline(maps, line)) {
    for (const char* name : {"libpython", "libtorch", "libc10", "/flydsl/"}) {
      if (line.find(name) != std::string::npos) {
        std::printf("mapped: %s\n", line.c_str());
        found = true;
        break;
      }
    }
  }
  return found;
}

// One problem. G, M, N and K are the API's: for the packed axis (M for 2D-3D,
// N for 3D-2D, K for 2D-2D) the total, which `groups` divides.
struct Problem {
  std::string name;
  mslk_grouped_layout layout;
  int64_t G, M, N, K;
  std::vector<int32_t> groups;  // sizes along the packed axis; empty for 3D-3D
};

// Runs `p` and, if it launched, compares every output written with the host
// reference. Returns the call's status.
int32_t run(const Problem& p, int bias, std::mt19937& rng) {
  const int64_t G = p.G, M = p.M, N = p.N, K = p.K;
  const bool d3d3 = p.layout == MSLK_GROUPED_3D3D;
  // [start, end) of each group along the packed axis.
  std::vector<int64_t> start(G, 0), end(G, 0);
  std::vector<int32_t> offsets;
  for (int64_t g = 0, at = 0; g < G && !d3d3; ++g) {
    start[g] = at;
    at += p.groups[g];
    end[g] = at;
    offsets.push_back(static_cast<int32_t>(at));
  }

  // Operand sizes, in elements, as the layouts give them in gemm_c.h.
  int64_t xq_n, wq_n, xs_n, ws_n, out_n;
  switch (p.layout) {
    case MSLK_GROUPED_2D3D:
      xq_n = M * K, wq_n = G * N * K, xs_n = M, ws_n = G * N, out_n = M * N;
      break;
    case MSLK_GROUPED_3D3D:
      xq_n = G * M * K, wq_n = G * N * K, xs_n = G * M, ws_n = G * N;
      out_n = G * M * N;
      break;
    case MSLK_GROUPED_3D2D:
      xq_n = G * M * K, wq_n = N * K, xs_n = G * M, ws_n = N, out_n = M * N;
      break;
    default:
      xq_n = M * K, wq_n = N * K, xs_n = G * M, ws_n = G * N, out_n = G * M * N;
      break;
  }
  std::uniform_int_distribution<int> exponent(4, 9), low(0, 7), sign(0, 1);
  auto random_fp8 = [&] {
    return static_cast<uint8_t>(
        (sign(rng) << 7) | (exponent(rng) << 3) | low(rng));
  };
  std::uniform_real_distribution<float> scale(0.5f, 1.5f);
  std::vector<uint8_t> xq(xq_n), wq(wq_n);
  std::vector<float> xs(xs_n), ws(ws_n);
  for (auto& v : xq) v = random_fp8();
  for (auto& v : wq) v = random_fp8();
  for (auto& v : xs) v = scale(rng);
  for (auto& v : ws) v = scale(rng);
  // A NaN sentinel, so outputs the kernel fails to write show up.
  const uint16_t sentinel = 0x7FC0;
  std::vector<uint16_t> out(out_n, sentinel);

  uint8_t* d_xq = to_device(xq);
  uint8_t* d_wq = to_device(wq);
  float* d_xs = to_device(xs);
  float* d_ws = to_device(ws);
  int32_t* d_offsets = d3d3 ? nullptr : to_device(offsets);
  uint16_t* d_out = to_device(out);
  hipStream_t stream;
  CHECK_HIP(hipStreamCreate(&stream));
  const mslk_fp8_rowwise_grouped_mm_args args{
      .layout = p.layout,
      .G = G,
      .M = M,
      .N = N,
      .K = K,
      .xq = d_xq,
      .wq = d_wq,
      .x_scale = d_xs,
      .w_scale = d_ws,
      .offsets = d_offsets,
      .out = d_out,
  };
  const int32_t status = mslk_fp8_rowwise_grouped_mm(&args, stream);
  CHECK_HIP(hipStreamSynchronize(stream));
  CHECK_HIP(hipMemcpy(out.data(), d_out, out_n * 2, hipMemcpyDeviceToHost));

  if (status == MSLK_STATUS_SUCCESS) {
    auto a = [&](int64_t i) { return double(decode_fp8(xq[i], bias)); };
    auto b = [&](int64_t i) { return double(decode_fp8(wq[i], bias)); };
    int64_t bad = 0, checked = 0;
    double worst = 0;
    // Compares out[o] with `ref`; nullopt-like NaN means "left unwritten".
    auto check = [&](int64_t o, double ref) {
      const double got = decode_bf16(out[o]);
      const double err = std::fabs(got - ref);
      worst = std::max(worst, err);
      // BF16 keeps 8 significant bits; the rest is FP32 accumulation.
      bad += !(err <= 1e-2 * std::fabs(ref) + 1e-2);
      ++checked;
    };
    for (int64_t g = 0; g < G; ++g) {
      switch (p.layout) {
        case MSLK_GROUPED_2D3D:
          for (int64_t m = start[g]; m < end[g]; ++m)
            for (int64_t n = 0; n < N; ++n) {
              double acc = 0;
              for (int64_t k = 0; k < K; ++k)
                acc += a(m * K + k) * b((g * N + n) * K + k);
              check(m * N + n, acc * xs[m] * ws[g * N + n]);
            }
          break;
        case MSLK_GROUPED_3D3D:
          for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n) {
              double acc = 0;
              for (int64_t k = 0; k < K; ++k)
                acc += a((g * M + m) * K + k) * b((g * N + n) * K + k);
              check((g * M + m) * N + n, acc * xs[g * M + m] * ws[g * N + n]);
            }
          break;
        case MSLK_GROUPED_3D2D:
          for (int64_t m = 0; m < M; ++m)
            for (int64_t n = start[g]; n < end[g]; ++n) {
              double acc = 0;
              for (int64_t k = 0; k < K; ++k)
                acc += a((g * M + m) * K + k) * b(n * K + k);
              check(m * N + n, acc * xs[g * M + m] * ws[n]);
            }
          break;
        default:
          // A group with no K is left as the caller passed it.
          if (start[g] == end[g]) {
            for (int64_t o = g * M * N; o < (g + 1) * M * N; ++o) {
              bad += out[o] != sentinel;
            }
            break;
          }
          for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n) {
              double acc = 0;
              for (int64_t k = start[g]; k < end[g]; ++k)
                acc += a(m * K + k) * b(n * K + k);
              check((g * M + m) * N + n, acc * xs[g * M + m] * ws[g * N + n]);
            }
          break;
      }
    }
    expect(
        bad == 0 && checked > 0,
        p.name + ": matches the host reference (" + std::to_string(checked) +
            " outputs, max abs err " + std::to_string(worst) + ", " +
            std::to_string(bad) + " off)");
  }

  CHECK_HIP(hipStreamDestroy(stream));
  for (void* ptr : {static_cast<void*>(d_xq), static_cast<void*>(d_wq),
                    static_cast<void*>(d_xs), static_cast<void*>(d_ws),
                    static_cast<void*>(d_offsets), static_cast<void*>(d_out)}) {
    if (ptr != nullptr) CHECK_HIP(hipFree(ptr));
  }
  return status;
}

// Every layout with uneven groups and an empty one where the layout has
// groups to vary, N and K both whole tiles and not.
std::vector<Problem> served_problems() {
  return {
      {"2D-3D, whole tiles", MSLK_GROUPED_2D3D, 4, 300, 256, 512, {100, 0, 37, 163}},
      {"2D-3D, N and K mid-tile", MSLK_GROUPED_2D3D, 3, 380, 200, 528, {1, 250, 129}},
      {"3D-3D, whole tiles", MSLK_GROUPED_3D3D, 3, 50, 256, 512, {}},
      {"3D-3D, N and K mid-tile", MSLK_GROUPED_3D3D, 2, 33, 136, 272, {}},
      {"3D-2D, whole tiles", MSLK_GROUPED_3D2D, 3, 40, 512, 512, {256, 0, 256}},
      {"3D-2D, N and K mid-tile", MSLK_GROUPED_3D2D, 3, 40, 200, 272, {64, 0, 136}},
      {"2D-2D, whole tiles", MSLK_GROUPED_2D2D, 2, 64, 256, 512, {256, 256}},
      {"2D-2D, N and K mid-tile", MSLK_GROUPED_2D2D, 3, 72, 200, 272, {128, 48, 96}},
  };
}

} // namespace

int main() {
  int device = 0;
  CHECK_HIP(hipGetDevice(&device));
  hipDeviceProp_t props;
  CHECK_HIP(hipGetDeviceProperties(&props, device));
  const std::string full_arch = props.gcnArchName;
  const std::string arch = full_arch.substr(0, full_arch.find(':'));
  std::printf("device %d: %s\n", device, arch.c_str());

  std::mt19937 rng(0);
  if (arch != "gfx950" && arch != "gfx942") {
    // No kernels are built for this architecture, so every problem must be
    // declined rather than launched.
    const Problem p = served_problems()[0];
    expect(run(p, 7, rng) == MSLK_STATUS_UNSUPPORTED, "unsupported on " + arch);
    return failures == 0 ? 0 : 1;
  }
  const int bias = arch == "gfx942" ? 8 : 7;

  for (const Problem& p : served_problems()) {
    expect(run(p, bias, rng) == MSLK_STATUS_SUCCESS, p.name + ": launched");
  }
  // K must reach a 16-byte load even with padding, which 520 does not.
  expect(
      run({"2D-3D, K not a multiple of 16", MSLK_GROUPED_2D3D, 2, 128, 256, 520,
           {64, 64}},
          bias, rng) == MSLK_STATUS_UNSUPPORTED,
      "2D-3D, K not a multiple of 16: unsupported");

  // An empty contraction writes zeros.
  {
    const int64_t M = 64, N = 128;
    std::vector<uint16_t> out(M * N, 0x3F80);
    uint16_t* d_out = to_device(out);
    int32_t* d_offsets = to_device(std::vector<int32_t>{64});
    const mslk_fp8_rowwise_grouped_mm_args args{
        .layout = MSLK_GROUPED_2D3D,
        .G = 1,
        .M = M,
        .N = N,
        .K = 0,
        .xq = nullptr,
        .wq = nullptr,
        .x_scale = nullptr,
        .w_scale = nullptr,
        .offsets = d_offsets,
        .out = d_out,
    };
    const int32_t status = mslk_fp8_rowwise_grouped_mm(&args, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(out.data(), d_out, out.size() * 2, hipMemcpyDeviceToHost));
    bool zero = true;
    for (uint16_t v : out) zero = zero && v == 0;
    expect(status == MSLK_STATUS_SUCCESS && zero, "K = 0: output zeroed");
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_offsets));
  }
  {
    mslk_fp8_rowwise_grouped_mm_args args{};
    args.layout = MSLK_GROUPED_2D3D;
    args.G = 2;
    args.M = args.N = 128;
    args.K = -1;
    expect(
        mslk_fp8_rowwise_grouped_mm(&args, nullptr) ==
            MSLK_STATUS_INVALID_ARGUMENT,
        "negative K: invalid");
    args.K = 128;
    args.layout = MSLK_GROUPED_3D2D;  // needs offsets, given none
    expect(
        mslk_fp8_rowwise_grouped_mm(&args, nullptr) ==
            MSLK_STATUS_INVALID_ARGUMENT,
        "3D-2D without offsets: invalid");
    expect(
        mslk_fp8_rowwise_grouped_mm(nullptr, nullptr) ==
            MSLK_STATUS_INVALID_ARGUMENT,
        "no arguments: invalid");
  }

  // The kernels are loaded on each GPU on its first launch there, so a second
  // GPU takes the same path again after the first has run.
  int count = 0;
  CHECK_HIP(hipGetDeviceCount(&count));
  if (count > 1) {
    CHECK_HIP(hipSetDevice(1));
    Problem p = served_problems()[0];
    p.name += " on device 1";
    expect(run(p, bias, rng) == MSLK_STATUS_SUCCESS, p.name + ": launched");
    CHECK_HIP(hipSetDevice(device));
  }

  expect(!foreign_runtime_mapped(), "no Python, PyTorch or FlyDSL in process");
  return failures == 0 ? 0 : 1;
}
