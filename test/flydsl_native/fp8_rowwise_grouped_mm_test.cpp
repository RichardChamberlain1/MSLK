/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Calls mslk_fp8_rowwise_grouped_mm from a program with no Python, PyTorch or
// FlyDSL in it, and checks the results against a reference computed on the
// host. Built with the native library when MSLK_FLYDSL_NATIVE is on; run it
// with a gfx950 device current. Exits non-zero on the first failure.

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

// e4m3fn: 1 sign, 4 exponent (bias 7) and 3 mantissa bits; no infinities,
// and S.1111.111 is NaN.
float decode_e4m3fn(uint8_t bits) {
  const int sign = bits >> 7;
  const int exponent = (bits >> 3) & 0xF;
  const int mantissa = bits & 0x7;
  const float magnitude = exponent == 0
      ? std::ldexp(mantissa / 8.0f, -6)
      : std::ldexp(1.0f + mantissa / 8.0f, exponent - 7);
  return sign ? -magnitude : magnitude;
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

struct Problem {
  int64_t N;
  int64_t K;
  std::vector<int32_t> group_rows;
};

// Runs one 2D-3D problem and compares it with the host reference. Returns the
// call's status.
int32_t run_2d3d(const Problem& p, std::mt19937& rng, const std::string& name) {
  const int64_t G = static_cast<int64_t>(p.group_rows.size());
  const int64_t N = p.N;
  const int64_t K = p.K;
  std::vector<int32_t> offsets(G);
  int64_t M = 0;
  for (int64_t g = 0; g < G; ++g) {
    M += p.group_rows[g];
    offsets[g] = static_cast<int32_t>(M);
  }

  // FP8 values with exponent fields 4..9, so magnitudes 1/8..4 and no NaN.
  std::uniform_int_distribution<int> exponent(4, 9), low(0, 7), sign(0, 1);
  auto random_fp8 = [&] {
    return static_cast<uint8_t>(
        (sign(rng) << 7) | (exponent(rng) << 3) | low(rng));
  };
  std::uniform_real_distribution<float> scale(0.5f, 1.5f);
  std::vector<uint8_t> xq(M * K), wq(G * N * K);
  std::vector<float> x_scale(M), w_scale(G * N);
  for (auto& v : xq) v = random_fp8();
  for (auto& v : wq) v = random_fp8();
  for (auto& v : x_scale) v = scale(rng);
  for (auto& v : w_scale) v = scale(rng);

  // Sentinel bytes, so rows the kernel fails to write show up.
  std::vector<uint16_t> out(M * N, 0x7FC0);
  uint8_t* d_xq = to_device(xq);
  uint8_t* d_wq = to_device(wq);
  float* d_x_scale = to_device(x_scale);
  float* d_w_scale = to_device(w_scale);
  int32_t* d_offsets = to_device(offsets);
  uint16_t* d_out = to_device(out);

  hipStream_t stream;
  CHECK_HIP(hipStreamCreate(&stream));
  mslk_fp8_rowwise_grouped_mm_args args{
      .layout = MSLK_GROUPED_2D3D,
      .G = G,
      .M = M,
      .N = N,
      .K = K,
      .xq = d_xq,
      .wq = d_wq,
      .x_scale = d_x_scale,
      .w_scale = d_w_scale,
      .offsets = d_offsets,
      .out = d_out,
  };
  const int32_t status = mslk_fp8_rowwise_grouped_mm(&args, stream);
  CHECK_HIP(hipStreamSynchronize(stream));
  CHECK_HIP(hipMemcpy(
      out.data(), d_out, out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

  if (status == MSLK_STATUS_SUCCESS) {
    int64_t bad = 0;
    double worst = 0;
    int64_t row = 0;
    for (int64_t g = 0; g < G; ++g) {
      for (; row < offsets[g]; ++row) {
        for (int64_t n = 0; n < N; ++n) {
          double ref = 0;
          for (int64_t k = 0; k < K; ++k) {
            ref += double(decode_e4m3fn(xq[row * K + k])) *
                decode_e4m3fn(wq[(g * N + n) * K + k]);
          }
          ref *= double(x_scale[row]) * w_scale[g * N + n];
          // BF16 keeps 8 significant bits; the rest is FP32 accumulation.
          const double got = decode_bf16(out[row * N + n]);
          const double err = std::fabs(got - ref);
          worst = std::max(worst, err);
          bad += !(err <= 1e-2 * std::fabs(ref) + 1e-2);
        }
      }
    }
    expect(
        bad == 0,
        name + ": matches the host reference (max abs err " +
            std::to_string(worst) + ", " + std::to_string(bad) +
            " elements off)");
  }

  CHECK_HIP(hipStreamDestroy(stream));
  CHECK_HIP(hipFree(d_xq));
  CHECK_HIP(hipFree(d_wq));
  CHECK_HIP(hipFree(d_x_scale));
  CHECK_HIP(hipFree(d_w_scale));
  CHECK_HIP(hipFree(d_offsets));
  CHECK_HIP(hipFree(d_out));
  return status;
}

} // namespace

int main() {
  int device = 0;
  CHECK_HIP(hipGetDevice(&device));
  hipDeviceProp_t props;
  CHECK_HIP(hipGetDeviceProperties(&props, device));
  const std::string arch =
      std::string(props.gcnArchName).substr(0, std::string(props.gcnArchName).find(':'));
  std::printf("device %d: %s\n", device, arch.c_str());

  std::mt19937 rng(0);
  if (arch != "gfx950") {
    // No kernels are built for this architecture, so every problem must be
    // declined rather than launched.
    const int32_t status = run_2d3d({256, 512, {64, 64}}, rng, "other arch");
    expect(status == MSLK_STATUS_UNSUPPORTED, "unsupported on " + arch);
    return failures == 0 ? 0 : 1;
  }

  // K a whole number of tiles, and not; uneven groups, one of them empty.
  expect(
      run_2d3d({256, 512, {100, 0, 37, 163}}, rng, "2D-3D, K = 4 tiles") ==
          MSLK_STATUS_SUCCESS,
      "2D-3D, K = 4 tiles: launched");
  expect(
      run_2d3d({384, 528, {1, 250, 129}}, rng, "2D-3D, K mid-tile") ==
          MSLK_STATUS_SUCCESS,
      "2D-3D, K mid-tile: launched");
  // N mid-tile needs a kernel that masks along N, which this build lacks.
  expect(
      run_2d3d({200, 512, {64, 64}}, rng, "2D-3D, N mid-tile") ==
          MSLK_STATUS_UNSUPPORTED,
      "2D-3D, N mid-tile: unsupported");
  // An empty contraction writes zeros.
  {
    const int64_t M = 64, N = 128;
    std::vector<uint16_t> out(M * N, 0x3F80);
    uint16_t* d_out = to_device(out);
    const int32_t offsets[1] = {64};
    int32_t* d_offsets = to_device(std::vector<int32_t>(offsets, offsets + 1));
    mslk_fp8_rowwise_grouped_mm_args args{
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
    CHECK_HIP(hipMemcpy(
        out.data(), d_out, out.size() * 2, hipMemcpyDeviceToHost));
    bool zero = true;
    for (uint16_t v : out) zero = zero && v == 0;
    expect(status == MSLK_STATUS_SUCCESS && zero, "K = 0: output zeroed");
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_offsets));
  }
  {
    mslk_fp8_rowwise_grouped_mm_args args{};
    args.layout = MSLK_GROUPED_3D3D;
    args.G = 2;
    args.M = args.N = args.K = 128;
    expect(
        mslk_fp8_rowwise_grouped_mm(&args, nullptr) == MSLK_STATUS_UNSUPPORTED,
        "3D-3D: unsupported");
    args.layout = MSLK_GROUPED_2D3D;
    args.K = -1;
    expect(
        mslk_fp8_rowwise_grouped_mm(&args, nullptr) ==
            MSLK_STATUS_INVALID_ARGUMENT,
        "negative K: invalid");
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
    expect(
        run_2d3d({256, 512, {100, 0, 37, 163}}, rng, "2D-3D on device 1") ==
            MSLK_STATUS_SUCCESS,
        "2D-3D on device 1: launched");
    CHECK_HIP(hipSetDevice(device));
  }

  expect(!foreign_runtime_mapped(), "no Python, PyTorch or FlyDSL in process");
  return failures == 0 ? 0 : 1;
}
