#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


# shellcheck disable=SC1091,SC2128
. "$( dirname -- "$BASH_SOURCE"; )/utils_base.bash"

################################################################################
# FlyDSL Setup Functions
################################################################################

install_flydsl_pip () {
  local env_name="$1"
  if [ "$env_name" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env"
    return 1
  else
    echo "################################################################################"
    echo "# Install FlyDSL (PIP)"
    echo "#"
    echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
    echo "################################################################################"
    echo ""
  fi

  # FlyDSL is a ROCm-only backend; skip it on other build variants.
  if [ "$BUILD_VARIANT" != "rocm" ]; then
    echo "[BUILD] Skipping FlyDSL install for BUILD_VARIANT '${BUILD_VARIANT}' (rocm only)"
    return 0
  fi

  # Single source of truth for the FlyDSL pin, shared with setup.py.
  # shellcheck disable=SC2155
  local flydsl_version=$(tr -d '[:space:]' < "$( dirname -- "$BASH_SOURCE"; )/../flydsl_version.txt")

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  echo "[BUILD] Installing flydsl==${flydsl_version} from PIP ..."
  # shellcheck disable=SC2086
  (exec_with_retries 3 conda run --no-capture-output ${env_prefix} python -m pip install "flydsl==${flydsl_version}") || return 1

  # shellcheck disable=SC2086
  (test_python_import_package "${env_name}" flydsl) || return 1

  echo "[CHECK] Printing out the flydsl version ..."
  # shellcheck disable=SC2086,SC2155
  installed_flydsl_version=$(conda run ${env_prefix} python -c "import flydsl; print(flydsl.__version__)")
  echo "################################################################################"
  echo "[CHECK] The installed VERSION of flydsl is: ${installed_flydsl_version}"
  echo "################################################################################"
  echo ""
}

compile_flydsl_aot () {
  local env_name="$1"
  if [ "$env_name" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env"
    return 1
  else
    echo "################################################################################"
    echo "# Pre-compile FlyDSL kernels (AOT)"
    echo "#"
    echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
    echo "################################################################################"
    echo ""
  fi

  if [ "$BUILD_VARIANT" != "rocm" ]; then
    echo "[BUILD] Skipping FlyDSL AOT for BUILD_VARIANT '${BUILD_VARIANT}' (rocm only)"
    return 0
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  # Run under MSLK_PYTHON_ONLY=1 so kernel-module imports don't load the
  # native library, which is not built at this point in the pipeline.
  echo "[BUILD] Pre-compiling FlyDSL kernels into the bundled cache ..."
  # shellcheck disable=SC2086
  (MSLK_PYTHON_ONLY=1 conda run --no-capture-output ${env_prefix} python -m mslk.flydsl.aot) || return 1
}

package_flydsl_native () {
  local env_name="$1"
  if [ "$env_name" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env"
    return 1
  else
    echo "################################################################################"
    echo "# Package the Native FlyDSL Library"
    echo "#"
    echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
    echo "################################################################################"
    echo ""
  fi

  # The wheel build leaves its CMake build tree behind; the library comes
  # from that same build, so it matches the wheel's mslk.so.
  local build_dir
  build_dir=$(find _skbuild -maxdepth 2 -type d -name cmake-build | head -n 1)
  if [ "$build_dir" == "" ] || [ ! -f "${build_dir}/libmslk_flydsl_native.a" ]; then
    echo "[PACKAGE] No native FlyDSL library was built (is MSLK_FLYDSL_NATIVE=1 set?)"
    return 1
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")
  local stage="dist/mslk_flydsl_native"

  echo "[PACKAGE] Installing the flydsl_native component of ${build_dir} ..."
  rm -rf "${stage}"
  # shellcheck disable=SC2086
  (print_exec conda run --no-capture-output ${env_prefix} \
    cmake --install "${build_dir}" --component flydsl_native --prefix "${stage}") || return 1
  (print_exec tar -czf dist/mslk_flydsl_native.tar.gz -C dist mslk_flydsl_native) || return 1

  # Building the test against the installed copy alone shows the library
  # needs nothing from MSLK's sources; the test job runs the result.
  echo "[PACKAGE] Building the native library's test against the package ..."
  # shellcheck disable=SC2086
  (print_exec conda run --no-capture-output ${env_prefix} \
    cmake -S test/flydsl_native -B build_flydsl_native_test \
      -DMSLK_FLYDSL_NATIVE_DIR="$(realpath "${stage}")") || return 1
  # shellcheck disable=SC2086
  (print_exec conda run --no-capture-output ${env_prefix} \
    cmake --build build_flydsl_native_test) || return 1
  (print_exec cp build_flydsl_native_test/mslk_flydsl_native_test dist/) || return 1
}

test_flydsl_native () {
  local env_name="$1"
  local test_binary="$2"
  if [ "$test_binary" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME TEST_BINARY"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} test_env ./mslk_flydsl_native_test"
    return 1
  else
    echo "################################################################################"
    echo "# Test the Native FlyDSL Library"
    echo "#"
    echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
    echo "################################################################################"
    echo ""
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")
  # The test needs only the HIP runtime, which the environment's PyTorch
  # brings with it, and the C++ runtime of the environment it was built in.
  # shellcheck disable=SC2155,SC2086
  local conda_prefix=$(conda run ${env_prefix} printenv CONDA_PREFIX)
  local hip_lib
  hip_lib=$(find "${conda_prefix}" /opt/rocm/lib -name 'libamdhip64.so*' 2> /dev/null | head -n 1)
  if [ "$hip_lib" == "" ]; then
    echo "[TEST] Could not find libamdhip64.so"
    return 1
  fi

  chmod +x "${test_binary}"
  (print_exec env \
    LD_LIBRARY_PATH="$(dirname "${hip_lib}"):${conda_prefix}/lib:${LD_LIBRARY_PATH}" \
    "${test_binary}") || return 1
}
