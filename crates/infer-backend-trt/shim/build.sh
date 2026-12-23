#!/usr/bin/env bash
set -euo pipefail

# Build libtrident_trt_shim.so against the installed CUDA & TensorRT headers/libs.
# Usage:
#   ./build.sh [/output/path/libtrident_trt_shim.so]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_LIB="${1:-${SCRIPT_DIR}/libtrident_trt_shim.so}"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
TRT_INC="${TRT_INC:-/usr/include/x86_64-linux-gnu}"
TRT_LIB="${TRT_LIB:-/usr/lib/x86_64-linux-gnu}"

ARCH="$(uname -m)"
if [[ "${ARCH}" == "aarch64" || "${ARCH}" == "arm64" ]]; then
  TRT_INC="${TRT_INC_OVERRIDE:-/usr/include/aarch64-linux-gnu}"
  TRT_LIB="${TRT_LIB_OVERRIDE:-/usr/lib/aarch64-linux-gnu}"
fi

INC_FLAGS=(
  "-I${SCRIPT_DIR}"
  "-I${CUDA_HOME}/include"
  "-I${TRT_INC}"
)
LIB_FLAGS=(
  "-L${CUDA_HOME}/lib64"
  "-L${TRT_LIB}"
)

# Also probe TensorRT tarball layouts (e.g., /usr/local/TensorRT)
for extra_dir in /usr/local/tensorrt /usr/local/TensorRT /opt/tensorrt; do
  if [[ -d "${extra_dir}/include" ]]; then
    INC_FLAGS+=("-I${extra_dir}/include")
  fi
  if [[ -d "${extra_dir}/lib" ]]; then
    LIB_FLAGS+=("-L${extra_dir}/lib")
  fi
done

echo "[trident-trt-shim] Building ${OUT_LIB} (${ARCH})..."
g++ -std=c++17 -O3 -fPIC -shared \
  "${INC_FLAGS[@]}" \
  "${SCRIPT_DIR}/trident_trt_shim.cpp" \
  "${LIB_FLAGS[@]}" \
  -lnvinfer -lnvinfer_plugin -lcudart \
  -Wl,-rpath,'$ORIGIN' \
  -o "${OUT_LIB}"

echo "[trident-trt-shim] Built ${OUT_LIB}"
