#!/usr/bin/env bash
set -euo pipefail

# Trident 多架构（linux/amd64 + linux/arm64）官方 CANN 9.0.0 镜像构建与推送脚本
#
# 用法示例：
#   1. 本地构建单架构镜像（自动匹配当前主机架构并加载到本地 docker）：
#      ./scripts/build-multiarch.sh
#
#   2. 构建并推送双架构（ARM64 + x86_64）镜像到目标镜像仓库：
#      IMAGE_REPO=ghcr.io/loucongv/trident \
#      TAG=0.1.0-cann9.0.0 \
#      PUSH=true \
#      ./scripts/build-multiarch.sh
#
#   3. 构建精简版昇腾 CANN 生产镜像（多阶段裁剪官方底座，~730 MB / 压缩 ~322 MB，推荐生产使用）：
#      TARGET=ascend-slim TAG=0.2.0-cann9.0.0-slim PUSH=true IMAGE_REPO=ghcr.io/loucongv/trident \
#      ./scripts/build-multiarch.sh
#
#   4. 仅构建轻量无 CANN 开发联调镜像（slim）：
#      TARGET=slim TAG=0.1.0-slim PUSH=true IMAGE_REPO=ghcr.io/loucongv/trident \
#      ./scripts/build-multiarch.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_REPO="${IMAGE_REPO:-ghcr.io/loucongv/trident}"
TAG="${TAG:-0.1.0-cann9.0.0}"
TARGET="${TARGET:-ascend}"
PLATFORMS="${PLATFORMS:-linux/amd64,linux/arm64}"
PUSH="${PUSH:-false}"
BUILDER_IMAGE="${BUILDER_IMAGE:-rust:1-bullseye}"
CANN_BASE_IMAGE="${CANN_BASE_IMAGE:-swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-310p-openeuler24.03-py3.11}"
TRT_BASE_IMAGE="${TRT_BASE_IMAGE:-nvcr.io/nvidia/tensorrt:24.05-py3}"
CARGO_MIRROR_URL="${CARGO_MIRROR_URL:-}"
BUILDER_NAME="${BUILDER_NAME:-trident-multiarch}"

FULL_IMAGE="${IMAGE_REPO}:${TAG}"

echo "=== Trident Multi-Arch Image Build ==="
echo "  Image          : ${FULL_IMAGE}"
echo "  Target         : ${TARGET}"
echo "  CANN Base      : ${CANN_BASE_IMAGE}"
echo "  TRT Base       : ${TRT_BASE_IMAGE}"
echo "  Builder Image  : ${BUILDER_IMAGE}"
echo "  Push           : ${PUSH}"

BUILD_ARGS=(
  --file "${ROOT_DIR}/docker/Dockerfile"
  --target "${TARGET}"
  --build-arg "BUILDER_IMAGE=${BUILDER_IMAGE}"
  --build-arg "CANN_BASE_IMAGE=${CANN_BASE_IMAGE}"
  --build-arg "TRT_BASE_IMAGE=${TRT_BASE_IMAGE}"
  --tag "${FULL_IMAGE}"
)

if [[ -n "${CARGO_MIRROR_URL}" ]]; then
  BUILD_ARGS+=(--build-arg "CARGO_MIRROR_URL=${CARGO_MIRROR_URL}")
fi
if [[ -n "${http_proxy:-${HTTP_PROXY:-}}" ]]; then
  BUILD_ARGS+=(--build-arg "http_proxy=${http_proxy:-${HTTP_PROXY}}")
fi
if [[ -n "${https_proxy:-${HTTPS_PROXY:-}}" ]]; then
  BUILD_ARGS+=(--build-arg "https_proxy=${https_proxy:-${HTTPS_PROXY}}")
fi
if [[ -n "${no_proxy:-${NO_PROXY:-}}" ]]; then
  BUILD_ARGS+=(--build-arg "no_proxy=${no_proxy:-${NO_PROXY}}")
fi
if [[ "${http_proxy:-${HTTP_PROXY:-}}${https_proxy:-${HTTPS_PROXY:-}}" == *"127.0.0.1"* || "${http_proxy:-${HTTP_PROXY:-}}${https_proxy:-${HTTPS_PROXY:-}}" == *"localhost"* ]]; then
  BUILD_ARGS+=(--network=host)
fi

if [[ "${PUSH}" == "true" ]]; then
  if ! docker buildx inspect "${BUILDER_NAME}" >/dev/null 2>&1; then
    echo "[INFO] Creating docker buildx builder '${BUILDER_NAME}'..."
    CREATE_ARGS=(--name "${BUILDER_NAME}" --driver docker-container --driver-opt network=host)
    if [[ -n "${http_proxy:-${HTTP_PROXY:-}}" ]]; then
      CREATE_ARGS+=(--driver-opt "env.http_proxy=${http_proxy:-${HTTP_PROXY}}")
    fi
    if [[ -n "${https_proxy:-${HTTPS_PROXY:-}}" ]]; then
      CREATE_ARGS+=(--driver-opt "env.https_proxy=${https_proxy:-${HTTPS_PROXY}}")
    fi
    if [[ -n "${no_proxy:-${NO_PROXY:-}}" ]]; then
      CREATE_ARGS+=(--driver-opt "\"env.no_proxy=${no_proxy:-${NO_PROXY}}\"")
    fi
    docker buildx create "${CREATE_ARGS[@]}" --use
  else
    docker buildx use "${BUILDER_NAME}"
  fi

  echo "  Platforms      : ${PLATFORMS}"
  docker buildx build \
    "${BUILD_ARGS[@]}" \
    --platform "${PLATFORMS}" \
    --push \
    "${ROOT_DIR}"
  echo "[OK] Pushed multi-arch manifest: ${FULL_IMAGE}"
else
  HOST_ARCH="$(uname -m)"
  case "${HOST_ARCH}" in
    x86_64|amd64) LOCAL_PLATFORM="linux/amd64" ;;
    aarch64|arm64) LOCAL_PLATFORM="linux/arm64" ;;
    *) echo "[ERR] Unsupported host arch: ${HOST_ARCH}" >&2; exit 1 ;;
  esac
  echo "  Local Platform : ${LOCAL_PLATFORM} (set PUSH=true to build & push ${PLATFORMS})"
  docker buildx build \
    "${BUILD_ARGS[@]}" \
    --platform "${LOCAL_PLATFORM}" \
    --load \
    "${ROOT_DIR}"
  echo "[OK] Loaded local image: ${FULL_IMAGE}"
fi
