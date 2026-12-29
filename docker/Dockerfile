# syntax=docker/dockerfile:1.7
# Trident 双架构（linux/amd64 + linux/arm64）零 QEMU 交叉编译 Dockerfile
#
# 特性：
# - Builder 固定在宿主机原生架构（$BUILDPLATFORM）交叉编译目标架构二进制，无需 QEMU 模拟；
# - Runtime 阶段零 RUN 指令（COPY --chmod=755），无 QEMU 环境下也可直接出 linux/amd64 + linux/arm64 双架构镜像；
# - infer-backend-ascend 采用运行期 dlopen("libascendcl.so") 懒加载，编译期零 CANN 依赖；
# - Builder 基于 Debian 11 (glibc 2.31)，产物向前兼容 openEuler 24.03 / Ubuntu 22.04 / 麒麟 V10；
# - 提供四个构建目标：
#     --target ascend (默认): 基于华为官方 CANN 9.0.0 310P 全量双架构镜像（~12 GB）
#     --target ascend-slim  : 多阶段裁剪官方 CANN 运行时镜像（~730 MB / 压缩 ~322 MB，推荐生产使用）
#     --target trt          : 基于 NVIDIA TensorRT 镜像（含 libtrident_trt_shim.so 双 Stream + CUDA Graph）
#     --target slim         : 极简无 NPU/GPU 镜像（~35MB，用于 Mock 开发联调或挂载宿主机驱动）

ARG BUILDER_IMAGE=rust:1-bullseye
# 华为官方 CANN 9.0.0 310P 多架构镜像（国内 SWR 镜像源，自动适配 linux/amd64 & linux/arm64）
ARG CANN_BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-310p-openeuler24.03-py3.11
ARG TRT_BASE_IMAGE=nvcr.io/nvidia/tensorrt:24.05-py3
ARG SLIM_BASE_IMAGE=debian:bullseye-slim

# ==================== Stage 1: 原生宿主机交叉编译 Rust 二进制 ====================
FROM --platform=$BUILDPLATFORM ${BUILDER_IMAGE} AS builder
ARG BUILDARCH
ARG TARGETARCH
ARG CARGO_MIRROR_URL=""
WORKDIR /src

# 仅在跨架构编译时安装对应交叉链接器与 Rust target（零 QEMU 模拟，编译速度提升 10x+）
RUN set -eux; \
    if [ "${BUILDARCH}" != "${TARGETARCH}" ]; then \
      apt-get update; \
      case "${TARGETARCH}" in \
        arm64) \
          apt-get install -y --no-install-recommends gcc-aarch64-linux-gnu libc6-dev-arm64-cross; \
          rustup target add aarch64-unknown-linux-gnu; \
          ;; \
        amd64) \
          apt-get install -y --no-install-recommends gcc-x86-64-linux-gnu libc6-dev-amd64-cross; \
          rustup target add x86_64-unknown-linux-gnu; \
          ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
      esac; \
      rm -rf /var/lib/apt/lists/*; \
    fi

RUN if [ -n "${CARGO_MIRROR_URL}" ]; then \
      mkdir -p /usr/local/cargo && \
      printf '[source.crates-io]\nreplace-with = "mirror"\n[source.mirror]\nregistry = "sparse+%s"\n' "${CARGO_MIRROR_URL}" > /usr/local/cargo/config.toml; \
    fi

COPY Cargo.toml Cargo.lock ./
COPY proto ./proto
COPY crates ./crates

# 按 TARGETARCH 独立缓存目录，支持 amd64 & arm64 并发构建不抢锁
RUN --mount=type=cache,id=trident-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=trident-target-${TARGETARCH},target=/src/target \
    set -eux; \
    case "${TARGETARCH}" in \
      amd64) \
        RUST_TARGET="x86_64-unknown-linux-gnu"; \
        export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc; \
        ;; \
      arm64) \
        RUST_TARGET="aarch64-unknown-linux-gnu"; \
        export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc; \
        ;; \
      *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    if [ "${BUILDARCH}" = "${TARGETARCH}" ]; then \
      cargo build --release -p infer-server; \
      cargo build --release -p infer-backend-ascend --example probe_om; \
      cargo build --release -p infer-backend-trt --example probe_trt; \
      cargo build --release -p infer-backend-ort --example probe_ort; \
      cp target/release/trident /usr/local/bin/trident; \
      cp target/release/examples/probe_om /usr/local/bin/trident-probe-om; \
      cp target/release/examples/probe_trt /usr/local/bin/trident-probe-trt; \
      cp target/release/examples/probe_ort /usr/local/bin/trident-probe-ort; \
    else \
      cargo build --release --target "${RUST_TARGET}" -p infer-server; \
      cargo build --release --target "${RUST_TARGET}" -p infer-backend-ascend --example probe_om; \
      cargo build --release --target "${RUST_TARGET}" -p infer-backend-trt --example probe_trt; \
      cargo build --release --target "${RUST_TARGET}" -p infer-backend-ort --example probe_ort; \
      cp "target/${RUST_TARGET}/release/trident" /usr/local/bin/trident; \
      cp "target/${RUST_TARGET}/release/examples/probe_om" /usr/local/bin/trident-probe-om; \
      cp "target/${RUST_TARGET}/release/examples/probe_trt" /usr/local/bin/trident-probe-trt; \
      cp "target/${RUST_TARGET}/release/examples/probe_ort" /usr/local/bin/trident-probe-ort; \
    fi

# ==================== Stage 2a: 极简无 NPU/GPU 镜像（开发/CI/Mock） ====================
FROM ${SLIM_BASE_IMAGE} AS slim
WORKDIR /app

COPY --from=builder /usr/local/bin/trident /usr/local/bin/trident
COPY --from=builder /usr/local/bin/trident-probe-om /usr/local/bin/trident-probe-om
COPY --from=builder /usr/local/bin/trident-probe-trt /usr/local/bin/trident-probe-trt
COPY --from=builder /usr/local/bin/trident-probe-ort /usr/local/bin/trident-probe-ort
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/trident-entrypoint.sh

ENV TRIDENT_HTTP_ADDR=0.0.0.0:8000 \
    TRIDENT_GRPC_ADDR=0.0.0.0:8001 \
    TRIDENT_MODEL_REPOSITORY=/models \
    TRIDENT_RELOAD_STRATEGY=drain-then-load \
    RUST_LOG=info

EXPOSE 8000 8001
ENTRYPOINT ["/usr/local/bin/trident-entrypoint.sh"]

# ==================== Stage 2b: NVIDIA TensorRT 生产镜像 ====================
FROM ${TRT_BASE_IMAGE} AS trt
WORKDIR /app

COPY crates/infer-backend-trt/shim /tmp/trt-shim
RUN bash /tmp/trt-shim/build.sh /usr/local/lib/libtrident_trt_shim.so && rm -rf /tmp/trt-shim

COPY --from=builder /usr/local/bin/trident /usr/local/bin/trident
COPY --from=builder /usr/local/bin/trident-probe-trt /usr/local/bin/trident-probe-trt
COPY --from=builder /usr/local/bin/trident-probe-ort /usr/local/bin/trident-probe-ort
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/trident-entrypoint.sh

ENV TRIDENT_HTTP_ADDR=0.0.0.0:8000 \
    TRIDENT_GRPC_ADDR=0.0.0.0:8001 \
    TRIDENT_MODEL_REPOSITORY=/models \
    TRIDENT_RELOAD_STRATEGY=drain-then-load \
    TRIDENT_TRT_SHIM_PATH=/usr/local/lib/libtrident_trt_shim.so \
    CUDA_MODULE_LOADING=LAZY \
    RUST_LOG=info

EXPOSE 8000 8001
ENTRYPOINT ["/usr/local/bin/trident-entrypoint.sh"]

# ==================== Stage 2c: 多阶段裁剪 CANN 运行时精简镜像（~730 MB，推荐生产） ====================
FROM ${CANN_BASE_IMAGE} AS cann-base

# 在宿主机原生架构下裁剪目标架构的 CANN 运行时，无需 QEMU 即可构建双架构精简镜像
FROM --platform=$BUILDPLATFORM ${SLIM_BASE_IMAGE} AS cann-pruner
ARG TARGETARCH
COPY docker/prune-cann.sh /tmp/prune-cann.sh
RUN --mount=type=bind,from=cann-base,source=/usr/local/Ascend,target=/src-ascend \
    --mount=type=bind,from=cann-base,source=/etc/Ascend,target=/src-etc-ascend \
    bash /tmp/prune-cann.sh /src-ascend /src-etc-ascend /out "${TARGETARCH}"

FROM ${SLIM_BASE_IMAGE} AS ascend-slim
WORKDIR /app

COPY --from=cann-pruner /out/usr/local/Ascend /usr/local/Ascend
COPY --from=cann-pruner /out/etc/Ascend /etc/Ascend
COPY --from=builder /usr/local/bin/trident /usr/local/bin/trident
COPY --from=builder /usr/local/bin/trident-probe-om /usr/local/bin/trident-probe-om
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/trident-entrypoint.sh

# 预置标准 CANN 运行时环境变量，确保直接 exec trident-probe-om 无需手动 source set_env.sh；
# 同时保留 /usr/local/Ascend/ascend-toolkit/latest/lib64（不匹配 set_env.sh 内部 ^/usr/local/Ascend/cann[/_-] 清理正则），
# 防止 HAMi hami-core 注入 /etc/ld.so.preload（依赖 libruntime.so）时在 set_env.sh 执行期间崩溃。
ENV ASCEND_HOME_PATH=/usr/local/Ascend/cann \
    ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann \
    ASCEND_OPP_PATH=/usr/local/Ascend/cann/opp \
    ASCEND_AICPU_PATH=/usr/local/Ascend/cann \
    LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/cann/lib64:/usr/local/Ascend/cann/lib64/plugin/nnengine:/usr/local/Ascend/cann/runtime/lib64:/usr/local/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64 \
    TRIDENT_HTTP_ADDR=0.0.0.0:8000 \
    TRIDENT_GRPC_ADDR=0.0.0.0:8001 \
    TRIDENT_MODEL_REPOSITORY=/models \
    TRIDENT_RELOAD_STRATEGY=drain-then-load \
    RUST_LOG=info

EXPOSE 8000 8001
ENTRYPOINT ["/usr/local/bin/trident-entrypoint.sh"]

# ==================== Stage 2d: 官方 CANN 9.0.0 全量昇腾镜像（默认） ====================
FROM ${CANN_BASE_IMAGE} AS ascend
WORKDIR /app

COPY --from=builder /usr/local/bin/trident /usr/local/bin/trident
COPY --from=builder /usr/local/bin/trident-probe-om /usr/local/bin/trident-probe-om
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/trident-entrypoint.sh

ENV TRIDENT_HTTP_ADDR=0.0.0.0:8000 \
    TRIDENT_GRPC_ADDR=0.0.0.0:8001 \
    TRIDENT_MODEL_REPOSITORY=/models \
    TRIDENT_RELOAD_STRATEGY=drain-then-load \
    RUST_LOG=info

EXPOSE 8000 8001
ENTRYPOINT ["/usr/local/bin/trident-entrypoint.sh"]
