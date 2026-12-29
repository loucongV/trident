#!/usr/bin/env bash
set -euo pipefail

# 在宿主机原生架构（$BUILDPLATFORM）下裁剪官方 CANN 底座镜像，
# 仅保留离线 `.om` 推理运行期所需的动态库、AICPU、Tiling/Proto 运行库与配置文件。
# 剔除离线编译/训练/调试工具链（TBE kernel 源码与预编译对象、ATC/TVM/毕昇编译器、
# simulator、tools、nnal/ATB、HCCL、aclnn eager API、静态库、Python 与开发头文件），
# 将 12+ GB 官方底座压至 ~730 MB（压缩后 ~322 MB），同时保持零 QEMU 双架构（amd64 + arm64）构建。

SRC_ASCEND="${1:?usage: prune-cann.sh <src_ascend> <src_etc_ascend> <out_root> <target_arch>}"
SRC_ETC="${2:?missing src_etc_ascend}"
OUT_ROOT="${3:?missing out_root}"
TARGET_ARCH="${4:?missing target_arch (amd64|arm64)}"

case "${TARGET_ARCH}" in
  arm64)
    ARCH_DIR="aarch64-linux"
    LINUX_ARCH="aarch64"
    ;;
  amd64)
    ARCH_DIR="x86_64-linux"
    LINUX_ARCH="x86_64"
    ;;
  *)
    echo "[ERR] Unsupported TARGETARCH: ${TARGET_ARCH}" >&2
    exit 1
    ;;
esac

# 动态识别 CANN 版本目录名（如 cann-9.0.0），避免升级 CANN 小版本时硬编码失效
CANN_VER=""
if [[ -L "${SRC_ASCEND}/cann" ]]; then
  CANN_VER="$(basename "$(readlink "${SRC_ASCEND}/cann")")"
fi
if [[ -z "${CANN_VER}" || ! -d "${SRC_ASCEND}/${CANN_VER}" ]]; then
  CANN_VER="$(find "${SRC_ASCEND}" -maxdepth 1 -mindepth 1 -type d -name 'cann-*' -printf '%f\n' | sort -V | tail -n 1)"
fi
if [[ -z "${CANN_VER}" || ! -d "${SRC_ASCEND}/${CANN_VER}/${ARCH_DIR}/lib64" ]]; then
  echo "[ERR] Cannot locate CANN runtime lib64 under ${SRC_ASCEND} for ${ARCH_DIR}" >&2
  ls -la "${SRC_ASCEND}" >&2 || true
  exit 1
fi

SRC_VER="${SRC_ASCEND}/${CANN_VER}"
OUT_ASCEND="${OUT_ROOT}/usr/local/Ascend"
OUT_VER="${OUT_ASCEND}/${CANN_VER}"
OUT_ARCH="${OUT_VER}/${ARCH_DIR}"

echo "[INFO] Pruning CANN runtime: version=${CANN_VER} arch=${ARCH_DIR}"

mkdir -p \
  "${OUT_ASCEND}/ascend-toolkit" \
  "${OUT_ARCH}/lib64" \
  "${OUT_ARCH}/data" \
  "${OUT_VER}/opp"

# 1. 保留顶层软链与 set_env.sh（保证 entrypoint.sh 与外部工具路径兼容）
ln -s "/usr/local/Ascend/${CANN_VER}" "${OUT_ASCEND}/cann"
ln -s "/usr/local/Ascend/cann" "${OUT_ASCEND}/ascend-toolkit/latest"
ln -s "/usr/local/Ascend/ascend-toolkit/latest/set_env.sh" "${OUT_ASCEND}/ascend-toolkit/set_env.sh"

cp -a "${SRC_VER}/set_env.sh" "${OUT_VER}/set_env.sh"
ln -s "${ARCH_DIR}/lib64" "${OUT_VER}/lib64"
ln -s "${ARCH_DIR}/conf" "${OUT_VER}/conf"
if [[ "${TARGET_ARCH}" == "arm64" && -L "${SRC_VER}/arm64-linux" ]]; then
  ln -s "${ARCH_DIR}" "${OUT_VER}/arm64-linux"
fi

if [[ -d "${SRC_ETC}" ]]; then
  mkdir -p "${OUT_ROOT}/etc"
  cp -a "${SRC_ETC}" "${OUT_ROOT}/etc/Ascend"
fi

# 2. 拷贝 <arch>-linux/lib64 运行时动态库，剔除编译器、静态库、HCCL 集合通信与 aclnn eager 库
shopt -s nullglob
for entry in "${SRC_VER}/${ARCH_DIR}/lib64"/*.so*; do
  base="$(basename "${entry}")"
  case "${base}" in
    libtvm.so*|\
    libge_compiler.so*|\
    libaihac_codegen.so*|\
    libaihac_autofusion.so*|\
    libfusion_pass.so*|\
    libmodel_deployer.so*|\
    libnca.so*|\
    libopapi.so*|libopapi_*.so*|\
    libhccl.so*|libhccl_*.so*|\
    libhcomm.so*)
      continue
      ;;
  esac
  cp -a "${entry}" "${OUT_ARCH}/lib64/"
done
shopt -u nullglob

# 仅保留推理引擎插件 nnengine 与 device 运行时库（跳过编译器插件 opskernel / pnecompiler）
if [[ -d "${SRC_VER}/${ARCH_DIR}/lib64/plugin/nnengine" ]]; then
  mkdir -p "${OUT_ARCH}/lib64/plugin"
  cp -a "${SRC_VER}/${ARCH_DIR}/lib64/plugin/nnengine" "${OUT_ARCH}/lib64/plugin/"
fi
if [[ -d "${SRC_VER}/${ARCH_DIR}/lib64/device" ]]; then
  cp -a "${SRC_VER}/${ARCH_DIR}/lib64/device" "${OUT_ARCH}/lib64/"
fi

# 3. 保留运行期配置与精简 runtime/lib64（跳过 114MB fusion_strategy、437MB simulator、devlib）
if [[ -d "${SRC_VER}/${ARCH_DIR}/conf" ]]; then
  cp -a "${SRC_VER}/${ARCH_DIR}/conf" "${OUT_ARCH}/conf"
fi
for data_sub in platform_config ascendcl_config; do
  if [[ -d "${SRC_VER}/${ARCH_DIR}/data/${data_sub}" ]]; then
    cp -a "${SRC_VER}/${ARCH_DIR}/data/${data_sub}" "${OUT_ARCH}/data/"
  fi
done
if [[ -d "${SRC_VER}/runtime/lib64" ]]; then
  mkdir -p "${OUT_VER}/runtime"
  cp -a "${SRC_VER}/runtime/lib64" "${OUT_VER}/runtime/"
fi

# 4. 裁剪 opp（剔除 4.2GB tbe/kernel、885MB built-in/data、146MB tbe/impl 与 framework 解析器），
#    保留运行期 op_proto / op_graph / op_host / op_tiling / aicpu 动态库与配置
copy_rel() {
  local rel="$1"
  if [[ -e "${SRC_VER}/${rel}" ]]; then
    mkdir -p "$(dirname "${OUT_VER}/${rel}")"
    cp -a "${SRC_VER}/${rel}" "${OUT_VER}/${rel}"
  fi
}

for rel in \
  opp/version.info \
  opp/scene.info \
  opp/lib64 \
  opp/vendors \
  opp/built-in/op_proto/lib \
  opp/built-in/op_graph/lib \
  opp/built-in/op_impl/ai_core/tbe/op_host/lib \
  opp/built-in/op_impl/ai_core/tbe/op_tiling/lib \
  opp/built-in/op_impl/ai_core/tbe/op_tiling_device/lib \
  opp/built-in/op_impl/ai_core/tbe/config \
  opp/built-in/op_impl/ai_core/tbe/impl_mode \
  opp/built-in/op_impl/ai_core/tbe/op_api/lib \
  opp/built-in/op_impl/ai_core/tbe/op_master_device/lib \
  opp/built-in/op_impl/aicpu/aicpu_kernel/lib \
  opp/built-in/op_impl/aicpu/config
do
  copy_rel "${rel}"
done

# 若包含芯片专属 AICPU 运行库（如 Ascend310P/aicpu），予以保留以保证含 AICPU 算子的 .om 正常执行
shopt -s nullglob
for chip_aicpu in "${SRC_VER}"/opp/Ascend*/aicpu; do
  rel="${chip_aicpu#${SRC_VER}/}"
  copy_rel "${rel}"
done
shopt -u nullglob

# 如 opp 内的 lib/linux 同时含多架构目录，移除非目标架构目录
while IFS= read -r linux_dir; do
  for sub in "${linux_dir}"/*; do
    [[ -d "${sub}" ]] || continue
    if [[ "$(basename "${sub}")" != "${LINUX_ARCH}" ]]; then
      rm -rf "${sub}"
    fi
  done
done < <(find "${OUT_VER}/opp" -type d -name linux 2>/dev/null || true)

echo "[INFO] Pruned CANN runtime size breakdown:"
du -sh "${OUT_ASCEND}" "${OUT_VER}/opp" "${OUT_ARCH}/lib64" 2>/dev/null || true
