#!/usr/bin/env bash
set -eu

# 若存在 ascend-toolkit/latest/lib64，先兜底加入 LD_LIBRARY_PATH：
# 华为 CANN 9.0 set_env.sh 内部 remove_env 会临时移除匹配 ^/usr/local/Ascend/cann[/_-] 的路径，
# 在 HAMi hami-core 注入 /etc/ld.so.preload（依赖 libruntime.so）的环境中会导致后续 tr/grep/sed 崩溃。
if [ -d /usr/local/Ascend/ascend-toolkit/latest/lib64 ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
        *":/usr/local/Ascend/ascend-toolkit/latest/lib64:"*) ;;
        *) export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
    esac
fi

# 自动加载容器内官方 CANN 9.0.0 / 8.x / Toolkit / NNRT 环境脚本（兼容 x86_64 与 aarch64）
for env_script in \
    /usr/local/Ascend/cann/set_env.sh \
    /usr/local/Ascend/cann-9.0.0/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/nnrt/set_env.sh
do
    if [ -f "$env_script" ]; then
        # set_env.sh 内部可能引用未定义变量，临时放宽 nounset
        set +u
        # shellcheck disable=SC1090
        . "$env_script"
        set -u
        break
    fi
done

# 补充本地 shim 库与宿主机挂载的 Ascend Driver 动态库路径
EXTRA_LIBS="/usr/local/lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64"
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${EXTRA_LIBS}:${LD_LIBRARY_PATH}"
else
    export LD_LIBRARY_PATH="${EXTRA_LIBS}"
fi

exec /usr/local/bin/trident "$@"
