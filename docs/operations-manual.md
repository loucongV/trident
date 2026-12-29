# Trident 生产操作与运维手册

本手册面向研发、算法工程与 SRE 人员，提供 **Trident** 从镜像构建、`.om` 模型上线前体检、仓库配置、容器/K8s 部署、客户端接入、日常热运维、性能调优到故障排查的完整标准化操作流程（SOP）。

---

## 目录

1. [环境要求与硬件约束](#1-环境要求与硬件约束)
2. [多架构镜像构建与推送](#2-多架构镜像构建与推送)
3. [模型仓库规范与 config.pbtxt 手册](#3-模型仓库规范与-configpbtxt-手册)
4. [上线前模型体检（trident-probe-om）](#4-上线前模型体检trident-probe-om)
5. [服务部署指南（Docker & Kubernetes）](#5-服务部署指南docker--kubernetes)
6. [启动参数与环境变量速查](#6-启动参数与环境变量速查)
7. [客户端接入指南（gRPC / HTTP / SHM）](#7-客户端接入指南grpc--http--shm)
8. [日常运维操作（探针 / 热加载 / 监控 / 停机）](#8-日常运维操作探针--热加载--监控--停机)
9. [性能调优实战指南](#9-性能调优实战指南)
10. [常见故障排查（Troubleshooting）](#10-常见故障排查troubleshooting)

---

## 1. 环境要求与硬件约束

### 1.1 运行环境要求

| 项目 | 要求 / 说明 |
| --- | --- |
| **CPU 架构** | `linux/arm64`（鲲鹏等）或 `linux/amd64` |
| **NPU 硬件** | Ascend 310P3 / 310P（推荐整卡部署）；无卡环境仅可运行 `backend: "mock"` |
| **宿主机驱动** | 已安装匹配 CANN 9.0.0 的 Ascend Driver（`/usr/local/Ascend/driver`） |
| **容器 CANN 底座** | 默认内置华为官方 CANN `9.0.0-310p-openeuler24.03-py3.11`（亦兼容 CANN 8.x / NNRT / Ubuntu 22.04 / 麒麟 V10） |
| **POSIX SHM（可选）** | 如启用 System Shared Memory 零拷贝，客户端与 Trident 须同节点或同 Pod 共享 `/dev/shm` |

### 1.2 重要硬件约束：整卡 vs HAMi vNPU 切分卡

> **实测结论（Ascend 310P3 + HAMi）**：
> - 部分轻量 CNN 模型（如 `face_detect`、`black_template`）可在 HAMi 切分卡（如 `310Pvir02`）上运行；
> - **包含复杂控制流/同步算子的模型（如 MaxViT 系列）在 HAMi `310Pvir02` 切分模板下会加载失败**，报错：
>   `rtModelLoadComplete ErrCode=507009 [task type not support: NOTIFY_RECORD]`。
> - **生产推荐方案**：使用 Trident **单进程独占整张 310P3 卡**，在同一进程内托管多个业务服务的所有模型（同卡混部 + 共享权重），彻底规避切分卡算子限制并大幅节省显存。
> - 若确需在切分卡部署新模型，上线前**务必先用 `trident-probe-om` 实测通过**。

---

## 2. 多架构镜像构建与推送

`docker/Dockerfile` 采用 **零 QEMU 原生交叉编译**（`$BUILDPLATFORM` 原生编译 `amd64` 与 `arm64` 二进制，Runtime 阶段零 `RUN`），可在任意 x86_64 或 ARM64 开发机上直接产出双架构镜像。

### 2.1 构建并推送双架构生产镜像（默认 CANN 9.0.0）

先确认已登录目标镜像仓库：

```bash
docker login ghcr.io
```

构建并推送 `linux/amd64` + `linux/arm64` 多架构 Manifest：

```bash
IMAGE_REPO=ghcr.io/loucongv/trident \
TAG=0.1.0-cann9.0.0 \
PUSH=true \
./scripts/build-multiarch.sh
```

验证远程双架构 Manifest：

```bash
docker buildx imagetools inspect ghcr.io/loucongv/trident:0.1.0-cann9.0.0
```

### 2.2 常用构建变体

```bash
# 1. 构建精简版昇腾双架构生产镜像（多阶段裁剪官方 CANN 9.0.0，去除编译器/Python/仿真器/离线算子核，保留完整 .om 推理与 AICPU/Tiling 运行时）
TARGET=ascend-slim \
IMAGE_REPO=ghcr.io/loucongv/trident \
TAG=0.2.0-cann9.0.0-slim \
PUSH=true \
./scripts/build-multiarch.sh

# 2. 仅本地构建当前主机架构（自动 --load 到本地 Docker，适合快速测试）
./scripts/build-multiarch.sh

# 3. 构建极简无 CANN 镜像（~33 MB，用于 Mock 联调、CI 或挂载宿主机 CANN）
TARGET=slim \
IMAGE_REPO=ghcr.io/loucongv/trident \
TAG=0.1.0-slim \
PUSH=true \
./scripts/build-multiarch.sh

# 4. 切换为 Ubuntu 22.04 官方 CANN 9.0.0 底座
CANN_BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-310p-ubuntu22.04-py3.11 \
TAG=0.1.0-cann9.0.0-ubuntu22.04 \
PUSH=true \
./scripts/build-multiarch.sh

# 5. 内网环境指定国内 Cargo 镜像源
CARGO_MIRROR_URL=https://rsproxy.cn/index/ \
./scripts/build-multiarch.sh
```

> 宿主机存在 `http_proxy` / `https_proxy` 时，`scripts/build-multiarch.sh` 会自动透传代理参数（若指向 `127.0.0.1` 会自动追加 `--network=host`）。

---

## 3. 模型仓库规范与 `config.pbtxt` 手册

### 3.1 目录结构规范（与 Triton 完全一致）

```text
/models/                           # TRIDENT_MODEL_REPOSITORY 根目录
├── face_detect/                   # 模型目录名（必须与 config.pbtxt 中 name 一致）
│   ├── config.pbtxt               # 模型配置文件（必填）
│   └── 1/                         # 正整数版本号目录（支持多版本 1/、2/，默认路由最大版本）
│       └── model.om               # 权重文件名（由 default_model_filename 指定，默认 model.om）
├── aigc_maxvit/
│   ├── config.pbtxt
│   ├── 1/
│   │   └── model.om
│   └── 2/                         # 新版本上线，未指定 version 时自动路由至 "2"
│       └── model.om
└── ...
```

规则说明：
- 隐藏目录（以 `.` 开头，如 `.git`）会被自动忽略；
- 版本子目录必须为正整数（`>= 1`），按数值升序排序；
- `backend: "ascend"` 要求每个版本目录下存在对应权重文件；`backend: "mock"` 允许无权重文件。

### 3.2 `config.pbtxt` 字段与扩展参数说明

| 字段 / 参数 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `name` | 否 | 目录名 | 若填写则必须与模型目录名完全一致 |
| `backend` | 否 | `"ascend"` | 支持 `"ascend"`、`"tensorrt"`（兼容 `"trt"` / `platform: "tensorrt_plan"`）、`"onnxruntime"`（兼容 `"ort"` / `platform: "onnxruntime_onnx"`）、`"mock"` |
| `max_batch_size` | 否 | `0` | `0` 表示无 batch 维度模型（`dims` 写完整 shape）；`>= 1` 表示第 0 维为 batch（`dims` 不含 batch 维） |
| `default_model_filename` | 否 | `"model.om"` / `"model.plan"` / `"model.onnx"` | 按后端自动选择默认权重文件名（Ascend 默认 `model.om`，TensorRT 默认 `model.plan`，ONNX Runtime 默认 `model.onnx`） |
| `input` / `output` | Ascend 可选，Mock 必填 | — | 声明 `name`、`data_type`（`TYPE_FP32`/`TYPE_FP16`/`TYPE_UINT8`/`TYPE_INT8`/`TYPE_INT16`/`TYPE_INT32`/`TYPE_INT64`/`TYPE_FP64`/`TYPE_BOOL`）、`dims` |
| `dynamic_batching` | 否 | 关闭 | 仅 `max_batch_size >= 1` 时允许开启；包含 `preferred_batch_size` 与 `max_queue_delay_microseconds` |
| `instance_group` | 否 | `count=1, gpus=[0]` | `kind`（`KIND_GPU`/`KIND_CPU`/`KIND_AUTO`）、`count`（每卡实例数）、`gpus`（逻辑设备 ID 列表） |
| `model_warmup` | 否 | 关闭 | 兼容 Triton 标准 `model_warmup` 块（`name`/`batch_size`/`count`/`inputs`，支持 `zero_data`/`random_data`/`input_data_file`），在 `/v2/health/ready` 变绿前逐实例、逐双缓冲槽位执行预热 |
| `parameters["auto_warmup"]` | 否 | `"false"` | 可选快捷预热开关（默认关闭，与 Triton 一致）；显式设为 `"true"` 且未写 `model_warmup` 时，自动按精选档位（`{1} ∪ preferred_batch_size` 或昇腾动态档位）全零预热，遇 `-1` 动态维度自动安全跳过 |
| `parameters["warmup_batch_sizes"]` | 否 | — | 配合 `auto_warmup: "true"` 显式指定预热 batch 档位列表（如 `"1,2,4,8"`） |
| `parameters["max_queue_size"]` | 否 | `"64"` | 单模型有界排队队列容量，满队立刻返回 `RESOURCE_EXHAUSTED`（HTTP 429） |
| `parameters["default_timeout_ms"]` | 否 | `"30000"` | 客户端未传 `grpc-timeout` 时的默认超时（毫秒） |
| `parameters["share_weights"]` | 否 | `"true"` | 同卡多实例是否共享一份只读权重显存；极少数驱动/模型异常时可设为 `"false"` 回退独立显存 |
| `parameters["eager_dispatch_when_idle"]` | 否 | `"false"` | 设为 `"true"` 时，存在空闲 Worker 且队列为空则跳过 `max_queue_delay_microseconds` 立即发射，优化低并发首包延迟 |
| `parameters["enable_cuda_graph"]` | 否 | `"false"` | 仅 `tensorrt` 后端有效：设为 `"true"` 时按 `(slot, shape)` 自动捕获并回放 CUDA Graph，显著降低轻模型 CPU 发射开销 |
| `parameters["trt_profile_index"]` | 否 | `"0"` | 仅 `tensorrt` 后端有效：指定使用的 Optimization Profile 索引（默认 `0`） |
| `parameters["execution_provider"]` | 否 | 按 `instance_group.kind` 推导 | 仅 `onnxruntime` 后端有效：`cpu` / `cuda` / `tensorrt` / `rocm` / `migraphx` / `cann` / `openvino` / `custom:<ProviderName>`（`KIND_GPU` 默认 `cuda`，`KIND_CPU` 默认 `cpu`） |
| `parameters["ort_opt_level"]` | 否 | `"all"` | 仅 `onnxruntime` 后端有效：图优化等级 `disable` / `basic` / `extended` / `all` |
| `parameters["ort_intra_op_threads"]` / `ort_inter_op_threads` | 否 | `1` / `1` | 仅 `onnxruntime` 后端有效：Session 算子内/算子间线程数（GPU 场景默认 1，避免多实例抢核） |
| `parameters["ort_use_iobinding"]` | 否 | `"false"`（开 CUDA Graph 默认 `"true"`） | 仅 `onnxruntime` 后端有效：常规 CPU 指针输入默认走低开销 `OrtSession::Run()`；开启 `ort_enable_cuda_graph` 时自动启用 `OrtIoBinding` |
| `parameters["ort_enable_cuda_graph"]` | 否 | `"false"` | 仅 `onnxruntime` + `cuda` EP 有效：是否开启 ORT 内置 CUDA Graph（适合静态 shape 模型） |
| `parameters["ort_ep_option.<key>"]` | 否 | — | 仅 `onnxruntime` 后端有效：向任意 EP（如 `rocm` / `migraphx` / `cann` / `custom:<Name>`）透传底层字符串选项 |
| `parameters["mock_mode"]` | 否 | `"echo"` | 仅 `mock` 后端有效：`"echo"`（回显/确定性输出）或 `"batch_size_marker"`（输出实际执行 batch 大小） |
| `parameters["mock_delay_ms"]` | 否 | `"0"` | 仅 `mock` 后端有效：模拟推理耗时（毫秒） |

> **ATC 张量改名兼容机制**：昇腾 ATC 编译 `.om` 时常将输出名改写为 `PartitionedCall_...` 或 `/Concat:0:...`。在 `config.pbtxt` 中只需按顺序声明业务期望的稳定协议名（如 `"output"`），Trident 会先按名精确匹配，未命中时自动按索引位置绑定（要求多输入/多输出的声明顺序与 `.om` 编译顺序一致，且 dtype 一致）。

### 3.3 生产级配置模板

#### 模板 A：动态 Batch 重算力模型（如 MaxViT 384/512）

```protobuf
name: "aigc_maxvit"
backend: "ascend"
max_batch_size: 2
default_model_filename: "model.om"

input [
  { name: "input", data_type: TYPE_FP32, dims: [ 3, 512, 512 ] }
]
output [
  { name: "output", data_type: TYPE_FP32, dims: [ 2 ] }
]

dynamic_batching {
  preferred_batch_size: [ 1, 2 ]
  max_queue_delay_microseconds: 6000
}

# 重算力模型在 8 核 310P3 上建议 count=1，减少上下文切换与冷启动耗时
instance_group [
  { count: 1, kind: KIND_GPU, gpus: [ 0 ] }
]

parameters: { key: "max_queue_size", value: { string_value: "64" } }
parameters: { key: "default_timeout_ms", value: { string_value: "15000" } }
parameters: { key: "share_weights", value: { string_value: "true" } }
```

#### 模板 B：静态 Batch=1、多输出检测模型（如 RetinaFace / YOLO）

```protobuf
name: "face_detect"
backend: "ascend"
max_batch_size: 1
default_model_filename: "model.om"

input [
  { name: "input", data_type: TYPE_FP32, dims: [ 640, 640, 3 ] }
]
output [
  { name: "loc", data_type: TYPE_FP32, dims: [ 16800, 4 ] },
  { name: "conf", data_type: TYPE_FP32, dims: [ 16800, 2 ] },
  { name: "landms", data_type: TYPE_FP32, dims: [ 16800, 10 ] }
]

# 轻算子模型建议 count=2 配合双缓冲充分压榨吞吐
instance_group [
  { count: 2, kind: KIND_GPU, gpus: [ 0 ] }
]

parameters: { key: "max_queue_size", value: { string_value: "128" } }
parameters: { key: "default_timeout_ms", value: { string_value: "5000" } }
```

#### 模板 C：无卡开发 / CI 联调 Mock 模型

```protobuf
name: "demo_mock"
backend: "mock"
max_batch_size: 4

input [
  { name: "input", data_type: TYPE_FP32, dims: [ 3, 224, 224 ] }
]
output [
  { name: "output", data_type: TYPE_FP32, dims: [ 10 ] }
]

dynamic_batching {
  preferred_batch_size: [ 1, 2, 4 ]
  max_queue_delay_microseconds: 5000
}

instance_group [
  { count: 2, kind: KIND_CPU }
]

parameters: { key: "mock_mode", value: { string_value: "echo" } }
parameters: { key: "mock_delay_ms", value: { string_value: "5" } }
```

#### 模板 D：NVIDIA TensorRT 模型（兼容现有 Triton `platform: "tensorrt_plan"`）

```protobuf
name: "resnet50_trt"
platform: "tensorrt_plan"
max_batch_size: 8
default_model_filename: "model.plan"

input [
  { name: "input", data_type: TYPE_FP16, dims: [ 3, 224, 224 ] }
]
output [
  { name: "output", data_type: TYPE_FP16, dims: [ 1000 ] }
]

dynamic_batching {
  preferred_batch_size: [ 1, 4, 8 ]
  max_queue_delay_microseconds: 2000
}

instance_group [
  { count: 1, kind: KIND_GPU, gpus: [ 0 ] }
]

# 轻/中模型推荐开启 CUDA Graph 消除 kernel launch CPU 开销
parameters: { key: "enable_cuda_graph", value: { string_value: "true" } }
parameters: { key: "trt_profile_index", value: { string_value: "0" } }
```

> TensorRT 镜像内置 `trident-probe-trt`，可用 `trident-probe-trt /models/resnet50_trt/1/model.plan 0 1` 在上线前验证 Engine 元信息、双实例共享权重并发一致性与 CUDA Graph 捕获。

#### 模板 E：通用 ONNX Runtime 模型（覆盖 NVIDIA CUDA / 海光 DCU ROCm & MIGraphX / 昇腾 CANN / CPU）

```protobuf
name: "feature_extract_onnx"
platform: "onnxruntime_onnx"
max_batch_size: 8
default_model_filename: "model.onnx"

input [
  { name: "input", data_type: TYPE_FP32, dims: [ 3, 224, 224 ] }
]
output [
  { name: "output", data_type: TYPE_FP32, dims: [ 2048 ] }
]

dynamic_batching {
  preferred_batch_size: [ 2, 4, 8 ]
  max_queue_delay_microseconds: 2000
}

instance_group [
  { count: 1, kind: KIND_GPU, gpus: [ 0 ] }
]

# 切换国产卡仅需改 execution_provider（如 "rocm" / "migraphx" / "cann" / "custom:MACAExecutionProvider"）
parameters: { key: "execution_provider", value: { string_value: "cuda" } }
parameters: { key: "ort_opt_level", value: { string_value: "all" } }

# 可选：兼容 Triton 标准 model_warmup（在 /v2/health/ready 变绿前消除首包 cuDNN 搜索与 CUDA Graph 捕获抖动）
model_warmup [
  {
    name: "warmup_bs1"
    batch_size: 1
    inputs {
      key: "input"
      value: { data_type: TYPE_FP32 dims: [ 3, 224, 224 ] zero_data: true }
    }
  },
  {
    name: "warmup_bs8"
    batch_size: 8
    inputs {
      key: "input"
      value: { data_type: TYPE_FP32 dims: [ 3, 224, 224 ] zero_data: true }
    }
  }
]
```

> 可通过环境变量 `TRIDENT_ORT_LIB_PATH` 指定 `libonnxruntime.so` 路径（未设置时默认按 `LD_LIBRARY_PATH` 加载 `libonnxruntime.so`），并使用 `trident-probe-ort /models/feature_extract_onnx/1/model.onnx cuda 0` 上线前体检。

---

## 4. 上线前模型体检（`trident-probe-om`）

容器镜像已内置 `trident-probe-om` 工具。**任何新编译的 `.om` 上线前，建议先运行一次体检**，一次验证：
1. `.om` 文件体积、冷加载耗时（`preload_ms`）；
2. 真实输入/输出张量数量、顺序、dtype、dims 及是否含隐藏动态 batch 张量；
3. 同卡 2 实例共享只读权重并发执行 10 轮，输出比特级一致且卸载无泄漏。

### 执行命令（Docker 方式）

```bash
docker run --rm \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /data/models:/models:ro \
  --entrypoint /bin/sh \
  ghcr.io/loucongv/trident:0.1.0-cann9.0.0 \
  -c 'source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann-9.0.0/set_env.sh; \
      export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:${LD_LIBRARY_PATH:-}"; \
      trident-probe-om /models/aigc_maxvit/1/model.om 0'
```

### 正常输出示例

```text
=== OM Probe Summary ===
path            : /models/aigc_maxvit/1/model.om
file_size_mb    : 229.40
preload_ms      : 6842.15
device_id       : 0
dynamic_batches : [1, 2]
inputs          : [TensorDesc { name: "input", dtype: Fp32, dims: [3, 512, 512] }]
outputs         : [TensorDesc { name: "PartitionedCall_/head/fc/Gemm_add_...", dtype: Fp32, dims: [2] }]
[PASS] 2 shared-weight instances executed 10x concurrently with bit-exact outputs and clean unload.
```

---

## 5. 服务部署指南（Docker & Kubernetes）

### 5.1 Docker 单机部署

```bash
docker run -d --name trident \
  --restart unless-stopped \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  --shm-size 2g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /data/model_repository:/models:ro \
  -e TRIDENT_RELOAD_STRATEGY=drain-then-load \
  -e RUST_LOG=info \
  -p 8000:8000 \
  -p 8001:8001 \
  ghcr.io/loucongv/trident:0.1.0-cann9.0.0
```

查看启动日志，确认所有模型与实例完成初始化：

```bash
docker logs -f trident
```

关键健康日志：
- `loaded AscendCL dynamic library`：成功 `dlopen("libascendcl.so")`；
- `ascend instance initialized ... reused_preload=true double_buffered=2`：Instance 0 成功复用探测句柄并启用双缓冲；
- `Trident v2 gRPC + HTTP/Metrics servers listening`：双协议服务就绪。

### 5.2 Kubernetes 共享推理池部署

生产清单模板见 [deploy/k8s/deployment.yaml](../deploy/k8s/deployment.yaml)，关键生产配置项：

1. **资源声明**：推荐整卡申请 `huawei.com/Ascend310P: "1"`（同卡承载多业务模型）。
2. **启动探针（`startupProbe`）**：大型 `.om` 仓库冷启动约 20~40 秒，配置 `startupProbe`（`GET /v2/health/ready`，`periodSeconds: 5`，`failureThreshold: 24`，最大宽限 120s）防止 `livenessProbe` 误杀重启。
3. **优雅停机**：`terminationGracePeriodSeconds: 45` 必须大于 `TRIDENT_GRACEFUL_TIMEOUT_SECS`（默认 `30`），确保在途推理全部完成后再释放 NPU 资源。
4. **共享内存卷**：挂载 `emptyDir`（`medium: Memory`，`sizeLimit: 2Gi`）到 `/dev/shm`。

部署命令：

```bash
kubectl apply -f deploy/k8s/deployment.yaml
kubectl rollout status deploy/trident-infer-server
```

### 5.3 同 Pod / 同节点 SHM 零拷贝部署

若希望业务侧获得最低延迟（如 4.7 MB 输入耗时从 ~9.4ms 降至 ~4.6ms）：
- **K8s 场景**：将业务容器与 Trident 容器放在同一 Pod（Sidecar 模式）并挂载同一个 `/dev/shm` `emptyDir(Memory)` 卷；或在 DaemonSet 模式下挂载同一宿主机 `/dev/shm`（需注意隔离 shm key 命名空间）。
- **Docker 场景**：业务容器启动时指定 `--ipc=container:trident`。

---

## 6. 启动参数与环境变量速查

所有参数均支持 CLI 选项与 `TRIDENT_*` 环境变量（CLI 优先于环境变量）：

| CLI 参数 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--model-repository` | `TRIDENT_MODEL_REPOSITORY` | 必填（容器默认 `/models`） | 模型仓库根目录 |
| `--grpc-addr` | `TRIDENT_GRPC_ADDR` | `0.0.0.0:8001` | gRPC 监听地址 |
| `--http-addr` | `TRIDENT_HTTP_ADDR` | `0.0.0.0:8000` | HTTP/REST v2 与 `/metrics` 监听地址 |
| `--max-grpc-message-bytes` | `TRIDENT_MAX_GRPC_MESSAGE_BYTES` | `67108864`（64 MiB） | gRPC 与 HTTP 单消息体上限 |
| `--reload-strategy` | `TRIDENT_RELOAD_STRATEGY` | `drain-then-load` | 热加载策略：`drain-then-load` 或 `swap` |
| `--graceful-timeout-secs` | `TRIDENT_GRACEFUL_TIMEOUT_SECS` | `30` | `SIGTERM` 优雅停机最大排空等待（秒） |
| `--strict-config` | `TRIDENT_STRICT_CONFIG` | `false` | 严格模式：遇到未支持 `config.pbtxt` 字段拒绝启动 |
| — | `TRIDENT_ASCEND_LIB_PATH` | 自动发现 | 可选，强制指定 `libascendcl.so` 绝对路径 |
| — | `RUST_LOG` | `info` | 日志级别（如 `info`、`debug`、`infer_backend_ascend=debug`） |

---

## 7. 客户端接入指南（gRPC / HTTP / SHM）

### 7.1 官方 `tritonclient[grpc]` 接入

已有业务若使用 `tritonclient[grpc]`，仅需将服务地址指向 `<trident-host>:8001` 即可零代码切换。

使用仓库内置脚本快速回归验证：

```bash
python3 tests/scripts/verify_tritonclient.py \
  --url 127.0.0.1:8001 \
  --model aigc_maxvit \
  --shape 1,3,512,512 \
  --concurrency 4
```

Python 最小接入代码：

```python
import numpy as np
import tritonclient.grpc as grpcclient

client = grpcclient.InferenceServerClient(url="trident-infer-server:8001")

arr = np.zeros((1, 3, 512, 512), dtype=np.float32)
inp = grpcclient.InferInput("input", arr.shape, "FP32")
inp.set_data_from_numpy(arr)
out = grpcclient.InferRequestedOutput("output")

# 建议始终传递 client_timeout（秒），Trident 会前置丢弃排队过期请求
resp = client.infer(model_name="aigc_maxvit", inputs=[inp], outputs=[out], client_timeout=5.0)
result = resp.as_numpy("output")
```

### 7.2 POSIX System Shared Memory 零拷贝接入（同节点 / 同 Pod）

```python
import numpy as np
import tritonclient.grpc as grpcclient
import tritonclient.utils.shared_memory as shm

client = grpcclient.InferenceServerClient(url="127.0.0.1:8001")

arr = np.ones((1, 640, 640, 3), dtype=np.float32)
byte_size = arr.nbytes

# 1. 创建并注册共享内存区域（建议按 worker 复用，避免每请求重复 register/unregister）
shm_handle = shm.create_shared_memory_region("in_region_0", "/trident_in_0", byte_size)
client.register_system_shared_memory("in_region_0", "/trident_in_0", byte_size)

try:
    # 2. 写入输入数据并绑定到 InferInput
    shm.set_shared_memory_region(shm_handle, [arr])
    inp = grpcclient.InferInput("input", arr.shape, "FP32")
    inp.set_shared_memory("in_region_0", byte_size)

    # 3. 发起推理（gRPC 仅传极小元数据，Trident 直接零拷贝读取 /dev/shm 映射区）
    resp = client.infer(model_name="face_detect", inputs=[inp])
    loc = resp.as_numpy("loc")
finally:
    client.unregister_system_shared_memory("in_region_0")
    shm.destroy_shared_memory_region(shm_handle)
```

> **并发安全提示**：多线程复用 SHM 时，每个工作线程应使用独立区域名（或互斥偏移槽位），不要在推理返回前覆写同一块 SHM 区域。

### 7.3 HTTP / REST v2 接入（curl 示例）

```bash
# 查询服务元数据
curl -s http://127.0.0.1:8000/v2 | jq .

# 查询模型元数据与配置
curl -s http://127.0.0.1:8000/v2/models/aigc_maxvit | jq .
curl -s http://127.0.0.1:8000/v2/models/aigc_maxvit/config | jq .

# JSON 推理（小张量或联调适用；大图生产场景请使用 gRPC 或 HTTP Binary Extension）
curl -s -X POST http://127.0.0.1:8000/v2/models/demo_mock/infer \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "req-001",
    "inputs": [
      {"name": "input", "shape": [1, 2], "datatype": "FP32", "data": [1.0, 2.0]}
    ]
  }' | jq .
```

> HTTP Binary Tensor Data Extension（`Inference-Header-Content-Length` 请求头）同样完整支持，可直接配合 `tritonclient[http]`（默认 `binary_data=True`）零额外开销使用。

---

## 8. 日常运维操作（探针 / 热加载 / 监控 / 停机）

### 8.1 健康探针与仓库状态

```bash
# 服务存活（200 OK）
curl -i http://127.0.0.1:8000/v2/health/live

# 服务就绪（全部已加载模型 Ready 且未进入停机摘流时返回 200；否则 503）
curl -i http://127.0.0.1:8000/v2/health/ready

# 单模型就绪（200 Ready / 400 Not Ready）
curl -i http://127.0.0.1:8000/v2/models/aigc_maxvit/ready

# 查看仓库内所有模型与版本状态
curl -s -X POST http://127.0.0.1:8000/v2/repository/index -d '{"ready": false}' | jq .
```

### 8.2 模型热加载、版本更新与热卸载

热加载操作由 `control_lock` 串行保护，并在卸载旧模型前先校验磁盘 `config.pbtxt` 与权重文件合法性，防止误配导致线上模型丢失。

**热更新模型版本标准流程**：
1. 将新版本权重（如 `2/model.om`）及更新后的 `config.pbtxt` 完整写入模型目录（建议先写临时文件再原子 `mv`）；
2. 触发热重载：
   ```bash
   curl -i -X POST http://127.0.0.1:8000/v2/repository/models/aigc_maxvit/load
   ```
3. 核对新版本就绪：
   ```bash
   curl -s -X POST http://127.0.0.1:8000/v2/repository/index | jq .
   ```

**热卸载模型**：

```bash
curl -i -X POST http://127.0.0.1:8000/v2/repository/models/aigc_maxvit/unload
```

**两种显存策略对比**（通过 `TRIDENT_RELOAD_STRATEGY` 配置）：

| 策略 | 行为 | 显存峰值 | 适用场景 |
| --- | --- | --- | --- |
| `drain-then-load`（默认） | 先摘流排空并卸载旧版本释放显存，再加载新版本 | 1x 权重显存 | 310P3 显存较紧张或大型模型原地更新（短暂不可用几秒） |
| `swap` | 先把新版本加载至就绪，再原子切换路由并排空旧版本 | 2x 权重显存 | 显存余量充足、要求零中断平滑切换的场景 |

### 8.3 优雅停机

发送 `SIGTERM`（或 `Ctrl-C`）后，Trident 自动执行：
1. 立即置位 `shutting_down`，`/v2/health/ready` 与 `ServerReady` 返回未就绪，触发 K8s Service 摘流；
2. 拒绝新推理请求，等待队列与在途批次在 `TRIDENT_GRACEFUL_TIMEOUT_SECS` 内执行完毕；
3. 按线程亲和逆序执行 `aclrtSynchronizeStream` → `aclmdlUnload` → 释放 Buffer/Workspace/共享权重 → `aclrtDestroyContext` → `aclrtResetDevice` → `aclFinalize`；
4. 清理全部 SHM 映射并退出，确保 `npu-smi info` 无残留进程与显存泄漏。

### 8.4 Prometheus 监控指标与告警建议

抓取地址：`GET http://<trident-host>:8000/metrics`（`deploy/k8s/deployment.yaml` 已预置 `prometheus.io/scrape: "true"` 注解）。

核心指标清单：

| 指标名 | 类型 | 关键标签 | 说明 |
| --- | --- | --- | --- |
| `trident_model_ready` | Gauge | `model`, `version` | 模型就绪状态（`1` 就绪 / `0` 不可用） |
| `trident_model_active_workers` | Gauge | `model`, `version` | 活跃推理 OS Worker 线程数 |
| `trident_infer_requests_total` | Counter | `model`, `version`, `protocol`, `status` | 推理请求总数（`grpc`/`http`，`ok`/`error`） |
| `trident_infer_rejected_total` | Counter | `model`, `version`, `reason` | 拒绝请求数（`queue_full` / `invalid_input`） |
| `trident_infer_dropped_expired_total` | Counter | `model`, `version` | 执行前因超时丢弃的请求数 |
| `trident_infer_dropped_cancelled_total` | Counter | `model`, `version` | 客户端断连后被提前拦截丢弃的请求数 |
| `trident_infer_backend_errors_total` | Counter | `model`, `version` | 后端执行错误次数（上升时关注实例重置日志） |
| `trident_infer_request_duration_seconds` | Histogram | `model`, `version` | 端到端请求延迟 |
| `trident_infer_queue_duration_seconds` | Histogram | `model`, `version` | 队列等待延迟（用于判断是否过载） |
| `trident_infer_exec_duration_seconds` | Histogram | `model`, `version` | 纯 NPU 批次执行耗时 |
| `trident_infer_batch_size` | Histogram | `model`, `version` | 实际执行批次大小分布（评估攒批命中率） |
| `trident_shm_regions_active` / `trident_shm_bytes_mapped` | Gauge | — | 当前已注册 SHM 区域数量与总字节数 |

常用 PromQL 与告警阈值参考：

```promql
# 各模型 QPS
sum by (model) (rate(trident_infer_requests_total{status="ok"}[1m]))

# 各模型 P99 端到端延迟
histogram_quantile(0.99, sum by (model, le) (rate(trident_infer_request_duration_seconds_bucket[1m])))

# 满队快失败告警（> 0 持续 1m 说明队列或算力已打满）
increase(trident_infer_rejected_total{reason="queue_full"}[1m]) > 0

# 模型 Worker 异常退出告警
trident_model_ready == 0 or trident_model_active_workers == 0
```

---

## 9. 性能调优实战指南

### 9.1 按模型计算特征选择实例数（`instance_group.count`）

在 8 AI Core 的 Ascend 310P3 上：
- **重算力饱和型模型**（如 MaxViT-384 / 512，单次推理 > 20ms 且吃满 AI Core）：
  - 推荐 **`count: 1`**（配合内建双缓冲流水线）。实测表明 `count=2` 会引入 AI Core 争抢、显存翻倍且冷启动更慢；`count=1` 反而将 5 模型流水线 QPS 从 `6.82` 提升至 `7.32 img/s`（99.5% 硬件极限），冷启动从 `34.4s` 降至 `20.4s`，显存从 `1780 MB` 降至 `1401 MB`。
- **轻算子 / 短延迟模型**（如 `face_detect`、`black_template`，单次推理 < 5ms）：
  - 推荐 **`count: 2`**，充分覆盖 NPU 算子空隙并压榨多并发吞吐。

### 9.2 动态组批参数调优

- **`preferred_batch_size`**：必须与 `.om` 编译时的 `--dynamic_batch_size` 档位一致（例如 `[1, 2]` 或 `[1, 2, 4]`）；增大 batch 需同步重新用 ATC 编译对应档位的 `.om`，并评估尾延迟是否仍在业务 SLA（如 500ms）内。
- **`max_queue_delay_microseconds`**：
  - 业务并发平稳且偏重吞吐：设为 `4000 ~ 8000`（4~8ms），显著提高 batch=2 命中率；
  - 业务低并发且对首包延迟敏感：设为 `1000 ~ 3000` 并开启 `eager_dispatch_when_idle: "true"`。

### 9.3 传输层优化

- 同节点/同 Pod 且输入张量较大（> 1 MB）：优先启用 **POSIX SHM 零拷贝**，可节省 2~5ms/次的序列化与拷贝开销；
- 跨 Pod / 跨机调用：优先在 ATC 阶段将模型输入改为 **UINT8 + AIPP**（或 FP16），可将 4.69 MB FP32 图像输入压缩至 1.17 MB（缩小 4 倍），显著降低网络带宽瓶颈。

### 9.4 显存预算估算（Ascend 310P3，21.5 GB 可用）

单模型进程 NPU 显存估算公式：
`总显存 ≈ Weight_Size（同卡共享仅 1 份） + count × (Work_Size + 2 × IO_Device_Buffers)`

> 实际案例：5 个视觉模型（含 3 个大型 MaxViT + 2 个检测/特征模型）在 `MaxViT count=1, 小模型 count=2` 下，总进程显存仅 **1.40 GB**，单张 310P3 可轻松同卡混部 4~6 套业务服务。

---

## 10. 常见故障排查（Troubleshooting）

| 现象 / 报错信息 | 常见原因 | 排查与解决方法 |
| --- | --- | --- |
| `unable to dlopen libascendcl.so` | 容器未正确加载 CANN `set_env.sh` 或宿主机未挂载 `/usr/local/Ascend/driver` | 检查容器内 `ldd /usr/local/Ascend/cann/lib64/libascendcl.so`；确认挂载了 `/usr/local/Ascend/driver` 与 `/dev/davinci*`；必要时显式设置 `TRIDENT_ASCEND_LIB_PATH` |
| `rtModelLoadComplete ErrCode=507009 [task type not support: NOTIFY_RECORD]` | 在 HAMi 切分卡（如 `310Pvir02`）加载了 MaxViT 等不支持切分模板的 `.om` | 改用整卡调度（`huawei.com/Ascend310P: "1"`），在单 Trident 进程内混部多个模型 |
| `model '...' config declares N output tensors, but .om has M` | `config.pbtxt` 声明的输入/输出数量与 `.om` 实际不一致（或漏掉了隐藏张量） | 运行 `trident-probe-om <model.om> 0` 查看真实过滤后的输入/输出列表并对齐 `config.pbtxt` |
| `input '...' byte length mismatch` / `shape mismatch` | 客户端发送张量布局（NCHW vs NHWC）、dtype 或 `max_batch_size` 与配置不符 | 检查 `GET /v2/models/<name>` 返回的 `shape`/`datatype`（例如部分检测模型是 NHWC `[1,640,640,3]`） |
| 推理返回 `RESOURCE_EXHAUSTED`（HTTP 429） | 瞬时并发超过队列上限（`max_queue_size`），触发保护性快失败 | 查看 `trident_infer_queue_duration_seconds` 与 `trident_infer_rejected_total{reason="queue_full"}`；按业务 SLA 适当调大 `max_queue_size` 或在客户端做限流/扩容 |
| 推理返回 `DEADLINE_EXCEEDED`（HTTP 504） | 请求在排队阶段已超过 `grpc-timeout` 或 `default_timeout_ms` 被前置丢弃 | 属于过载保护机制（避免无效计算拖垮 NPU）；检查上游超时设置是否合理，并观察 `trident_infer_dropped_expired_total` |
| Pod 在冷启动期间被 K8s 反复重启 | 多模型加载耗时（20~40s）超过 `livenessProbe` 初始宽限 | 在 Deployment 中配置 `startupProbe`（参见 [deploy/k8s/deployment.yaml](../deploy/k8s/deployment.yaml)） |
| SHM 报错 `shared memory region '...' is not registered` 或 `shm_open failed` | 客户端与服务端未共享 `/dev/shm`，或 SHM key 含非法路径字符 | 确认双方共享同一 `/dev/shm`（同 Pod 挂载同一 `emptyDir` 或 Docker `--ipc=container:`），且 key 仅含单层文件名（如 `/trident_in_0`） |
| 热加载失败并提示显存不足（OOM） | `TRIDENT_RELOAD_STRATEGY=swap` 时双份权重超过剩余显存 | 将 `TRIDENT_RELOAD_STRATEGY` 切换为默认的 `drain-then-load` |
