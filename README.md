# Trident

轻量、通用、硬件可插拔的 Rust 推理服务，协议兼容 **Triton / KServe v2（gRPC + HTTP + POSIX System Shared Memory）**，面向昇腾 NPU（CANN 9.0.0 / Ascend 310P3，原生支持 **ARM64 鲲鹏** 与 **x86_64**）及后续多国产算力扩展。

> - **快速运维与生产部署**：请直接阅读 [生产操作与运维手册（docs/operations-manual.md）](docs/operations-manual.md)
> - **详细架构与契约设计**：参见 [架构设计文档（docs/ascend-rust-triton-server-design.md）](docs/ascend-rust-triton-server-design.md)

---

## 为什么选择 Trident

在国产昇腾 310P3 等 NPU 生产环境中，传统 PyACL / C++ 单模型服务常面临多进程权重重复占用显存、缺乏跨请求动态组批、业务与硬件强耦合、无法平替 Triton 客户端生态等问题。Trident 通过纯 Rust 单二进制架构解决这些痛点：

- **零业务代码改造平替 Triton**：线格式兼容官方 `tritonclient[grpc]` / `tritonclient[http]`（覆盖全部 13 个核心 RPC、HTTP JSON、Binary Tensor Data Extension 及 POSIX System Shared Memory 零拷贝）。
- **极致性能与低显存占用**：同卡多实例共享只读权重、单次读盘内存加载 + Probe 句柄复用、双缓冲异步流水线（Event 重叠 CPU/NPU）与 SHM 零拷贝视图。
- **单二进制多架构交付**：`infer-backend-ascend`（`dlopen("libascendcl.so")`）、`infer-backend-trt`（`dlopen("libtrident_trt_shim.so")`）与 `infer-backend-ort`（纯 C `dlopen("libonnxruntime.so")`）均采用运行期懒加载，编译期零 CANN / CUDA / TensorRT / ORT 依赖；同一套二进制可在无卡机器跑 `mock`、在昇腾跑 `ascend`、在 NVIDIA GPU 跑 `tensorrt`、在 NVIDIA / 海光 DCU（ROCm/MIGraphX）/ 昇腾 CANN / OpenVINO / 厂商定制 EP 跑 `onnxruntime`。
- **硬件可插拔**：协议层、动态组批调度层与硬件后端通过 `ExecutionBackend` / `LoadedModel` / `ModelInstance` Trait 彻底解耦，后续接入寒武纪、海光、沐曦、TensorRT 仅需新增后端 crate。
- **生产级运维闭环**：模型热加载/热卸载（`drain-then-load` / `swap` 显存策略）、K8s `startup/live/ready` 探针、Prometheus `/metrics`、双协议 `SIGTERM` 优雅停机。

---

## 昇腾 310P3 真机实测表现

在真实 **鲲鹏 ARM64 + Ascend 310P3（整卡 8 AI Core / 21.5 GB）+ CANN 9.0.0** 环境下，搭载 5 个真实生产视觉模型（`face_detect`、`black_template`、`liveness_maxvit`、`aigc_maxvit`、`deepfake_maxvit`）实测结果：

| 指标 | 优化前 / 旧 PyACL 基线 | Trident 实测结果 | 提升 |
| --- | --- | --- | --- |
| 5 模型全链路吞吐（整卡硬件极限 7.36 img/s） | 旧 PyACL 2-worker：`4.00 img/s` | **`7.32 img/s`**（P50 561ms，达到硬件极限 **99.5%**） | **+83%** |
| 轻算子单模型峰值 QPS（`face_detect`） | 双缓冲前：`298.94 QPS` | **`412.09 QPS`** | **+37.9%** |
| 5 模型冷启动总耗时 | 优化前：`56.0 s` | **`20.4 s`**（MaxViT `count=1`） / `34.4 s`（`count=2`） | **-63.5%** |
| 同节点 POSIX SHM 真零拷贝（`face_detect` 4.69 MB 输入） | gRPC TCP：`9.43 ms` | **`4.60 ms`** | **-51%** |
| 进程 NPU 显存占用（5 模型同卡混部） | 旧 PyACL 2-worker：`2642 MB` | **`1401 MB`**（整卡剩余 **18.4 GB** 可继续混部） | **-47%** |

---

## 架构概览

```mermaid
flowchart LR
    Client["tritonclient (gRPC / HTTP / SHM)"]
    subgraph Trident["Trident 单进程推理服务"]
        Proto["infer-protocol<br/>gRPC :8001 | HTTP & /metrics :8000 | POSIX SHM"]
        Reg["infer-registry<br/>版本路由 | 同卡权重去重 | 热加载控制面"]
        Sched["infer-scheduler<br/>有界队列 | Dynamic Batching | 双缓冲 Worker 线程池"]
        Backend["ExecutionBackend Trait<br/>infer-backend-ascend (dlopen ACL) | infer-backend-mock"]
    end
    NPU["Ascend 310P3 NPU<br/>共享只读权重 + 双缓冲 Event 异步流水"]

    Client --> Proto --> Reg --> Sched --> Backend --> NPU
```

---

## 5 分钟快速上手

### 1. 本地编译与全量测试（无需昇腾硬件或 CANN）

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p infer-server
```

验证编译产物无 `libascendcl.so` 静态/动态链接依赖：

```bash
ldd target/release/trident
```

### 2. 构建并推送双架构生产镜像（ARM64 + x86_64，官方 CANN 9.0.0）

```bash
# 构建并推送精简版昇腾双架构生产镜像（多阶段裁剪官方 CANN 9.0.0 底座，推荐生产使用）
TARGET=ascend-slim \
IMAGE_REPO=ghcr.io/loucongv/trident \
TAG=0.2.0-cann9.0.0-slim \
PUSH=true \
./scripts/build-multiarch.sh

# 构建并推送全量官方 CANN 9.0.0 双架构镜像（保留 Python/ATC/Profiler 等完整工具链）
IMAGE_REPO=ghcr.io/loucongv/trident \
TAG=0.1.0-cann9.0.0 \
PUSH=true \
./scripts/build-multiarch.sh

# 仅本地构建当前主机架构镜像
./scripts/build-multiarch.sh

# 构建极简无 CANN 镜像（~33MB，用于 Mock 开发联调与 CI）
TARGET=slim IMAGE_REPO=ghcr.io/loucongv/trident TAG=0.1.0-slim PUSH=true \
./scripts/build-multiarch.sh

# 构建 NVIDIA TensorRT 生产镜像（双 Stream + 双缓冲 + 可选 CUDA Graph）
TARGET=trt IMAGE_REPO=ghcr.io/loucongv/trident TAG=0.1.0-trt24.05 \
./scripts/build-multiarch.sh
```

### 3. 昇腾 310P3 单机启动

```bash
docker run -d --name trident \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  --shm-size 2g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /data/model_repository:/models:ro \
  -p 8000:8000 \
  -p 8001:8001 \
  ghcr.io/loucongv/trident:0.1.0-cann9.0.0
```

健康检查与客户端连通性验证：

```bash
curl -i http://127.0.0.1:8000/v2/health/ready
python3 tests/scripts/verify_tritonclient.py --url 127.0.0.1:8001 --model aigc_maxvit --shape 1,3,512,512
```

### 4. Kubernetes 部署

按需修改 [deploy/k8s/deployment.yaml](deploy/k8s/deployment.yaml) 中的镜像标签、资源名与模型存储卷后执行：

```bash
kubectl apply -f deploy/k8s/deployment.yaml
```

---

## 仓库目录结构

```text
.
├── Cargo.toml                         # Rust Workspace 根配置
├── proto/grpc_service.proto           # Triton v2 gRPC 协议定义（13 个 RPC）
├── crates/
│   ├── infer-core/                    # 核心类型（DataType/TensorData/Metrics/Backend Trait）
│   ├── infer-config/                  # config.pbtxt 解析器与模型仓库扫描校验
│   ├── infer-scheduler/               # 有界队列、Dynamic Batching、双缓冲 OS Worker 线程池
│   ├── infer-registry/                # 版本路由、同卡权重共享、热加载/卸载控制面
│   ├── infer-protocol/                # gRPC + HTTP/REST v2 + POSIX System SHM 零拷贝
│   ├── infer-backend-ascend/          # 昇腾 ACL 后端（dlopen 懒加载、共享权重、双缓冲、probe_om）
│   ├── infer-backend-trt/             # NVIDIA TensorRT 后端（dlopen C-ABI shim、双 Stream、CUDA Graph、probe_trt）
│   ├── infer-backend-ort/             # 通用 ONNX Runtime 后端（纯 C dlopen、IOBinding、覆盖 CUDA/TRT/ROCm/MIGraphX/CANN/CPU/Custom EP）
│   ├── infer-backend-mock/            # 无硬件 Mock 后端（单测、压测、CI 联调）
│   └── infer-server/                  # 统一二进制入口 `trident` 与端到端集成测试
├── docker/
│   ├── Dockerfile                     # 零 QEMU 原生交叉编译多架构 Dockerfile（ascend / slim）
│   └── entrypoint.sh                  # 自动加载 CANN set_env.sh 与驱动库路径
├── scripts/build-multiarch.sh         # 双架构镜像构建与推送脚本
├── deploy/k8s/deployment.yaml         # K8s 生产部署清单（含 startup/live/ready 探针）
├── tests/scripts/verify_tritonclient.py # 官方 tritonclient[grpc] 协议兼容性校验脚本
└── docs/
    ├── operations-manual.md           # 生产操作与运维手册
    └── ascend-rust-triton-server-design.md # 架构与契约设计文档
```

---

## 核心特性与当前边界

| 能力维度 | 当前支持情况 |
| --- | --- |
| **协议** | Triton v2 gRPC（13 RPC）、HTTP/REST v2（JSON + Binary Extension）、POSIX `/dev/shm` 零拷贝、Prometheus `/metrics` |
| **形状支持** | 静态 Shape、动态 Batch（ATC `--dynamic_batch_size`）；**暂不支持**动态分辨率（`--dynamic_image_size`）与任意动态维度（`--dynamic_dims`） |
| **适用模型** | 通用 CV（分类/检测/分割/特征/风控）、固定长度编码器类模型；**不适用**自回归 LLM（无 KV-Cache / Continuous Batching） |
| **硬件与架构** | 昇腾 310P（CANN 8.x / 9.0.0）、NVIDIA GPU（TensorRT 8.5+ / 10.x，兼容 `platform: "tensorrt_plan"`）、通用 ONNX Runtime（兼容 `platform: "onnxruntime_onnx"`，通过 `execution_provider` 覆盖 CUDA / TensorRT / 海光 ROCm & MIGraphX / CANN / OpenVINO / CPU / `custom:<EP>`）、无卡 Mock；原生支持 `linux/arm64` 与 `linux/amd64` |
| **部署模式** | 单机 Docker、K8s 共享推理池（整卡多模型混部）、同 Pod / 同节点 SHM 零拷贝 |

更多配置模板、调优参数、运维 SOP 与排障指南，请查阅 [docs/operations-manual.md](docs/operations-manual.md)。
