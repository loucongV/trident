# 鲲鹏 / 昇腾通用 Rust 推理服务架构与 Phase 1 详细设计（Triton v2 协议兼容）

## 1. 目标与约束

### 1.1 背景与问题
当前在 NVIDIA 生态中，各算法服务统一通过 `tritonclient` 调用 Triton Inference Server；迁移到鲲鹏 ARM64 + 昇腾 310P3 时，出现了两类高成本问题：
1. **业务仓强耦合硬件**：多个算法服务各自嵌入 PyACL / C++ 封装与 CANN Toolkit（单镜像 13~15 GB），无法共享显存与攒批，且每换一种国产芯片都要改业务代码。
2. **在鲲鹏 ARM64 维护无 CUDA 版 NVIDIA Triton 成本高**：脱离 CUDA 编译和维护 Triton 整套 C++ 依赖链（CMake/gRPC/Protobuf/Boost）重、镜像仍偏大（1.5~3 GB）。

### 1.2 核心目标
构建一个**轻量、通用、硬件可插拔的 Rust 推理服务（`trident`）**：
- **协议兼容 Triton / KServe v2（gRPC + HTTP）**：业务侧继续沿用现有 `tritonclient[grpc]`，NVIDIA 连官方 Triton、昇腾/国产芯片连本服务，**业务代码零分支**。
- **多模型 + 多实例 + 多卡**：配置驱动（兼容 Triton `model_repository` + `config.pbtxt`），同卡多实例共享权重不翻倍占显存，单进程可管多卡自动负载均衡。
- **单卡吞吐逼近硬件物理上限**：支持 Dynamic Batching、独立 Stream 异步执行与 Pinned Host Buffer 零拷贝。
- **极简私有化交付**：单精简二进制（15~30 MB），运行镜像仅依赖 CANN NNRT（总解压体积 < 850 MB，业务服务彻底剥离 CANN）。

### 1.3 约束与验收基线（基于 Ascend 310P3 实测）
- **精度约束**：严格不做 INT8 量化，全链路 NPU 计算保持 FP16 无损推理。数值对比现有 C++ / PyACL 引擎：
  - 归一化输出 / 概率值：`max_abs_diff < 1e-4`；
  - Raw logits / 检测框坐标：同时核对 `max_rel_diff < 1e-3`（或 `max_abs_diff < 1e-4`）及下游业务结果（类别、检测框 IoU）零漂移。
- **数据类型与“业务零分支”契约**：
  - 业务侧现有 `tritonclient` 调用传入 `FP32`（`np.float32`）张量并期望读回 `FP32`。
  - **默认策略**：`.om` 转模保持外部 I/O 为 `FP32`（内部算子 `--precision_mode=allow_fp32_to_fp16` / `force_fp16`），服务端直接透传字节流，零额外 CPU cast、业务代码零改动；若后续某模型为降网络带宽显式切换为 `FP16` 输入输出，由业务与模型配置同步切为 `TYPE_FP16`，不在协议层做隐式静默精度转换。
- **特殊模型边界（`face_detect` NMS 后处理差异）**：
  - 核对真实代码发现：NVIDIA Triton 侧 `face-detect` ONNX 内含 NMS 子图，返回 4 个输出（`output`/`output2`/`output3`/`output4`）；而当前昇腾 `face_detect_v3.om` 将 NMS 拆到了 CPU 后处理，`.om` 仅输出 3 个原始张量（`loc`, `conf`, `landms`）。
  - **边界决策**：推理底座保持通用纯推理定位，不硬编码单一算法后处理。Phase 0 需二选一拍板：
    1. **优先**：重新导出/验证含 NMS 的 4 输出 `face_detect.om`，实现业务侧完全零分支；
    2. **兜底**：若昇腾算子限制无法无损内嵌 NMS，则推理服务仅负责 `face_detect` 3 输出纯推理，由业务侧拿到 3 个原始张量后复用纯 CPU/NumPy 后处理（不含 CANN 依赖，业务镜像仍 `< 1 GB`）。
- **吞吐基线**（以典型 5 模型视觉检测链路为准）：
  - 半卡 `vir04`（4 AI Core）：纯 NPU 理论上限 `3.02 QPS`，验收目标 `≥ 2.85 QPS`（≥ 94% 理论上限）；
  - 整卡 310P3（8 AI Core）：验收目标 `≥ 5.5 QPS`（对比旧 PyACL 整卡 `4.00 QPS` 提升 ≥ 37%）。
- **协议开销基线**：
  - 同 Pod / 同机启用 System Shared Memory 时，额外开销 `< 3ms`；
  - 跨 Pod 普通 gRPC（FP32/FP16 输入）时，单次推理额外开销 `< 10ms`（待实测校准）。
- **兼容约束**：支持 ARM64（openEuler 24.03 / 麒麟 V10）与 x86_64（开发与 Mock 测试）；兼容 `tritonclient[grpc]==2.59.0`（`InferInput` / `InferRequestedOutput` / `infer` / `is_server_live`）。

---

## 2. 系统架构与模块划分

### 2.1 整体架构（业务与硬件彻底解耦）

```mermaid
flowchart LR
    subgraph BizPods["业务服务层 (无 CANN / 无 PyTorch / < 1GB 镜像)"]
        SVC_A["vision-detect-svc"]
        SVC_B["heatmap-svc"]
        SVC_C["risk-analysis-svc"]
        SVC_D["trace-svc"]
    end

    subgraph InferServer["trident (Rust 单二进制 + CANN NNRT, ~650MB)"]
        API["Protocol Layer (Triton v2 gRPC / HTTP / System SHM)"]
        REG["Model Registry (模型仓库扫描 / 版本路由 / 生命周期)"]
        BATCH["Dynamic Batcher (每模型独立队列 / 攒批 / 取消与背压)"]
        IFACE["Backend Trait (极简同步批量执行契约)"]
        ACL["backend-ascend (权重共享 / 专属OS线程 / 独立Stream / PinnedBuffer)"]
        MOCK["backend-mock (无硬件测试与压测后端)"]
        OBS["Observability (Prometheus / RequestId / Health)"]
    end

    subgraph HW["物理昇腾 310P3 (整卡或多卡)"]
        D0["Device 0 (8 AI Core / 21.5GB)"]
        D1["Device 1 (8 AI Core / 21.5GB)"]
    end

    SVC_A & SVC_B & SVC_C & SVC_D -->|"标准 Triton v2 gRPC / SHM"| API
    API --> REG
    REG --> BATCH
    BATCH --> IFACE
    IFACE --> ACL
    IFACE -.->|"开发/CI"| MOCK
    ACL --> D0 & D1
    API -.-> OBS
    BATCH -.-> OBS
    ACL -.-> OBS
```

### 2.2 模块职责与依赖方向（严格单向无环）

| 模块（Crate） | 职责 | 依赖 | 独立变化点 |
|---|---|---|---|
| `infer-core` | 定义领域模型（`DataType`、`TensorDesc`、`TensorBuf`、`ModelMetadata`、`BatchInput/Output`、`InferError`）及极简硬件无关 Trait（`ExecutionBackend`、`LoadedModel`、`ModelInstance`） | 无（纯领域层） | **极度稳定** |
| `infer-config` | 解析 `model_repository` 目录结构与 `config.pbtxt`（含白名单字段校验与 `max_batch_size` 维度规范化） | `infer-core` | 配置格式扩展 |
| `infer-scheduler` | 每模型一个 `ModelDispatcher`：有界队列、Dynamic Batching 聚合与拆包、超容分批、超时/断连裁剪、背压与专属 Worker 线程驱动 | `infer-core` | 调度/攒批策略变化 |
| `infer-registry` | 管理模型仓库装载、版本路由、`ModelDispatcher` 生命周期与状态（`Loading`/`Ready`/`Unready`/`Unloading`） | `infer-core`, `infer-config`, `infer-scheduler` | 装载/热更新策略变化 |
| `infer-protocol` | Triton v2 gRPC（`tonic`）+ HTTP（Phase 2 `axum`）+ System SHM（Phase 2），负责协议编解码、张量校验、gRPC 超时透传 | `infer-core`, `infer-registry`, `infer-scheduler` | 协议面扩展 |
| `infer-backend-ascend` | 封装 `libascendcl.so`（`bindgen` + `--features ascend`），实现共享权重加载、动态 Batch 隐藏张量处理、Pinned Buffer、异步 Stream、实例隔离与错误恢复 | `infer-core` | 仅随 CANN 版本变化 |
| `infer-backend-mock` | 内存恒等/可配延迟 Mock 后端，用于无昇腾开发机与 CI 全链路集成测试、攒批/背压边界验证 | `infer-core` | 测试模拟需求 |
| `infer-server` | 二进制入口：CLI/Env 配置、日志与 `/metrics` 初始化、优雅停机编排 | 全部上层 crate + 按 feature 装配 backend | 启动与运维装配 |

> **极简抽象原则（ISP / YAGNI）**：上层 `infer-core` **不暴露** Stream、Context、Pinned Memory、Dynamic Batch 档位或权重共享等昇腾特有概念；这些细节全部封装在 `infer-backend-ascend` 内部。未来接入海光 / 寒武纪 / 沐曦 / TensorRT，只需实现约 300~500 行的 `ExecutionBackend` + `LoadedModel` + `ModelInstance`。

---

## 3. 核心机制、契约与边界设计

### 3.1 昇腾 ACL 线程模型、共享权重与生命周期

昇腾 ACL 有三条硬约束：**Context 线程亲和性**、**同一 `model_id` 共享 workspace 不可并发执行**、以及 **`aclrtSynchronizeStream` 阻塞线程**。本设计采用 **“每实例 1 个专属 OS 线程 + 同卡串行共享权重加载 + 严格逆序释放”** 规避竞态与泄漏：

```mermaid
flowchart TD
    Q["ModelDispatcher 有界队列 (Tokio 异步侧)"]
    CH["crossbeam_channel::Receiver (有界同步通道)"]
    W["Device 0 SharedWeights (Arc<DeviceWeight>, 仅 1 份权重显存)"]
    I0["Instance 0 (std::thread::spawn)<br/>bind Context(dev 0) + 独立 work_ptr + Stream 0 + Pinned Buffer"]
    I1["Instance 1 (std::thread::spawn)<br/>bind Context(dev 0) + 独立 work_ptr + Stream 1 + Pinned Buffer"]
    I2["Instance 2 (std::thread::spawn)<br/>bind Context(dev 1) + Device 1 SharedWeights + Stream 2"]

    Q -->|"组批发射"| CH
    CH -->|"阻塞抢占 Batch"| I0 & I1 & I2
    W -.->|"同卡串行 aclmdlLoadFromFileWithMem"| I0 & I1
```

关键实现约束：
1. **运行时边界隔离（严禁混用 Tokio Worker）**：
   - 每个 `ModelInstance` 运行在独立的 `std::thread::spawn` 线程中（线程名 `ascend-{model}-d{dev}-i{idx}`），线程启动时一次性绑定 `aclrtSetContext(ctx)`，循环从 `crossbeam_channel` 阻塞取批执行，完成后通过 `tokio::sync::oneshot::Sender` 将结果回传给 gRPC 协程。
   - 严禁在 `tokio::spawn` 中直接执行 ACL 同步调用。
2. **共享权重加载与生命周期（Phase 0 必测项）**：
   - 同卡加载某模型时，通过 **Per-Device 串行控制锁**顺序执行加载流程，杜绝多线程并发 `aclmdlLoadFromFileWithMem` 写坏同一块 `weight_ptr`；
   - 流程：`aclmdlQuerySize(om_path)` → 仅首次 `aclrtMalloc(weight_size)` 封装为 `Arc<DeviceWeight>` → 每个实例各自 `aclrtMalloc(work_size)` → 串行调用 `aclmdlLoadFromFileWithMem`；
   - **释放顺序硬契约**：实例退出时必须在所属 OS 线程（绑定同一 Context）按序执行：`aclmdlUnload(model_id)` → 销毁 `aclmdlDataset` / `Stream` / `PinnedBuffer` → `aclrtFree(work_ptr)` → 递减 `Arc<DeviceWeight>`；当最后一个引用归零时，在对应 Device Context 线程执行 `aclrtFree(weight_ptr)`；
   - **前置验证与降级开关**：Phase 0 在目标 Ascend 310P3 CANN 环境中实测确认“同卡 2 实例共用同一 `weight_ptr` 并发推理无精度漂移且卸载无异常”；同时保留配置开关 `share_weights: false`，应对特定算子或版本出现 weight 区原地修改的极端情况。
3. **动态 Batch 隐藏张量与静态 Batch 兼容**：
   - 模型加载时先查 `aclmdlGetInputIndexByName(desc, ACL_DYNAMIC_TENSOR_NAME)`（即 `ascend_mbatch_shape_data`）与 `aclmdlGetDynamicBatch(desc)`：
     - **动态 Batch 模型**：对外元数据自动过滤掉该隐藏输入索引，仅暴露真实业务输入；内部为该隐藏输入保留独立 `aclDataBuffer`，每次执行前按 `actual_batch` 选择最小的合法档位 `target_batch`（如档位 `[1, 2]`，1 走 1，2 走 2），调用 `aclmdlSetDynamicBatchSize(model_id, input_dataset, dynamic_idx, target_batch)`；
     - **静态 Batch 模型**（无动态档位）：读取 `.om` 固定第 0 维 `static_batch`，校验配置并跳过 `set_dynamic_batch`。
   - H2D / D2H 仅按 `actual_batch` 拷贝有效字节到预分配的 `aclrtMallocHost` Pinned Memory，避免每请求分配与无效拷贝。
4. **ATC 改名与位置映射（Positional Binding）**：
   - 昇腾 ATC 转模时经常改写 ONNX 的输入/输出张量名（如追加 `:0` 或算子前缀），而业务侧硬编码 `"input"` / `"output"`（以及 `output2..4`）。
   - **映射契约**：若 `config.pbtxt` 显式声明了 `input` / `output`，按**名称精确匹配优先；未命中时按声明顺序（positional index）绑定到 `.om` 的第 `i` 个业务输入/输出**（启动日志显式打印 `api_name -> om_name [idx]` 映射表）；若未声明，则直接采用 `.om` 原始名并校验数量。
5. **ACL 错误分级与故障恢复**：
   - 单次执行返回非 0 时，立刻提取 `aclGetRecentErrMsg()`，给该批所有请求返回 `INTERNAL`；
   - 区分错误级别：连续失败达到阈值（如 `max_consecutive_errors = 3`）或返回流/设备异常码时，当前实例标记为不可用并尝试在同线程调用 `reset_on_thread()` 重建 Stream/Context/实例；重建仍失败则摘除故障实例（若全部实例失效则标记该模型 `UNREADY`），故障隔离在单模型/单实例内。

### 3.2 Triton v2 协议契约与边界

1. **gRPC RPC 覆盖清单**：
   - **Phase 1（MVP 必选，7 个 RPC）**：
     - `ServerLive`、`ServerReady`、`ServerMetadata`
     - `ModelReady`、`ModelMetadata`、`ModelConfig`
     - `ModelInfer`
     > 注：除 5 个核心 RPC 外，Phase 1 一并补齐 `ServerMetadata` 与 `ModelConfig`，避免通用 `tritonclient` 封装在初始化或元数据探活时报 `UNIMPLEMENTED`。
   - **Phase 2（生产化扩展）**：
     - `SystemSharedMemoryStatus`、`SystemSharedMemoryRegister`、`SystemSharedMemoryUnregister`
     - `RepositoryIndex`、`RepositoryModelLoad`、`RepositoryModelUnload`
     - HTTP/REST v2 等价接口 + `/metrics`。
2. **消息体积与张量编码契约**：
   - `tonic` 默认 `max_decoding_message_size` 仅 **4 MB**（`512×512×3` FP32 batch=2 已达 6 MB）。服务启动默认将 `max_decoding_message_size` / `max_encoding_message_size` 设为 **64 MB**（支持 CLI/环境变量配置）。
   - **Payload 编码**：主路径全面使用 Triton 高性能二进制字段 `raw_input_contents` / `raw_output_contents`（小端字节序，与 `tritonclient.grpc` 默认行为一致）。若收到非空 typed `InferTensorContents`（如 `fp32_contents`）而 `raw_input_contents` 为空，按小端字节序列化为连续 `Bytes` 兼容，**严禁静默读取为空缓冲**。
   - **输出过滤**：请求携带 `outputs`（`InferRequestedOutput`）时校验名称全部合法并仅返回请求的张量；`outputs` 为空时返回模型全部输出张量。
3. **`max_batch_size` 维度规范（严格对齐 Triton）**：
   - **`max_batch_size >= 1`**：`config.pbtxt` 中的 `dims` **不含 batch 维**（例如 `[3, 512, 512]`）；客户端请求必须带第 0 维 batch（例如 `[B, 3, 512, 512]`，且 `1 <= B <= max_batch_size`）；`ModelMetadata` 返回给客户端的 `shape` 自动前置 `-1`（`[-1, 3, 512, 512]`）。
   - **`max_batch_size == 0`**：模型无 batch 维度，`config.pbtxt` 中的 `dims` 即完整张量 shape；客户端请求必须精确匹配完整 dims，调度器自动旁路攒批单请求执行。
4. **System Shared Memory 安全边界（Phase 2）**：
   - 维护全局 `ShmRegistry`（`RwLock<HashMap<String, Arc<ShmRegion>>>`）；
   - 请求解析时前置校验 `offset + byte_size <= region.len()`，并持有 `Arc<ShmRegion>` 直到 H2D 读取 / D2H 写回全部完成；
   - `Unregister` 仅从注册表摘除名称，真正 `munmap` 延迟到最后一个 `Arc<ShmRegion>` Drop，彻底杜绝推理中 `munmap` 导致的 `SIGSEGV`；
   - 输出走 SHM 时，按 Triton 规范返回输出元信息并将对应 `raw_output_contents` 置空。

### 3.3 Dynamic Batching 调度、拼批与取消语义

1. **拼批规则（覆盖 `batch >= 1` 与超容场景）**：
   - `max_batch_size == 0`：不攒批，单请求直接入执行通道。
   - `req.batch > max_batch_size`：在 `infer-protocol` 校验阶段直接返回 gRPC `INVALID_ARGUMENT`。
   - **队头超容提前发射（Peek-Before-Pop）**：假设 `max_batch_size = 2`，当前批次已累加 `cur_batch = 1`，队头下一请求为 `next.batch = 2`（`1 + 2 > 2`）：
     - 立刻把当前 `cur_batch = 1` 发射执行，将 `next.batch = 2` 留在队头作为下一批的首个请求，避免越界或死等超时。
   - **发射触发条件（任一满足即发）**：
     1. `cur_batch` 达到 `max_batch_size`（或命中配置的最大可达 `preferred_batch_size`）；
     2. 当前批次首个有效请求等待时长达到 `max_queue_delay_microseconds`；
     3. 下一个有效请求合入会超过 `max_batch_size`。
   - **低并发延迟优化（可选开关）**：支持 `eager_dispatch_when_idle: bool`（默认 `false` 优先吞吐；开启后在存在空闲实例且无排队积压时缩短等待窗口，压低低并发首包延迟）。
2. **取消与超时联动**：
   - `infer-protocol` 解析 gRPC `grpc-timeout` metadata，换算为绝对 `Instant` 作为 `deadline`（未传则应用 `default_request_timeout`，默认 30s）。
   - Batcher 拼批前对每个待入批任务双重检查：`Instant::now() >= task.deadline || task.resp_tx.is_closed()`。任一命中立即丢弃并计数 `infer_dropped_expired_total`，**绝不把死请求送进 NPU**。
3. **多卡负载均衡**：
   - 同一模型若在 `instance_group` 中配置多卡（如 `gpus: [0, 1]`），所有实例的 OS 线程共享同一个 `ModelDispatcher` 的 `crossbeam_channel::Receiver`，由空闲实例自然抢占批次（work-stealing），按实际算力自动负载均衡。

### 3.4 成功路径与失败路径推演

#### 成功路径（含 Dynamic Batching）
```mermaid
sequenceDiagram
    participant C1 as 业务请求 A (tritonclient)
    participant C2 as 业务请求 B (tritonclient)
    participant P as infer-protocol (gRPC)
    participant B as infer-scheduler (Batcher)
    participant I as Ascend Instance OS Thread

    C1->>P: ModelInferRequest (batch=1, raw_input_contents)
    P->>P: 校验模型 Ready / 输入名与位置映射 / Shape / Dtype / 字节数
    P->>B: Enqueue(InferTask A, deadline)
    Note over B: 启动 max_queue_delay 计时 (2.5ms)
    C2->>P: ModelInferRequest (batch=1, raw_input_contents)
    P->>B: Enqueue(InferTask B, deadline)
    Note over B: 凑满 target_batch=2，检查未过期未取消，立即发射
    B->>I: crossbeam::send(ExecBatch([A, B]))
    I->>I: 拼入 PinnedHost -> H2D -> set_dynamic_batch(2) -> ExecuteAsync -> D2H -> SyncStream
    I-->>P: oneshot 返回拆分后的 [resA, resB]
    P-->>C1: ModelInferResponse A (raw_output_contents)
    P-->>C2: ModelInferResponse B (raw_output_contents)
```

#### 失败与边界路径设计

| 场景 | 处理机制 | 最终状态与可观测信号 |
|---|---|---|
| **队列积压 / 突发流量** | 每模型队列硬上限 `max_queue_size`（默认 64）；满队立即快速失败返回 gRPC `RESOURCE_EXHAUSTED` | 保护已入队请求 P99 不雪崩；`infer_rejected_total{model,reason="queue_full"}` |
| **客户端超时或主动断连** | 拼批前检查 `deadline` 与 `oneshot::is_closed()`，剔除死请求 | 零无效 NPU 算力浪费；`infer_dropped_expired_total{model}` |
| **输入 Shape / Dtype / 字节数 / Batch 超限** | 在 `infer-protocol` 按模型元数据前置校验，返回 `INVALID_ARGUMENT`（附期望 vs 实际信息） | 零 NPU 污染；`infer_rejected_total{model,reason="invalid_input"}` |
| **单次 ACL 执行异常 / 流故障** | 记录 `aclGetRecentErrMsg()`，该批全部返回 `INTERNAL`；连续失败达阈值触发实例同线程重建，重建失败则摘除实例/标记 `UNREADY` | 单实例故障隔离，不拖垮同进程其他模型；`infer_backend_errors_total{model,device}` |
| **SHM 越界或并发 Unregister** | `offset + byte_size <= len` 前置拦截（`INVALID_ARGUMENT`）；`Arc<ShmRegion>` 延迟 `munmap` | 杜绝越界读写与 `SIGSEGV` |
| **热加载显存不足（Phase 2）** | 支持配置 `reload_strategy: drain_then_load | swap`（21.5GB 显存紧张时默认 `drain_then_load` 先摘流卸载再加载） | 避免双份权重同时驻留 OOM |
| **优雅停机（K8s 滚动升级）** | 收到 `SIGTERM` → `/v2/health/ready` 与 `ServerReady` 立刻返回不可用 → 拒收新请求 → 等待在途批次完成（上限 `graceful_timeout`）→ 停止 Worker 线程 → 同线程逆序释放 ACL 资源 | 零在途请求截断、零 NPU 显存泄漏 |

---

## 4. 模型仓库规范与配置契约

沿用 Triton 目录结构（模型文件从 `model.plan`/`model.onnx` 换为 `model.om`）：

```text
model_repository/
├── face_detect/
│   ├── config.pbtxt
│   └── 1/
│       └── model.om
├── aigc_maxvit/
│   ├── config.pbtxt
│   └── 1/
│       └── model.om
├── deepfake_maxvit/
│   ├── config.pbtxt
│   └── 1/
│       └── model.om
├── liveness_maxvit/
│   ├── config.pbtxt
│   └── 1/
│       └── model.om
└── black_template/
    ├── config.pbtxt
    └── 1/
        └── model.om
```

### 4.1 `config.pbtxt` 契约与解析策略
- **解析选型**：Rust 的 `prost` 不自带完整 protobuf text format 解析器。在 `infer-config` 中实现/选用轻量子集 textproto 解析器（明确语法覆盖：标量、`[ ... ]` 数组、嵌套块、`#` 注释），**对未知/未实现字段记录显式 `WARN` 日志（支持 `--strict-config` 直接启动报错），严禁静默忽略**。
- **支持字段白名单（Phase 1）**：
  - 顶层：`name`, `backend`（`"ascend"` / `"mock"`）, `max_batch_size`, `default_model_filename`（默认 `"model.om"`）；
  - `input` / `output`：`name`, `data_type`（`TYPE_FP32`, `TYPE_FP16`, `TYPE_UINT8`, `TYPE_INT8`, `TYPE_INT16`, `TYPE_INT32`, `TYPE_INT64`, `TYPE_BOOL`, `TYPE_FP64`）, `dims`；省略时从 `.om` 自动推导；
  - `dynamic_batching`：`preferred_batch_size`, `max_queue_delay_microseconds`；
  - `instance_group`：`count`, `kind`（`KIND_GPU` / `KIND_CPU` / `KIND_AUTO`）, `gpus`（映射为昇腾逻辑 `device_id`）；
  - `parameters`：扩展键值，如 `max_queue_size`（默认 `"64"`）、`share_weights`（默认 `"true"`）、`eager_dispatch_when_idle`（默认 `"false"`）、`default_timeout_ms`（默认 `"30000"`）。

`config.pbtxt` 示例：
```protobuf
name: "aigc_maxvit"
backend: "ascend"
max_batch_size: 2

input [
  { name: "input", data_type: TYPE_FP32, dims: [ 3, 512, 512 ] }
]
output [
  { name: "output", data_type: TYPE_FP32, dims: [ 1 ] }
]

dynamic_batching {
  preferred_batch_size: [ 1, 2 ]
  max_queue_delay_microseconds: 2500
}

instance_group [
  { count: 1, kind: KIND_GPU, gpus: [ 0 ] }
]

parameters: {
  key: "max_queue_size"
  value: { string_value: "64" }
}
```

---

## 5. Phase 1 详细工程设计（Cargo Workspace、目录结构与核心接口）

### 5.1 Cargo Workspace 划分与 Feature 隔离

采用单仓库多 Crate Workspace，通过 Cargo feature 实现**无 CANN 开发机与 CI 100% 可编译可测**：
- 默认构建（开发机 / CI）：`cargo test --workspace`（仅编译 `infer-backend-mock`，覆盖协议、配置、攒批、超容、取消、背压与端到端 `tritonclient` 联调）；
- 昇腾生产构建：`cargo build --release --features ascend`（启用 `infer-backend-ascend` 并动态链接 `libascendcl.so`）。

```mermaid
flowchart BT
    CORE["infer-core"]
    CFG["infer-config"] --> CORE
    SCH["infer-scheduler"] --> CORE
    REG["infer-registry"] --> CORE & CFG & SCH
    PROTO["infer-protocol"] --> CORE & REG & SCH
    MOCK["infer-backend-mock"] --> CORE
    ASC["infer-backend-ascend (feature=ascend)"] --> CORE
    SRV["infer-server (bin)"] --> CORE & CFG & SCH & REG & PROTO & MOCK
    SRV -.->|"feature=ascend"| ASC
```

### 5.2 Phase 1 详细目录结构

```text
infer-server/
├── Cargo.toml                          # Workspace 根配置、共享依赖版本与 release profile
├── Cargo.lock
├── docs/
│   └── ascend-rust-triton-server-design.md
├── proto/
│   └── grpc_service.proto              # 官方 Triton/KServe v2 精简 proto（Phase 1/2 所需 message & RPC）
├── crates/
│   ├── infer-core/                     # 纯领域层：张量/元数据/错误码/Backend Trait（零重依赖）
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── dtype.rs                # DataType 枚举、字节宽、Triton/pbtxt 双向映射
│   │       ├── tensor.rs               # TensorDesc、TensorBuf、RequestInputs、BatchInput、BatchOutput
│   │       ├── metadata.rs             # ModelMetadata、DynamicBatchConfig、InstanceSpec、ModelLoadOptions
│   │       ├── error.rs                # InferError（精确映射 gRPC Status Code）
│   │       └── backend.rs              # ExecutionBackend / LoadedModel / ModelInstance Trait
│   │
│   ├── infer-config/                   # 模型仓库扫描 & config.pbtxt 解析与校验
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── pbtxt.rs                # Triton config.pbtxt 子集解析器（未知字段告警/报错）
│   │       └── repository.rs           # 目录扫描、数字版本发现（取最大版本）、配置合法性校验
│   │
│   ├── infer-scheduler/                # Dynamic Batcher + OS Worker 线程池
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── task.rs                 # InferTask（含 deadline + oneshot）、ExecBatch
│   │       ├── batcher.rs              # 有界队列、攒批、peek 防超容、超时/断连过滤
│   │       ├── worker.rs               # std::thread 实例执行循环、结果零拷贝 slice 拆包与故障重建
│   │       └── dispatcher.rs           # ModelDispatcher 对外门面（infer / shutdown / is_ready）
│   │
│   ├── infer-registry/                 # 模型生命周期与版本路由
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       └── registry.rs             # ModelRegistry（load_repository / resolve / is_server_ready / shutdown_all）
│   │
│   ├── infer-protocol/                 # Triton v2 gRPC 服务实现
│   │   ├── Cargo.toml
│   │   ├── build.rs                    # tonic-build 编译 proto/grpc_service.proto
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── grpc.rs                 # GRPCInferenceService 实现（Phase 1 7 个 RPC）
│   │       ├── validate.rs             # 输入名/位置映射、Shape/Dtype/字节长度校验、typed contents 兼容
│   │       └── timeout.rs              # grpc-timeout metadata 解析 -> Instant
│   │
│   ├── infer-backend-mock/             # 无硬件 Mock 后端（单测/集成测试/基准测试）
│   │   ├── Cargo.toml
│   │   └── src/
│   │       └── lib.rs                  # 支持回显、可配模拟延迟、可配错误注入与 batch 统计
│   │
│   ├── infer-backend-ascend/           # 昇腾 ACL 后端（独立 crate，仅 feature=ascend 编译）
│   │   ├── Cargo.toml
│   │   ├── build.rs                    # bindgen 读取 $ASCEND_HOME/include/acl/acl.h 并链接 libascendcl
│   │   └── src/
│   │       ├── lib.rs                  # AscendBackend（aclInit/aclFinalize、Per-Device 串行加载锁）
│   │       ├── ffi.rs                  # bindgen 输出 + ACL 返回码与 aclGetRecentErrMsg 封装
│   │       ├── device.rs               # DeviceContext、DeviceBuffer、PinnedHostBuffer（RAII）
│   │       ├── model.rs                # AscendLoadedModel（SharedWeights、隐藏 dynamic tensor 过滤、位置映射）
│   │       └── instance.rs             # AscendModelInstance（work_ptr/Stream/Dataset、H2D-Exec-D2H）
│   │
│   └── infer-server/                   # 可执行二进制入口
│       ├── Cargo.toml
│       └── src/
│           ├── main.rs                 # CLI/Env 解析、tracing 日志、tonic Server 与 SIGTERM 优雅停机
│           └── config.rs               # ServerConfig（监听地址、max_grpc_msg_bytes、repo 路径、graceful_timeout）
│
├── tests/                              # 跨 crate 端到端集成测试
│   ├── mock_e2e_test.rs                # Rust tonic 客户端全链路测试（攒批/超容/满队/取消/停机）
│   └── scripts/
│       └── verify_tritonclient.py      # 直接用 tritonclient[grpc]==2.59.0 验证 7 个 RPC 与 5 模型契约
└── docker/
    ├── Dockerfile                      # 双架构（ARM64 + x86_64）多阶段构建（官方 CANN 9.0.0 / slim）
    └── entrypoint.sh                   # 自动加载 CANN 9.0.0 / 8.x set_env.sh 并 exec trident
```

### 5.3 核心 Trait 与领域数据类型定义（`infer-core`）

```rust
// crates/infer-core/src/dtype.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    Bool,
    Uint8,
    Int8,
    Int16,
    Int32,
    Int64,
    Fp16,
    Fp32,
    Fp64,
}

impl DataType {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::Uint8 | Self::Int8 => 1,
            Self::Int16 | Self::Fp16 => 2,
            Self::Int32 | Self::Fp32 => 4,
            Self::Int64 | Self::Fp64 => 8,
        }
    }

    pub fn from_triton_str(s: &str) -> Option<Self> { /* 支持 "FP32" 与 "TYPE_FP32" */ }
    pub const fn as_triton_str(self) -> &'static str { /* "FP32", "FP16", ... */ }
}
```

```rust
// crates/infer-core/src/tensor.rs
use bytes::Bytes;

/// 单个输入或输出张量的静态描述
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    /// 对外暴露的 Triton 协议名称（如 "input" / "output"）
    pub name: String,
    pub dtype: DataType,
    /// max_batch_size >= 1 时不含 batch 维；max_batch_size == 0 时为完整 shape
    pub dims: Vec<i64>,
}

/// 单个请求的张量字节缓冲（按模型声明顺序排列，避免热路径 HashMap 查找）
#[derive(Debug, Clone)]
pub struct TensorBuf {
    pub dtype: DataType,
    /// 包含 batch 维（若 max_batch_size >= 1）的完整运行时 shape
    pub shape: Vec<i64>,
    /// 连续小端原始字节（优先零拷贝引用自 prost Bytes）
    pub data: Bytes,
}

/// 单条推理输入（顺序严格对应 ModelMetadata.inputs）
#[derive(Debug, Clone)]
pub struct RequestInputs {
    /// max_batch_size == 0 时固定为 1
    pub batch_size: usize,
    pub tensors: Vec<TensorBuf>,
}

/// 传给 Backend 实例的整批输入
pub struct BatchInput {
    /// 保留各请求原始 Bytes 切片，由 Backend 在拷入 PinnedHost 时一步完成拼批，减少一次堆拷贝
    pub requests: Vec<RequestInputs>,
    /// 累加后的有效 batch 大小（sum of request.batch_size）
    pub total_batch: usize,
}

/// Backend 返回的整批原始输出（按 ModelMetadata.outputs 顺序）
pub struct BatchOutput {
    /// 每个输出张量的整批连续字节（覆盖 total_batch 条样本），调度层按 batch_size 零拷贝 Bytes::slice 拆分
    pub tensors: Vec<TensorBuf>,
}
```

```rust
// crates/infer-core/src/metadata.rs
#[derive(Debug, Clone)]
pub struct DynamicBatchConfig {
    pub preferred_batch_sizes: Vec<usize>,
    pub max_queue_delay_us: u64,
    pub eager_dispatch_when_idle: bool,
}

#[derive(Debug, Clone)]
pub struct InstanceGroupSpec {
    pub count: usize,
    pub device_ids: Vec<i32>, // CPU/Mock 场景默认 [0]
}

#[derive(Debug, Clone)]
pub struct ModelMetadata {
    pub name: String,
    pub version: String,
    pub backend: String,
    pub max_batch_size: usize,
    pub inputs: Vec<TensorDesc>,
    pub outputs: Vec<TensorDesc>,
    pub dynamic_batching: Option<DynamicBatchConfig>,
    pub instance_groups: Vec<InstanceGroupSpec>,
    pub max_queue_size: usize,
    pub default_timeout_ms: u64,
    /// 保留原始 pbtxt 摘要/结构化配置，用于回答 ModelConfig RPC
    pub raw_config_pbtxt: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ModelLoadOptions {
    pub declared_inputs: Vec<TensorDesc>,
    pub declared_outputs: Vec<TensorDesc>,
    pub max_batch_size: usize,
    pub preferred_batch_sizes: Vec<usize>,
    pub share_weights: bool,
}
```

```rust
// crates/infer-core/src/error.rs
#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("model not ready: {0}")]
    ModelNotReady(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("queue full for model {0}")]
    QueueFull(String),
    #[error("request expired before execution")]
    DeadlineExceeded,
    #[error("backend execution failed (recoverable={recoverable}): {message}")]
    Backend {
        message: String,
        /// false 表示流/上下文损坏，触发 Worker 在同线程调用 reset_on_thread 重建
        recoverable: bool,
    },
    #[error("internal error: {0}")]
    Internal(String),
}
```

```rust
// crates/infer-core/src/backend.rs
use std::path::Path;
use std::sync::Arc;

/// 硬件后端顶层入口（进程级单例，如 AscendBackend / MockBackend）
pub trait ExecutionBackend: Send + Sync + 'static {
    fn name(&self) -> &'static str;

    /// 加载某模型在某逻辑设备上的只读权重与元信息（同卡多实例共享同一个 LoadedModel）
    fn load_model(
        &self,
        model_path: &Path,
        device_id: i32,
        options: &ModelLoadOptions,
    ) -> Result<Arc<dyn LoadedModel>, InferError>;
}

/// 单卡上的已加载模型句柄（持有共享只读权重与最终元数据）
pub trait LoadedModel: Send + Sync + 'static {
    /// 已完成配置校验、位置映射、以及隐藏 dynamic batch tensor 过滤后的最终元数据
    fn metadata(&self) -> &ModelMetadata;

    /// 支持的动态 batch 档位；静态 batch 模型返回空切片
    fn supported_dynamic_batches(&self) -> &[usize];

    /// 创建执行实例句柄（真正的 Context/Stream 绑定在专属 OS 线程调用 init_on_thread 完成）
    fn create_instance(&self, instance_id: usize) -> Result<Box<dyn ModelInstance>, InferError>;
}

/// 单个模型执行实例（独占 1 个 std::thread，无需 Sync，仅在启动前 Send 至专属线程）
pub trait ModelInstance: Send + 'static {
    /// 在专属 OS 线程启动时调用一次（绑定 aclrtSetContext、创建 Stream/Dataset/PinnedBuffer）
    fn init_on_thread(&mut self) -> Result<(), InferError>;

    /// 同步执行一个完整批次（由所属 OS 线程串行调用，无锁）
    fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError>;

    /// 发生不可恢复错误时在同线程重建内部 Stream / Context / 模型句柄
    fn reset_on_thread(&mut self) -> Result<(), InferError>;

    /// 线程退出前在同线程有序释放 ACL 资源（早于 Drop）
    fn shutdown_on_thread(&mut self);
}
```

> **设计要点**：显式声明 `init_on_thread` / `reset_on_thread` / `shutdown_on_thread`，将昇腾 ACL 严格的线程亲和与逆序释放要求变成类型级协议，杜绝“主线程创建、Worker 线程执行、未知线程 Drop”导致的隐蔽泄漏或段错误。

### 5.4 调度层、注册中心与协议层关键接口定义

```rust
// crates/infer-scheduler/src/dispatcher.rs
pub struct InferResponse {
    /// 顺序对应 ModelMetadata.outputs
    pub tensors: Vec<TensorBuf>,
}

pub struct ModelDispatcher {
    // 持有 ModelMetadata、健康状态原子标志、有界 tokio::sync::mpsc 队列、
    // crossbeam 通道、Worker JoinHandle 集合与停机信号
}

impl ModelDispatcher {
    pub fn metadata(&self) -> &ModelMetadata;
    pub fn is_ready(&self) -> bool;

    /// 异步提交推理请求：满队立即返回 Err(InferError::QueueFull)
    pub async fn infer(
        &self,
        inputs: RequestInputs,
        deadline: std::time::Instant,
    ) -> Result<InferResponse, InferError>;

    /// 优雅停机：停止接收新请求，排空在途批次并 join 所有实例 OS 线程
    pub async fn shutdown(&self, timeout: std::time::Duration);
}
```

```rust
// crates/infer-registry/src/registry.rs
pub struct ModelRegistry {
    // RwLock<HashMap<(String, String), Arc<ModelDispatcher>>> + 最新版本索引
}

impl ModelRegistry {
    pub fn load_repository(
        repo_dir: &Path,
        backends: HashMap<String, Arc<dyn ExecutionBackend>>,
    ) -> Result<Self, InferError>;

    pub fn is_server_ready(&self) -> bool;

    /// version 为空字符串时自动路由至已加载的最大数字版本号
    pub fn resolve(&self, name: &str, version: &str) -> Result<Arc<ModelDispatcher>, InferError>;

    pub async fn shutdown_all(&self, timeout: std::time::Duration);
}
```

```rust
// crates/infer-protocol/src/grpc.rs
pub struct TritonGrpcService {
    registry: Arc<ModelRegistry>,
    server_name: String,
    server_version: String,
    default_timeout: std::time::Duration,
    shutting_down: Arc<AtomicBool>,
}

// 实现 tonic 生成的 GrpcInferenceService trait：
// - server_live       -> 进程存活即 true
// - server_ready      -> !shutting_down && registry.is_server_ready()
// - server_metadata   -> name / version / extensions
// - model_ready       -> registry.resolve(name, version).map(|d| d.is_ready())
// - model_metadata    -> 返回含 [-1, ...] 前置 batch 维的标准 TensorMetadata
// - model_config      -> 返回结构化 ModelConfig
// - model_infer       -> 校验 -> deadline 计算 -> dispatcher.infer -> 过滤 outputs -> raw_output_contents
```

---

## 6. 镜像与部署方案

### 6.1 多阶段瘦身 Dockerfile（目标运行镜像 ~650 MB）
- **Builder 阶段**：`openEuler 24.03 ARM64` + Rust toolchain + CANN 头文件（仅编译期用来 `bindgen` 生成 FFI 绑定，构建完丢弃）。
- **Runtime 阶段**：`openEuler 24.03 slim` + **仅安装 CANN NNRT（~450 MB）** + 拷贝 `trident` 单二进制（~20 MB）。
- **驱动与 NNRT 兼容约束**：容器运行时依赖宿主机通过 Ascend K8s Device Plugin 挂载 `/usr/local/Ascend/driver`；构建镜像前必须核对宿主机 Driver 版本与镜像内 CANN NNRT 版本的官方兼容矩阵，并在镜像内固定 `LD_LIBRARY_PATH`。
- **模型分离**：`.om` 模型通过 PVC / HostPath / 独立权重镜像 InitContainer 挂载到 `/models`，推理底座与模型版本解耦。

### 6.2 K8s 部署形态（支持两种模式）
1. **单卡/多卡共享推理池（推荐私有化默认）**：
   - 独立 Deployment 独占整张或多张 310P3（无需 HAMi vNPU 切分，绕开所有切分兼容性问题），通过 ClusterIP Service 为多个上游业务服务统一提供推理。
2. **极致低延迟 Sidecar 模式（可选，Phase 2 启用 SHM）**：
   - 将 `trident` 与核心检测容器放进同一 Pod，挂载共享 `/dev/shm`（`emptyDir: { medium: Memory }`），走 System Shared Memory，协议损耗压到 `< 3ms`。

---

## 7. 备选方案对比与取舍

| 方案 | 选择结论 | 理由与代价 |
|---|---|---|
| **本方案：Rust 通用推理服务（Triton v2 兼容）** | **推荐** | 兼容既有 `tritonclient`、镜像小（~650MB）、无 CUDA 编译负担、天然支持多模型多实例合卡与后续国产芯片扩展；代价是需自研并维护核心 Rust 代码 |
| NVIDIA Triton + 自写 C++ Ascend Backend | 备选 | 复用 Triton 全部高级特性（Ensemble/BLS），但鲲鹏 ARM64 无 CUDA 编译与升级维护成本高、基础镜像 2~3 GB |
| 进程内 C++ 引擎 | 现状过渡 | 单服务延迟最低，但各业务镜像仍需绑 CANN（14 GB）、无法跨服务合卡与跨芯片复用 |

---

## 8. 实施路线、前置验证与回退策略

### 8.1 分阶段交付
- **Phase 0 — 310P3 关键假设前置 PoC（1~2 天）**：
  - 在 Ascend 310P3 实测节点上对现有 5 个 `.om` 做一次元信息体检（记录每个 `.om` 真实输入/输出名、dtype、shape、是否含 `ascend_mbatch_shape_data` 与支持档位、`work_size` / `weight_size`）；
  - 用最小 Rust/C 程序实测：**同卡 2 实例串行调用 `aclmdlLoadFromFileWithMem` 共用 1 份 `weight_ptr` 并行推理的精度与卸载稳定性**；
  - 确认 `face_detect` 走“含 NMS 4 输出 `.om`”还是“3 输出原始 `.om` + 调用侧纯 CPU 后处理”。
- **Phase 1 — MVP（1~2 周）**：
  - 搭建 Workspace 与 `infer-core` / `infer-config` / `infer-scheduler` / `infer-registry` / `infer-protocol` / `infer-backend-mock`；
  - 在开发机跑通 `tritonclient[grpc]==2.59.0` 端到端测试（7 个 RPC、拼批、超容分批、超时取消、满队背压）；
  - 实现 `infer-backend-ascend`（静态 + 动态 Batch + 隐藏张量过滤 + 共享权重多实例 + 多卡 + 位置映射）；
  - 在 Ascend 310P3 实测节点用 5 个 `.om` 与进程内 C++ 引擎对标精度与满载 QPS（半卡 `≥ 2.85`、整卡 `≥ 5.5`）。
- **Phase 2 — 生产化（1 周）**：
  - 补齐 System Shared Memory（含并发 `Arc` 保护）、HTTP v2 接口、Prometheus `/metrics`、热加载（支持 `drain_then_load` / `swap`）与优雅停机；
  - 接入多业务服务完成同卡合卡联调。
- **Phase 3 — 生态扩展（按需）**：
  - 沉淀统一转模校验工具链（ONNX → OM + 算子/TransData 静态体检 + 精度/吞吐自动门禁）；
  - 按需扩展第二个国产芯片 Backend（如海光 / 寒武纪 / 沐曦）。

### 8.2 灰度与回退
- 业务侧可保留 `INFERENCE_BACKEND=triton | ascend` 开关，切流仅需改环境变量指向新推理服务地址；
- 若出现异常，将业务服务 `INFERENCE_BACKEND` 切回本地进程内模式（或旧镜像）即可秒级回退，零数据迁移风险。
