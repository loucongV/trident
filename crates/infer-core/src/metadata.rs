use std::collections::BTreeMap;

use crate::{BatchInput, DataType, TensorDesc};

/// Triton `model_warmup.inputs` 的样本数据源（封闭枚举）
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WarmupInputData {
    /// 全零字节填充
    Zero,
    /// 确定性有限伪随机数据（浮点落在 `[-0.5, 0.5]`，避免随机字节产生 NaN/Inf）
    Random,
    /// 从 `<model_dir>/warmup/<filename>` 读取原始小端字节文件
    File(String),
}

/// 单输入张量的预热规格
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmupInputSpec {
    pub data_type: DataType,
    pub dims: Vec<i64>,
    pub data: WarmupInputData,
}

/// 对齐 Triton `ModelWarmup` 的单条预热配置
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelWarmupSpec {
    pub name: String,
    /// `max_batch_size > 0` 时为 `1..=max_batch_size`；`max_batch_size == 0` 时为 `0` 或 `1`
    pub batch_size: usize,
    /// 每实例重复执行次数（默认 `1`）
    pub count: usize,
    pub inputs: BTreeMap<String, WarmupInputSpec>,
}

/// 已物化的可执行预热批次（所有 Worker 线程只读共享，避免重复读盘或构造字节）
#[derive(Debug)]
pub struct WarmupSample {
    pub name: String,
    pub count: usize,
    pub batch: BatchInput,
}

/// 传给 `ModelDispatcher` 的预热执行计划
#[derive(Debug, Default)]
pub struct WarmupPlan {
    /// `true`（显式 `model_warmup`）：任一预热样本失败直接拒绝模型就绪；
    /// `false`（可选 `auto_warmup`）：失败仅打 `WARN` 日志不阻断启动
    pub strict: bool,
    pub samples: Vec<WarmupSample>,
}

impl WarmupPlan {
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// 动态攒批调度参数
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicBatchConfig {
    pub preferred_batch_sizes: Vec<usize>,
    pub max_queue_delay_us: u64,
    /// 为 `true` 时，在存在空闲实例且无排队积压时跳过等待窗口，降低低并发首包延迟
    pub eager_dispatch_when_idle: bool,
}

/// 实例运行设备类型（对齐 Triton `ModelInstanceGroup.Kind`）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceKind {
    Auto,
    Gpu,
    Cpu,
}

/// 模型实例组配置
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceGroupSpec {
    pub kind: InstanceKind,
    pub count: usize,
    /// 逻辑设备 ID 列表（昇腾对应 device_id；CPU/Mock 默认 `[0]`）
    pub device_ids: Vec<i32>,
}

/// 模型对外完整元数据（供 Registry、Scheduler 与 Protocol 层共享）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
    pub name: String,
    pub version: String,
    pub backend: String,
    pub max_batch_size: usize,
    pub inputs: Vec<TensorDesc>,
    pub outputs: Vec<TensorDesc>,
    pub dynamic_batching: Option<DynamicBatchConfig>,
    pub instance_groups: Vec<InstanceGroupSpec>,
    pub default_model_filename: String,
    pub max_queue_size: usize,
    pub default_timeout_ms: u64,
    pub parameters: BTreeMap<String, String>,
}

/// 传给 `ExecutionBackend::load_model` 的加载参数
#[derive(Debug, Clone)]
pub struct ModelLoadOptions {
    pub model_name: String,
    pub model_version: String,
    pub declared_inputs: Vec<TensorDesc>,
    pub declared_outputs: Vec<TensorDesc>,
    pub max_batch_size: usize,
    pub dynamic_batching: Option<DynamicBatchConfig>,
    pub instance_groups: Vec<InstanceGroupSpec>,
    pub default_model_filename: String,
    pub max_queue_size: usize,
    pub default_timeout_ms: u64,
    pub share_weights: bool,
    pub parameters: BTreeMap<String, String>,
}
