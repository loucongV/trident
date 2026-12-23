use std::collections::BTreeMap;

use crate::TensorDesc;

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
