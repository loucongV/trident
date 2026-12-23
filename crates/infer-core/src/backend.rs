use std::path::Path;
use std::sync::Arc;

use crate::{BatchInput, BatchOutput, InferError, ModelLoadOptions, ModelMetadata};

/// 异步双缓冲流水线提交句柄
#[derive(Debug, Clone, Copy)]
pub struct SubmittedBatch {
    pub slot_id: usize,
    pub total_batch: usize,
}

/// 硬件后端顶层入口（进程级单例，如 `AscendBackend` / `MockBackend`）
pub trait ExecutionBackend: Send + Sync + 'static {
    fn name(&self) -> &'static str;

    /// 加载某模型在某逻辑设备上的只读权重与元信息（同卡多实例共享同一个 `LoadedModel`）
    fn load_model(
        &self,
        model_path: &Path,
        device_id: i32,
        options: &ModelLoadOptions,
    ) -> Result<Arc<dyn LoadedModel>, InferError>;
}

/// 单卡上的已加载模型句柄（持有共享只读权重与最终绑定后的元数据）
pub trait LoadedModel: Send + Sync + 'static {
    /// 已完成配置校验、位置映射、以及 ACL 隐藏张量过滤后的最终元数据
    fn metadata(&self) -> &ModelMetadata;

    /// 支持的动态 batch 档位；静态 batch 模型返回空切片
    fn supported_dynamic_batches(&self) -> &[usize];

    /// 创建执行实例句柄（真正的 Context/Stream 绑定在专属 OS 线程中调用 `init_on_thread` 完成）
    fn create_instance(&self, instance_id: usize) -> Result<Box<dyn ModelInstance>, InferError>;
}

/// 单个模型执行实例（独占 1 个 OS 线程，无需 `Sync`，仅在启动前 `Send` 至专属线程）
pub trait ModelInstance: Send + 'static {
    /// 在专属 OS 线程启动时调用一次（绑定 Context、创建 Stream/Dataset/PinnedBuffer）
    fn init_on_thread(&mut self) -> Result<(), InferError>;

    /// 同步执行一个完整批次（由所属 OS 线程串行调用，无需内部加锁）
    fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError>;

    /// 当底层发生不可恢复错误时，在同线程重建 Stream / Context / 模型句柄
    fn reset_on_thread(&mut self) -> Result<(), InferError>;

    /// 线程退出前在同线程有序释放底层资源（早于 `Drop`，保障线程亲和释放顺序）
    fn shutdown_on_thread(&mut self);

    /// 支持的双缓冲流水线槽位数；默认 `1`（退化为同步 `execute`），双缓冲后端返回 `2`
    fn pipeline_slots(&self) -> usize {
        1
    }

    /// 异步提交整批至指定槽位（仅在 `pipeline_slots() > 1` 时由调度器调用）
    fn submit_batch(
        &mut self,
        _slot_id: usize,
        _batch: &BatchInput,
    ) -> Result<SubmittedBatch, InferError> {
        Err(InferError::Internal(
            "pipelined submit_batch not supported by this backend".into(),
        ))
    }

    /// 同步等待指定槽位执行完成并取回输出（仅在 `pipeline_slots() > 1` 时由调度器调用）
    fn collect_batch(&mut self, _submitted: SubmittedBatch) -> Result<BatchOutput, InferError> {
        Err(InferError::Internal(
            "pipelined collect_batch not supported by this backend".into(),
        ))
    }
}
