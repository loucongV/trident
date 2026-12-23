use std::time::Instant;

use infer_core::{InferError, RequestInputs, TensorBuf};
use tokio::sync::{oneshot, OwnedSemaphorePermit};

/// 单条请求的推理结果（张量顺序对应 `ModelMetadata.outputs`）
#[derive(Debug, Clone)]
pub struct InferResponse {
    pub tensors: Vec<TensorBuf>,
}

/// 进入模型队列的单条推理任务
pub struct InferTask {
    pub inputs: RequestInputs,
    pub enqueued_at: Instant,
    pub deadline: Instant,
    pub resp_tx: oneshot::Sender<Result<InferResponse, InferError>>,
}

impl InferTask {
    pub fn is_cancelled(&self) -> bool {
        self.resp_tx.is_closed()
    }

    pub fn is_expired(&self, now: Instant) -> bool {
        now >= self.deadline
    }
}

/// 组批完成、等待 Worker OS 线程同步执行的批次
pub struct ExecBatch {
    pub tasks: Vec<InferTask>,
    pub total_batch: usize,
    /// 持有在途并发配额，Worker 执行完毕 Drop 后自动归还给 Batcher
    pub _inflight_permit: OwnedSemaphorePermit,
}
