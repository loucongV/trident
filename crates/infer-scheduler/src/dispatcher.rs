use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use infer_core::{
    InferError, ModelInstance, ModelMetadata, ModelMetrics, RequestInputs, WarmupPlan,
};
use parking_lot::Mutex;
use tokio::sync::{mpsc, oneshot, Semaphore};
use tokio::task::JoinHandle as TokioJoinHandle;
use tracing::{info, warn};

use crate::batcher::{BatcherCounters, BatcherLoop};
use crate::task::InferTask;
use crate::worker::spawn_instance_worker;

pub use crate::task::InferResponse;

/// 调度器实时统计快照（供测试与 `/metrics` 使用）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatcherStats {
    pub active_workers: usize,
    pub rejected_queue_full: u64,
    pub dropped_expired: u64,
    pub dropped_cancelled: u64,
    pub batches_dispatched: u64,
    pub samples_dispatched: u64,
}

/// 单个模型版本的调度门面：管理有界队列、Dynamic Batcher 与独占 OS Worker 线程池
pub struct ModelDispatcher {
    metadata: Arc<ModelMetadata>,
    accepting: AtomicBool,
    active_workers: Arc<AtomicUsize>,
    counters: Arc<BatcherCounters>,
    metrics: Option<Arc<ModelMetrics>>,
    /// 停机时通过 `take()` 关闭发送端，触发 Batcher 排空队列并关闭下游 Worker 通道
    queue_tx: Mutex<Option<mpsc::Sender<InferTask>>>,
    batcher_handle: Mutex<Option<TokioJoinHandle<()>>>,
    worker_handles: Mutex<Vec<JoinHandle<()>>>,
}

impl ModelDispatcher {
    /// 启动该模型版本的全部专属 OS Worker 线程及异步 Batcher 协程
    pub fn start(
        metadata: ModelMetadata,
        instances: Vec<Box<dyn ModelInstance>>,
    ) -> Result<Self, InferError> {
        Self::start_with_metrics(metadata, instances, None)
    }

    /// 带 Prometheus 指标句柄启动模型调度器（不执行预热）
    pub fn start_with_metrics(
        metadata: ModelMetadata,
        instances: Vec<Box<dyn ModelInstance>>,
        metrics: Option<Arc<ModelMetrics>>,
    ) -> Result<Self, InferError> {
        Self::start_with_warmup(
            metadata,
            instances,
            metrics,
            Arc::new(WarmupPlan::default()),
        )
    }

    /// 带 Prometheus 指标与启动预热计划启动模型调度器（所有 Worker 预热完成后才返回 Ready）
    pub fn start_with_warmup(
        metadata: ModelMetadata,
        instances: Vec<Box<dyn ModelInstance>>,
        metrics: Option<Arc<ModelMetrics>>,
        warmup_plan: Arc<WarmupPlan>,
    ) -> Result<Self, InferError> {
        if instances.is_empty() {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' must have at least one instance",
                metadata.name
            )));
        }

        let metadata = Arc::new(metadata);
        let worker_count = instances.len();
        let (queue_tx, queue_rx) = mpsc::channel::<InferTask>(metadata.max_queue_size);
        let (batch_tx, batch_rx) = crossbeam_channel::unbounded();
        let total_pipeline_slots: usize = instances
            .iter()
            .map(|inst| inst.pipeline_slots().max(1))
            .sum();
        // 在途批次数上限与后端真实流水槽位对齐：双缓冲后端为 worker_count * 2，
        // 单槽同步后端为 worker_count，避免 Worker 忙碌时提前封出半满小批滞留在下游通道
        let inflight_sem = Arc::new(Semaphore::new(total_pipeline_slots));
        let counters = Arc::new(BatcherCounters::default());
        let active_workers = Arc::new(AtomicUsize::new(0));

        let mut worker_handles = Vec::with_capacity(worker_count);
        for (idx, instance) in instances.into_iter().enumerate() {
            match spawn_instance_worker(
                metadata.name.clone(),
                idx,
                instance,
                Arc::clone(&metadata),
                batch_rx.clone(),
                Arc::clone(&counters),
                metrics.clone(),
                Arc::clone(&active_workers),
                Arc::clone(&warmup_plan),
            ) {
                Ok(h) => worker_handles.push(h),
                Err(err) => {
                    // 任一实例初始化失败时，关闭通道回收已启动线程，防止线程与设备资源泄漏
                    drop(batch_tx);
                    drop(batch_rx);
                    for h in worker_handles {
                        let _ = h.join();
                    }
                    return Err(err);
                }
            }
        }
        // 主线程不持有 receiver，仅由各个 Worker 线程持有
        drop(batch_rx);

        let batcher = BatcherLoop::new(
            Arc::clone(&metadata),
            queue_rx,
            batch_tx,
            inflight_sem,
            Arc::clone(&counters),
            metrics.clone(),
        );
        let batcher_handle = tokio::spawn(batcher.run());

        Ok(Self {
            metadata,
            accepting: AtomicBool::new(true),
            active_workers,
            counters,
            metrics,
            queue_tx: Mutex::new(Some(queue_tx)),
            batcher_handle: Mutex::new(Some(batcher_handle)),
            worker_handles: Mutex::new(worker_handles),
        })
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    pub fn is_ready(&self) -> bool {
        self.accepting.load(Ordering::Acquire) && self.active_workers.load(Ordering::Acquire) > 0
    }

    pub fn stats(&self) -> DispatcherStats {
        DispatcherStats {
            active_workers: self.active_workers.load(Ordering::Acquire),
            rejected_queue_full: self.counters.rejected_queue_full.load(Ordering::Relaxed),
            dropped_expired: self.counters.dropped_expired.load(Ordering::Relaxed),
            dropped_cancelled: self.counters.dropped_cancelled.load(Ordering::Relaxed),
            batches_dispatched: self.counters.batches_dispatched.load(Ordering::Relaxed),
            samples_dispatched: self.counters.samples_dispatched.load(Ordering::Relaxed),
        }
    }

    /// 异步提交推理请求：满队立刻返回 `InferError::QueueFull`，不阻塞调用方
    pub async fn infer(
        &self,
        inputs: RequestInputs,
        deadline: Instant,
    ) -> Result<InferResponse, InferError> {
        if !self.is_ready() {
            return Err(InferError::ModelNotReady(self.metadata.name.clone()));
        }
        let now = Instant::now();
        if now >= deadline {
            self.counters
                .dropped_expired
                .fetch_add(1, Ordering::Relaxed);
            if let Some(ref m) = self.metrics {
                m.dropped_expired.fetch_add(1, Ordering::Relaxed);
            }
            return Err(InferError::DeadlineExceeded);
        }

        let tx = {
            let guard = self.queue_tx.lock();
            guard.clone()
        }
        .ok_or_else(|| InferError::ModelNotReady(self.metadata.name.clone()))?;

        let (resp_tx, resp_rx) = oneshot::channel();
        let task = InferTask {
            inputs,
            enqueued_at: now,
            deadline,
            resp_tx,
        };

        match tx.try_send(task) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.counters
                    .rejected_queue_full
                    .fetch_add(1, Ordering::Relaxed);
                if let Some(ref m) = self.metrics {
                    m.rejected_queue_full.fetch_add(1, Ordering::Relaxed);
                }
                return Err(InferError::QueueFull(self.metadata.name.clone()));
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(InferError::ModelNotReady(self.metadata.name.clone()));
            }
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(remaining, resp_rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(InferError::ModelNotReady(format!(
                "model '{}' aborted request during shutdown",
                self.metadata.name
            ))),
            Err(_) => Err(InferError::DeadlineExceeded),
        }
    }

    /// 优雅停机：立刻停止接新请求，等待在途批次完成并 join 所有实例 OS 线程
    pub async fn shutdown(&self, timeout: Duration) {
        self.accepting.store(false, Ordering::Release);
        // Drop queue_tx 以通知 Batcher 排空现有队列后退出，进而关闭 crossbeam 通道通知 Worker 退出
        let _ = self.queue_tx.lock().take();

        let batcher_handle = self.batcher_handle.lock().take();
        let worker_handles = std::mem::take(&mut *self.worker_handles.lock());

        let deadline = Instant::now() + timeout;
        if let Some(handle) = batcher_handle {
            let rem = deadline.saturating_duration_since(Instant::now());
            if tokio::time::timeout(rem, handle).await.is_err() {
                warn!(
                    model = %self.metadata.name,
                    "timed out waiting for batcher to drain during shutdown"
                );
            }
        }

        let rem = deadline.saturating_duration_since(Instant::now());
        let join_fut = tokio::task::spawn_blocking(move || {
            for handle in worker_handles {
                let _ = handle.join();
            }
        });

        match tokio::time::timeout(rem, join_fut).await {
            Ok(_) => info!(model = %self.metadata.name, "model dispatcher shutdown complete"),
            Err(_) => warn!(
                model = %self.metadata.name,
                "timed out waiting for worker threads during shutdown"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use bytes::Bytes;
    use infer_core::{
        BatchInput, BatchOutput, DataType, DynamicBatchConfig, InferError, InstanceGroupSpec,
        InstanceKind, ModelInstance, ModelMetadata, RequestInputs, TensorBuf, TensorDesc,
    };

    use super::ModelDispatcher;

    struct TestEchoInstance {
        delay: Duration,
        fail_first: Arc<AtomicUsize>,
        recoverable_fail: bool,
        resets: Arc<AtomicUsize>,
        shutdowns: Arc<AtomicUsize>,
    }

    impl ModelInstance for TestEchoInstance {
        fn init_on_thread(&mut self) -> Result<(), InferError> {
            Ok(())
        }

        fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError> {
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            if self.fail_first.load(Ordering::Acquire) > 0 {
                self.fail_first.fetch_sub(1, Ordering::AcqRel);
                return Err(InferError::Backend {
                    message: "injected failure".into(),
                    recoverable: self.recoverable_fail,
                });
            }

            // 按顺序拼接所有请求的输入字节作为输出，验证拆包不错位
            let mut merged = Vec::new();
            for req in &batch.requests {
                merged.extend_from_slice(&req.tensors[0].data);
            }
            Ok(BatchOutput {
                tensors: vec![TensorBuf {
                    dtype: DataType::Fp32,
                    shape: vec![batch.total_batch as i64, 1],
                    data: Bytes::from(merged).into(),
                }],
            })
        }

        fn reset_on_thread(&mut self) -> Result<(), InferError> {
            self.resets.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }

        fn shutdown_on_thread(&mut self) {
            self.shutdowns.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn sample_metadata(max_batch_size: usize, max_queue_size: usize, delay_us: u64) -> ModelMetadata {
        ModelMetadata {
            name: "test_model".into(),
            version: "1".into(),
            backend: "mock".into(),
            max_batch_size,
            inputs: vec![TensorDesc {
                name: "input".into(),
                dtype: DataType::Fp32,
                dims: vec![1],
            }],
            outputs: vec![TensorDesc {
                name: "output".into(),
                dtype: DataType::Fp32,
                dims: vec![1],
            }],
            dynamic_batching: (max_batch_size > 0).then(|| DynamicBatchConfig {
                preferred_batch_sizes: vec![1, max_batch_size],
                max_queue_delay_us: delay_us,
                eager_dispatch_when_idle: false,
            }),
            instance_groups: vec![InstanceGroupSpec {
                kind: InstanceKind::Cpu,
                count: 1,
                device_ids: vec![0],
            }],
            default_model_filename: "model.om".into(),
            max_queue_size,
            default_timeout_ms: 5000,
            parameters: BTreeMap::new(),
        }
    }

    fn make_req(values: &[f32]) -> RequestInputs {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        RequestInputs {
            batch_size: values.len(),
            tensors: vec![TensorBuf {
                dtype: DataType::Fp32,
                shape: vec![values.len() as i64, 1],
                data: Bytes::from(bytes).into(),
            }],
        }
    }

    fn decode_f32(buf: &TensorBuf) -> Vec<f32> {
        buf.data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }

    #[tokio::test]
    async fn dynamic_batching_combines_and_splits_without_mismatch() {
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let inst = Box::new(TestEchoInstance {
            delay: Duration::from_millis(5),
            fail_first: Arc::new(AtomicUsize::new(0)),
            recoverable_fail: true,
            resets: Arc::new(AtomicUsize::new(0)),
            shutdowns: Arc::clone(&shutdowns),
        });
        let dispatcher = Arc::new(
            ModelDispatcher::start(sample_metadata(2, 16, 40_000), vec![inst]).unwrap(),
        );

        let d1 = Arc::clone(&dispatcher);
        let d2 = Arc::clone(&dispatcher);
        let deadline = Instant::now() + Duration::from_secs(2);
        let (r1, r2) = tokio::join!(
            d1.infer(make_req(&[11.5]), deadline),
            d2.infer(make_req(&[22.5]), deadline),
        );

        assert_eq!(decode_f32(&r1.unwrap().tensors[0]), vec![11.5]);
        assert_eq!(decode_f32(&r2.unwrap().tensors[0]), vec![22.5]);
        let stats = dispatcher.stats();
        assert_eq!(stats.samples_dispatched, 2);
        assert_eq!(stats.batches_dispatched, 1);

        dispatcher.shutdown(Duration::from_secs(2)).await;
        assert_eq!(shutdowns.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn peek_before_pop_flushes_when_next_request_exceeds_max_batch() {
        let inst = Box::new(TestEchoInstance {
            delay: Duration::from_millis(5),
            fail_first: Arc::new(AtomicUsize::new(0)),
            recoverable_fail: true,
            resets: Arc::new(AtomicUsize::new(0)),
            shutdowns: Arc::new(AtomicUsize::new(0)),
        });
        let dispatcher = Arc::new(
            ModelDispatcher::start(sample_metadata(2, 16, 50_000), vec![inst]).unwrap(),
        );

        // 请求 1 (batch=1) + 请求 2 (batch=2)，max_batch_size=2：不能合并，必须拆成两批都成功返回
        let deadline = Instant::now() + Duration::from_secs(2);
        let (r1, r2) = tokio::join!(
            dispatcher.infer(make_req(&[1.0]), deadline),
            dispatcher.infer(make_req(&[2.0, 3.0]), deadline),
        );

        assert_eq!(decode_f32(&r1.unwrap().tensors[0]), vec![1.0]);
        assert_eq!(decode_f32(&r2.unwrap().tensors[0]), vec![2.0, 3.0]);
        assert_eq!(dispatcher.stats().batches_dispatched, 2);

        dispatcher.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn queue_full_fails_fast_and_unrecoverable_error_triggers_reset() {
        let resets = Arc::new(AtomicUsize::new(0));
        let inst = Box::new(TestEchoInstance {
            delay: Duration::from_millis(30),
            fail_first: Arc::new(AtomicUsize::new(1)),
            recoverable_fail: false,
            resets: Arc::clone(&resets),
            shutdowns: Arc::new(AtomicUsize::new(0)),
        });
        // max_queue_size = 1，模拟满队快失败
        let dispatcher = Arc::new(
            ModelDispatcher::start(sample_metadata(1, 1, 0), vec![inst]).unwrap(),
        );

        let deadline = Instant::now() + Duration::from_secs(2);
        // 首次触发不可恢复失败 -> 触发 reset_on_thread
        let first_err = dispatcher.infer(make_req(&[9.0]), deadline).await.unwrap_err();
        assert!(matches!(first_err, InferError::Backend { recoverable: false, .. }));
        assert_eq!(resets.load(Ordering::Acquire), 1);

        // 重置后恢复正常
        let ok_res = dispatcher.infer(make_req(&[7.0]), deadline).await.unwrap();
        assert_eq!(decode_f32(&ok_res.tensors[0]), vec![7.0]);

        // 并发灌入 8 个请求，队列容量为 1 + 并发配额 2，必然出现 QueueFull
        let mut futs = Vec::new();
        for i in 0..8 {
            let d = Arc::clone(&dispatcher);
            futs.push(tokio::spawn(async move {
                d.infer(make_req(&[i as f32]), Instant::now() + Duration::from_secs(2))
                    .await
            }));
        }
        let mut queue_full_hits = 0usize;
        for f in futs {
            if matches!(f.await.unwrap(), Err(InferError::QueueFull(_))) {
                queue_full_hits += 1;
            }
        }
        assert!(queue_full_hits > 0, "expected fast-fail QueueFull under burst");

        dispatcher.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn expired_and_cancelled_requests_are_dropped_before_execution() {
        let inst = Box::new(TestEchoInstance {
            delay: Duration::from_millis(60),
            fail_first: Arc::new(AtomicUsize::new(0)),
            recoverable_fail: true,
            resets: Arc::new(AtomicUsize::new(0)),
            shutdowns: Arc::new(AtomicUsize::new(0)),
        });
        let dispatcher = Arc::new(
            ModelDispatcher::start(sample_metadata(2, 16, 20_000), vec![inst]).unwrap(),
        );

        // 已经过期的请求立刻失败且绝不计入已执行样本
        let expired_err = dispatcher
            .infer(make_req(&[1.0]), Instant::now() - Duration::from_millis(1))
            .await
            .unwrap_err();
        assert!(matches!(expired_err, InferError::DeadlineExceeded));

        // 发起请求并在 5ms 后主动 drop Future 模拟客户端断连取消
        let d_cancel = Arc::clone(&dispatcher);
        let cancel_handle = tokio::spawn(async move {
            let _ = d_cancel
                .infer(make_req(&[2.0]), Instant::now() + Duration::from_secs(2))
                .await;
        });
        tokio::time::sleep(Duration::from_millis(2)).await;
        cancel_handle.abort();
        let _ = cancel_handle.await;

        // 等攒批窗口自然走完，确认被取消请求被拦截丢弃而非送去执行
        tokio::time::sleep(Duration::from_millis(40)).await;
        let stats = dispatcher.stats();
        assert_eq!(stats.samples_dispatched, 0);
        assert!(stats.dropped_expired >= 1);

        dispatcher.shutdown(Duration::from_secs(2)).await;
    }

    struct TestPipelinedInstance {
        slots: [Option<Vec<u8>>; 2],
        active_in_flight: usize,
        max_concurrent_slots: Arc<AtomicUsize>,
    }

    impl ModelInstance for TestPipelinedInstance {
        fn init_on_thread(&mut self) -> Result<(), InferError> {
            Ok(())
        }

        fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError> {
            let sub = self.submit_batch(0, batch)?;
            self.collect_batch(sub)
        }

        fn reset_on_thread(&mut self) -> Result<(), InferError> {
            self.slots = [None, None];
            self.active_in_flight = 0;
            Ok(())
        }

        fn shutdown_on_thread(&mut self) {}

        fn pipeline_slots(&self) -> usize {
            2
        }

        fn submit_batch(
            &mut self,
            slot_id: usize,
            batch: &BatchInput,
        ) -> Result<infer_core::SubmittedBatch, InferError> {
            let mut merged = Vec::new();
            for req in &batch.requests {
                merged.extend_from_slice(&req.tensors[0].data);
            }
            self.slots[slot_id] = Some(merged);
            self.active_in_flight += 1;
            self.max_concurrent_slots
                .fetch_max(self.active_in_flight, Ordering::AcqRel);
            // 留一点时间让后续请求先入队，确保双槽流水被触发
            std::thread::sleep(Duration::from_millis(10));
            Ok(infer_core::SubmittedBatch {
                slot_id,
                total_batch: batch.total_batch,
            })
        }

        fn collect_batch(
            &mut self,
            submitted: infer_core::SubmittedBatch,
        ) -> Result<BatchOutput, InferError> {
            self.active_in_flight = self.active_in_flight.saturating_sub(1);
            let data = self.slots[submitted.slot_id]
                .take()
                .expect("slot must contain submitted batch");
            Ok(BatchOutput {
                tensors: vec![TensorBuf {
                    dtype: DataType::Fp32,
                    shape: vec![submitted.total_batch as i64, 1],
                    data: Bytes::from(data).into(),
                }],
            })
        }
    }

    #[tokio::test]
    async fn double_buffered_pipeline_overlaps_two_slots_and_preserves_order() {
        let max_slots = Arc::new(AtomicUsize::new(0));
        let inst = Box::new(TestPipelinedInstance {
            slots: [None, None],
            active_in_flight: 0,
            max_concurrent_slots: Arc::clone(&max_slots),
        });
        // max_batch_size=1，连续并发提交 4 个请求 -> 必须触发 2 个槽位同时在途流水
        let dispatcher = Arc::new(
            ModelDispatcher::start(sample_metadata(1, 16, 0), vec![inst]).unwrap(),
        );

        let deadline = Instant::now() + Duration::from_secs(3);
        let mut futs = Vec::new();
        for i in 0..4 {
            let d = Arc::clone(&dispatcher);
            futs.push(tokio::spawn(async move {
                let res = d.infer(make_req(&[(i + 1) as f32 * 10.0]), deadline).await.unwrap();
                decode_f32(&res.tensors[0])
            }));
        }

        for (i, f) in futs.into_iter().enumerate() {
            assert_eq!(f.await.unwrap(), vec![(i + 1) as f32 * 10.0]);
        }
        assert_eq!(
            max_slots.load(Ordering::Acquire),
            2,
            "expected double-buffered worker to overlap 2 slots in flight"
        );

        dispatcher.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn pull_based_batching_absorbs_backlog_at_zero_delay() {
        let inst = Box::new(TestEchoInstance {
            delay: Duration::from_millis(25),
            fail_first: Arc::new(AtomicUsize::new(0)),
            recoverable_fail: true,
            resets: Arc::new(AtomicUsize::new(0)),
            shutdowns: Arc::new(AtomicUsize::new(0)),
        });
        // max_batch_size=8，delay=0，单槽实例：首个请求占住 Worker 期间积压的 8 个请求应在释放配额后合为 1 整批
        let dispatcher = Arc::new(
            ModelDispatcher::start(sample_metadata(8, 32, 0), vec![inst]).unwrap(),
        );
        let deadline = Instant::now() + Duration::from_secs(3);

        // 先发射 1 个请求占满 Worker（25ms）
        let d0 = Arc::clone(&dispatcher);
        let first = tokio::spawn(async move {
            d0.infer(make_req(&[0.0]), deadline).await.unwrap()
        });
        tokio::time::sleep(Duration::from_millis(4)).await;

        // Worker 忙碌期间连续打入 8 个请求
        let mut rest = Vec::with_capacity(8);
        for i in 1..=8 {
            let d = Arc::clone(&dispatcher);
            rest.push(tokio::spawn(async move {
                let res = d.infer(make_req(&[i as f32]), deadline).await.unwrap();
                decode_f32(&res.tensors[0])[0]
            }));
        }

        let _ = first.await.unwrap();
        for (idx, h) in rest.into_iter().enumerate() {
            assert_eq!(h.await.unwrap(), (idx + 1) as f32);
        }

        let stats = dispatcher.stats();
        assert_eq!(stats.samples_dispatched, 9);
        // 理想情况下仅 2 个批次（第 1 批=1，第 2 批=8），绝不会提前封出碎片小批
        assert!(
            stats.batches_dispatched <= 3,
            "expected backlog to coalesce into full batch, got {} batches",
            stats.batches_dispatched
        );

        dispatcher.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn warmup_runs_on_every_worker_and_every_pipeline_slot_before_ready() {
        let slot_hits = Arc::new(AtomicUsize::new(0));

        struct CountingPipelinedInstance {
            slot_hits: Arc<AtomicUsize>,
            fail_warmup: bool,
        }

        impl ModelInstance for CountingPipelinedInstance {
            fn init_on_thread(&mut self) -> Result<(), InferError> {
                Ok(())
            }
            fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError> {
                let sub = self.submit_batch(0, batch)?;
                self.collect_batch(sub)
            }
            fn reset_on_thread(&mut self) -> Result<(), InferError> {
                Ok(())
            }
            fn shutdown_on_thread(&mut self) {}
            fn pipeline_slots(&self) -> usize {
                2
            }
            fn submit_batch(
                &mut self,
                slot_id: usize,
                batch: &BatchInput,
            ) -> Result<infer_core::SubmittedBatch, InferError> {
                if self.fail_warmup {
                    return Err(InferError::Backend {
                        message: "bad warmup input".into(),
                        recoverable: false,
                    });
                }
                self.slot_hits.fetch_add(1, Ordering::AcqRel);
                Ok(infer_core::SubmittedBatch {
                    slot_id,
                    total_batch: batch.total_batch,
                })
            }
            fn collect_batch(
                &mut self,
                submitted: infer_core::SubmittedBatch,
            ) -> Result<BatchOutput, InferError> {
                Ok(BatchOutput {
                    tensors: vec![TensorBuf {
                        dtype: DataType::Fp32,
                        shape: vec![submitted.total_batch as i64, 1],
                        data: Bytes::from(vec![0u8; submitted.total_batch * 4]).into(),
                    }],
                })
            }
        }

        let plan = Arc::new(infer_core::WarmupPlan {
            strict: true,
            samples: vec![infer_core::WarmupSample {
                name: "bs1".into(),
                count: 2,
                batch: BatchInput {
                    total_batch: 1,
                    requests: vec![make_req(&[0.0])],
                },
            }],
        });

        let instances: Vec<Box<dyn ModelInstance>> = vec![
            Box::new(CountingPipelinedInstance {
                slot_hits: Arc::clone(&slot_hits),
                fail_warmup: false,
            }),
            Box::new(CountingPipelinedInstance {
                slot_hits: Arc::clone(&slot_hits),
                fail_warmup: false,
            }),
        ];

        let dispatcher = ModelDispatcher::start_with_warmup(
            sample_metadata(2, 16, 0),
            instances,
            None,
            Arc::clone(&plan),
        )
        .unwrap();

        // 2 个 Worker × 2 个双缓冲槽位 × count=2 = 8 次预热全部在 start_with_warmup 返回前完成
        assert_eq!(slot_hits.load(Ordering::Acquire), 8);
        dispatcher.shutdown(Duration::from_secs(2)).await;

        // 严格模式预热失败时必须阻止模型就绪
        let bad_inst: Vec<Box<dyn ModelInstance>> = vec![Box::new(CountingPipelinedInstance {
            slot_hits: Arc::clone(&slot_hits),
            fail_warmup: true,
        })];
        let err = ModelDispatcher::start_with_warmup(
            sample_metadata(2, 16, 0),
            bad_inst,
            None,
            plan,
        )
        .err()
        .expect("strict warmup failure must reject startup");
        assert!(matches!(err, InferError::Backend { .. }));
    }
}
