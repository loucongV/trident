use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::Sender as CbSender;
use infer_core::{DynamicBatchConfig, InferError, ModelMetadata, ModelMetrics};
use tokio::sync::{mpsc, Semaphore};
use tracing::{debug, warn};

use crate::task::{ExecBatch, InferTask};

/// Batcher 共享可观测计数
#[derive(Debug, Default)]
pub struct BatcherCounters {
    pub rejected_queue_full: AtomicU64,
    pub dropped_expired: AtomicU64,
    pub dropped_cancelled: AtomicU64,
    pub batches_dispatched: AtomicU64,
    pub samples_dispatched: AtomicU64,
    pub idle_workers: AtomicUsize,
}

pub struct BatcherLoop {
    metadata: Arc<ModelMetadata>,
    queue_rx: mpsc::Receiver<InferTask>,
    batch_tx: CbSender<ExecBatch>,
    inflight_sem: Arc<Semaphore>,
    counters: Arc<BatcherCounters>,
    metrics: Option<Arc<ModelMetrics>>,
    /// 当队头任务合入当前批会超过 `max_batch_size` 时，暂存于此供下一批优先消费
    pending_head: Option<InferTask>,
}

impl BatcherLoop {
    pub fn new(
        metadata: Arc<ModelMetadata>,
        queue_rx: mpsc::Receiver<InferTask>,
        batch_tx: CbSender<ExecBatch>,
        inflight_sem: Arc<Semaphore>,
        counters: Arc<BatcherCounters>,
        metrics: Option<Arc<ModelMetrics>>,
    ) -> Self {
        Self {
            metadata,
            queue_rx,
            batch_tx,
            inflight_sem,
            counters,
            metrics,
            pending_head: None,
        }
    }

    pub async fn run(mut self) {
        let model_name = self.metadata.name.clone();
        loop {
            let Some(first) = self.next_live_task().await else {
                debug!(model = %model_name, "batcher queue closed, exiting");
                break;
            };

            // 先等待真实可用的 Worker 流水槽位（pull-based），再从队列捞满已积压请求；
            // 避免 max_queue_delay_us = 0 时在 GPU 忙碌期间提前封出半满小批干等信号量
            let permit = match self.inflight_sem.clone().acquire_owned().await {
                Ok(p) => p,
                Err(_) => {
                    fail_tasks(
                        vec![first],
                        InferError::ModelNotReady(format!("model '{}' is shutting down", model_name)),
                    );
                    break;
                }
            };

            // 等待配额期间队头任务可能已过期或被客户端取消，先检查再决定是否进入攒批
            let Some(first) = self.check_task_alive(first, Instant::now()) else {
                drop(permit);
                continue;
            };

            let tasks = match (
                &self.metadata.dynamic_batching,
                self.metadata.max_batch_size,
            ) {
                (Some(db_cfg), max_bs) if max_bs > 0 => {
                    self.collect_dynamic_batch(first, max_bs, db_cfg.clone())
                        .await
                }
                // 与 Triton 默认调度语义对齐：max_batch_size > 1 且未显式配置 dynamic_batching 时，
                // 仅零等待贪心吸纳队列中已积压请求（max_queue_delay_us = 0），零额外首包延迟。
                (None, max_bs) if max_bs > 1 => {
                    self.collect_dynamic_batch(
                        first,
                        max_bs,
                        DynamicBatchConfig {
                            preferred_batch_sizes: vec![],
                            max_queue_delay_us: 0,
                            eager_dispatch_when_idle: true,
                        },
                    )
                    .await
                }
                _ => vec![first],
            };

            if tasks.is_empty() {
                drop(permit);
                continue;
            }

            // 攒批窗口结束后再做一次过期/取消剔除，杜绝把等待期间已超时的请求送入后端
            let (live_tasks, live_batch) = self.filter_live(tasks);
            if live_tasks.is_empty() {
                drop(permit);
                continue;
            }

            self.counters
                .batches_dispatched
                .fetch_add(1, Ordering::Relaxed);
            self.counters
                .samples_dispatched
                .fetch_add(live_batch as u64, Ordering::Relaxed);

            let exec_batch = ExecBatch {
                tasks: live_tasks,
                total_batch: live_batch,
                _inflight_permit: permit,
            };

            if let Err(err) = self.batch_tx.send(exec_batch) {
                warn!(model = %model_name, "all worker threads exited, failing pending batch");
                fail_tasks(
                    err.0.tasks,
                    InferError::ModelNotReady(format!("model '{}' workers unavailable", model_name)),
                );
                break;
            }
        }
    }

    /// 阻塞等待下一条未过期且未取消的任务
    async fn next_live_task(&mut self) -> Option<InferTask> {
        loop {
            let candidate = if let Some(head) = self.pending_head.take() {
                head
            } else {
                self.queue_rx.recv().await?
            };

            if let Some(live) = self.check_task_alive(candidate, Instant::now()) {
                return Some(live);
            }
        }
    }

    /// 按 Triton Dynamic Batching 语义聚合一个批次（含 peek 防超容与截止时间约束）
    async fn collect_dynamic_batch(
        &mut self,
        first: InferTask,
        max_batch_size: usize,
        cfg: DynamicBatchConfig,
    ) -> Vec<InferTask> {
        let mut cur_batch = first.inputs.batch_size;
        let first_deadline = first.deadline;
        let mut tasks = vec![first];

        let target_max = cfg
            .preferred_batch_sizes
            .iter()
            .copied()
            .max()
            .map(|p| p.min(max_batch_size))
            .unwrap_or(max_batch_size);

        if cur_batch >= target_max || cur_batch >= max_batch_size {
            return tasks;
        }

        // 先非阻塞吃掉已经排在队列里的请求，保证高并发下零等待直接满批
        if self.drain_ready_tasks(&mut tasks, &mut cur_batch, max_batch_size, target_max) {
            return tasks;
        }

        // 低并发首包优化：开启 eager_dispatch_when_idle 且有空闲实例且队列已空时立即发射
        if cfg.eager_dispatch_when_idle
            && self.counters.idle_workers.load(Ordering::Acquire) > 0
        {
            return tasks;
        }

        if cfg.max_queue_delay_us == 0 {
            return tasks;
        }

        let delay_deadline = Instant::now() + Duration::from_micros(cfg.max_queue_delay_us);
        // 攒批等待窗口绝不能超过队头请求自身的 deadline
        let wait_until = delay_deadline.min(first_deadline);
        let sleep = tokio::time::sleep_until(tokio::time::Instant::from_std(wait_until));
        tokio::pin!(sleep);

        loop {
            if cur_batch >= target_max || cur_batch >= max_batch_size {
                break;
            }

            tokio::select! {
                biased;
                maybe_next = self.queue_rx.recv() => {
                    let Some(candidate) = maybe_next else {
                        break;
                    };
                    let Some(task) = self.check_task_alive(candidate, Instant::now()) else {
                        continue;
                    };
                    if cur_batch + task.inputs.batch_size > max_batch_size {
                        // 队头超容：暂存供下一批优先消费，立即发射当前已攒批次
                        self.pending_head = Some(task);
                        break;
                    }
                    cur_batch += task.inputs.batch_size;
                    tasks.push(task);
                }
                _ = &mut sleep => {
                    break;
                }
            }
        }

        tasks
    }

    /// 非阻塞贪心吸纳队列中已有任务；返回 `true` 表示已满足发射条件（满批或遇到超容队头）
    fn drain_ready_tasks(
        &mut self,
        tasks: &mut Vec<InferTask>,
        cur_batch: &mut usize,
        max_batch_size: usize,
        target_max: usize,
    ) -> bool {
        while *cur_batch < target_max && *cur_batch < max_batch_size {
            let candidate = if let Some(head) = self.pending_head.take() {
                head
            } else {
                match self.queue_rx.try_recv() {
                    Ok(t) => t,
                    Err(_) => return false,
                }
            };

            let Some(task) = self.check_task_alive(candidate, Instant::now()) else {
                continue;
            };

            if *cur_batch + task.inputs.batch_size > max_batch_size {
                self.pending_head = Some(task);
                return true;
            }

            *cur_batch += task.inputs.batch_size;
            tasks.push(task);
        }
        true
    }

    fn filter_live(&self, tasks: Vec<InferTask>) -> (Vec<InferTask>, usize) {
        let now = Instant::now();
        let mut live = Vec::with_capacity(tasks.len());
        let mut total = 0;
        for task in tasks {
            if let Some(t) = self.check_task_alive(task, now) {
                total += t.inputs.batch_size;
                live.push(t);
            }
        }
        (live, total)
    }

    fn check_task_alive(&self, task: InferTask, now: Instant) -> Option<InferTask> {
        if task.is_cancelled() {
            self.counters
                .dropped_cancelled
                .fetch_add(1, Ordering::Relaxed);
            if let Some(ref m) = self.metrics {
                m.dropped_cancelled.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        if task.is_expired(now) {
            self.counters
                .dropped_expired
                .fetch_add(1, Ordering::Relaxed);
            if let Some(ref m) = self.metrics {
                m.dropped_expired.fetch_add(1, Ordering::Relaxed);
            }
            let _ = task.resp_tx.send(Err(InferError::DeadlineExceeded));
            return None;
        }
        Some(task)
    }
}

fn fail_tasks(tasks: Vec<InferTask>, err: InferError) {
    let msg = err.to_string();
    for task in tasks {
        let _ = task.resp_tx.send(Err(InferError::ModelNotReady(msg.clone())));
    }
}
