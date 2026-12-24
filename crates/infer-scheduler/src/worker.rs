use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crossbeam_channel::{Receiver as CbReceiver, TryRecvError};
use infer_core::{
    BatchInput, BatchOutput, InferError, ModelInstance, ModelMetadata, ModelMetrics,
    SubmittedBatch, TensorBuf, WarmupPlan,
};
use tokio::sync::{oneshot, OwnedSemaphorePermit};
use tracing::{error, info, warn};

use crate::batcher::BatcherCounters;
use crate::task::{ExecBatch, InferResponse};

const MAX_CONSECUTIVE_ERRORS: usize = 3;

/// 拆包后待执行的纯净批次（按值 move，热路径零 `RequestInputs` clone 分配）
struct PreparedBatch {
    batch_input: BatchInput,
    request_batches: Vec<usize>,
    resp_txs: Vec<oneshot::Sender<Result<InferResponse, InferError>>>,
    _inflight_permit: OwnedSemaphorePermit,
}

/// 已经提交至后端某个双缓冲槽位、正在硬件上异步执行的批次
struct InFlightSlot {
    submitted: SubmittedBatch,
    submitted_at: Instant,
    request_batches: Vec<usize>,
    resp_txs: Vec<oneshot::Sender<Result<InferResponse, InferError>>>,
    _inflight_permit: OwnedSemaphorePermit,
}

/// 启动独占 OS 线程运行单个 `ModelInstance`，并在 `init_on_thread` 完成后同步返回启动结果
#[allow(clippy::too_many_arguments)]
pub fn spawn_instance_worker(
    model_name: String,
    worker_idx: usize,
    mut instance: Box<dyn ModelInstance>,
    metadata: Arc<ModelMetadata>,
    batch_rx: CbReceiver<ExecBatch>,
    counters: Arc<BatcherCounters>,
    metrics: Option<Arc<ModelMetrics>>,
    active_workers: Arc<AtomicUsize>,
    warmup_plan: Arc<WarmupPlan>,
) -> Result<JoinHandle<()>, InferError> {
    let thread_name = format!("infer-{}-w{}", model_name, worker_idx);
    let (init_tx, init_rx) = crossbeam_channel::bounded::<Result<(), InferError>>(1);

    let handle = thread::Builder::new()
        .name(thread_name.clone())
        .spawn(move || {
            if let Err(err) = instance.init_on_thread() {
                error!(
                    model = %model_name,
                    worker = worker_idx,
                    error = %err,
                    "model instance init_on_thread failed"
                );
                let _ = init_tx.send(Err(err));
                return;
            }

            // 在向主线程宣告 Ready 之前，按当前实例（及双缓冲全槽位）执行用户配置的预热
            if !warmup_plan.is_empty() {
                if let Err(err) =
                    run_worker_warmup(&model_name, worker_idx, instance.as_mut(), &warmup_plan)
                {
                    error!(
                        model = %model_name,
                        worker = worker_idx,
                        error = %err,
                        "model instance warmup failed"
                    );
                    instance.shutdown_on_thread();
                    let _ = init_tx.send(Err(err));
                    return;
                }
            }

            active_workers.fetch_add(1, Ordering::AcqRel);
            let _ = init_tx.send(Ok(()));
            info!(
                model = %model_name,
                worker = worker_idx,
                pipeline_slots = instance.pipeline_slots(),
                "model worker thread ready"
            );

            if instance.pipeline_slots() >= 2 {
                run_pipelined_worker_loop(
                    &model_name,
                    worker_idx,
                    instance.as_mut(),
                    &metadata,
                    &batch_rx,
                    &counters,
                    metrics.as_deref(),
                );
            } else {
                run_sync_worker_loop(
                    &model_name,
                    worker_idx,
                    instance.as_mut(),
                    &metadata,
                    &batch_rx,
                    &counters,
                    metrics.as_deref(),
                );
            }

            instance.shutdown_on_thread();
            active_workers.fetch_sub(1, Ordering::AcqRel);
            info!(model = %model_name, worker = worker_idx, "model worker thread exited cleanly");
        })
        .map_err(|e| {
            InferError::Internal(format!(
                "failed to spawn worker thread '{}': {}",
                thread_name, e
            ))
        })?;

    match init_rx.recv() {
        Ok(Ok(())) => Ok(handle),
        Ok(Err(err)) => {
            let _ = handle.join();
            Err(err)
        }
        Err(_) => {
            let _ = handle.join();
            Err(InferError::Internal(format!(
                "worker thread '{}' terminated unexpectedly during init",
                thread_name
            )))
        }
    }
}

/// 逐槽位执行启动预热（保证 `count >= 2` 与双缓冲 `slot 0/1` 的 CUDA Graph / cuDNN 搜索全部热态就绪）
fn run_worker_warmup(
    model_name: &str,
    worker_idx: usize,
    instance: &mut dyn ModelInstance,
    plan: &WarmupPlan,
) -> Result<(), InferError> {
    let t0 = Instant::now();
    let slots = instance.pipeline_slots().max(1);
    let mut total_runs = 0usize;

    for sample in &plan.samples {
        for _ in 0..sample.count {
            if slots >= 2 {
                for slot_id in 0..slots {
                    let res = instance
                        .submit_batch(slot_id, &sample.batch)
                        .and_then(|sub| instance.collect_batch(sub));
                    if let Err(err) = res {
                        if plan.strict {
                            return Err(InferError::Backend {
                                message: format!(
                                    "model '{}' warmup '{}' (slot {}) failed: {}",
                                    model_name, sample.name, slot_id, err
                                ),
                                recoverable: false,
                            });
                        }
                        warn!(
                            model = %model_name,
                            worker = worker_idx,
                            warmup = %sample.name,
                            slot = slot_id,
                            error = %err,
                            "auto_warmup sample failed; skipping remaining warmup for this worker"
                        );
                        return Ok(());
                    }
                    total_runs += 1;
                }
            } else if let Err(err) = instance.execute(&sample.batch) {
                if plan.strict {
                    return Err(InferError::Backend {
                        message: format!(
                            "model '{}' warmup '{}' failed: {}",
                            model_name, sample.name, err
                        ),
                        recoverable: false,
                    });
                }
                warn!(
                    model = %model_name,
                    worker = worker_idx,
                    warmup = %sample.name,
                    error = %err,
                    "auto_warmup sample failed; skipping remaining warmup for this worker"
                );
                return Ok(());
            } else {
                total_runs += 1;
            }
        }
    }

    info!(
        model = %model_name,
        worker = worker_idx,
        samples = plan.samples.len(),
        runs = total_runs,
        slots,
        strict = plan.strict,
        elapsed_ms = format_args!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0),
        "model instance warmup completed"
    );
    Ok(())
}

/// 同步单槽位执行循环（用于 Mock 或无双缓冲后端）
fn run_sync_worker_loop(
    model_name: &str,
    worker_idx: usize,
    instance: &mut dyn ModelInstance,
    metadata: &ModelMetadata,
    batch_rx: &CbReceiver<ExecBatch>,
    counters: &BatcherCounters,
    metrics: Option<&ModelMetrics>,
) {
    let mut consecutive_errors: usize = 0;

    loop {
        counters.idle_workers.fetch_add(1, Ordering::AcqRel);
        let recv_res = batch_rx.recv();
        counters.idle_workers.fetch_sub(1, Ordering::AcqRel);

        let Ok(exec_batch) = recv_res else {
            break;
        };

        let Some(prepared) = prepare_live_batch(exec_batch, counters, metrics) else {
            continue;
        };

        let PreparedBatch {
            batch_input,
            request_batches,
            resp_txs,
            _inflight_permit: inflight_permit,
        } = prepared;
        let total_batch = batch_input.total_batch;
        let exec_start = Instant::now();
        let exec_res = instance.execute(&batch_input);
        // 推理完成立刻归还配额，让 Batcher 在本线程拆包回传与释放旧缓冲的同时并行组装下一批，消除批间气泡
        drop(inflight_permit);
        drop(batch_input);

        match exec_res {
            Ok(batch_output) => {
                if let Some(m) = metrics {
                    m.exec_duration.observe(exec_start.elapsed().as_secs_f64());
                }
                consecutive_errors = 0;
                dispatch_batch_output(
                    metadata,
                    resp_txs,
                    &request_batches,
                    total_batch,
                    batch_output,
                );
            }
            Err(err) => {
                if handle_execution_error(
                    model_name,
                    worker_idx,
                    instance,
                    metrics,
                    &mut consecutive_errors,
                    resp_txs,
                    err,
                ) {
                    break;
                }
            }
        }
    }
}

/// 双缓冲异步流水线循环（`pipeline_slots() >= 2`）：
/// 当 NPU 正在执行槽位 `slot` 时，CPU 提前抢占下一批并拼装进槽位 `1 - slot` 并异步下发，
/// 彻底消除批次间的 Host 拼装与拆包气泡；低并发队列空时立即回收当前槽位，零额外等待。
fn run_pipelined_worker_loop(
    model_name: &str,
    worker_idx: usize,
    instance: &mut dyn ModelInstance,
    metadata: &ModelMetadata,
    batch_rx: &CbReceiver<ExecBatch>,
    counters: &BatcherCounters,
    metrics: Option<&ModelMetrics>,
) {
    let mut consecutive_errors: usize = 0;
    let mut in_flight: Option<InFlightSlot> = None;
    let mut next_slot: usize = 0;
    let mut channel_closed = false;

    loop {
        // 1. 若当前无在途批，阻塞等待首个批次
        if in_flight.is_none() {
            if channel_closed {
                break;
            }
            counters.idle_workers.fetch_add(1, Ordering::AcqRel);
            let recv_res = batch_rx.recv();
            counters.idle_workers.fetch_sub(1, Ordering::AcqRel);

            let Ok(exec_batch) = recv_res else {
                break;
            };
            let Some(prepared) = prepare_live_batch(exec_batch, counters, metrics) else {
                continue;
            };

            let slot_id = next_slot;
            let submit_start = Instant::now();
            match instance.submit_batch(slot_id, &prepared.batch_input) {
                Ok(submitted) => {
                    next_slot ^= 1;
                    in_flight = Some(InFlightSlot {
                        submitted,
                        submitted_at: submit_start,
                        request_batches: prepared.request_batches,
                        resp_txs: prepared.resp_txs,
                        _inflight_permit: prepared._inflight_permit,
                    });
                }
                Err(err) => {
                    if handle_execution_error(
                        model_name,
                        worker_idx,
                        instance,
                        metrics,
                        &mut consecutive_errors,
                        prepared.resp_txs,
                        err,
                    ) {
                        break;
                    }
                    next_slot = 0;
                    continue;
                }
            }
        }

        // 2. 此时已有 1 个批次在 NPU 上执行；非阻塞探测下一批，有货立刻拼入另一槽位实现 CPU/NPU 重叠
        let mut second_flight: Option<InFlightSlot> = None;
        if !channel_closed {
            loop {
                match batch_rx.try_recv() {
                    Ok(next_exec) => {
                        let Some(prepared) = prepare_live_batch(next_exec, counters, metrics) else {
                            continue;
                        };
                        let slot_id = next_slot;
                        let submit_start = Instant::now();
                        match instance.submit_batch(slot_id, &prepared.batch_input) {
                            Ok(submitted) => {
                                next_slot ^= 1;
                                second_flight = Some(InFlightSlot {
                                    submitted,
                                    submitted_at: submit_start,
                                    request_batches: prepared.request_batches,
                                    resp_txs: prepared.resp_txs,
                                    _inflight_permit: prepared._inflight_permit,
                                });
                            }
                            Err(err) => {
                                // 提交第二批失败前先安全回收第一批，防止丢失在途请求响应
                                if let Some(first) = in_flight.take() {
                                    match instance.collect_batch(first.submitted) {
                                        Ok(out) => {
                                            dispatch_batch_output(
                                                metadata,
                                                first.resp_txs,
                                                &first.request_batches,
                                                first.submitted.total_batch,
                                                out,
                                            );
                                        }
                                        Err(collect_err) => {
                                            fail_txs(first.resp_txs, collect_err);
                                        }
                                    }
                                }
                                if handle_execution_error(
                                    model_name,
                                    worker_idx,
                                    instance,
                                    metrics,
                                    &mut consecutive_errors,
                                    prepared.resp_txs,
                                    err,
                                ) {
                                    return;
                                }
                                next_slot = 0;
                            }
                        }
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        channel_closed = true;
                        break;
                    }
                }
            }
        }

        // 3. 回收先提交的在途批次并立刻拆包回传（与此同时 second_flight 已在 NPU 排队/执行）
        let Some(first) = in_flight.take() else {
            continue;
        };

        match instance.collect_batch(first.submitted) {
            Ok(batch_output) => {
                if let Some(m) = metrics {
                    m.exec_duration
                        .observe(first.submitted_at.elapsed().as_secs_f64());
                }
                consecutive_errors = 0;
                dispatch_batch_output(
                    metadata,
                    first.resp_txs,
                    &first.request_batches,
                    first.submitted.total_batch,
                    batch_output,
                );
                in_flight = second_flight;
            }
            Err(err) => {
                // 第一批失败时，先安全排空已下发到 Stream 的第二批，防止可恢复错误下未同步槽位被复写
                if let Some(second) = second_flight.take() {
                    match instance.collect_batch(second.submitted) {
                        Ok(out) => {
                            if let Some(m) = metrics {
                                m.exec_duration
                                    .observe(second.submitted_at.elapsed().as_secs_f64());
                            }
                            dispatch_batch_output(
                                metadata,
                                second.resp_txs,
                                &second.request_batches,
                                second.submitted.total_batch,
                                out,
                            );
                        }
                        Err(second_err) => {
                            fail_txs(second.resp_txs, second_err);
                        }
                    }
                }
                if handle_execution_error(
                    model_name,
                    worker_idx,
                    instance,
                    metrics,
                    &mut consecutive_errors,
                    first.resp_txs,
                    err,
                ) {
                    break;
                }
                next_slot = 0;
            }
        }
    }
}

/// 剔除通道排队期间已超时或客户端断连的任务，按值 move 组装 `BatchInput`（零 `RequestInputs` clone）
fn prepare_live_batch(
    exec_batch: ExecBatch,
    counters: &BatcherCounters,
    metrics: Option<&ModelMetrics>,
) -> Option<PreparedBatch> {
    let now = Instant::now();
    let cap = exec_batch.tasks.len();
    let mut requests = Vec::with_capacity(cap);
    let mut request_batches = Vec::with_capacity(cap);
    let mut resp_txs = Vec::with_capacity(cap);
    let mut total_batch = 0usize;

    for task in exec_batch.tasks {
        if task.is_cancelled() {
            counters.dropped_cancelled.fetch_add(1, Ordering::Relaxed);
            if let Some(m) = metrics {
                m.dropped_cancelled.fetch_add(1, Ordering::Relaxed);
            }
            continue;
        }
        if task.is_expired(now) {
            counters.dropped_expired.fetch_add(1, Ordering::Relaxed);
            if let Some(m) = metrics {
                m.dropped_expired.fetch_add(1, Ordering::Relaxed);
            }
            let _ = task.resp_tx.send(Err(InferError::DeadlineExceeded));
            continue;
        }
        if let Some(m) = metrics {
            m.queue_duration
                .observe(now.saturating_duration_since(task.enqueued_at).as_secs_f64());
        }
        let bs = task.inputs.batch_size;
        total_batch += bs;
        request_batches.push(bs);
        requests.push(task.inputs);
        resp_txs.push(task.resp_tx);
    }

    if requests.is_empty() {
        return None;
    }

    if let Some(m) = metrics {
        m.batch_size.observe(total_batch as f64);
    }

    Some(PreparedBatch {
        batch_input: BatchInput {
            requests,
            total_batch,
        },
        request_batches,
        resp_txs,
        _inflight_permit: exec_batch._inflight_permit,
    })
}

/// 处理单次执行错误并在不可恢复或连续失败达阈值时触发同线程重置；返回 `true` 表示需退出 Worker 线程
fn handle_execution_error(
    model_name: &str,
    worker_idx: usize,
    instance: &mut dyn ModelInstance,
    metrics: Option<&ModelMetrics>,
    consecutive_errors: &mut usize,
    resp_txs: Vec<oneshot::Sender<Result<InferResponse, InferError>>>,
    err: InferError,
) -> bool {
    if let Some(m) = metrics {
        m.backend_errors.fetch_add(1, Ordering::Relaxed);
    }
    let recoverable = match &err {
        InferError::Backend { recoverable, .. } => *recoverable,
        _ => true,
    };
    *consecutive_errors += 1;
    error!(
        model = %model_name,
        worker = worker_idx,
        consecutive_errors = *consecutive_errors,
        recoverable,
        error = %err,
        "batch execution failed"
    );
    fail_txs(resp_txs, err);

    if !recoverable || *consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
        warn!(
            model = %model_name,
            worker = worker_idx,
            "attempting in-thread instance reset"
        );
        match instance.reset_on_thread() {
            Ok(()) => {
                *consecutive_errors = 0;
                info!(
                    model = %model_name,
                    worker = worker_idx,
                    "model instance reset succeeded"
                );
            }
            Err(reset_err) => {
                error!(
                    model = %model_name,
                    worker = worker_idx,
                    error = %reset_err,
                    "model instance reset failed, retiring worker thread"
                );
                return true;
            }
        }
    }
    false
}

fn fail_txs(resp_txs: Vec<oneshot::Sender<Result<InferResponse, InferError>>>, err: InferError) {
    let recoverable = match &err {
        InferError::Backend { recoverable, .. } => *recoverable,
        _ => true,
    };
    let err_msg = err.to_string();
    for tx in resp_txs {
        let _ = tx.send(Err(InferError::Backend {
            message: err_msg.clone(),
            recoverable,
        }));
    }
}

/// 将整批连续输出零拷贝（`TensorData::slice`）拆分回批内每个请求
fn dispatch_batch_output(
    metadata: &ModelMetadata,
    resp_txs: Vec<oneshot::Sender<Result<InferResponse, InferError>>>,
    request_batches: &[usize],
    total_batch: usize,
    batch_output: BatchOutput,
) {
    if batch_output.tensors.len() != metadata.outputs.len() {
        let msg = format!(
            "backend returned {} output tensors, expected {}",
            batch_output.tensors.len(),
            metadata.outputs.len()
        );
        for tx in resp_txs {
            let _ = tx.send(Err(InferError::Internal(msg.clone())));
        }
        return;
    }

    // 单请求批直接零拷贝透传
    if resp_txs.len() == 1 {
        let tx = resp_txs.into_iter().next().unwrap();
        let _ = tx.send(Ok(InferResponse {
            tensors: batch_output.tensors,
        }));
        return;
    }

    // 预校验每个输出张量按样本字节步长严格对齐
    let mut sample_strides = Vec::with_capacity(batch_output.tensors.len());
    for (idx, tensor) in batch_output.tensors.iter().enumerate() {
        if total_batch == 0 || tensor.data.len() % total_batch != 0 {
            let msg = format!(
                "output tensor #{} byte length {} is not divisible by total_batch {}",
                idx,
                tensor.data.len(),
                total_batch
            );
            for tx in resp_txs {
                let _ = tx.send(Err(InferError::Internal(msg.clone())));
            }
            return;
        }
        if metadata.max_batch_size > 0
            && (tensor.shape.is_empty() || tensor.shape[0] != total_batch as i64)
        {
            let msg = format!(
                "output tensor #{} shape {:?} batch dim does not match total_batch {}",
                idx, tensor.shape, total_batch
            );
            for tx in resp_txs {
                let _ = tx.send(Err(InferError::Internal(msg.clone())));
            }
            return;
        }
        sample_strides.push(tensor.data.len() / total_batch);
    }

    let mut sample_offset = 0usize;
    for (tx, &req_batch) in resp_txs.into_iter().zip(request_batches.iter()) {
        let mut req_tensors = Vec::with_capacity(batch_output.tensors.len());
        for (t_idx, out_tensor) in batch_output.tensors.iter().enumerate() {
            let stride = sample_strides[t_idx];
            let byte_start = sample_offset * stride;
            let byte_end = (sample_offset + req_batch) * stride;
            let mut req_shape = out_tensor.shape.clone();
            if metadata.max_batch_size > 0 && !req_shape.is_empty() {
                req_shape[0] = req_batch as i64;
            }
            req_tensors.push(TensorBuf {
                dtype: out_tensor.dtype,
                shape: req_shape,
                data: out_tensor.data.slice(byte_start..byte_end),
            });
        }
        sample_offset += req_batch;
        let _ = tx.send(Ok(InferResponse {
            tensors: req_tensors,
        }));
    }
}
