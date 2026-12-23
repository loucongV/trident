use std::ptr;
use std::sync::Arc;

use bytes::Bytes;
use infer_core::{
    BatchInput, BatchOutput, InferError, ModelInstance, SubmittedBatch, TensorBuf,
};
use tracing::{debug, info};

use crate::device::{DeviceBuffer, PinnedHostBuffer, SharedDeviceWeight};
use crate::ffi::{
    aclDataBuffer, aclmdlDataset, aclrtContext, aclrtEvent, aclrtMemcpyKind, aclrtStream,
    AscendLib,
};
use crate::model::{select_target_batch, AscendModelSpec, OmTensorBinding};

/// 每个实例的双缓冲槽位数（槽位 0 与槽位 1 独立持有 Host/Device/Dataset/Event，支持 CPU/NPU 流水重叠）
const DOUBLE_BUFFER_SLOTS: usize = 2;

struct IoSlot {
    binding: OmTensorBinding,
    device_buf: DeviceBuffer,
    host_buf: PinnedHostBuffer,
}

/// 单套完整 IO 与同步事件缓冲槽（双缓冲实例持有 2 套）
struct BufferSlot {
    input_dataset: *mut aclmdlDataset,
    output_dataset: *mut aclmdlDataset,
    data_buffers: Vec<*mut aclDataBuffer>,
    input_slots: Vec<IoSlot>,
    output_slots: Vec<IoSlot>,
    dynamic_dev_buf: Option<DeviceBuffer>,
    done_event: aclrtEvent,
    /// `submit_batch` 阶段记录的输出 `(shape, actual_bytes)`，供 `collect_batch` 精确切出有效字节
    pending_outputs: Vec<(Vec<i64>, usize)>,
}

impl BufferSlot {
    fn empty() -> Self {
        Self {
            input_dataset: ptr::null_mut(),
            output_dataset: ptr::null_mut(),
            data_buffers: Vec::new(),
            input_slots: Vec::new(),
            output_slots: Vec::new(),
            dynamic_dev_buf: None,
            done_event: ptr::null_mut(),
            pending_outputs: Vec::new(),
        }
    }

    unsafe fn cleanup_on_thread(&mut self, lib: &'static AscendLib) {
        if !self.done_event.is_null() {
            let _ = (lib.aclrtDestroyEvent)(self.done_event);
            self.done_event = ptr::null_mut();
        }
        if !self.input_dataset.is_null() {
            let _ = (lib.aclmdlDestroyDataset)(self.input_dataset);
            self.input_dataset = ptr::null_mut();
        }
        if !self.output_dataset.is_null() {
            let _ = (lib.aclmdlDestroyDataset)(self.output_dataset);
            self.output_dataset = ptr::null_mut();
        }
        for buf in self.data_buffers.drain(..) {
            if !buf.is_null() {
                let _ = (lib.aclDestroyDataBuffer)(buf);
            }
        }
        for slot in &mut self.input_slots {
            slot.device_buf.free_in_thread();
            slot.host_buf.free_in_thread();
        }
        for slot in &mut self.output_slots {
            slot.device_buf.free_in_thread();
            slot.host_buf.free_in_thread();
        }
        if let Some(ref mut dyn_buf) = self.dynamic_dev_buf {
            dyn_buf.free_in_thread();
        }
        self.pending_outputs.clear();
    }
}

struct ActiveRuntime {
    lib: &'static AscendLib,
    context: aclrtContext,
    stream: aclrtStream,
    model_id: Option<u32>,
    work_buf: DeviceBuffer,
    /// `share_weights == false` 时由实例独占权重显存
    owned_weight_buf: Option<DeviceBuffer>,
    /// 保留共享权重引用，确保 `aclmdlUnload` 发生于 `SharedDeviceWeight::drop` 之前
    _shared_weight_guard: Option<Arc<SharedDeviceWeight>>,
    buffer_slots: Vec<BufferSlot>,
}

impl ActiveRuntime {
    /// 严格逆序释放全部已分配的 ACL 资源（安全支持部分初始化失败场景）
    fn cleanup_on_thread(&mut self) {
        let lib = self.lib;
        unsafe {
            if !self.context.is_null() {
                let _ = (lib.aclrtSetCurrentContext)(self.context);
            }
            if !self.stream.is_null() {
                let _ = (lib.aclrtSynchronizeStream)(self.stream);
            }
            if let Some(model_id) = self.model_id.take() {
                let _ = (lib.aclmdlUnload)(model_id);
            }
            for slot in &mut self.buffer_slots {
                slot.cleanup_on_thread(lib);
            }
            self.buffer_slots.clear();
            if !self.stream.is_null() {
                let _ = (lib.aclrtDestroyStream)(self.stream);
                self.stream = ptr::null_mut();
            }
            self.work_buf.free_in_thread();
            if let Some(ref mut owned_w) = self.owned_weight_buf {
                owned_w.free_in_thread();
            }
            drop(self._shared_weight_guard.take());
            if !self.context.is_null() {
                let _ = (lib.aclrtDestroyContext)(self.context);
                self.context = ptr::null_mut();
            }
        }
    }
}

// 仅在所属专属 OS 线程创建、执行与释放
unsafe impl Send for ActiveRuntime {}

/// 单个昇腾模型执行实例（独占 OS 线程、独立 Context / Stream / Workspace / 双缓冲 Pinned Buffers）
pub struct AscendModelInstance {
    instance_id: usize,
    spec: Arc<AscendModelSpec>,
    runtime: Option<ActiveRuntime>,
}

impl AscendModelInstance {
    pub(crate) fn new(instance_id: usize, spec: Arc<AscendModelSpec>) -> Self {
        Self {
            instance_id,
            spec,
            runtime: None,
        }
    }

    fn allocate_io_slot(
        lib: &'static AscendLib,
        dataset: *mut aclmdlDataset,
        data_buffers: &mut Vec<*mut aclDataBuffer>,
        binding: OmTensorBinding,
        kind: &str,
    ) -> Result<IoSlot, InferError> {
        let device_buf =
            unsafe { DeviceBuffer::alloc(lib, binding.max_byte_size, &format!("aclrtMalloc({kind})"))? };
        let host_buf = unsafe {
            PinnedHostBuffer::alloc(
                lib,
                binding.max_byte_size,
                &format!("aclrtMallocHost({kind})"),
            )?
        };
        let acl_buf = unsafe { (lib.aclCreateDataBuffer)(device_buf.as_ptr(), device_buf.size()) };
        if acl_buf.is_null() {
            return Err(InferError::Internal(format!(
                "aclCreateDataBuffer({kind}) returned null"
            )));
        }
        data_buffers.push(acl_buf);
        unsafe {
            lib.check(
                (lib.aclmdlAddDatasetBuffer)(dataset, acl_buf),
                &format!("aclmdlAddDatasetBuffer({kind})"),
                false,
            )?;
        }
        Ok(IoSlot {
            binding,
            device_buf,
            host_buf,
        })
    }

    fn allocate_buffer_slot(&self, lib: &'static AscendLib) -> Result<BufferSlot, InferError> {
        let spec = &self.spec;
        let mut slot = BufferSlot::empty();
        let res = (|| -> Result<(), InferError> {
            unsafe {
                lib.check(
                    (lib.aclrtCreateEvent)(&mut slot.done_event),
                    "aclrtCreateEvent",
                    false,
                )?;
            }

            slot.input_dataset = unsafe { (lib.aclmdlCreateDataset)() };
            slot.output_dataset = unsafe { (lib.aclmdlCreateDataset)() };
            if slot.input_dataset.is_null() || slot.output_dataset.is_null() {
                return Err(InferError::Internal(
                    "aclmdlCreateDataset returned null".into(),
                ));
            }

            // 按 .om 真实索引顺序组装 input_dataset（含隐藏 dynamic_batch_input）
            let total_om_inputs =
                spec.input_bindings.len() + usize::from(spec.dynamic_batch_input.is_some());

            for om_idx in 0..total_om_inputs {
                if let Some((dyn_idx, dyn_bytes)) = spec.dynamic_batch_input {
                    if om_idx == dyn_idx {
                        let dbuf = unsafe {
                            DeviceBuffer::alloc(lib, dyn_bytes, "aclrtMalloc(dynamic_meta)")?
                        };
                        let acl_buf =
                            unsafe { (lib.aclCreateDataBuffer)(dbuf.as_ptr(), dbuf.size()) };
                        if acl_buf.is_null() {
                            return Err(InferError::Internal(
                                "aclCreateDataBuffer(dynamic_meta) returned null".into(),
                            ));
                        }
                        slot.data_buffers.push(acl_buf);
                        unsafe {
                            lib.check(
                                (lib.aclmdlAddDatasetBuffer)(slot.input_dataset, acl_buf),
                                "aclmdlAddDatasetBuffer(dynamic_meta)",
                                false,
                            )?;
                        }
                        slot.dynamic_dev_buf = Some(dbuf);
                        continue;
                    }
                }

                let binding = spec
                    .input_bindings
                    .iter()
                    .find(|b| b.om_index == om_idx)
                    .ok_or_else(|| {
                        InferError::Internal(format!(
                            "missing input binding for om_index {}",
                            om_idx
                        ))
                    })?
                    .clone();

                let io = Self::allocate_io_slot(
                    lib,
                    slot.input_dataset,
                    &mut slot.data_buffers,
                    binding,
                    "input",
                )?;
                slot.input_slots.push(io);
            }

            // 确保 input_slots 顺序与 ModelMetadata.inputs 顺序一致
            slot.input_slots.sort_by_key(|io| {
                spec.metadata
                    .inputs
                    .iter()
                    .position(|d| d.name == io.binding.api_name)
                    .unwrap_or(usize::MAX)
            });

            // 按 .om 真实索引组装 output_dataset
            for om_idx in 0..spec.output_bindings.len() {
                let binding = spec
                    .output_bindings
                    .iter()
                    .find(|b| b.om_index == om_idx)
                    .ok_or_else(|| {
                        InferError::Internal(format!(
                            "missing output binding for om_index {}",
                            om_idx
                        ))
                    })?
                    .clone();

                let io = Self::allocate_io_slot(
                    lib,
                    slot.output_dataset,
                    &mut slot.data_buffers,
                    binding,
                    "output",
                )?;
                slot.output_slots.push(io);
            }

            slot.output_slots.sort_by_key(|io| {
                spec.metadata
                    .outputs
                    .iter()
                    .position(|d| d.name == io.binding.api_name)
                    .unwrap_or(usize::MAX)
            });

            Ok(())
        })();

        if let Err(err) = res {
            unsafe {
                slot.cleanup_on_thread(lib);
            }
            return Err(err);
        }
        Ok(slot)
    }
}

impl ModelInstance for AscendModelInstance {
    fn init_on_thread(&mut self) -> Result<(), InferError> {
        let spec = &self.spec;
        let lib = spec.lib;

        // 同卡模型加载串行化，防止多实例并发 aclmdlLoadFromMemWithMem 写竞争共享权重
        let _guard = spec.device_lock.lock();

        // 使用空壳 ActiveRuntime 托管初始化全过程，任一步骤出错都通过 cleanup_on_thread 零泄漏回收
        let mut rt = ActiveRuntime {
            lib,
            context: ptr::null_mut(),
            stream: ptr::null_mut(),
            model_id: None,
            work_buf: DeviceBuffer::empty(),
            owned_weight_buf: None,
            _shared_weight_guard: spec.shared_weight.clone(),
            buffer_slots: Vec::with_capacity(DOUBLE_BUFFER_SLOTS),
        };

        let mut reused_preload = false;
        let init_res = (|| -> Result<(), InferError> {
            // 优先接管探测阶段已加载好的首个模型句柄，跳过重复 aclmdlLoad，显著加速冷启动
            if let Some(mut pre) = spec.preloaded.lock().take() {
                reused_preload = true;
                rt.context = pre.context;
                pre.context = ptr::null_mut();
                rt.model_id = pre.model_id.take();
                rt.work_buf = std::mem::replace(&mut pre.work_buf, DeviceBuffer::empty());
                rt.owned_weight_buf = pre.owned_weight_buf.take();

                unsafe {
                    lib.check((lib.aclrtSetDevice)(spec.device_id), "aclrtSetDevice", false)?;
                    lib.check(
                        (lib.aclrtSetCurrentContext)(rt.context),
                        "aclrtSetCurrentContext(reuse)",
                        false,
                    )?;
                    lib.check(
                        (lib.aclrtCreateStream)(&mut rt.stream),
                        "aclrtCreateStream",
                        false,
                    )?;
                }
            } else {
                unsafe {
                    lib.check((lib.aclrtSetDevice)(spec.device_id), "aclrtSetDevice", false)?;
                    lib.check(
                        (lib.aclrtCreateContext)(&mut rt.context, spec.device_id),
                        "aclrtCreateContext",
                        false,
                    )?;
                    lib.check(
                        (lib.aclrtSetCurrentContext)(rt.context),
                        "aclrtSetCurrentContext",
                        false,
                    )?;
                    lib.check(
                        (lib.aclrtCreateStream)(&mut rt.stream),
                        "aclrtCreateStream",
                        false,
                    )?;
                }

                rt.work_buf =
                    unsafe { DeviceBuffer::alloc(lib, spec.work_size, "aclrtMalloc(work)")? };
                let weight_ptr = if spec.share_weights {
                    let w = spec.shared_weight.as_ref().ok_or_else(|| {
                        InferError::Internal(
                            "shared_weight missing while share_weights=true".into(),
                        )
                    })?;
                    w.as_ptr()
                } else {
                    let owned = unsafe {
                        DeviceBuffer::alloc(lib, spec.weight_size, "aclrtMalloc(private_weight)")?
                    };
                    let ptr = owned.as_ptr();
                    rt.owned_weight_buf = Some(owned);
                    ptr
                };

                let mut model_id: u32 = 0;
                unsafe {
                    lib.check(
                        (lib.aclmdlLoadFromMemWithMem)(
                            spec.om_bytes.as_ptr() as *const _,
                            spec.om_bytes.len(),
                            &mut model_id,
                            rt.work_buf.as_ptr(),
                            spec.work_size,
                            weight_ptr,
                            spec.weight_size,
                        ),
                        "aclmdlLoadFromMemWithMem",
                        false,
                    )?;
                }
                rt.model_id = Some(model_id);
            }

            // 为双缓冲流水线分配 2 套独立 (Host Pinned + Device + Dataset + Event) 槽位
            for _ in 0..DOUBLE_BUFFER_SLOTS {
                rt.buffer_slots.push(self.allocate_buffer_slot(lib)?);
            }

            Ok(())
        })();

        if let Err(err) = init_res {
            rt.cleanup_on_thread();
            return Err(err);
        }

        self.runtime = Some(rt);

        info!(
            model = %spec.metadata.name,
            device = spec.device_id,
            instance = self.instance_id,
            share_weights = spec.share_weights,
            reused_preload,
            double_buffered = DOUBLE_BUFFER_SLOTS,
            "ascend instance initialized"
        );
        Ok(())
    }

    fn pipeline_slots(&self) -> usize {
        DOUBLE_BUFFER_SLOTS
    }

    fn submit_batch(
        &mut self,
        slot_id: usize,
        batch: &BatchInput,
    ) -> Result<SubmittedBatch, InferError> {
        let spec = &self.spec;
        let lib = spec.lib;
        let rt = self.runtime.as_mut().ok_or_else(|| InferError::Backend {
            message: "ascend instance not initialized".into(),
            recoverable: false,
        })?;

        let target_batch = if !spec.dynamic_batches.is_empty() {
            select_target_batch(batch.total_batch, &spec.dynamic_batches).ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "batch size {} exceeds supported dynamic batch profiles {:?}",
                    batch.total_batch, spec.dynamic_batches
                ))
            })?
        } else {
            spec.static_batch_size.unwrap_or(batch.total_batch)
        };

        let model_id = rt.model_id.ok_or_else(|| InferError::Backend {
            message: "ascend model_id missing".into(),
            recoverable: false,
        })?;
        let stream = rt.stream;

        let slot = rt.buffer_slots.get_mut(slot_id).ok_or_else(|| {
            InferError::Internal(format!("invalid double-buffer slot_id {}", slot_id))
        })?;

        // 1. 将批内各请求输入直接（SHM 零中间拷贝或 Bytes）拼入该槽位 Pinned Host Buffer 并异步 H2D
        for (in_idx, io) in slot.input_slots.iter_mut().enumerate() {
            let mut offset = 0usize;
            let host_dst = io.host_buf.as_mut_slice();
            for req in &batch.requests {
                let src = req.tensors[in_idx].data.as_slice();
                let end = offset + src.len();
                if end > host_dst.len() {
                    return Err(InferError::InvalidArgument(format!(
                        "input '{}' merged batch bytes {} exceeds .om buffer capacity {}",
                        io.binding.api_name,
                        end,
                        host_dst.len()
                    )));
                }
                host_dst[offset..end].copy_from_slice(src);
                offset = end;
            }

            if offset > 0 {
                unsafe {
                    lib.check(
                        (lib.aclrtMemcpyAsync)(
                            io.device_buf.as_ptr(),
                            io.device_buf.size(),
                            io.host_buf.as_ptr(),
                            offset,
                            aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "aclrtMemcpyAsync(H2D)",
                        false,
                    )?;
                }
            }
        }

        // 2. 动态 Batch 档位切换（每个槽位独立持有 dynamic_dev_buf，不会与另一在途槽位互相覆盖）
        if let Some((dyn_idx, _)) = spec.dynamic_batch_input {
            unsafe {
                lib.check(
                    (lib.aclmdlSetDynamicBatchSize)(
                        model_id,
                        slot.input_dataset,
                        dyn_idx,
                        target_batch as u64,
                    ),
                    "aclmdlSetDynamicBatchSize",
                    true,
                )?;
            }
        }

        // 3. 异步推理执行
        unsafe {
            lib.check(
                (lib.aclmdlExecuteAsync)(model_id, slot.input_dataset, slot.output_dataset, stream),
                "aclmdlExecuteAsync",
                false,
            )?;
        }

        // 4. 异步 D2H（仅回拷 actual_batch 对应有效字节）
        slot.pending_outputs.clear();
        for (out_idx, io) in slot.output_slots.iter().enumerate() {
            let desc = &spec.metadata.outputs[out_idx];
            let mut shape = Vec::with_capacity(desc.dims.len() + 1);
            if spec.metadata.max_batch_size > 0 {
                shape.push(batch.total_batch as i64);
            }
            shape.extend_from_slice(&desc.dims);
            let actual_bytes = TensorBuf::expected_byte_size(&shape, desc.dtype)?;
            if actual_bytes > io.host_buf.size() {
                return Err(InferError::Internal(format!(
                    "output '{}' actual bytes {} exceeds .om output buffer {}",
                    desc.name,
                    actual_bytes,
                    io.host_buf.size()
                )));
            }

            if actual_bytes > 0 {
                unsafe {
                    lib.check(
                        (lib.aclrtMemcpyAsync)(
                            io.host_buf.as_ptr(),
                            io.host_buf.size(),
                            io.device_buf.as_ptr(),
                            actual_bytes,
                            aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "aclrtMemcpyAsync(D2H)",
                        false,
                    )?;
                }
            }
            slot.pending_outputs.push((shape, actual_bytes));
        }

        // 5. 在 Stream 上打完成事件标记后立刻返回，让 Worker 线程可并行拼装下一批至另一槽位
        unsafe {
            lib.check(
                (lib.aclrtRecordEvent)(slot.done_event, stream),
                "aclrtRecordEvent",
                false,
            )?;
        }

        debug!(
            model = %spec.metadata.name,
            device = spec.device_id,
            instance = self.instance_id,
            slot_id,
            actual_batch = batch.total_batch,
            target_batch,
            "ascend batch submitted asynchronously"
        );

        Ok(SubmittedBatch {
            slot_id,
            total_batch: batch.total_batch,
        })
    }

    fn collect_batch(&mut self, submitted: SubmittedBatch) -> Result<BatchOutput, InferError> {
        let spec = &self.spec;
        let lib = spec.lib;
        let rt = self.runtime.as_mut().ok_or_else(|| InferError::Backend {
            message: "ascend instance not initialized".into(),
            recoverable: false,
        })?;

        let slot = rt.buffer_slots.get_mut(submitted.slot_id).ok_or_else(|| {
            InferError::Internal(format!(
                "invalid double-buffer slot_id {}",
                submitted.slot_id
            ))
        })?;

        unsafe {
            lib.check(
                (lib.aclrtSynchronizeEvent)(slot.done_event),
                "aclrtSynchronizeEvent",
                false,
            )?;
        }

        let pending = std::mem::take(&mut slot.pending_outputs);
        let mut tensors = Vec::with_capacity(slot.output_slots.len());
        for ((io, (shape, actual_bytes)), desc) in slot
            .output_slots
            .iter()
            .zip(pending)
            .zip(spec.metadata.outputs.iter())
        {
            let slice = &io.host_buf.as_slice()[..actual_bytes];
            tensors.push(TensorBuf {
                dtype: desc.dtype,
                shape,
                data: Bytes::copy_from_slice(slice).into(),
            });
        }

        Ok(BatchOutput { tensors })
    }

    fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError> {
        let submitted = self.submit_batch(0, batch)?;
        self.collect_batch(submitted)
    }

    fn reset_on_thread(&mut self) -> Result<(), InferError> {
        self.shutdown_on_thread();
        self.init_on_thread()
    }

    fn shutdown_on_thread(&mut self) {
        if let Some(mut rt) = self.runtime.take() {
            rt.cleanup_on_thread();
        }
    }
}

impl Drop for AscendModelInstance {
    fn drop(&mut self) {
        self.shutdown_on_thread();
    }
}
