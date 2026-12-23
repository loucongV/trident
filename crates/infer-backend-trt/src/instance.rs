use std::ptr;
use std::sync::Arc;

use bytes::Bytes;
use infer_core::{
    BatchInput, BatchOutput, InferError, ModelInstance, SubmittedBatch, TensorBuf,
};
use tracing::{debug, info};

use crate::device::{CudaDeviceBuffer, CudaPinnedHostBuffer};
use crate::ffi::{
    CudaEvent, TrtContext, TrtShimLib, TrtSubmitInput, TrtSubmitOutput, TRIDENT_TRT_MAX_DIMS,
};
use crate::model::{TrtModelSpec, TrtTensorBinding};

/// 双缓冲流水线槽位数：搭配 shim 内双 CUDA Stream（`copy_stream` + `compute_stream`）实现 H2D / Compute / D2H 三级硬件重叠
const DOUBLE_BUFFER_SLOTS: usize = 2;

struct IoSlot {
    binding: TrtTensorBinding,
    device_buf: CudaDeviceBuffer,
    host_buf: CudaPinnedHostBuffer,
}

struct BufferSlot {
    input_slots: Vec<IoSlot>,
    output_slots: Vec<IoSlot>,
    done_event: CudaEvent,
    /// `submit_batch` 返回的实际输出 `(shape, byte_size)`，供 `collect_batch` 精确读取有效字节
    pending_outputs: Vec<(Vec<i64>, usize)>,
}

impl BufferSlot {
    fn empty() -> Self {
        Self {
            input_slots: Vec::new(),
            output_slots: Vec::new(),
            done_event: ptr::null_mut(),
            pending_outputs: Vec::new(),
        }
    }

    unsafe fn cleanup_on_thread(&mut self, lib: &'static TrtShimLib) {
        if !self.done_event.is_null() {
            let _ = (lib.destroy_event)(self.done_event);
            self.done_event = ptr::null_mut();
        }
        for slot in &mut self.input_slots {
            slot.device_buf.free_in_thread();
            slot.host_buf.free_in_thread();
        }
        for slot in &mut self.output_slots {
            slot.device_buf.free_in_thread();
            slot.host_buf.free_in_thread();
        }
        self.pending_outputs.clear();
    }
}

struct ActiveRuntime {
    lib: &'static TrtShimLib,
    device_id: i32,
    context: *mut TrtContext,
    buffer_slots: Vec<BufferSlot>,
}

impl ActiveRuntime {
    /// 严格逆序释放实例资源：先同步双 Stream，再释放 Event / Buffer，最后销毁 `TrtContext`
    fn cleanup_on_thread(&mut self) {
        let lib = self.lib;
        unsafe {
            let _ = (lib.set_device)(self.device_id);
            if !self.context.is_null() {
                let _ = (lib.context_sync)(self.context);
            }
            for slot in &mut self.buffer_slots {
                slot.cleanup_on_thread(lib);
            }
            self.buffer_slots.clear();
            if !self.context.is_null() {
                (lib.context_destroy)(self.context);
                self.context = ptr::null_mut();
            }
        }
    }
}

unsafe impl Send for ActiveRuntime {}

/// 单个 TensorRT 执行实例（独占 1 个 OS 线程，持有独立 `IExecutionContext`、双 Stream 与 2 套双缓冲 Pinned/Device 槽位）
pub struct TrtModelInstance {
    instance_id: usize,
    spec: Arc<TrtModelSpec>,
    runtime: Option<ActiveRuntime>,
}

impl TrtModelInstance {
    pub(crate) fn new(instance_id: usize, spec: Arc<TrtModelSpec>) -> Self {
        Self {
            instance_id,
            spec,
            runtime: None,
        }
    }

    fn allocate_io_slot(
        lib: &'static TrtShimLib,
        binding: TrtTensorBinding,
        kind: &str,
    ) -> Result<IoSlot, InferError> {
        let device_buf = unsafe {
            CudaDeviceBuffer::alloc(lib, binding.max_byte_size, &format!("malloc_device({kind})"))?
        };
        let host_buf = unsafe {
            CudaPinnedHostBuffer::alloc(
                lib,
                binding.max_byte_size,
                &format!("malloc_host({kind})"),
            )?
        };
        Ok(IoSlot {
            binding,
            device_buf,
            host_buf,
        })
    }

    fn allocate_buffer_slot(&self, lib: &'static TrtShimLib) -> Result<BufferSlot, InferError> {
        let spec = &self.spec;
        let mut slot = BufferSlot::empty();
        let res = (|| -> Result<(), InferError> {
            unsafe {
                lib.check((lib.create_event)(&mut slot.done_event), "create_event", false)?;
            }
            for binding in &spec.input_bindings {
                slot.input_slots
                    .push(Self::allocate_io_slot(lib, binding.clone(), "input")?);
            }
            for binding in &spec.output_bindings {
                slot.output_slots
                    .push(Self::allocate_io_slot(lib, binding.clone(), "output")?);
            }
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

impl ModelInstance for TrtModelInstance {
    fn init_on_thread(&mut self) -> Result<(), InferError> {
        let spec = &self.spec;
        let lib = spec.lib;

        let _guard = spec.device_lock.lock();

        let mut rt = ActiveRuntime {
            lib,
            device_id: spec.device_id,
            context: ptr::null_mut(),
            buffer_slots: Vec::with_capacity(DOUBLE_BUFFER_SLOTS),
        };

        let init_res = (|| -> Result<(), InferError> {
            unsafe {
                lib.check((lib.set_device)(spec.device_id), "set_device", false)?;
                lib.check(
                    (lib.context_create)(
                        spec.engine.as_ptr(),
                        spec.device_id,
                        spec.profile_index,
                        i32::from(spec.enable_cuda_graph),
                        &mut rt.context,
                    ),
                    "context_create",
                    false,
                )?;
            }
            if rt.context.is_null() {
                return Err(InferError::Backend {
                    message: "TRT context_create returned null".into(),
                    recoverable: false,
                });
            }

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
            profile = spec.profile_index,
            cuda_graph = spec.enable_cuda_graph,
            double_buffered = DOUBLE_BUFFER_SLOTS,
            "tensorrt instance initialized"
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
            message: "tensorrt instance not initialized".into(),
            recoverable: false,
        })?;

        let slot = rt.buffer_slots.get_mut(slot_id).ok_or_else(|| {
            InferError::Internal(format!("invalid double-buffer slot_id {}", slot_id))
        })?;

        let mut submit_inputs = Vec::with_capacity(slot.input_slots.len());
        for (in_idx, io) in slot.input_slots.iter_mut().enumerate() {
            let merged_shape = resolve_merged_input_shape(
                spec.metadata.max_batch_size,
                batch,
                in_idx,
                &io.binding,
            )?;

            let mut offset = 0usize;
            let host_dst = io.host_buf.as_mut_slice();
            for req in &batch.requests {
                let src = req.tensors[in_idx].data.as_slice();
                let end = offset + src.len();
                if end > host_dst.len() {
                    return Err(InferError::InvalidArgument(format!(
                        "input '{}' merged batch bytes {} exceeds TensorRT profile capacity {}",
                        io.binding.api_name,
                        end,
                        host_dst.len()
                    )));
                }
                host_dst[offset..end].copy_from_slice(src);
                offset = end;
            }

            let mut dims_arr = [0i64; TRIDENT_TRT_MAX_DIMS];
            for (d_idx, &dim) in merged_shape.iter().enumerate() {
                dims_arr[d_idx] = dim;
            }

            submit_inputs.push(TrtSubmitInput {
                name: io.binding.c_name.as_ptr(),
                host_ptr: io.host_buf.as_ptr() as *const _,
                dev_ptr: io.device_buf.as_ptr(),
                byte_size: offset,
                nb_dims: merged_shape.len() as i32,
                dims: dims_arr,
            });
        }

        let mut submit_outputs: Vec<TrtSubmitOutput> = slot
            .output_slots
            .iter()
            .map(|io| TrtSubmitOutput {
                name: io.binding.c_name.as_ptr(),
                host_ptr: io.host_buf.as_ptr(),
                dev_ptr: io.device_buf.as_ptr(),
                capacity_bytes: io.host_buf.size(),
                out_nb_dims: 0,
                out_dims: [0; TRIDENT_TRT_MAX_DIMS],
                out_byte_size: 0,
            })
            .collect();

        unsafe {
            lib.check(
                (lib.context_submit)(
                    rt.context,
                    slot_id as i32,
                    submit_inputs.as_ptr(),
                    submit_inputs.len() as i32,
                    submit_outputs.as_mut_ptr(),
                    submit_outputs.len() as i32,
                    slot.done_event,
                ),
                "context_submit",
                false,
            )?;
        }

        slot.pending_outputs.clear();
        for (out_idx, out) in submit_outputs.iter().enumerate() {
            let nb_dims = usize::try_from(out.out_nb_dims).map_err(|_| {
                InferError::Internal(format!(
                    "TensorRT output #{} invalid nb_dims {}",
                    out_idx, out.out_nb_dims
                ))
            })?;
            if nb_dims > TRIDENT_TRT_MAX_DIMS {
                return Err(InferError::Internal(format!(
                    "TensorRT output #{} nb_dims {} exceeds max {}",
                    out_idx, nb_dims, TRIDENT_TRT_MAX_DIMS
                )));
            }
            let shape = out.out_dims[..nb_dims].to_vec();
            let capacity = slot.output_slots[out_idx].host_buf.size();
            if out.out_byte_size > capacity {
                return Err(InferError::Internal(format!(
                    "TensorRT output '{}' bytes {} exceeds host buffer {}",
                    spec.metadata.outputs[out_idx].name, out.out_byte_size, capacity
                )));
            }
            slot.pending_outputs.push((shape, out.out_byte_size));
        }

        debug!(
            model = %spec.metadata.name,
            device = spec.device_id,
            instance = self.instance_id,
            slot_id,
            total_batch = batch.total_batch,
            "tensorrt batch submitted asynchronously"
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
            message: "tensorrt instance not initialized".into(),
            recoverable: false,
        })?;

        let slot = rt.buffer_slots.get_mut(submitted.slot_id).ok_or_else(|| {
            InferError::Internal(format!(
                "invalid double-buffer slot_id {}",
                submitted.slot_id
            ))
        })?;

        unsafe {
            lib.check((lib.sync_event)(slot.done_event), "sync_event", false)?;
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

impl Drop for TrtModelInstance {
    fn drop(&mut self) {
        self.shutdown_on_thread();
    }
}

/// 合并批内请求的运行时输入 shape，并校验所有维度落在 TensorRT Optimization Profile `[min, max]` 范围内
fn resolve_merged_input_shape(
    max_batch_size: usize,
    batch: &BatchInput,
    in_idx: usize,
    binding: &TrtTensorBinding,
) -> Result<Vec<i64>, InferError> {
    let first = batch.requests.first().ok_or_else(|| {
        InferError::InvalidArgument("cannot submit empty batch to TensorRT backend".into())
    })?;
    let first_shape = &first.tensors[in_idx].shape;
    if first_shape.len() > TRIDENT_TRT_MAX_DIMS {
        return Err(InferError::InvalidArgument(format!(
            "input '{}' rank {} exceeds TensorRT max {}",
            binding.api_name,
            first_shape.len(),
            TRIDENT_TRT_MAX_DIMS
        )));
    }

    let mut merged = first_shape.clone();
    if max_batch_size > 0 && !merged.is_empty() {
        merged[0] = batch.total_batch as i64;
        for req in batch.requests.iter().skip(1) {
            let s = &req.tensors[in_idx].shape;
            if s.len() != merged.len() || s[1..] != merged[1..] {
                return Err(InferError::InvalidArgument(format!(
                    "input '{}' inner shape mismatch across dynamic batch requests: {:?} vs {:?}",
                    binding.api_name,
                    &merged[1..],
                    &s[1..]
                )));
            }
        }
    }

    for (axis, &dim) in merged.iter().enumerate() {
        if let (Some(&min_d), Some(&max_d)) = (binding.min_dims.get(axis), binding.max_dims.get(axis))
        {
            if dim < min_d || dim > max_d {
                return Err(InferError::InvalidArgument(format!(
                    "input '{}' axis {} dim {} out of TensorRT profile range [{}..={}]",
                    binding.api_name, axis, dim, min_d, max_d
                )));
            }
        }
    }

    Ok(merged)
}
