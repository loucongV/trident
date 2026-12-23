use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Arc;

use bytes::Bytes;
use infer_core::{
    BatchInput, BatchOutput, DataType, InferError, ModelInstance, TensorBuf,
};
use tracing::{debug, info};

use crate::ffi::{
    core_dtype_to_ort, OrtAllocator, OrtIoBinding, OrtLib, OrtMemoryInfo,
    OrtTensorTypeAndShapeInfo, OrtValue, ORT_ALLOCATOR_ARENA, ORT_MEM_TYPE_DEFAULT,
};
use crate::model::{OrtModelSpec, OrtTensorBinding};

/// RAII 封装临时创建的输入/输出 `OrtValue*` 列表，确保错误提前返回时无句柄泄漏
struct OrtValueGuard {
    lib: &'static OrtLib,
    values: Vec<*mut OrtValue>,
}

impl OrtValueGuard {
    fn new(lib: &'static OrtLib, cap: usize) -> Self {
        Self {
            lib,
            values: Vec::with_capacity(cap),
        }
    }

    fn push(&mut self, v: *mut OrtValue) {
        self.values.push(v);
    }
}

impl Drop for OrtValueGuard {
    fn drop(&mut self) {
        for v in self.values.drain(..) {
            if !v.is_null() {
                unsafe {
                    (self.lib.release_value)(v);
                }
            }
        }
    }
}

struct ActiveOrtRuntime {
    lib: &'static OrtLib,
    allocator: *mut OrtAllocator,
    cpu_mem_info: *mut OrtMemoryInfo,
    io_binding: *mut OrtIoBinding,
    /// 多请求拼批时复用的连续暂存缓冲（单请求批走零拷贝直传，不触碰此缓冲）
    staging_inputs: Vec<Vec<u8>>,
    /// `Run()` 热路径复用的名称与指针数组，消除每批堆分配
    in_names: Vec<*const c_char>,
    out_names: Vec<*const c_char>,
    in_ptrs: Vec<*const OrtValue>,
    raw_outputs: Vec<*mut OrtValue>,
}

impl ActiveOrtRuntime {
    fn cleanup_on_thread(&mut self) {
        let lib = self.lib;
        unsafe {
            if !self.io_binding.is_null() {
                (lib.release_io_binding)(self.io_binding);
                self.io_binding = ptr::null_mut();
            }
            if !self.cpu_mem_info.is_null() {
                (lib.release_memory_info)(self.cpu_mem_info);
                self.cpu_mem_info = ptr::null_mut();
            }
        }
        self.staging_inputs.clear();
    }
}

unsafe impl Send for ActiveOrtRuntime {}

/// 单个 ONNX Runtime 执行实例（独占 OS 线程、独立可复用 `OrtIoBinding` 与拼批缓冲，同卡共享 `OrtSession` 权重）
pub struct OrtModelInstance {
    instance_id: usize,
    spec: Arc<OrtModelSpec>,
    runtime: Option<ActiveOrtRuntime>,
}

impl OrtModelInstance {
    pub(crate) fn new(instance_id: usize, spec: Arc<OrtModelSpec>) -> Self {
        Self {
            instance_id,
            spec,
            runtime: None,
        }
    }

    fn execute_with_iobinding(
        &mut self,
        batch: &BatchInput,
    ) -> Result<BatchOutput, InferError> {
        let spec = &self.spec;
        let lib = spec.lib;
        let rt = self.runtime.as_mut().ok_or_else(|| InferError::Backend {
            message: "onnxruntime instance not initialized".into(),
            recoverable: false,
        })?;

        let mut in_guard = OrtValueGuard::new(lib, spec.input_bindings.len());
        let io_binding = rt.io_binding;

        unsafe {
            (lib.clear_bound_inputs)(io_binding);
            (lib.clear_bound_outputs)(io_binding);
        }

        // 1. 绑定输入（单请求零拷贝直包原始字节切片，多请求拼入可复用 staging 缓冲）
        for (in_idx, binding) in spec.input_bindings.iter().enumerate() {
            let merged_shape =
                resolve_merged_input_shape(spec.metadata.max_batch_size, batch, in_idx, binding)?;
            let (data_ptr, data_len) = prepare_input_slice(
                batch,
                in_idx,
                &mut rt.staging_inputs[in_idx],
            );

            let mut ort_val: *mut OrtValue = ptr::null_mut();
            unsafe {
                lib.check(
                    (lib.create_tensor_with_data)(
                        rt.cpu_mem_info,
                        data_ptr,
                        data_len,
                        merged_shape.as_ptr(),
                        merged_shape.len(),
                        core_dtype_to_ort(binding.dtype),
                        &mut ort_val,
                    ),
                    "CreateTensorWithDataAsOrtValue",
                    true,
                )?;
            }
            in_guard.push(ort_val);

            unsafe {
                lib.check(
                    (lib.bind_input)(io_binding, binding.c_name.as_ptr(), ort_val),
                    "BindInput",
                    true,
                )?;
            }
        }

        // 2. 将所有输出绑定至 CPU MemoryInfo（GPU EP 自动执行高效异步 D2H 并原生支持任意动态输出 Shape）
        for binding in &spec.output_bindings {
            unsafe {
                lib.check(
                    (lib.bind_output_to_device)(
                        io_binding,
                        binding.c_name.as_ptr(),
                        rt.cpu_mem_info,
                    ),
                    "BindOutputToDevice",
                    true,
                )?;
            }
        }

        // 3. 执行推理并同步输出
        unsafe {
            lib.check(
                (lib.run_with_binding)(spec.session.as_ptr(), ptr::null(), io_binding),
                "RunWithBinding",
                false,
            )?;
            lib.check(
                (lib.synchronize_bound_outputs)(io_binding),
                "SynchronizeBoundOutputs",
                false,
            )?;
        }

        // 4. 取回绑定输出数组并精确按实际 shape 提取字节（确保数组指针与每个 OrtValue 均零泄漏释放）
        let mut out_vals_ptr: *mut *mut OrtValue = ptr::null_mut();
        let mut out_count: usize = 0;
        unsafe {
            lib.check(
                (lib.get_bound_output_values)(
                    io_binding,
                    rt.allocator,
                    &mut out_vals_ptr,
                    &mut out_count,
                ),
                "GetBoundOutputValues",
                false,
            )?;
        }

        let mut out_guard = OrtValueGuard::new(lib, out_count);
        if !out_vals_ptr.is_null() {
            unsafe {
                for i in 0..out_count {
                    out_guard.push(*out_vals_ptr.add(i));
                }
                let _ = (lib.allocator_free)(rt.allocator, out_vals_ptr as *mut c_void);
            }
        }

        let tensors = extract_output_tensors(lib, &spec.output_bindings, &out_guard.values)?;

        unsafe {
            (lib.clear_bound_inputs)(io_binding);
            (lib.clear_bound_outputs)(io_binding);
        }

        Ok(BatchOutput { tensors })
    }

    fn execute_with_run(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError> {
        let spec = &self.spec;
        let lib = spec.lib;
        let rt = self.runtime.as_mut().ok_or_else(|| InferError::Backend {
            message: "onnxruntime instance not initialized".into(),
            recoverable: false,
        })?;

        let mut in_guard = OrtValueGuard::new(lib, spec.input_bindings.len());
        rt.in_ptrs.clear();

        for (in_idx, binding) in spec.input_bindings.iter().enumerate() {
            let merged_shape =
                resolve_merged_input_shape(spec.metadata.max_batch_size, batch, in_idx, binding)?;
            let (data_ptr, data_len) =
                prepare_input_slice(batch, in_idx, &mut rt.staging_inputs[in_idx]);

            let mut ort_val: *mut OrtValue = ptr::null_mut();
            unsafe {
                lib.check(
                    (lib.create_tensor_with_data)(
                        rt.cpu_mem_info,
                        data_ptr,
                        data_len,
                        merged_shape.as_ptr(),
                        merged_shape.len(),
                        core_dtype_to_ort(binding.dtype),
                        &mut ort_val,
                    ),
                    "CreateTensorWithDataAsOrtValue",
                    true,
                )?;
            }
            in_guard.push(ort_val);
            rt.in_ptrs.push(ort_val as *const OrtValue);
        }

        rt.raw_outputs.fill(ptr::null_mut());

        unsafe {
            lib.check(
                (lib.run)(
                    spec.session.as_ptr(),
                    ptr::null(),
                    rt.in_names.as_ptr(),
                    rt.in_ptrs.as_ptr(),
                    rt.in_ptrs.len(),
                    rt.out_names.as_ptr(),
                    rt.out_names.len(),
                    rt.raw_outputs.as_mut_ptr(),
                ),
                "Run",
                false,
            )?;
        }

        let mut out_guard = OrtValueGuard::new(lib, rt.raw_outputs.len());
        for v in rt.raw_outputs.iter_mut() {
            out_guard.push(std::mem::replace(v, ptr::null_mut()));
        }

        let tensors = extract_output_tensors(lib, &spec.output_bindings, &out_guard.values)?;
        Ok(BatchOutput { tensors })
    }
}

impl ModelInstance for OrtModelInstance {
    fn init_on_thread(&mut self) -> Result<(), InferError> {
        let spec = &self.spec;
        let lib = spec.lib;

        let mut rt = ActiveOrtRuntime {
            lib,
            allocator: ptr::null_mut(),
            cpu_mem_info: ptr::null_mut(),
            io_binding: ptr::null_mut(),
            staging_inputs: vec![Vec::new(); spec.input_bindings.len()],
            in_names: spec
                .input_bindings
                .iter()
                .map(|b| b.c_name.as_ptr())
                .collect(),
            out_names: spec
                .output_bindings
                .iter()
                .map(|b| b.c_name.as_ptr())
                .collect(),
            in_ptrs: Vec::with_capacity(spec.input_bindings.len()),
            raw_outputs: vec![ptr::null_mut(); spec.output_bindings.len()],
        };

        let init_res = (|| -> Result<(), InferError> {
            unsafe {
                lib.check(
                    (lib.get_default_allocator)(&mut rt.allocator),
                    "GetAllocatorWithDefaultOptions",
                    false,
                )?;
                lib.check(
                    (lib.create_cpu_memory_info)(
                        ORT_ALLOCATOR_ARENA,
                        ORT_MEM_TYPE_DEFAULT,
                        &mut rt.cpu_mem_info,
                    ),
                    "CreateCpuMemoryInfo",
                    false,
                )?;
                if spec.use_iobinding {
                    lib.check(
                        (lib.create_io_binding)(spec.session.as_ptr(), &mut rt.io_binding),
                        "CreateIoBinding",
                        false,
                    )?;
                }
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
            ep = spec.provider.label(),
            iobinding = spec.use_iobinding,
            "onnxruntime instance initialized"
        );
        Ok(())
    }

    fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError> {
        let use_iobinding = self.spec.use_iobinding;
        let res = if use_iobinding {
            self.execute_with_iobinding(batch)
        } else {
            self.execute_with_run(batch)
        };
        if res.is_ok() {
            debug!(
                model = %self.spec.metadata.name,
                device = self.spec.device_id,
                instance = self.instance_id,
                total_batch = batch.total_batch,
                "onnxruntime batch executed"
            );
        }
        res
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

impl Drop for OrtModelInstance {
    fn drop(&mut self) {
        self.shutdown_on_thread();
    }
}

/// 单请求时零拷贝直接返回 `TensorData` 切片指针；多请求时合并至可复用连续暂存缓冲
fn prepare_input_slice(
    batch: &BatchInput,
    in_idx: usize,
    staging: &mut Vec<u8>,
) -> (*mut c_void, usize) {
    if batch.requests.len() == 1 {
        let slice = batch.requests[0].tensors[in_idx].data.as_slice();
        return (slice.as_ptr() as *mut c_void, slice.len());
    }

    let total_bytes: usize = batch
        .requests
        .iter()
        .map(|r| r.tensors[in_idx].data.len())
        .sum();
    staging.clear();
    if staging.capacity() < total_bytes {
        staging.reserve(total_bytes - staging.len());
    }
    for req in &batch.requests {
        staging.extend_from_slice(req.tensors[in_idx].data.as_slice());
    }
    (staging.as_mut_ptr() as *mut c_void, staging.len())
}

fn resolve_merged_input_shape(
    max_batch_size: usize,
    batch: &BatchInput,
    in_idx: usize,
    binding: &OrtTensorBinding,
) -> Result<Vec<i64>, InferError> {
    let first = batch.requests.first().ok_or_else(|| {
        InferError::InvalidArgument("cannot execute empty batch in ONNX Runtime backend".into())
    })?;
    let mut merged = first.tensors[in_idx].shape.clone();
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
    Ok(merged)
}

fn extract_output_tensors(
    lib: &'static OrtLib,
    output_bindings: &[OrtTensorBinding],
    values: &[*mut OrtValue],
) -> Result<Vec<TensorBuf>, InferError> {
    if values.len() != output_bindings.len() {
        return Err(InferError::Internal(format!(
            "ONNX Runtime returned {} output values, expected {}",
            values.len(),
            output_bindings.len()
        )));
    }

    let mut tensors = Vec::with_capacity(values.len());
    for (binding, &val) in output_bindings.iter().zip(values.iter()) {
        if val.is_null() {
            return Err(InferError::Internal(format!(
                "ONNX Runtime returned null OrtValue for output '{}'",
                binding.api_name
            )));
        }

        let mut shape_info: *mut OrtTensorTypeAndShapeInfo = ptr::null_mut();
        unsafe {
            lib.check(
                (lib.get_tensor_type_and_shape)(val, &mut shape_info),
                "GetTensorTypeAndShape",
                false,
            )?;
        }

        let shape_res = (|| -> Result<(DataType, Vec<i64>), InferError> {
            let mut elem_type = 0;
            let mut ndims: usize = 0;
            unsafe {
                lib.check(
                    (lib.get_tensor_element_type)(shape_info, &mut elem_type),
                    "GetTensorElementType(output)",
                    false,
                )?;
                lib.check(
                    (lib.get_dimensions_count)(shape_info, &mut ndims),
                    "GetDimensionsCount(output)",
                    false,
                )?;
            }
            let dtype = crate::ffi::ort_dtype_to_core(elem_type).unwrap_or(binding.dtype);
            let mut dims = vec![0i64; ndims];
            if ndims > 0 {
                unsafe {
                    lib.check(
                        (lib.get_dimensions)(shape_info, dims.as_mut_ptr(), ndims),
                        "GetDimensions(output)",
                        false,
                    )?;
                }
            }
            Ok((dtype, dims))
        })();

        unsafe {
            (lib.release_tensor_type_and_shape_info)(shape_info);
        }
        let (dtype, shape) = shape_res?;
        let byte_size = TensorBuf::expected_byte_size(&shape, dtype)?;

        let data = if byte_size == 0 {
            Bytes::new()
        } else {
            let mut raw_ptr: *mut c_void = ptr::null_mut();
            unsafe {
                lib.check(
                    (lib.get_tensor_mutable_data)(val, &mut raw_ptr),
                    "GetTensorMutableData",
                    false,
                )?;
                if raw_ptr.is_null() {
                    return Err(InferError::Internal(format!(
                        "ONNX Runtime output '{}' data pointer is null",
                        binding.api_name
                    )));
                }
                let slice = std::slice::from_raw_parts(raw_ptr as *const u8, byte_size);
                Bytes::copy_from_slice(slice)
            }
        };

        tensors.push(TensorBuf {
            dtype,
            shape,
            data: data.into(),
        });
    }

    Ok(tensors)
}
