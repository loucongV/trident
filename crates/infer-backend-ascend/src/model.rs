use std::ffi::{CStr, CString};
use std::fs;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use infer_core::{
    DataType, InferError, LoadedModel, ModelInstance, ModelLoadOptions, ModelMetadata, TensorDesc,
};
use parking_lot::Mutex;
use tracing::info;

use crate::device::{DeviceBuffer, SharedDeviceWeight};
use crate::ffi::{
    acl_dtype_to_core, aclmdlBatch, aclmdlDesc, aclmdlIODims, aclrtContext, loaded_ascend_lib,
    AscendLib, ACL_DYNAMIC_TENSOR_NAME, ACL_SUCCESS,
};
use crate::instance::AscendModelInstance;

/// 探测阶段已加载好的首个模型实例句柄，供 Instance 0 直接接管复用（消除冗余一次完整 Load/Unload，大幅提速冷启动）
pub(crate) struct PreloadedModel {
    pub context: aclrtContext,
    pub model_id: Option<u32>,
    pub work_buf: DeviceBuffer,
    pub owned_weight_buf: Option<DeviceBuffer>,
}

unsafe impl Send for PreloadedModel {}

impl PreloadedModel {
    /// 在当前已绑定对应 ACL Context 的线程中释放预加载句柄及关联显存（早于 Context 销毁）。
    ///
    /// # Safety
    /// 调用方必须已在当前线程绑定 `self.context`（若非空）。
    pub(crate) unsafe fn cleanup_in_current_context(&mut self, lib: &'static AscendLib) {
        if let Some(mid) = self.model_id.take() {
            let _ = (lib.aclmdlUnload)(mid);
        }
        self.work_buf.free_in_thread();
        if let Some(ref mut w) = self.owned_weight_buf {
            w.free_in_thread();
        }
    }
}

impl Drop for PreloadedModel {
    fn drop(&mut self) {
        if self.context.is_null() && self.model_id.is_none() {
            return;
        }
        let Some(lib) = loaded_ascend_lib() else {
            return;
        };
        unsafe {
            if !self.context.is_null() {
                let _ = (lib.aclrtSetCurrentContext)(self.context);
            }
            self.cleanup_in_current_context(lib);
            if !self.context.is_null() {
                let _ = (lib.aclrtDestroyContext)(self.context);
                self.context = ptr::null_mut();
            }
        }
    }
}

/// 单个 `.om` 输入/输出张量的底层绑定描述
#[derive(Debug, Clone)]
pub struct OmTensorBinding {
    /// `.om` 内部原始索引（含隐藏动态张量偏移后的真实索引）
    pub om_index: usize,
    /// `.om` 内部原始名称（用于日志核对 ATC 改名情况）
    pub om_name: String,
    /// 对外暴露的 Triton 协议名（来自 config.pbtxt 或回退为 om_name）
    pub api_name: String,
    pub dtype: DataType,
    /// `.om` 报告的完整维度（含 batch 维）
    pub om_dims: Vec<i64>,
    /// `.om` 预分配的最大缓冲字节数（覆盖最大档位 batch）
    pub max_byte_size: usize,
}

/// 同卡多实例共享的只读模型规格（通过 `Arc` 零拷贝透传给各 `AscendModelInstance`）
pub(crate) struct AscendModelSpec {
    pub(crate) lib: &'static AscendLib,
    /// 单次从磁盘读入的 `.om` 字节缓冲，供同卡其余实例及故障重建直接 `aclmdlLoadFromMemWithMem`（零重复磁盘 IO）
    pub(crate) om_bytes: Vec<u8>,
    pub(crate) device_id: i32,
    pub(crate) device_lock: Arc<Mutex<()>>,
    pub(crate) work_size: usize,
    pub(crate) weight_size: usize,
    pub(crate) share_weights: bool,
    pub(crate) shared_weight: Option<Arc<SharedDeviceWeight>>,
    /// 探测阶段已加载好的首个模型句柄，由首个创建的 `AscendModelInstance` 接管复用
    pub(crate) preloaded: Mutex<Option<PreloadedModel>>,
    pub(crate) metadata: ModelMetadata,
    pub(crate) input_bindings: Vec<OmTensorBinding>,
    pub(crate) output_bindings: Vec<OmTensorBinding>,
    /// 隐藏的 `ascend_mbatch_shape_data` 输入索引及缓冲区大小（静态 batch 模型为 `None`）
    pub(crate) dynamic_batch_input: Option<(usize, usize)>,
    pub(crate) dynamic_batches: Vec<usize>,
    /// 静态 batch 模型固定第 0 维大小（动态 batch 模型为 `None`）
    pub(crate) static_batch_size: Option<usize>,
}

/// 单卡上的昇腾已加载模型（同卡多实例共享 `AscendModelSpec` 中的只读权重、`.om` 字节缓冲与元信息）
pub struct AscendLoadedModel {
    spec: Arc<AscendModelSpec>,
}

impl AscendLoadedModel {
    /// 在 `device_lock` 串行保护下读盘一次 `.om`、查询大小、加载共享权重并提取/校验元数据，
    /// 同时保留探测加载的 `(context, model_id, work_buf)` 给首个实例零成本复用。
    pub fn load(
        lib: &'static AscendLib,
        model_path: &Path,
        device_id: i32,
        device_lock: Arc<Mutex<()>>,
        options: &ModelLoadOptions,
    ) -> Result<Arc<Self>, InferError> {
        let om_bytes = fs::read(model_path).map_err(|e| {
            InferError::InvalidConfig(format!(
                "failed to read .om model '{}': {}",
                model_path.display(),
                e
            ))
        })?;

        let guard = device_lock.lock();

        let mut work_size: usize = 0;
        let mut weight_size: usize = 0;
        unsafe {
            lib.check(
                (lib.aclmdlQuerySizeFromMem)(
                    om_bytes.as_ptr() as *const _,
                    om_bytes.len(),
                    &mut work_size,
                    &mut weight_size,
                ),
                "aclmdlQuerySizeFromMem",
                false,
            )?;
        }

        let mut ctx = ptr::null_mut();
        unsafe {
            lib.check((lib.aclrtSetDevice)(device_id), "aclrtSetDevice", false)?;
            lib.check(
                (lib.aclrtCreateContext)(&mut ctx, device_id),
                "aclrtCreateContext(preload)",
                false,
            )?;
            lib.check(
                (lib.aclrtSetCurrentContext)(ctx),
                "aclrtSetCurrentContext(preload)",
                false,
            )?;
        }

        let mut shared_weight_raw = if options.share_weights {
            Some(unsafe { SharedDeviceWeight::alloc(lib, device_id, weight_size)? })
        } else {
            None
        };

        let mut preloaded = PreloadedModel {
            context: ctx,
            model_id: None,
            work_buf: DeviceBuffer::empty(),
            owned_weight_buf: None,
        };

        let inspect_result = (|| -> Result<InspectedOm, InferError> {
            preloaded.work_buf =
                unsafe { DeviceBuffer::alloc(lib, work_size, "aclrtMalloc(preload_work)")? };

            let weight_ptr = if let Some(ref sw) = shared_weight_raw {
                sw.as_ptr()
            } else {
                let owned = unsafe {
                    DeviceBuffer::alloc(lib, weight_size, "aclrtMalloc(preload_weight)")?
                };
                let ptr = owned.as_ptr();
                preloaded.owned_weight_buf = Some(owned);
                ptr
            };

            let mut model_id: u32 = 0;
            unsafe {
                lib.check(
                    (lib.aclmdlLoadFromMemWithMem)(
                        om_bytes.as_ptr() as *const _,
                        om_bytes.len(),
                        &mut model_id,
                        preloaded.work_buf.as_ptr(),
                        work_size,
                        weight_ptr,
                        weight_size,
                    ),
                    "aclmdlLoadFromMemWithMem(preload)",
                    false,
                )?;
            }
            preloaded.model_id = Some(model_id);

            let desc = unsafe { (lib.aclmdlCreateDesc)() };
            if desc.is_null() {
                return Err(InferError::Internal("aclmdlCreateDesc returned null".into()));
            }

            let inspect = unsafe {
                let res = lib
                    .check((lib.aclmdlGetDesc)(desc, model_id), "aclmdlGetDesc", false)
                    .and_then(|_| inspect_om_desc(lib, desc, options));
                let _ = (lib.aclmdlDestroyDesc)(desc);
                res
            }?;

            Ok(inspect)
        })();

        // 失败时在当前绑定的 Context 内彻底清理已分配句柄与共享权重，防止泄漏或悬垂
        let inspected = match inspect_result {
            Ok(v) => v,
            Err(err) => {
                unsafe {
                    preloaded.cleanup_in_current_context(lib);
                    if let Some(ref mut sw) = shared_weight_raw {
                        sw.free_in_thread();
                    }
                    if !preloaded.context.is_null() {
                        let _ = (lib.aclrtDestroyContext)(preloaded.context);
                        preloaded.context = ptr::null_mut();
                    }
                }
                drop(guard);
                return Err(err);
            }
        };

        drop(guard);
        let shared_weight = shared_weight_raw.map(Arc::new);

        for b in &inspected.input_bindings {
            info!(
                model = %options.model_name,
                device = device_id,
                api_name = %b.api_name,
                om_name = %b.om_name,
                om_index = b.om_index,
                dtype = %b.dtype,
                om_dims = ?b.om_dims,
                "bound ascend input tensor"
            );
        }
        for b in &inspected.output_bindings {
            info!(
                model = %options.model_name,
                device = device_id,
                api_name = %b.api_name,
                om_name = %b.om_name,
                om_index = b.om_index,
                dtype = %b.dtype,
                om_dims = ?b.om_dims,
                "bound ascend output tensor"
            );
        }

        Ok(Arc::new(Self {
            spec: Arc::new(AscendModelSpec {
                lib,
                om_bytes,
                device_id,
                device_lock,
                work_size,
                weight_size,
                share_weights: options.share_weights,
                shared_weight,
                preloaded: Mutex::new(Some(preloaded)),
                metadata: inspected.metadata,
                input_bindings: inspected.input_bindings,
                output_bindings: inspected.output_bindings,
                dynamic_batch_input: inspected.dynamic_batch_input,
                dynamic_batches: inspected.dynamic_batches,
                static_batch_size: inspected.static_batch_size,
            }),
        }))
    }
}

impl LoadedModel for AscendLoadedModel {
    fn metadata(&self) -> &ModelMetadata {
        &self.spec.metadata
    }

    fn supported_dynamic_batches(&self) -> &[usize] {
        &self.spec.dynamic_batches
    }

    fn create_instance(&self, instance_id: usize) -> Result<Box<dyn ModelInstance>, InferError> {
        Ok(Box::new(AscendModelInstance::new(
            instance_id,
            Arc::clone(&self.spec),
        )))
    }
}

struct InspectedOm {
    metadata: ModelMetadata,
    input_bindings: Vec<OmTensorBinding>,
    output_bindings: Vec<OmTensorBinding>,
    dynamic_batch_input: Option<(usize, usize)>,
    dynamic_batches: Vec<usize>,
    static_batch_size: Option<usize>,
}

unsafe fn inspect_om_desc(
    lib: &'static AscendLib,
    desc: *mut aclmdlDesc,
    options: &ModelLoadOptions,
) -> Result<InspectedOm, InferError> {
    // 1. 探测动态 Batch 隐藏输入索引及合法档位
    let dyn_name = CString::new(ACL_DYNAMIC_TENSOR_NAME).unwrap();
    let mut dyn_idx: usize = 0;
    let has_dyn_input =
        (lib.aclmdlGetInputIndexByName)(desc, dyn_name.as_ptr(), &mut dyn_idx) == ACL_SUCCESS;

    let mut batch_info = aclmdlBatch::default();
    let mut dynamic_batches = Vec::new();
    if (lib.aclmdlGetDynamicBatch)(desc, &mut batch_info) == ACL_SUCCESS && batch_info.batchCount > 0
    {
        for &raw_b in batch_info
            .batch
            .iter()
            .take(batch_info.batchCount.min(batch_info.batch.len()))
        {
            let b = raw_b as usize;
            if b > 0 {
                dynamic_batches.push(b);
            }
        }
        dynamic_batches.sort_unstable();
        dynamic_batches.dedup();
    }

    let dynamic_batch_input = if has_dyn_input && !dynamic_batches.is_empty() {
        let dyn_bytes = (lib.aclmdlGetInputSizeByIndex)(desc, dyn_idx);
        Some((dyn_idx, dyn_bytes))
    } else {
        None
    };

    // 2. 枚举全部非隐藏输入张量
    let num_inputs = (lib.aclmdlGetNumInputs)(desc);
    let mut raw_inputs = Vec::new();
    for i in 0..num_inputs {
        if dynamic_batch_input.map(|(di, _)| di == i).unwrap_or(false) {
            continue;
        }
        let name_ptr = (lib.aclmdlGetInputNameByIndex)(desc, i);
        let om_name = if name_ptr.is_null() {
            format!("input_{i}")
        } else {
            CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
        };
        let acl_dt = (lib.aclmdlGetInputDataType)(desc, i);
        let dtype = acl_dtype_to_core(acl_dt).ok_or_else(|| {
            InferError::InvalidConfig(format!(
                "model '{}' input '{}' has unsupported ACL dtype {:?}",
                options.model_name, om_name, acl_dt
            ))
        })?;
        let mut io_dims = aclmdlIODims::default();
        lib.check(
            (lib.aclmdlGetInputDims)(desc, i, &mut io_dims),
            "aclmdlGetInputDims",
            false,
        )?;
        let dims = io_dims.dims[..io_dims.dimCount].to_vec();
        let max_byte_size = (lib.aclmdlGetInputSizeByIndex)(desc, i);
        raw_inputs.push((i, om_name, dtype, dims, max_byte_size));
    }

    // 3. 枚举全部输出张量
    let num_outputs = (lib.aclmdlGetNumOutputs)(desc);
    let mut raw_outputs = Vec::new();
    for i in 0..num_outputs {
        let name_ptr = (lib.aclmdlGetOutputNameByIndex)(desc, i);
        let om_name = if name_ptr.is_null() {
            format!("output_{i}")
        } else {
            CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
        };
        let acl_dt = (lib.aclmdlGetOutputDataType)(desc, i);
        let dtype = acl_dtype_to_core(acl_dt).ok_or_else(|| {
            InferError::InvalidConfig(format!(
                "model '{}' output '{}' has unsupported ACL dtype {:?}",
                options.model_name, om_name, acl_dt
            ))
        })?;
        let mut io_dims = aclmdlIODims::default();
        lib.check(
            (lib.aclmdlGetOutputDims)(desc, i, &mut io_dims),
            "aclmdlGetOutputDims",
            false,
        )?;
        let dims = io_dims.dims[..io_dims.dimCount].to_vec();
        let max_byte_size = (lib.aclmdlGetOutputSizeByIndex)(desc, i);
        raw_outputs.push((i, om_name, dtype, dims, max_byte_size));
    }

    // 4. 校验动态/静态 Batch 档位与 config.pbtxt 对齐
    let static_batch_size = if dynamic_batches.is_empty() && options.max_batch_size > 0 {
        let inferred = raw_inputs
            .first()
            .and_then(|(_, _, _, dims, _)| dims.first().copied())
            .filter(|&d| d > 0)
            .map(|d| d as usize);
        if let Some(sb) = inferred {
            if options.max_batch_size > sb {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' static .om batch size {} is smaller than config max_batch_size {}",
                    options.model_name, sb, options.max_batch_size
                )));
            }
        }
        inferred
    } else {
        if let Some(ref db) = options.dynamic_batching {
            for &pref in &db.preferred_batch_sizes {
                if select_target_batch(pref, &dynamic_batches).is_none() {
                    return Err(InferError::InvalidConfig(format!(
                        "model '{}' preferred_batch_size {} exceeds .om dynamic batch profiles {:?}",
                        options.model_name, pref, dynamic_batches
                    )));
                }
            }
        }
        None
    };

    // 5. 执行名称优先 + 位置回退映射（解决 ATC 改名导致无法匹配 "input"/"output" 的问题）
    let (input_bindings, final_inputs) = bind_tensors(
        &options.model_name,
        "input",
        options.max_batch_size,
        &options.declared_inputs,
        raw_inputs,
    )?;
    let (output_bindings, final_outputs) = bind_tensors(
        &options.model_name,
        "output",
        options.max_batch_size,
        &options.declared_outputs,
        raw_outputs,
    )?;

    let metadata = ModelMetadata {
        name: options.model_name.clone(),
        version: options.model_version.clone(),
        backend: "ascend".to_string(),
        max_batch_size: options.max_batch_size,
        inputs: final_inputs,
        outputs: final_outputs,
        dynamic_batching: options.dynamic_batching.clone(),
        instance_groups: options.instance_groups.clone(),
        default_model_filename: options.default_model_filename.clone(),
        max_queue_size: options.max_queue_size,
        default_timeout_ms: options.default_timeout_ms,
        parameters: options.parameters.clone(),
    };

    Ok(InspectedOm {
        metadata,
        input_bindings,
        output_bindings,
        dynamic_batch_input,
        dynamic_batches,
        static_batch_size,
    })
}

/// 纯函数：根据实际 batch 挑选最小的合法动态档位（例如档位 `[1, 2, 4]` 时 `actual=2 -> 2`, `actual=3 -> 4`）
pub fn select_target_batch(actual_batch: usize, supported_profiles: &[usize]) -> Option<usize> {
    supported_profiles
        .iter()
        .copied()
        .filter(|&p| p >= actual_batch)
        .min()
}

/// 纯函数：将 `config.pbtxt` 声明的张量绑定到 `.om` 原始张量（名称精确匹配优先，未命中时按索引位置绑定）
pub fn bind_tensors(
    model_name: &str,
    kind: &str,
    max_batch_size: usize,
    declared: &[TensorDesc],
    raw: Vec<(usize, String, DataType, Vec<i64>, usize)>,
) -> Result<(Vec<OmTensorBinding>, Vec<TensorDesc>), InferError> {
    if declared.is_empty() {
        let mut bindings = Vec::with_capacity(raw.len());
        let mut descs = Vec::with_capacity(raw.len());
        for (om_index, om_name, dtype, om_dims, max_byte_size) in raw {
            let api_dims = if max_batch_size > 0 && !om_dims.is_empty() {
                om_dims[1..].to_vec()
            } else {
                om_dims.clone()
            };
            descs.push(TensorDesc {
                name: om_name.clone(),
                dtype,
                dims: api_dims,
            });
            bindings.push(OmTensorBinding {
                om_index,
                om_name: om_name.clone(),
                api_name: om_name,
                dtype,
                om_dims,
                max_byte_size,
            });
        }
        return Ok((bindings, descs));
    }

    if declared.len() != raw.len() {
        return Err(InferError::InvalidConfig(format!(
            "model '{}' config declares {} {} tensors, but .om has {}",
            model_name,
            declared.len(),
            kind,
            raw.len()
        )));
    }

    let mut used = vec![false; raw.len()];
    let mut bindings = Vec::with_capacity(declared.len());
    let mut descs = Vec::with_capacity(declared.len());

    for (pos, decl) in declared.iter().enumerate() {
        let matched_idx = raw
            .iter()
            .enumerate()
            .find(|(idx, (_, om_name, _, _, _))| !used[*idx] && om_name == &decl.name)
            .map(|(idx, _)| idx)
            .unwrap_or(pos);

        if used[matched_idx] {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' {} tensor '{}' positional binding conflict at index {}",
                model_name, kind, decl.name, matched_idx
            )));
        }
        used[matched_idx] = true;

        let (om_index, ref om_name, om_dtype, ref om_dims, max_byte_size) = raw[matched_idx];
        if om_dtype != decl.dtype {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' {} tensor '{}' dtype mismatch: config declares {}, .om has {}",
                model_name, kind, decl.name, decl.dtype, om_dtype
            )));
        }

        bindings.push(OmTensorBinding {
            om_index,
            om_name: om_name.clone(),
            api_name: decl.name.clone(),
            dtype: om_dtype,
            om_dims: om_dims.clone(),
            max_byte_size,
        });
        descs.push(decl.clone());
    }

    Ok((bindings, descs))
}

#[cfg(test)]
mod tests {
    use super::{bind_tensors, select_target_batch};
    use infer_core::{DataType, TensorDesc};

    #[test]
    fn select_smallest_valid_dynamic_batch_profile() {
        let profiles = [1, 2, 4, 8];
        assert_eq!(select_target_batch(1, &profiles), Some(1));
        assert_eq!(select_target_batch(2, &profiles), Some(2));
        assert_eq!(select_target_batch(3, &profiles), Some(4));
        assert_eq!(select_target_batch(9, &profiles), None);
    }

    #[test]
    fn positional_binding_handles_atc_renamed_tensors() {
        let declared = vec![TensorDesc {
            name: "output".into(),
            dtype: DataType::Fp32,
            dims: vec![1],
        }];
        let raw = vec![(
            0,
            "PartitionedCall_Sigmoid_0:0".into(),
            DataType::Fp32,
            vec![2, 1],
            8,
        )];

        let (bindings, descs) = bind_tensors("aigc", "output", 2, &declared, raw).unwrap();
        assert_eq!(bindings[0].api_name, "output");
        assert_eq!(bindings[0].om_name, "PartitionedCall_Sigmoid_0:0");
        assert_eq!(descs[0].name, "output");
    }
}
