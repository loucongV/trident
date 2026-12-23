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

use crate::ffi::{
    trt_dtype_to_core, TrtEngine, TrtShimLib, TrtTensorInfo, TRIDENT_TRT_MAX_DIMS,
};
use crate::instance::TrtModelInstance;
use crate::SharedTrtRuntime;

/// 同卡共享的只读 TensorRT `ICudaEngine` 句柄（多个 `IExecutionContext` 实例复用同一份 GPU 权重显存）
pub(crate) struct SharedTrtEngine {
    lib: &'static TrtShimLib,
    raw: *mut TrtEngine,
}

// ICudaEngine 在同卡多 IExecutionContext 间只读共享，仅在最后一个 Arc 归零后销毁
unsafe impl Send for SharedTrtEngine {}
unsafe impl Sync for SharedTrtEngine {}

impl SharedTrtEngine {
    pub(crate) fn as_ptr(&self) -> *mut TrtEngine {
        self.raw
    }
}

impl Drop for SharedTrtEngine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (self.lib.engine_destroy)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// 单个 TensorRT I/O 张量的底层绑定描述
#[derive(Debug, Clone)]
pub struct TrtTensorBinding {
    /// Engine 内部原始名称
    pub trt_name: String,
    /// 预构建的 C 字符串（热路径 `submit_batch` 零分配）
    pub c_name: CString,
    /// 对外暴露的 Triton 协议名称
    pub api_name: String,
    pub dtype: DataType,
    /// Engine 声明的原始维度（动态维为 `-1`）
    pub trt_dims: Vec<i64>,
    pub min_dims: Vec<i64>,
    pub opt_dims: Vec<i64>,
    pub max_dims: Vec<i64>,
    /// 对应 `max_dims` 的缓冲区容量（字节）
    pub max_byte_size: usize,
}

/// 同卡多实例共享的只读模型规格
pub(crate) struct TrtModelSpec {
    pub(crate) lib: &'static TrtShimLib,
    /// 注意字段声明顺序：`engine` 必须在 `_runtime_guard` 之前声明，确保 `ICudaEngine` 总是早于 `IRuntime` 销毁
    pub(crate) engine: SharedTrtEngine,
    pub(crate) _runtime_guard: Option<Arc<SharedTrtRuntime>>,
    pub(crate) device_id: i32,
    pub(crate) device_lock: Arc<Mutex<()>>,
    pub(crate) profile_index: i32,
    pub(crate) enable_cuda_graph: bool,
    pub(crate) metadata: ModelMetadata,
    pub(crate) input_bindings: Vec<TrtTensorBinding>,
    pub(crate) output_bindings: Vec<TrtTensorBinding>,
    pub(crate) dynamic_batches: Vec<usize>,
}

/// 单卡上的 TensorRT 已加载模型（同卡多实例共用 1 份 `ICudaEngine` 只读权重）
pub struct TrtLoadedModel {
    spec: Arc<TrtModelSpec>,
}

impl TrtLoadedModel {
    /// 单次读盘 `.plan`/`.engine` 并在 `device_lock` 保护下反序列化为共享 `ICudaEngine`
    pub(crate) fn load(
        lib: &'static TrtShimLib,
        runtime: Arc<SharedTrtRuntime>,
        model_path: &Path,
        device_id: i32,
        device_lock: Arc<Mutex<()>>,
        options: &ModelLoadOptions,
    ) -> Result<Arc<Self>, InferError> {
        let profile_index = parse_profile_index(options)?;
        let enable_cuda_graph = parse_enable_cuda_graph(options)?;

        let plan_bytes = fs::read(model_path).map_err(|e| {
            InferError::InvalidConfig(format!(
                "failed to read TensorRT engine '{}': {}",
                model_path.display(),
                e
            ))
        })?;
        if plan_bytes.is_empty() {
            return Err(InferError::InvalidConfig(format!(
                "TensorRT engine '{}' is empty",
                model_path.display()
            )));
        }

        Self::load_from_bytes(
            lib,
            Some(runtime),
            &plan_bytes,
            device_id,
            device_lock,
            profile_index,
            enable_cuda_graph,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_bytes(
        lib: &'static TrtShimLib,
        runtime: Option<Arc<SharedTrtRuntime>>,
        plan_bytes: &[u8],
        device_id: i32,
        device_lock: Arc<Mutex<()>>,
        profile_index: i32,
        enable_cuda_graph: bool,
        options: &ModelLoadOptions,
    ) -> Result<Arc<Self>, InferError> {
        let guard = device_lock.lock();
        let runtime_ptr = runtime
            .as_ref()
            .map(|r| r.as_ptr())
            .unwrap_or(ptr::null_mut());

        let mut raw_engine: *mut TrtEngine = ptr::null_mut();
        unsafe {
            lib.check(
                (lib.engine_load)(
                    runtime_ptr,
                    device_id,
                    plan_bytes.as_ptr() as *const _,
                    plan_bytes.len(),
                    profile_index,
                    &mut raw_engine,
                ),
                "engine_load",
                false,
            )?;
        }
        if raw_engine.is_null() {
            return Err(InferError::Backend {
                message: "TRT engine_load succeeded but returned null engine".into(),
                recoverable: false,
            });
        }
        let engine = SharedTrtEngine {
            lib,
            raw: raw_engine,
        };

        let num_profiles = unsafe { (lib.engine_num_profiles)(engine.as_ptr()) };
        let num_tensors = unsafe { (lib.engine_num_tensors)(engine.as_ptr()) };
        if num_tensors <= 0 {
            return Err(InferError::InvalidConfig(format!(
                "TensorRT model '{}' reported {} I/O tensors",
                options.model_name, num_tensors
            )));
        }

        let mut raw_inputs = Vec::new();
        let mut raw_outputs = Vec::new();
        for idx in 0..num_tensors {
            let mut info = TrtTensorInfo::default();
            unsafe {
                lib.check(
                    (lib.engine_tensor_info)(engine.as_ptr(), idx, &mut info),
                    "engine_tensor_info",
                    false,
                )?;
            }
            let parsed = parse_raw_tensor_info(&options.model_name, &info)?;
            if info.is_input != 0 {
                raw_inputs.push(parsed);
            } else {
                raw_outputs.push(parsed);
            }
        }

        let (input_bindings, final_inputs) = bind_trt_tensors(
            &options.model_name,
            "input",
            options.max_batch_size,
            &options.declared_inputs,
            raw_inputs,
        )?;
        let (output_bindings, final_outputs) = bind_trt_tensors(
            &options.model_name,
            "output",
            options.max_batch_size,
            &options.declared_outputs,
            raw_outputs,
        )?;

        // 校验 batch 维度与 Engine Optimization Profile 上下界兼容
        let mut dynamic_batches = Vec::new();
        if options.max_batch_size > 0 {
            if let Some(first_in) = input_bindings.first() {
                if let (Some(&min_b), Some(&max_b)) =
                    (first_in.min_dims.first(), first_in.max_dims.first())
                {
                    if max_b > 0 && options.max_batch_size > max_b as usize {
                        return Err(InferError::InvalidConfig(format!(
                            "model '{}' config max_batch_size {} exceeds TensorRT profile max batch {}",
                            options.model_name, options.max_batch_size, max_b
                        )));
                    }
                    if min_b > 0 && max_b > min_b {
                        let upper = (max_b as usize).min(options.max_batch_size);
                        let lower = (min_b as usize).min(upper);
                        dynamic_batches = (lower..=upper).collect();
                    }
                }
            }
        }

        for b in &input_bindings {
            info!(
                model = %options.model_name,
                device = device_id,
                profile = profile_index,
                api_name = %b.api_name,
                trt_name = %b.trt_name,
                dtype = %b.dtype,
                trt_dims = ?b.trt_dims,
                min_dims = ?b.min_dims,
                max_dims = ?b.max_dims,
                "bound tensorrt input tensor"
            );
        }
        for b in &output_bindings {
            info!(
                model = %options.model_name,
                device = device_id,
                profile = profile_index,
                api_name = %b.api_name,
                trt_name = %b.trt_name,
                dtype = %b.dtype,
                trt_dims = ?b.trt_dims,
                max_dims = ?b.max_dims,
                "bound tensorrt output tensor"
            );
        }
        info!(
            model = %options.model_name,
            device = device_id,
            num_profiles,
            profile_index,
            enable_cuda_graph,
            "loaded shared TensorRT ICudaEngine"
        );

        let metadata = ModelMetadata {
            name: options.model_name.clone(),
            version: options.model_version.clone(),
            backend: "tensorrt".to_string(),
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

        drop(guard);

        Ok(Arc::new(Self {
            spec: Arc::new(TrtModelSpec {
                lib,
                engine,
                _runtime_guard: runtime,
                device_id,
                device_lock,
                profile_index,
                enable_cuda_graph,
                metadata,
                input_bindings,
                output_bindings,
                dynamic_batches,
            }),
        }))
    }

    pub fn num_profiles(&self) -> i32 {
        unsafe { (self.spec.lib.engine_num_profiles)(self.spec.engine.as_ptr()) }
    }

    pub fn input_bindings(&self) -> &[TrtTensorBinding] {
        &self.spec.input_bindings
    }

    pub fn output_bindings(&self) -> &[TrtTensorBinding] {
        &self.spec.output_bindings
    }
}

impl LoadedModel for TrtLoadedModel {
    fn metadata(&self) -> &ModelMetadata {
        &self.spec.metadata
    }

    fn supported_dynamic_batches(&self) -> &[usize] {
        &self.spec.dynamic_batches
    }

    fn create_instance(&self, instance_id: usize) -> Result<Box<dyn ModelInstance>, InferError> {
        Ok(Box::new(TrtModelInstance::new(
            instance_id,
            Arc::clone(&self.spec),
        )))
    }
}

#[derive(Debug, Clone)]
pub struct RawTrtTensor {
    pub name: String,
    pub dtype: DataType,
    pub dims: Vec<i64>,
    pub min_dims: Vec<i64>,
    pub opt_dims: Vec<i64>,
    pub max_dims: Vec<i64>,
    pub max_byte_size: usize,
}

fn parse_raw_tensor_info(
    model_name: &str,
    info: &TrtTensorInfo,
) -> Result<RawTrtTensor, InferError> {
    let name = unsafe { CStr::from_ptr(info.name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if name.is_empty() {
        return Err(InferError::InvalidConfig(format!(
            "TensorRT model '{}' contains tensor with empty name",
            model_name
        )));
    }
    let dtype = trt_dtype_to_core(info.dtype).ok_or_else(|| {
        InferError::InvalidConfig(format!(
            "TensorRT model '{}' tensor '{}' has unsupported dtype code {}",
            model_name, name, info.dtype
        ))
    })?;
    let nb_dims = usize::try_from(info.nb_dims).map_err(|_| {
        InferError::InvalidConfig(format!(
            "TensorRT model '{}' tensor '{}' has invalid nb_dims {}",
            model_name, name, info.nb_dims
        ))
    })?;
    if nb_dims > TRIDENT_TRT_MAX_DIMS {
        return Err(InferError::InvalidConfig(format!(
            "TensorRT model '{}' tensor '{}' nb_dims {} exceeds max {}",
            model_name, name, nb_dims, TRIDENT_TRT_MAX_DIMS
        )));
    }
    let max_byte_size = usize::try_from(info.max_byte_size).map_err(|_| {
        InferError::InvalidConfig(format!(
            "TensorRT model '{}' tensor '{}' max_byte_size {} overflows usize",
            model_name, name, info.max_byte_size
        ))
    })?;

    Ok(RawTrtTensor {
        name,
        dtype,
        dims: info.dims[..nb_dims].to_vec(),
        min_dims: info.min_dims[..nb_dims].to_vec(),
        opt_dims: info.opt_dims[..nb_dims].to_vec(),
        max_dims: info.max_dims[..nb_dims].to_vec(),
        max_byte_size,
    })
}

/// 纯函数：将 `config.pbtxt` 声明张量绑定到 TensorRT Engine 原始张量（名称精确匹配优先，未命中按位置回退）
pub fn bind_trt_tensors(
    model_name: &str,
    kind: &str,
    max_batch_size: usize,
    declared: &[TensorDesc],
    raw: Vec<RawTrtTensor>,
) -> Result<(Vec<TrtTensorBinding>, Vec<TensorDesc>), InferError> {
    if declared.is_empty() {
        let mut bindings = Vec::with_capacity(raw.len());
        let mut descs = Vec::with_capacity(raw.len());
        for t in raw {
            let api_dims = if max_batch_size > 0 && !t.dims.is_empty() {
                t.dims[1..].to_vec()
            } else {
                t.dims.clone()
            };
            let c_name = CString::new(t.name.as_str()).map_err(|_| {
                InferError::InvalidConfig(format!(
                    "model '{}' tensor name '{}' contains NUL byte",
                    model_name, t.name
                ))
            })?;
            descs.push(TensorDesc {
                name: t.name.clone(),
                dtype: t.dtype,
                dims: api_dims,
            });
            bindings.push(TrtTensorBinding {
                trt_name: t.name.clone(),
                c_name,
                api_name: t.name,
                dtype: t.dtype,
                trt_dims: t.dims,
                min_dims: t.min_dims,
                opt_dims: t.opt_dims,
                max_dims: t.max_dims,
                max_byte_size: t.max_byte_size,
            });
        }
        return Ok((bindings, descs));
    }

    if declared.len() != raw.len() {
        return Err(InferError::InvalidConfig(format!(
            "model '{}' config declares {} {} tensors, but TensorRT engine has {}",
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
            .find(|(idx, t)| !used[*idx] && t.name == decl.name)
            .map(|(idx, _)| idx)
            .unwrap_or(pos);

        if used[matched_idx] {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' {} tensor '{}' positional binding conflict at index {}",
                model_name, kind, decl.name, matched_idx
            )));
        }
        used[matched_idx] = true;

        let t = &raw[matched_idx];
        if t.dtype != decl.dtype {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' {} tensor '{}' dtype mismatch: config declares {}, engine has {}",
                model_name, kind, decl.name, decl.dtype, t.dtype
            )));
        }

        let expected_rank = decl.dims.len() + usize::from(max_batch_size > 0);
        if t.dims.len() != expected_rank {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' {} tensor '{}' rank mismatch: config expects rank {}, engine has {:?} (rank {})",
                model_name,
                kind,
                decl.name,
                expected_rank,
                t.dims,
                t.dims.len()
            )));
        }

        let c_name = CString::new(t.name.as_str()).map_err(|_| {
            InferError::InvalidConfig(format!(
                "model '{}' tensor name '{}' contains NUL byte",
                model_name, t.name
            ))
        })?;

        bindings.push(TrtTensorBinding {
            trt_name: t.name.clone(),
            c_name,
            api_name: decl.name.clone(),
            dtype: t.dtype,
            trt_dims: t.dims.clone(),
            min_dims: t.min_dims.clone(),
            opt_dims: t.opt_dims.clone(),
            max_dims: t.max_dims.clone(),
            max_byte_size: t.max_byte_size,
        });
        descs.push(decl.clone());
    }

    Ok((bindings, descs))
}

fn parse_profile_index(options: &ModelLoadOptions) -> Result<i32, InferError> {
    match options.parameters.get("trt_profile_index") {
        None => Ok(0),
        Some(raw) => {
            let idx = raw.trim().parse::<i32>().map_err(|e| {
                InferError::InvalidConfig(format!(
                    "model '{}' invalid trt_profile_index '{}': {}",
                    options.model_name, raw, e
                ))
            })?;
            if idx < 0 {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' trt_profile_index must be >= 0, got {}",
                    options.model_name, idx
                )));
            }
            Ok(idx)
        }
    }
}

fn parse_enable_cuda_graph(options: &ModelLoadOptions) -> Result<bool, InferError> {
    match options.parameters.get("enable_cuda_graph") {
        None => Ok(false),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(InferError::InvalidConfig(format!(
                "model '{}' invalid enable_cuda_graph '{}' (expected bool)",
                options.model_name, raw
            ))),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{bind_trt_tensors, RawTrtTensor};
    use infer_core::{DataType, TensorDesc};

    #[test]
    fn bind_tensors_matches_by_name_and_falls_back_by_position() {
        let declared = vec![TensorDesc {
            name: "output".into(),
            dtype: DataType::Fp32,
            dims: vec![10],
        }];
        let raw = vec![RawTrtTensor {
            name: "logits_renamed".into(),
            dtype: DataType::Fp32,
            dims: vec![-1, 10],
            min_dims: vec![1, 10],
            opt_dims: vec![2, 10],
            max_dims: vec![4, 10],
            max_byte_size: 4 * 10 * 4,
        }];

        let (bindings, descs) = bind_trt_tensors("cls", "output", 4, &declared, raw).unwrap();
        assert_eq!(bindings[0].api_name, "output");
        assert_eq!(bindings[0].trt_name, "logits_renamed");
        assert_eq!(descs[0].name, "output");
    }

    #[test]
    fn bind_tensors_rejects_dtype_and_rank_mismatch() {
        let declared = vec![TensorDesc {
            name: "input".into(),
            dtype: DataType::Fp16,
            dims: vec![3, 224, 224],
        }];
        let raw = vec![RawTrtTensor {
            name: "input".into(),
            dtype: DataType::Fp32,
            dims: vec![1, 3, 224, 224],
            min_dims: vec![1, 3, 224, 224],
            opt_dims: vec![1, 3, 224, 224],
            max_dims: vec![1, 3, 224, 224],
            max_byte_size: 3 * 224 * 224 * 4,
        }];
        assert!(bind_trt_tensors("cls", "input", 1, &declared, raw).is_err());
    }
}
