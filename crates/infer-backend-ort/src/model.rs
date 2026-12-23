use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use infer_core::{
    DataType, InferError, InstanceKind, LoadedModel, ModelInstance, ModelLoadOptions,
    ModelMetadata, TensorDesc,
};
use parking_lot::Mutex;
use tracing::info;

use crate::ffi::{
    ort_dtype_to_core, OrtAllocator, OrtCANNProviderOptions, OrtCUDAProviderOptionsV2, OrtLib,
    OrtSession, OrtSessionOptions, OrtTensorRTProviderOptionsV2, OrtTensorTypeAndShapeInfo,
    OrtTypeInfo, ORT_GRAPH_OPT_DISABLE_ALL, ORT_GRAPH_OPT_ENABLE_ALL, ORT_GRAPH_OPT_ENABLE_BASIC,
    ORT_GRAPH_OPT_ENABLE_EXTENDED,
};
use crate::instance::OrtModelInstance;
use crate::SharedOrtEnv;

/// 封闭的 ONNX Runtime Execution Provider 枚举（支持主流 GPU/国产 NPU，同时支持 `custom:<Name>` 透传定制 EP）
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionProvider {
    Cpu,
    Cuda,
    TensorRt,
    Rocm,
    MiGraphX,
    Cann,
    OpenVino,
    Custom(String),
}

impl ExecutionProvider {
    pub fn parse(options: &ModelLoadOptions) -> Result<Self, InferError> {
        if let Some(raw) = options.parameters.get("execution_provider") {
            let trimmed = raw.trim();
            if let Some(custom_name) = trimmed.strip_prefix("custom:") {
                let name = custom_name.trim();
                if name.is_empty() {
                    return Err(InferError::InvalidConfig(format!(
                        "model '{}' execution_provider 'custom:' requires non-empty provider name",
                        options.model_name
                    )));
                }
                return Ok(Self::Custom(name.to_string()));
            }
            return match trimmed.to_ascii_lowercase().as_str() {
                "cpu" => Ok(Self::Cpu),
                "cuda" => Ok(Self::Cuda),
                "tensorrt" | "trt" => Ok(Self::TensorRt),
                "rocm" => Ok(Self::Rocm),
                "migraphx" => Ok(Self::MiGraphX),
                "cann" | "ascend" => Ok(Self::Cann),
                "openvino" => Ok(Self::OpenVino),
                other => Err(InferError::InvalidConfig(format!(
                    "model '{}' unsupported execution_provider '{}' (expected cpu|cuda|tensorrt|rocm|migraphx|cann|openvino|custom:<Name>)",
                    options.model_name, other
                ))),
            };
        }

        // 未显式指定时按 instance_group.kind 选择明确默认值（不静默降级）
        let is_cpu = options
            .instance_groups
            .first()
            .map(|g| g.kind == InstanceKind::Cpu)
            .unwrap_or(false);
        if is_cpu {
            Ok(Self::Cpu)
        } else {
            Ok(Self::Cuda)
        }
    }

    pub fn label(&self) -> &str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::TensorRt => "tensorrt",
            Self::Rocm => "rocm",
            Self::MiGraphX => "migraphx",
            Self::Cann => "cann",
            Self::OpenVino => "openvino",
            Self::Custom(name) => name.as_str(),
        }
    }
}

/// 同卡共享的线程安全 `OrtSession`（ORT 的 `Run`/`RunWithBinding` 天然支持多线程并发执行，多实例共享 1 份 GPU 权重显存）
pub(crate) struct SharedOrtSession {
    lib: &'static OrtLib,
    raw: *mut OrtSession,
}

unsafe impl Send for SharedOrtSession {}
unsafe impl Sync for SharedOrtSession {}

impl SharedOrtSession {
    pub(crate) fn as_ptr(&self) -> *mut OrtSession {
        self.raw
    }
}

impl Drop for SharedOrtSession {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (self.lib.release_session)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone)]
pub struct OrtTensorBinding {
    pub ort_name: String,
    pub c_name: CString,
    pub api_name: String,
    pub dtype: DataType,
    pub ort_dims: Vec<i64>,
}

/// 同卡多实例共享的只读模型规格（`session` 在 `_env_guard` 之前声明，保证 Session 先于 Env 释放）
pub(crate) struct OrtModelSpec {
    pub(crate) lib: &'static OrtLib,
    pub(crate) session: SharedOrtSession,
    pub(crate) _env_guard: Arc<SharedOrtEnv>,
    pub(crate) device_id: i32,
    pub(crate) provider: ExecutionProvider,
    pub(crate) use_iobinding: bool,
    pub(crate) metadata: ModelMetadata,
    pub(crate) input_bindings: Vec<OrtTensorBinding>,
    pub(crate) output_bindings: Vec<OrtTensorBinding>,
}

/// 单卡上的 ONNX Runtime 已加载模型（多实例并发复用同一个 `OrtSession` 权重与独立 `OrtIoBinding`）
pub struct OrtLoadedModel {
    spec: Arc<OrtModelSpec>,
}

impl OrtLoadedModel {
    pub(crate) fn load(
        lib: &'static OrtLib,
        env: Arc<SharedOrtEnv>,
        model_path: &Path,
        device_id: i32,
        device_lock: Arc<Mutex<()>>,
        options: &ModelLoadOptions,
    ) -> Result<Arc<Self>, InferError> {
        let model_bytes = fs::read(model_path).map_err(|e| {
            InferError::InvalidConfig(format!(
                "failed to read ONNX model '{}': {}",
                model_path.display(),
                e
            ))
        })?;
        if model_bytes.is_empty() {
            return Err(InferError::InvalidConfig(format!(
                "ONNX model '{}' is empty",
                model_path.display()
            )));
        }

        Self::load_from_bytes(lib, env, &model_bytes, device_id, device_lock, options)
    }

    pub(crate) fn load_from_bytes(
        lib: &'static OrtLib,
        env: Arc<SharedOrtEnv>,
        model_bytes: &[u8],
        device_id: i32,
        device_lock: Arc<Mutex<()>>,
        options: &ModelLoadOptions,
    ) -> Result<Arc<Self>, InferError> {
        let provider = ExecutionProvider::parse(options)?;
        let opt_level = parse_opt_level(options)?;
        let default_intra = if provider == ExecutionProvider::Cpu { 4 } else { 1 };
        let intra_threads = parse_positive_i32(options, "ort_intra_op_threads", default_intra)?;
        let inter_threads = parse_positive_i32(options, "ort_inter_op_threads", 1)?;
        let enable_cuda_graph = parse_bool_param(options, "ort_enable_cuda_graph", false)?;
        // CPU 内存输入/输出路径直接走 OrtSession::Run 更高效（省去每批 Clear/Bind/Sync 开销）；
        // 仅开启 ORT CUDA Graph 时自动默认启用 IOBinding，或由用户显式通过 ort_use_iobinding 覆盖
        let use_iobinding = parse_bool_param(options, "ort_use_iobinding", enable_cuda_graph)?;
        let cudnn_search = parse_cudnn_search(options)?;
        let extra_ep_options = extract_ep_options(options);

        let guard = device_lock.lock();

        let mut sess_opts: *mut OrtSessionOptions = ptr::null_mut();
        unsafe {
            lib.check(
                (lib.create_session_options)(&mut sess_opts),
                "CreateSessionOptions",
                false,
            )?;
        }

        let create_res = (|| -> Result<SharedOrtSession, InferError> {
            unsafe {
                lib.check(
                    (lib.set_graph_opt_level)(sess_opts, opt_level),
                    "SetSessionGraphOptimizationLevel",
                    false,
                )?;
                lib.check(
                    (lib.set_intra_op_threads)(sess_opts, intra_threads),
                    "SetIntraOpNumThreads",
                    false,
                )?;
                lib.check(
                    (lib.set_inter_op_threads)(sess_opts, inter_threads),
                    "SetInterOpNumThreads",
                    false,
                )?;
                // 降低线程池自旋占用，提升多实例共享 GPU/CPU 时的 P99 稳定性
                let _ = (lib.add_session_config_entry)(
                    sess_opts,
                    c"session.intra_op.allow_spinning".as_ptr(),
                    c"0".as_ptr(),
                );
            }

            append_execution_provider(
                lib,
                sess_opts,
                &provider,
                device_id,
                enable_cuda_graph,
                &cudnn_search,
                &extra_ep_options,
            )?;

            let mut raw_session: *mut OrtSession = ptr::null_mut();
            unsafe {
                lib.check(
                    (lib.create_session_from_array)(
                        env.as_ptr(),
                        model_bytes.as_ptr() as *const _,
                        model_bytes.len(),
                        sess_opts,
                        &mut raw_session,
                    ),
                    "CreateSessionFromArray",
                    false,
                )?;
            }
            if raw_session.is_null() {
                return Err(InferError::Backend {
                    message: "ORT CreateSessionFromArray returned null".into(),
                    recoverable: false,
                });
            }
            Ok(SharedOrtSession {
                lib,
                raw: raw_session,
            })
        })();

        unsafe {
            (lib.release_session_options)(sess_opts);
        }
        let session = create_res?;
        drop(guard);

        let (raw_inputs, raw_outputs) =
            inspect_session_io(lib, session.as_ptr(), &options.model_name)?;

        let (input_bindings, final_inputs) = bind_ort_tensors(
            &options.model_name,
            "input",
            options.max_batch_size,
            &options.declared_inputs,
            raw_inputs,
        )?;
        let (output_bindings, final_outputs) = bind_ort_tensors(
            &options.model_name,
            "output",
            options.max_batch_size,
            &options.declared_outputs,
            raw_outputs,
        )?;

        for b in &input_bindings {
            info!(
                model = %options.model_name,
                device = device_id,
                ep = provider.label(),
                api_name = %b.api_name,
                ort_name = %b.ort_name,
                dtype = %b.dtype,
                ort_dims = ?b.ort_dims,
                "bound onnxruntime input tensor"
            );
        }
        for b in &output_bindings {
            info!(
                model = %options.model_name,
                device = device_id,
                ep = provider.label(),
                api_name = %b.api_name,
                ort_name = %b.ort_name,
                dtype = %b.dtype,
                ort_dims = ?b.ort_dims,
                "bound onnxruntime output tensor"
            );
        }
        info!(
            model = %options.model_name,
            device = device_id,
            ep = provider.label(),
            cuda_graph = enable_cuda_graph,
            iobinding = use_iobinding,
            intra_threads,
            inter_threads,
            "loaded shared ONNX Runtime OrtSession"
        );

        let metadata = ModelMetadata {
            name: options.model_name.clone(),
            version: options.model_version.clone(),
            backend: "onnxruntime".to_string(),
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

        Ok(Arc::new(Self {
            spec: Arc::new(OrtModelSpec {
                lib,
                session,
                _env_guard: env,
                device_id,
                provider,
                use_iobinding,
                metadata,
                input_bindings,
                output_bindings,
            }),
        }))
    }

    pub fn provider(&self) -> &ExecutionProvider {
        &self.spec.provider
    }
}

impl LoadedModel for OrtLoadedModel {
    fn metadata(&self) -> &ModelMetadata {
        &self.spec.metadata
    }

    fn supported_dynamic_batches(&self) -> &[usize] {
        // ONNX Runtime 原生支持连续动态 batch，无离散档位限制
        &[]
    }

    fn create_instance(&self, instance_id: usize) -> Result<Box<dyn ModelInstance>, InferError> {
        Ok(Box::new(OrtModelInstance::new(
            instance_id,
            Arc::clone(&self.spec),
        )))
    }
}

fn append_execution_provider(
    lib: &'static OrtLib,
    sess_opts: *mut OrtSessionOptions,
    provider: &ExecutionProvider,
    device_id: i32,
    enable_cuda_graph: bool,
    cudnn_search: &str,
    extra_ep_options: &BTreeMap<String, String>,
) -> Result<(), InferError> {
    let dev_str = device_id.to_string();

    match provider {
        ExecutionProvider::Cpu => Ok(()),
        ExecutionProvider::Cuda => {
            let mut cuda_opts: *mut OrtCUDAProviderOptionsV2 = ptr::null_mut();
            unsafe {
                lib.check(
                    (lib.create_cuda_options)(&mut cuda_opts),
                    "CreateCUDAProviderOptions",
                    false,
                )?;
            }
            let res = (|| -> Result<(), InferError> {
                let mut opts = BTreeMap::new();
                opts.insert("device_id".to_string(), dev_str);
                opts.insert("cudnn_conv_algo_search".to_string(), cudnn_search.to_string());
                opts.insert(
                    "enable_cuda_graph".to_string(),
                    if enable_cuda_graph { "1" } else { "0" }.to_string(),
                );
                opts.insert("do_copy_in_default_stream".to_string(), "1".to_string());
                for (k, v) in extra_ep_options {
                    opts.insert(k.clone(), v.clone());
                }
                let (_ck, _cv, k_ptrs, v_ptrs) = to_c_kv_pairs(&opts)?;
                unsafe {
                    lib.check(
                        (lib.update_cuda_options)(
                            cuda_opts,
                            k_ptrs.as_ptr(),
                            v_ptrs.as_ptr(),
                            k_ptrs.len(),
                        ),
                        "UpdateCUDAProviderOptions",
                        false,
                    )?;
                    lib.check(
                        (lib.append_ep_cuda_v2)(sess_opts, cuda_opts),
                        "SessionOptionsAppendExecutionProvider_CUDA_V2",
                        false,
                    )?;
                }
                Ok(())
            })();
            unsafe {
                (lib.release_cuda_options)(cuda_opts);
            }
            res
        }
        ExecutionProvider::TensorRt => {
            let mut trt_opts: *mut OrtTensorRTProviderOptionsV2 = ptr::null_mut();
            unsafe {
                lib.check(
                    (lib.create_trt_options)(&mut trt_opts),
                    "CreateTensorRTProviderOptions",
                    false,
                )?;
            }
            let res = (|| -> Result<(), InferError> {
                let mut opts = BTreeMap::new();
                opts.insert("device_id".to_string(), dev_str);
                opts.insert("trt_fp16_enable".to_string(), "1".to_string());
                for (k, v) in extra_ep_options {
                    opts.insert(k.clone(), v.clone());
                }
                let (_ck, _cv, k_ptrs, v_ptrs) = to_c_kv_pairs(&opts)?;
                unsafe {
                    lib.check(
                        (lib.update_trt_options)(
                            trt_opts,
                            k_ptrs.as_ptr(),
                            v_ptrs.as_ptr(),
                            k_ptrs.len(),
                        ),
                        "UpdateTensorRTProviderOptions",
                        false,
                    )?;
                    lib.check(
                        (lib.append_ep_trt_v2)(sess_opts, trt_opts),
                        "SessionOptionsAppendExecutionProvider_TensorRT_V2",
                        false,
                    )?;
                }
                Ok(())
            })();
            unsafe {
                (lib.release_trt_options)(trt_opts);
            }
            res?;
            // TensorRT EP 需串联 CUDA EP 承接非 TRT 子图算子
            let empty = BTreeMap::new();
            append_execution_provider(
                lib,
                sess_opts,
                &ExecutionProvider::Cuda,
                device_id,
                false,
                cudnn_search,
                &empty,
            )
        }
        ExecutionProvider::Cann => {
            let mut cann_opts: *mut OrtCANNProviderOptions = ptr::null_mut();
            unsafe {
                lib.check(
                    (lib.create_cann_options)(&mut cann_opts),
                    "CreateCANNProviderOptions",
                    false,
                )?;
            }
            let res = (|| -> Result<(), InferError> {
                let mut opts = BTreeMap::new();
                opts.insert("device_id".to_string(), dev_str);
                for (k, v) in extra_ep_options {
                    opts.insert(k.clone(), v.clone());
                }
                let (_ck, _cv, k_ptrs, v_ptrs) = to_c_kv_pairs(&opts)?;
                unsafe {
                    lib.check(
                        (lib.update_cann_options)(
                            cann_opts,
                            k_ptrs.as_ptr(),
                            v_ptrs.as_ptr(),
                            k_ptrs.len(),
                        ),
                        "UpdateCANNProviderOptions",
                        false,
                    )?;
                    lib.check(
                        (lib.append_ep_cann)(sess_opts, cann_opts),
                        "SessionOptionsAppendExecutionProvider_CANN",
                        false,
                    )?;
                }
                Ok(())
            })();
            unsafe {
                (lib.release_cann_options)(cann_opts);
            }
            res
        }
        ExecutionProvider::Rocm => append_generic_ep(
            lib,
            sess_opts,
            "ROCM",
            Some(&dev_str),
            extra_ep_options,
        ),
        ExecutionProvider::MiGraphX => append_generic_ep(
            lib,
            sess_opts,
            "MIGraphX",
            Some(&dev_str),
            extra_ep_options,
        ),
        ExecutionProvider::OpenVino => {
            append_generic_ep(lib, sess_opts, "OpenVINO", None, extra_ep_options)
        }
        ExecutionProvider::Custom(name) => append_generic_ep(
            lib,
            sess_opts,
            name.as_str(),
            Some(&dev_str),
            extra_ep_options,
        ),
    }
}

fn append_generic_ep(
    lib: &'static OrtLib,
    sess_opts: *mut OrtSessionOptions,
    ep_name: &str,
    default_device_id: Option<&str>,
    extra_ep_options: &BTreeMap<String, String>,
) -> Result<(), InferError> {
    let prov_c = CString::new(ep_name).map_err(|_| {
        InferError::InvalidConfig(format!("execution provider '{}' contains NUL byte", ep_name))
    })?;
    let mut opts = BTreeMap::new();
    if let Some(dev) = default_device_id {
        opts.insert("device_id".to_string(), dev.to_string());
    }
    for (k, v) in extra_ep_options {
        opts.insert(k.clone(), v.clone());
    }
    let (_ck, _cv, k_ptrs, v_ptrs) = to_c_kv_pairs(&opts)?;
    let (kp, vp, len) = if k_ptrs.is_empty() {
        (ptr::null(), ptr::null(), 0)
    } else {
        (k_ptrs.as_ptr(), v_ptrs.as_ptr(), k_ptrs.len())
    };
    unsafe {
        lib.check(
            (lib.append_ep_generic)(sess_opts, prov_c.as_ptr(), kp, vp, len),
            &format!("SessionOptionsAppendExecutionProvider({})", ep_name),
            false,
        )
    }
}

#[allow(clippy::type_complexity)]
fn to_c_kv_pairs(
    opts: &BTreeMap<String, String>,
) -> Result<
    (
        Vec<CString>,
        Vec<CString>,
        Vec<*const c_char>,
        Vec<*const c_char>,
    ),
    InferError,
> {
    let mut c_keys = Vec::with_capacity(opts.len());
    let mut c_vals = Vec::with_capacity(opts.len());
    for (k, v) in opts {
        c_keys.push(CString::new(k.as_str()).map_err(|_| {
            InferError::InvalidConfig(format!("ORT EP option key '{}' contains NUL byte", k))
        })?);
        c_vals.push(CString::new(v.as_str()).map_err(|_| {
            InferError::InvalidConfig(format!("ORT EP option '{}' value contains NUL byte", k))
        })?);
    }
    let k_ptrs: Vec<*const c_char> = c_keys.iter().map(|s| s.as_ptr()).collect();
    let v_ptrs: Vec<*const c_char> = c_vals.iter().map(|s| s.as_ptr()).collect();
    Ok((c_keys, c_vals, k_ptrs, v_ptrs))
}

fn extract_ep_options(options: &ModelLoadOptions) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in &options.parameters {
        if let Some(opt_key) = k.strip_prefix("ort_ep_option.") {
            let trimmed = opt_key.trim();
            if !trimmed.is_empty() {
                out.insert(trimmed.to_string(), v.trim().to_string());
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct RawOrtTensor {
    pub name: String,
    pub dtype: DataType,
    pub dims: Vec<i64>,
}

fn inspect_session_io(
    lib: &'static OrtLib,
    session: *const OrtSession,
    model_name: &str,
) -> Result<(Vec<RawOrtTensor>, Vec<RawOrtTensor>), InferError> {
    let mut allocator: *mut OrtAllocator = ptr::null_mut();
    unsafe {
        lib.check(
            (lib.get_default_allocator)(&mut allocator),
            "GetAllocatorWithDefaultOptions",
            false,
        )?;
    }

    let mut num_inputs: usize = 0;
    let mut num_outputs: usize = 0;
    unsafe {
        lib.check(
            (lib.session_get_input_count)(session, &mut num_inputs),
            "SessionGetInputCount",
            false,
        )?;
        lib.check(
            (lib.session_get_output_count)(session, &mut num_outputs),
            "SessionGetOutputCount",
            false,
        )?;
    }

    let mut inputs = Vec::with_capacity(num_inputs);
    for idx in 0..num_inputs {
        inputs.push(read_session_tensor_meta(
            lib, session, allocator, model_name, true, idx,
        )?);
    }

    let mut outputs = Vec::with_capacity(num_outputs);
    for idx in 0..num_outputs {
        outputs.push(read_session_tensor_meta(
            lib, session, allocator, model_name, false, idx,
        )?);
    }

    Ok((inputs, outputs))
}

fn read_session_tensor_meta(
    lib: &'static OrtLib,
    session: *const OrtSession,
    allocator: *mut OrtAllocator,
    model_name: &str,
    is_input: bool,
    idx: usize,
) -> Result<RawOrtTensor, InferError> {
    let mut name_ptr: *mut c_char = ptr::null_mut();
    unsafe {
        let status = if is_input {
            (lib.session_get_input_name)(session, idx, allocator, &mut name_ptr)
        } else {
            (lib.session_get_output_name)(session, idx, allocator, &mut name_ptr)
        };
        lib.check(status, "SessionGetIOName", false)?;
    }
    let name = unsafe {
        let s = CStr::from_ptr(name_ptr).to_string_lossy().into_owned();
        let _ = (lib.allocator_free)(allocator, name_ptr as *mut c_void);
        s
    };

    let mut type_info: *mut OrtTypeInfo = ptr::null_mut();
    unsafe {
        let status = if is_input {
            (lib.session_get_input_type_info)(session, idx, &mut type_info)
        } else {
            (lib.session_get_output_type_info)(session, idx, &mut type_info)
        };
        lib.check(status, "SessionGetIOTypeInfo", false)?;
    }

    let parsed = (|| -> Result<(DataType, Vec<i64>), InferError> {
        let mut tensor_info: *const OrtTensorTypeAndShapeInfo = ptr::null();
        let mut elem_type: c_int = 0;
        let mut ndims: usize = 0;
        unsafe {
            lib.check(
                (lib.cast_type_info_to_tensor_info)(type_info, &mut tensor_info),
                "CastTypeInfoToTensorInfo",
                false,
            )?;
            if tensor_info.is_null() {
                return Err(InferError::InvalidConfig(format!(
                    "ONNX model '{}' tensor '{}' is not a tensor type",
                    model_name, name
                )));
            }
            lib.check(
                (lib.get_tensor_element_type)(tensor_info, &mut elem_type),
                "GetTensorElementType",
                false,
            )?;
            lib.check(
                (lib.get_dimensions_count)(tensor_info, &mut ndims),
                "GetDimensionsCount",
                false,
            )?;
        }
        let dtype = ort_dtype_to_core(elem_type).ok_or_else(|| {
            InferError::InvalidConfig(format!(
                "ONNX model '{}' tensor '{}' has unsupported ORT dtype {}",
                model_name, name, elem_type
            ))
        })?;
        let mut dims = vec![0i64; ndims];
        if ndims > 0 {
            unsafe {
                lib.check(
                    (lib.get_dimensions)(tensor_info, dims.as_mut_ptr(), ndims),
                    "GetDimensions",
                    false,
                )?;
            }
        }
        Ok((dtype, dims))
    })();

    unsafe {
        (lib.release_type_info)(type_info);
    }
    let (dtype, dims) = parsed?;
    Ok(RawOrtTensor { name, dtype, dims })
}

/// 纯函数：将 `config.pbtxt` 声明的张量绑定到 ONNX 模型原始张量（名称匹配优先，未命中按位置回退）
pub fn bind_ort_tensors(
    model_name: &str,
    kind: &str,
    max_batch_size: usize,
    declared: &[TensorDesc],
    raw: Vec<RawOrtTensor>,
) -> Result<(Vec<OrtTensorBinding>, Vec<TensorDesc>), InferError> {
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
                    "model '{}' tensor '{}' contains NUL byte",
                    model_name, t.name
                ))
            })?;
            descs.push(TensorDesc {
                name: t.name.clone(),
                dtype: t.dtype,
                dims: api_dims,
            });
            bindings.push(OrtTensorBinding {
                ort_name: t.name.clone(),
                c_name,
                api_name: t.name,
                dtype: t.dtype,
                ort_dims: t.dims,
            });
        }
        return Ok((bindings, descs));
    }

    if declared.len() != raw.len() {
        return Err(InferError::InvalidConfig(format!(
            "model '{}' config declares {} {} tensors, but ONNX model has {}",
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
                "model '{}' {} tensor '{}' dtype mismatch: config declares {}, ONNX has {}",
                model_name, kind, decl.name, decl.dtype, t.dtype
            )));
        }
        let c_name = CString::new(t.name.as_str()).map_err(|_| {
            InferError::InvalidConfig(format!(
                "model '{}' tensor '{}' contains NUL byte",
                model_name, t.name
            ))
        })?;

        bindings.push(OrtTensorBinding {
            ort_name: t.name.clone(),
            c_name,
            api_name: decl.name.clone(),
            dtype: t.dtype,
            ort_dims: t.dims.clone(),
        });
        descs.push(decl.clone());
    }

    Ok((bindings, descs))
}

fn parse_opt_level(options: &ModelLoadOptions) -> Result<c_int, InferError> {
    match options.parameters.get("ort_opt_level").map(|s| s.trim()) {
        None => Ok(ORT_GRAPH_OPT_ENABLE_ALL),
        Some(v) => match v.to_ascii_lowercase().as_str() {
            "disable" | "none" => Ok(ORT_GRAPH_OPT_DISABLE_ALL),
            "basic" => Ok(ORT_GRAPH_OPT_ENABLE_BASIC),
            "extended" => Ok(ORT_GRAPH_OPT_ENABLE_EXTENDED),
            "all" => Ok(ORT_GRAPH_OPT_ENABLE_ALL),
            other => Err(InferError::InvalidConfig(format!(
                "model '{}' invalid ort_opt_level '{}' (expected disable|basic|extended|all)",
                options.model_name, other
            ))),
        },
    }
}

fn parse_cudnn_search(options: &ModelLoadOptions) -> Result<String, InferError> {
    match options
        .parameters
        .get("ort_cudnn_conv_algo_search")
        .map(|s| s.trim())
    {
        // 与 ORT 官方及 Triton ORT 后端保持一致，默认 EXHAUSTIVE 获取最优 cuDNN TensorCore 算子
        None => Ok("EXHAUSTIVE".to_string()),
        Some(v) => match v.to_ascii_uppercase().as_str() {
            "EXHAUSTIVE" => Ok("EXHAUSTIVE".to_string()),
            "HEURISTIC" => Ok("HEURISTIC".to_string()),
            "DEFAULT" => Ok("DEFAULT".to_string()),
            other => Err(InferError::InvalidConfig(format!(
                "model '{}' invalid ort_cudnn_conv_algo_search '{}' (expected EXHAUSTIVE|HEURISTIC|DEFAULT)",
                options.model_name, other
            ))),
        },
    }
}

fn parse_positive_i32(
    options: &ModelLoadOptions,
    key: &str,
    default: i32,
) -> Result<c_int, InferError> {
    match options.parameters.get(key) {
        None => Ok(default),
        Some(raw) => {
            let v = raw.trim().parse::<i32>().map_err(|e| {
                InferError::InvalidConfig(format!(
                    "model '{}' invalid {} '{}': {}",
                    options.model_name, key, raw, e
                ))
            })?;
            if v <= 0 {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' {} must be > 0, got {}",
                    options.model_name, key, v
                )));
            }
            Ok(v)
        }
    }
}

fn parse_bool_param(
    options: &ModelLoadOptions,
    key: &str,
    default: bool,
) -> Result<bool, InferError> {
    match options.parameters.get(key) {
        None => Ok(default),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(InferError::InvalidConfig(format!(
                "model '{}' invalid boolean {}='{}'",
                options.model_name, key, raw
            ))),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{bind_ort_tensors, ExecutionProvider, RawOrtTensor};
    use infer_core::{DataType, InstanceGroupSpec, InstanceKind, ModelLoadOptions, TensorDesc};

    fn base_opts() -> ModelLoadOptions {
        ModelLoadOptions {
            model_name: "m".into(),
            model_version: "1".into(),
            declared_inputs: vec![],
            declared_outputs: vec![],
            max_batch_size: 4,
            dynamic_batching: None,
            instance_groups: vec![InstanceGroupSpec {
                kind: InstanceKind::Gpu,
                count: 1,
                device_ids: vec![0],
            }],
            default_model_filename: "model.onnx".into(),
            max_queue_size: 16,
            default_timeout_ms: 5000,
            share_weights: true,
            parameters: BTreeMap::new(),
        }
    }

    #[test]
    fn execution_provider_parses_closed_enum_and_rejects_unknown() {
        let mut opts = base_opts();
        assert_eq!(ExecutionProvider::parse(&opts).unwrap(), ExecutionProvider::Cuda);

        opts.parameters.insert("execution_provider".into(), "migraphx".into());
        assert_eq!(
            ExecutionProvider::parse(&opts).unwrap(),
            ExecutionProvider::MiGraphX
        );

        opts.parameters.insert("execution_provider".into(), "rocm".into());
        assert_eq!(ExecutionProvider::parse(&opts).unwrap(), ExecutionProvider::Rocm);

        opts.parameters
            .insert("execution_provider".into(), "custom:MACA".into());
        assert_eq!(
            ExecutionProvider::parse(&opts).unwrap(),
            ExecutionProvider::Custom("MACA".into())
        );

        opts.parameters.insert("execution_provider".into(), "cdua".into());
        assert!(ExecutionProvider::parse(&opts).is_err());
    }

    #[test]
    fn bind_ort_tensors_handles_mixed_dtypes_and_positional_fallback() {
        let declared = vec![
            TensorDesc {
                name: "RGB".into(),
                dtype: DataType::Uint8,
                dims: vec![-1, 512, 512, 3],
            },
            TensorDesc {
                name: "TASK_ID".into(),
                dtype: DataType::Int64,
                dims: vec![1],
            },
        ];
        let raw = vec![
            RawOrtTensor {
                name: "RGB".into(),
                dtype: DataType::Uint8,
                dims: vec![-1, 512, 512, 3],
            },
            RawOrtTensor {
                name: "TASK_ID".into(),
                dtype: DataType::Int64,
                dims: vec![1],
            },
        ];
        let (bindings, descs) = bind_ort_tensors("edge", "input", 0, &declared, raw).unwrap();
        assert_eq!(bindings.len(), 2);
        assert_eq!(descs[0].dtype, DataType::Uint8);
        assert_eq!(descs[1].dtype, DataType::Int64);
    }
}
