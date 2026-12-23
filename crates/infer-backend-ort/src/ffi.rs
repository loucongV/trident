#![allow(non_camel_case_types, dead_code)]

use std::env;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

use infer_core::{DataType, InferError};
use parking_lot::Mutex;
use tracing::info;

/// 请求 ORT C-API v17（向后兼容 ORT 1.17 ~ 1.22+ 及各国产卡厂商定制 ORT 分支）
pub const ORT_API_VERSION_MIN: u32 = 17;

pub type OrtStatus = c_void;
pub type OrtEnv = c_void;
pub type OrtSession = c_void;
pub type OrtSessionOptions = c_void;
pub type OrtRunOptions = c_void;
pub type OrtTypeInfo = c_void;
pub type OrtTensorTypeAndShapeInfo = c_void;
pub type OrtMemoryInfo = c_void;
pub type OrtAllocator = c_void;
pub type OrtValue = c_void;
pub type OrtIoBinding = c_void;
pub type OrtCUDAProviderOptionsV2 = c_void;
pub type OrtTensorRTProviderOptionsV2 = c_void;
pub type OrtCANNProviderOptions = c_void;

pub const ORT_LOGGING_LEVEL_WARNING: c_int = 2;

pub const ORT_GRAPH_OPT_DISABLE_ALL: c_int = 0;
pub const ORT_GRAPH_OPT_ENABLE_BASIC: c_int = 1;
pub const ORT_GRAPH_OPT_ENABLE_EXTENDED: c_int = 2;
pub const ORT_GRAPH_OPT_ENABLE_ALL: c_int = 99;

pub const ORT_ALLOCATOR_DEVICE: c_int = 0;
pub const ORT_ALLOCATOR_ARENA: c_int = 1;
pub const ORT_MEM_TYPE_DEFAULT: c_int = 0;

// ONNXTensorElementDataType（与 onnxruntime_c_api.h 精确对齐）
pub const ONNX_DTYPE_FLOAT: c_int = 1;
pub const ONNX_DTYPE_UINT8: c_int = 2;
pub const ONNX_DTYPE_INT8: c_int = 3;
pub const ONNX_DTYPE_INT16: c_int = 5;
pub const ONNX_DTYPE_INT32: c_int = 6;
pub const ONNX_DTYPE_INT64: c_int = 7;
pub const ONNX_DTYPE_BOOL: c_int = 9;
pub const ONNX_DTYPE_FLOAT16: c_int = 10;
pub const ONNX_DTYPE_DOUBLE: c_int = 11;

// `struct OrtApi` 0-based 函数指针槽位（核对自官方 microsoft/onnxruntime v1.18.0 onnxruntime_c_api.h；
// ORT C-API 严格追加演进，所有 0..225 槽位在 ORT 1.14+ 保持恒定）
pub(crate) const SLOT_GET_ERROR_MESSAGE: usize = 2;
pub(crate) const SLOT_CREATE_ENV: usize = 3;
pub(crate) const SLOT_CREATE_SESSION_FROM_ARRAY: usize = 8;
pub(crate) const SLOT_RUN: usize = 9;
pub(crate) const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
pub(crate) const SLOT_SET_GRAPH_OPT_LEVEL: usize = 23;
pub(crate) const SLOT_SET_INTRA_OP_THREADS: usize = 24;
pub(crate) const SLOT_SET_INTER_OP_THREADS: usize = 25;
pub(crate) const SLOT_SESSION_GET_INPUT_COUNT: usize = 30;
pub(crate) const SLOT_SESSION_GET_OUTPUT_COUNT: usize = 31;
pub(crate) const SLOT_SESSION_GET_INPUT_TYPE_INFO: usize = 33;
pub(crate) const SLOT_SESSION_GET_OUTPUT_TYPE_INFO: usize = 34;
pub(crate) const SLOT_SESSION_GET_INPUT_NAME: usize = 36;
pub(crate) const SLOT_SESSION_GET_OUTPUT_NAME: usize = 37;
pub(crate) const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
pub(crate) const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
pub(crate) const SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO: usize = 55;
pub(crate) const SLOT_GET_TENSOR_ELEMENT_TYPE: usize = 60;
pub(crate) const SLOT_GET_DIMENSIONS_COUNT: usize = 61;
pub(crate) const SLOT_GET_DIMENSIONS: usize = 62;
pub(crate) const SLOT_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
pub(crate) const SLOT_CREATE_CPU_MEMORY_INFO: usize = 69;
pub(crate) const SLOT_ALLOCATOR_FREE: usize = 76;
pub(crate) const SLOT_GET_DEFAULT_ALLOCATOR: usize = 78;
pub(crate) const SLOT_RELEASE_ENV: usize = 92;
pub(crate) const SLOT_RELEASE_STATUS: usize = 93;
pub(crate) const SLOT_RELEASE_MEMORY_INFO: usize = 94;
pub(crate) const SLOT_RELEASE_SESSION: usize = 95;
pub(crate) const SLOT_RELEASE_VALUE: usize = 96;
pub(crate) const SLOT_RELEASE_TYPE_INFO: usize = 98;
pub(crate) const SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
pub(crate) const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;
pub(crate) const SLOT_ADD_SESSION_CONFIG_ENTRY: usize = 130;
pub(crate) const SLOT_RUN_WITH_BINDING: usize = 133;
pub(crate) const SLOT_CREATE_IO_BINDING: usize = 134;
pub(crate) const SLOT_RELEASE_IO_BINDING: usize = 135;
pub(crate) const SLOT_BIND_INPUT: usize = 136;
pub(crate) const SLOT_BIND_OUTPUT_TO_DEVICE: usize = 138;
pub(crate) const SLOT_GET_BOUND_OUTPUT_VALUES: usize = 140;
pub(crate) const SLOT_CLEAR_BOUND_INPUTS: usize = 141;
pub(crate) const SLOT_CLEAR_BOUND_OUTPUTS: usize = 142;
pub(crate) const SLOT_APPEND_EP_TRT_V2: usize = 170;
pub(crate) const SLOT_CREATE_TRT_OPTIONS: usize = 171;
pub(crate) const SLOT_UPDATE_TRT_OPTIONS: usize = 172;
pub(crate) const SLOT_RELEASE_TRT_OPTIONS: usize = 174;
pub(crate) const SLOT_SYNCHRONIZE_BOUND_OUTPUTS: usize = 203;
pub(crate) const SLOT_APPEND_EP_CUDA_V2: usize = 204;
pub(crate) const SLOT_CREATE_CUDA_OPTIONS: usize = 205;
pub(crate) const SLOT_UPDATE_CUDA_OPTIONS: usize = 206;
pub(crate) const SLOT_RELEASE_CUDA_OPTIONS: usize = 208;
pub(crate) const SLOT_APPEND_EP_GENERIC: usize = 216;
pub(crate) const SLOT_APPEND_EP_CANN: usize = 220;
pub(crate) const SLOT_CREATE_CANN_OPTIONS: usize = 221;
pub(crate) const SLOT_UPDATE_CANN_OPTIONS: usize = 222;
pub(crate) const SLOT_RELEASE_CANN_OPTIONS: usize = 224;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "C" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

/// 通过 `dlopen("libonnxruntime.so")` 懒加载并从 `OrtGetApiBase()->GetApi(17)` 解析的纯 C 函数表。
/// 编译期零 ONNX Runtime 依赖，无需 C++ shim，一套二进制覆盖 CPU / NVIDIA / 海光 DCU / 昇腾 / 沐曦等全部 ORT EP。
pub struct OrtLib {
    _handle: *mut c_void,
    pub version_string: String,

    pub get_error_message: unsafe extern "C" fn(status: *const OrtStatus) -> *const c_char,
    pub release_status: unsafe extern "C" fn(status: *mut OrtStatus),

    pub create_env: unsafe extern "C" fn(
        log_level: c_int,
        log_id: *const c_char,
        out: *mut *mut OrtEnv,
    ) -> *mut OrtStatus,
    pub release_env: unsafe extern "C" fn(env: *mut OrtEnv),

    pub create_session_options: unsafe extern "C" fn(out: *mut *mut OrtSessionOptions) -> *mut OrtStatus,
    pub release_session_options: unsafe extern "C" fn(opts: *mut OrtSessionOptions),
    pub set_graph_opt_level:
        unsafe extern "C" fn(opts: *mut OrtSessionOptions, level: c_int) -> *mut OrtStatus,
    pub set_intra_op_threads:
        unsafe extern "C" fn(opts: *mut OrtSessionOptions, threads: c_int) -> *mut OrtStatus,
    pub set_inter_op_threads:
        unsafe extern "C" fn(opts: *mut OrtSessionOptions, threads: c_int) -> *mut OrtStatus,
    pub add_session_config_entry: unsafe extern "C" fn(
        opts: *mut OrtSessionOptions,
        key: *const c_char,
        value: *const c_char,
    ) -> *mut OrtStatus,

    pub create_session_from_array: unsafe extern "C" fn(
        env: *const OrtEnv,
        model_data: *const c_void,
        model_data_len: usize,
        opts: *const OrtSessionOptions,
        out: *mut *mut OrtSession,
    ) -> *mut OrtStatus,
    pub release_session: unsafe extern "C" fn(session: *mut OrtSession),

    pub session_get_input_count:
        unsafe extern "C" fn(session: *const OrtSession, out: *mut usize) -> *mut OrtStatus,
    pub session_get_output_count:
        unsafe extern "C" fn(session: *const OrtSession, out: *mut usize) -> *mut OrtStatus,
    pub session_get_input_name: unsafe extern "C" fn(
        session: *const OrtSession,
        index: usize,
        allocator: *mut OrtAllocator,
        out_name: *mut *mut c_char,
    ) -> *mut OrtStatus,
    pub session_get_output_name: unsafe extern "C" fn(
        session: *const OrtSession,
        index: usize,
        allocator: *mut OrtAllocator,
        out_name: *mut *mut c_char,
    ) -> *mut OrtStatus,
    pub session_get_input_type_info: unsafe extern "C" fn(
        session: *const OrtSession,
        index: usize,
        out: *mut *mut OrtTypeInfo,
    ) -> *mut OrtStatus,
    pub session_get_output_type_info: unsafe extern "C" fn(
        session: *const OrtSession,
        index: usize,
        out: *mut *mut OrtTypeInfo,
    ) -> *mut OrtStatus,
    pub cast_type_info_to_tensor_info: unsafe extern "C" fn(
        type_info: *const OrtTypeInfo,
        out: *mut *const OrtTensorTypeAndShapeInfo,
    ) -> *mut OrtStatus,
    pub release_type_info: unsafe extern "C" fn(type_info: *mut OrtTypeInfo),

    pub get_tensor_element_type: unsafe extern "C" fn(
        info: *const OrtTensorTypeAndShapeInfo,
        out: *mut c_int,
    ) -> *mut OrtStatus,
    pub get_dimensions_count: unsafe extern "C" fn(
        info: *const OrtTensorTypeAndShapeInfo,
        out: *mut usize,
    ) -> *mut OrtStatus,
    pub get_dimensions: unsafe extern "C" fn(
        info: *const OrtTensorTypeAndShapeInfo,
        dim_values: *mut i64,
        dim_values_len: usize,
    ) -> *mut OrtStatus,
    pub get_tensor_type_and_shape: unsafe extern "C" fn(
        value: *const OrtValue,
        out: *mut *mut OrtTensorTypeAndShapeInfo,
    ) -> *mut OrtStatus,
    pub release_tensor_type_and_shape_info:
        unsafe extern "C" fn(info: *mut OrtTensorTypeAndShapeInfo),

    pub get_default_allocator: unsafe extern "C" fn(out: *mut *mut OrtAllocator) -> *mut OrtStatus,
    pub allocator_free:
        unsafe extern "C" fn(allocator: *mut OrtAllocator, ptr: *mut c_void) -> *mut OrtStatus,
    pub create_cpu_memory_info: unsafe extern "C" fn(
        alloc_type: c_int,
        mem_type: c_int,
        out: *mut *mut OrtMemoryInfo,
    ) -> *mut OrtStatus,
    pub release_memory_info: unsafe extern "C" fn(info: *mut OrtMemoryInfo),

    pub create_tensor_with_data: unsafe extern "C" fn(
        mem_info: *const OrtMemoryInfo,
        data: *mut c_void,
        data_len: usize,
        shape: *const i64,
        shape_len: usize,
        dtype: c_int,
        out: *mut *mut OrtValue,
    ) -> *mut OrtStatus,
    pub get_tensor_mutable_data:
        unsafe extern "C" fn(value: *mut OrtValue, out: *mut *mut c_void) -> *mut OrtStatus,
    pub release_value: unsafe extern "C" fn(value: *mut OrtValue),

    pub run: unsafe extern "C" fn(
        session: *mut OrtSession,
        run_opts: *const OrtRunOptions,
        input_names: *const *const c_char,
        inputs: *const *const OrtValue,
        input_len: usize,
        output_names: *const *const c_char,
        output_names_len: usize,
        outputs: *mut *mut OrtValue,
    ) -> *mut OrtStatus,

    pub create_io_binding:
        unsafe extern "C" fn(session: *mut OrtSession, out: *mut *mut OrtIoBinding) -> *mut OrtStatus,
    pub release_io_binding: unsafe extern "C" fn(binding: *mut OrtIoBinding),
    pub bind_input: unsafe extern "C" fn(
        binding: *mut OrtIoBinding,
        name: *const c_char,
        value: *const OrtValue,
    ) -> *mut OrtStatus,
    pub bind_output_to_device: unsafe extern "C" fn(
        binding: *mut OrtIoBinding,
        name: *const c_char,
        mem_info: *const OrtMemoryInfo,
    ) -> *mut OrtStatus,
    pub clear_bound_inputs: unsafe extern "C" fn(binding: *mut OrtIoBinding),
    pub clear_bound_outputs: unsafe extern "C" fn(binding: *mut OrtIoBinding),
    pub run_with_binding: unsafe extern "C" fn(
        session: *mut OrtSession,
        run_opts: *const OrtRunOptions,
        binding: *const OrtIoBinding,
    ) -> *mut OrtStatus,
    pub get_bound_output_values: unsafe extern "C" fn(
        binding: *const OrtIoBinding,
        allocator: *mut OrtAllocator,
        out_values: *mut *mut *mut OrtValue,
        out_count: *mut usize,
    ) -> *mut OrtStatus,
    pub synchronize_bound_outputs: unsafe extern "C" fn(binding: *mut OrtIoBinding) -> *mut OrtStatus,

    // Execution Provider 注册函数（CUDA V2 / TensorRT V2 / CANN / 通用字符串 EP）
    pub create_cuda_options:
        unsafe extern "C" fn(out: *mut *mut OrtCUDAProviderOptionsV2) -> *mut OrtStatus,
    pub update_cuda_options: unsafe extern "C" fn(
        opts: *mut OrtCUDAProviderOptionsV2,
        keys: *const *const c_char,
        values: *const *const c_char,
        num_keys: usize,
    ) -> *mut OrtStatus,
    pub release_cuda_options: unsafe extern "C" fn(opts: *mut OrtCUDAProviderOptionsV2),
    pub append_ep_cuda_v2: unsafe extern "C" fn(
        session_opts: *mut OrtSessionOptions,
        cuda_opts: *const OrtCUDAProviderOptionsV2,
    ) -> *mut OrtStatus,

    pub create_trt_options:
        unsafe extern "C" fn(out: *mut *mut OrtTensorRTProviderOptionsV2) -> *mut OrtStatus,
    pub update_trt_options: unsafe extern "C" fn(
        opts: *mut OrtTensorRTProviderOptionsV2,
        keys: *const *const c_char,
        values: *const *const c_char,
        num_keys: usize,
    ) -> *mut OrtStatus,
    pub release_trt_options: unsafe extern "C" fn(opts: *mut OrtTensorRTProviderOptionsV2),
    pub append_ep_trt_v2: unsafe extern "C" fn(
        session_opts: *mut OrtSessionOptions,
        trt_opts: *const OrtTensorRTProviderOptionsV2,
    ) -> *mut OrtStatus,

    pub create_cann_options:
        unsafe extern "C" fn(out: *mut *mut OrtCANNProviderOptions) -> *mut OrtStatus,
    pub update_cann_options: unsafe extern "C" fn(
        opts: *mut OrtCANNProviderOptions,
        keys: *const *const c_char,
        values: *const *const c_char,
        num_keys: usize,
    ) -> *mut OrtStatus,
    pub release_cann_options: unsafe extern "C" fn(opts: *mut OrtCANNProviderOptions),
    pub append_ep_cann: unsafe extern "C" fn(
        session_opts: *mut OrtSessionOptions,
        cann_opts: *const OrtCANNProviderOptions,
    ) -> *mut OrtStatus,

    pub append_ep_generic: unsafe extern "C" fn(
        session_opts: *mut OrtSessionOptions,
        provider_name: *const c_char,
        keys: *const *const c_char,
        values: *const *const c_char,
        num_keys: usize,
    ) -> *mut OrtStatus,
}

unsafe impl Send for OrtLib {}
unsafe impl Sync for OrtLib {}

static ORT_LIB: OnceLock<OrtLib> = OnceLock::new();
static ORT_LOAD_LOCK: Mutex<()> = Mutex::new(());

/// 获取已缓存的 `OrtLib`（首次调用时通过 `dlopen("libonnxruntime.so")` 懒加载）
pub fn ort_lib() -> Result<&'static OrtLib, InferError> {
    if let Some(lib) = ORT_LIB.get() {
        return Ok(lib);
    }
    let _guard = ORT_LOAD_LOCK.lock();
    if let Some(lib) = ORT_LIB.get() {
        return Ok(lib);
    }
    let loaded = OrtLib::load()?;
    let _ = ORT_LIB.set(loaded);
    Ok(ORT_LIB.get().expect("ORT_LIB just initialized"))
}

macro_rules! vtable_fn {
    ($table:expr, $slot:expr) => {{
        let ptr = *$table.add($slot);
        if ptr.is_null() {
            return Err(InferError::Backend {
                message: format!("ONNX Runtime OrtApi slot {} is null", $slot),
                recoverable: false,
            });
        }
        std::mem::transmute(ptr)
    }};
}

impl OrtLib {
    fn load() -> Result<Self, InferError> {
        let candidates = candidate_ort_paths();
        let mut errors = Vec::new();
        let mut opened: Option<(String, *mut c_void)> = None;

        for candidate in &candidates {
            let Ok(c_path) = CString::new(candidate.as_str()) else {
                continue;
            };
            // RTLD_GLOBAL 确保 libonnxruntime_providers_shared.so / CUDA EP 等动态插件能解析主库符号
            let handle =
                unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if !handle.is_null() {
                opened = Some((candidate.clone(), handle));
                break;
            }
            errors.push(format!("{}: {}", candidate, last_dlerror()));
        }

        let Some((loaded_from, handle)) = opened else {
            return Err(InferError::Backend {
                message: format!(
                    "unable to dlopen libonnxruntime.so (set TRIDENT_ORT_LIB_PATH or add libonnxruntime.so to LD_LIBRARY_PATH). Tried: {}",
                    errors.join(" | ")
                ),
                recoverable: false,
            });
        };

        let res = unsafe { Self::from_handle(handle) };
        match res {
            Ok(lib) => {
                info!(
                    library = %loaded_from,
                    ort_version = %lib.version_string,
                    "loaded ONNX Runtime dynamic library"
                );
                Ok(lib)
            }
            Err(err) => {
                unsafe {
                    libc::dlclose(handle);
                }
                Err(err)
            }
        }
    }

    #[allow(clippy::missing_transmute_annotations)]
    unsafe fn from_handle(handle: *mut c_void) -> Result<Self, InferError> {
        let sym = libc::dlsym(handle, c"OrtGetApiBase".as_ptr());
        if sym.is_null() {
            return Err(InferError::Backend {
                message: format!("failed to resolve OrtGetApiBase: {}", last_dlerror()),
                recoverable: false,
            });
        }
        let get_base: unsafe extern "C" fn() -> *const OrtApiBase = std::mem::transmute(sym);
        let base = get_base();
        if base.is_null() {
            return Err(InferError::Backend {
                message: "OrtGetApiBase() returned null".into(),
                recoverable: false,
            });
        }

        let ver_ptr = ((*base).get_version_string)();
        let version_string = if ver_ptr.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(ver_ptr).to_string_lossy().into_owned()
        };

        let table = ((*base).get_api)(ORT_API_VERSION_MIN);
        if table.is_null() {
            return Err(InferError::Backend {
                message: format!(
                    "ONNX Runtime '{}' does not support ORT_API_VERSION {} (requires ORT >= 1.17)",
                    version_string, ORT_API_VERSION_MIN
                ),
                recoverable: false,
            });
        }

        Self::from_vtable(handle, version_string, table)
    }

    #[allow(clippy::missing_transmute_annotations)]
    pub(crate) unsafe fn from_vtable(
        handle: *mut c_void,
        version_string: String,
        table: *const *const c_void,
    ) -> Result<Self, InferError> {
        Ok(Self {
            _handle: handle,
            version_string,
            get_error_message: vtable_fn!(table, SLOT_GET_ERROR_MESSAGE),
            release_status: vtable_fn!(table, SLOT_RELEASE_STATUS),
            create_env: vtable_fn!(table, SLOT_CREATE_ENV),
            release_env: vtable_fn!(table, SLOT_RELEASE_ENV),
            create_session_options: vtable_fn!(table, SLOT_CREATE_SESSION_OPTIONS),
            release_session_options: vtable_fn!(table, SLOT_RELEASE_SESSION_OPTIONS),
            set_graph_opt_level: vtable_fn!(table, SLOT_SET_GRAPH_OPT_LEVEL),
            set_intra_op_threads: vtable_fn!(table, SLOT_SET_INTRA_OP_THREADS),
            set_inter_op_threads: vtable_fn!(table, SLOT_SET_INTER_OP_THREADS),
            add_session_config_entry: vtable_fn!(table, SLOT_ADD_SESSION_CONFIG_ENTRY),
            create_session_from_array: vtable_fn!(table, SLOT_CREATE_SESSION_FROM_ARRAY),
            release_session: vtable_fn!(table, SLOT_RELEASE_SESSION),
            session_get_input_count: vtable_fn!(table, SLOT_SESSION_GET_INPUT_COUNT),
            session_get_output_count: vtable_fn!(table, SLOT_SESSION_GET_OUTPUT_COUNT),
            session_get_input_name: vtable_fn!(table, SLOT_SESSION_GET_INPUT_NAME),
            session_get_output_name: vtable_fn!(table, SLOT_SESSION_GET_OUTPUT_NAME),
            session_get_input_type_info: vtable_fn!(table, SLOT_SESSION_GET_INPUT_TYPE_INFO),
            session_get_output_type_info: vtable_fn!(table, SLOT_SESSION_GET_OUTPUT_TYPE_INFO),
            cast_type_info_to_tensor_info: vtable_fn!(table, SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO),
            release_type_info: vtable_fn!(table, SLOT_RELEASE_TYPE_INFO),
            get_tensor_element_type: vtable_fn!(table, SLOT_GET_TENSOR_ELEMENT_TYPE),
            get_dimensions_count: vtable_fn!(table, SLOT_GET_DIMENSIONS_COUNT),
            get_dimensions: vtable_fn!(table, SLOT_GET_DIMENSIONS),
            get_tensor_type_and_shape: vtable_fn!(table, SLOT_GET_TENSOR_TYPE_AND_SHAPE),
            release_tensor_type_and_shape_info: vtable_fn!(
                table,
                SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO
            ),
            get_default_allocator: vtable_fn!(table, SLOT_GET_DEFAULT_ALLOCATOR),
            allocator_free: vtable_fn!(table, SLOT_ALLOCATOR_FREE),
            create_cpu_memory_info: vtable_fn!(table, SLOT_CREATE_CPU_MEMORY_INFO),
            release_memory_info: vtable_fn!(table, SLOT_RELEASE_MEMORY_INFO),
            create_tensor_with_data: vtable_fn!(table, SLOT_CREATE_TENSOR_WITH_DATA),
            get_tensor_mutable_data: vtable_fn!(table, SLOT_GET_TENSOR_MUTABLE_DATA),
            release_value: vtable_fn!(table, SLOT_RELEASE_VALUE),
            run: vtable_fn!(table, SLOT_RUN),
            create_io_binding: vtable_fn!(table, SLOT_CREATE_IO_BINDING),
            release_io_binding: vtable_fn!(table, SLOT_RELEASE_IO_BINDING),
            bind_input: vtable_fn!(table, SLOT_BIND_INPUT),
            bind_output_to_device: vtable_fn!(table, SLOT_BIND_OUTPUT_TO_DEVICE),
            clear_bound_inputs: vtable_fn!(table, SLOT_CLEAR_BOUND_INPUTS),
            clear_bound_outputs: vtable_fn!(table, SLOT_CLEAR_BOUND_OUTPUTS),
            run_with_binding: vtable_fn!(table, SLOT_RUN_WITH_BINDING),
            get_bound_output_values: vtable_fn!(table, SLOT_GET_BOUND_OUTPUT_VALUES),
            synchronize_bound_outputs: vtable_fn!(table, SLOT_SYNCHRONIZE_BOUND_OUTPUTS),
            create_cuda_options: vtable_fn!(table, SLOT_CREATE_CUDA_OPTIONS),
            update_cuda_options: vtable_fn!(table, SLOT_UPDATE_CUDA_OPTIONS),
            release_cuda_options: vtable_fn!(table, SLOT_RELEASE_CUDA_OPTIONS),
            append_ep_cuda_v2: vtable_fn!(table, SLOT_APPEND_EP_CUDA_V2),
            create_trt_options: vtable_fn!(table, SLOT_CREATE_TRT_OPTIONS),
            update_trt_options: vtable_fn!(table, SLOT_UPDATE_TRT_OPTIONS),
            release_trt_options: vtable_fn!(table, SLOT_RELEASE_TRT_OPTIONS),
            append_ep_trt_v2: vtable_fn!(table, SLOT_APPEND_EP_TRT_V2),
            create_cann_options: vtable_fn!(table, SLOT_CREATE_CANN_OPTIONS),
            update_cann_options: vtable_fn!(table, SLOT_UPDATE_CANN_OPTIONS),
            release_cann_options: vtable_fn!(table, SLOT_RELEASE_CANN_OPTIONS),
            append_ep_cann: vtable_fn!(table, SLOT_APPEND_EP_CANN),
            append_ep_generic: vtable_fn!(table, SLOT_APPEND_EP_GENERIC),
        })
    }

    /// 检查 `OrtStatus*` 并在非空时读取错误消息并释放 Status 对象
    ///
    /// # Safety
    /// `status` 必须为空指针或由 ORT C API 返回的有效 `OrtStatus*`。
    pub unsafe fn check(
        &self,
        status: *mut OrtStatus,
        op: &str,
        recoverable: bool,
    ) -> Result<(), InferError> {
        if status.is_null() {
            return Ok(());
        }
        let msg_ptr = (self.get_error_message)(status);
        let msg = if msg_ptr.is_null() {
            "unknown ONNX Runtime error".to_string()
        } else {
            CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
        };
        (self.release_status)(status);
        Err(InferError::Backend {
            message: format!("ORT {} failed: {}", op, msg),
            recoverable,
        })
    }
}

/// 构造按优先级排序的 `libonnxruntime.so` 候选路径（覆盖标准安装、Triton 容器与国产卡镜像）
pub fn candidate_ort_paths() -> Vec<String> {
    let mut paths = Vec::new();

    if let Ok(explicit) = env::var("TRIDENT_ORT_LIB_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            paths.push(trimmed.to_string());
        }
    }

    paths.push("libonnxruntime.so".to_string());

    for default_path in [
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib/libonnxruntime.so",
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
        "/usr/lib/aarch64-linux-gnu/libonnxruntime.so",
        "/opt/tritonserver/backends/onnxruntime/libonnxruntime.so",
    ] {
        let p = PathBuf::from(default_path);
        if p.exists() && !paths.iter().any(|x| x == default_path) {
            paths.push(default_path.to_string());
        }
    }

    paths
}

pub fn ort_dtype_to_core(dt: c_int) -> Option<DataType> {
    match dt {
        ONNX_DTYPE_FLOAT => Some(DataType::Fp32),
        ONNX_DTYPE_FLOAT16 => Some(DataType::Fp16),
        ONNX_DTYPE_DOUBLE => Some(DataType::Fp64),
        ONNX_DTYPE_UINT8 => Some(DataType::Uint8),
        ONNX_DTYPE_INT8 => Some(DataType::Int8),
        ONNX_DTYPE_INT16 => Some(DataType::Int16),
        ONNX_DTYPE_INT32 => Some(DataType::Int32),
        ONNX_DTYPE_INT64 => Some(DataType::Int64),
        ONNX_DTYPE_BOOL => Some(DataType::Bool),
        _ => None,
    }
}

pub fn core_dtype_to_ort(dt: DataType) -> c_int {
    match dt {
        DataType::Fp32 => ONNX_DTYPE_FLOAT,
        DataType::Fp16 => ONNX_DTYPE_FLOAT16,
        DataType::Fp64 => ONNX_DTYPE_DOUBLE,
        DataType::Uint8 => ONNX_DTYPE_UINT8,
        DataType::Int8 => ONNX_DTYPE_INT8,
        DataType::Int16 => ONNX_DTYPE_INT16,
        DataType::Int32 => ONNX_DTYPE_INT32,
        DataType::Int64 => ONNX_DTYPE_INT64,
        DataType::Bool => ONNX_DTYPE_BOOL,
    }
}

fn last_dlerror() -> String {
    unsafe {
        let ptr = libc::dlerror();
        if ptr.is_null() {
            "unknown dlerror".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

/// 测试辅助：为 `OrtLib` 暴露所需槽位索引，便于构造进程内模拟 vtable
#[cfg(test)]
pub(crate) mod test_slots {
    pub(crate) const TOTAL_SLOTS: usize = 230;
    pub(crate) use super::{
        SLOT_ADD_SESSION_CONFIG_ENTRY, SLOT_ALLOCATOR_FREE, SLOT_APPEND_EP_CANN,
        SLOT_APPEND_EP_CUDA_V2, SLOT_APPEND_EP_GENERIC, SLOT_APPEND_EP_TRT_V2, SLOT_BIND_INPUT,
        SLOT_BIND_OUTPUT_TO_DEVICE, SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO, SLOT_CLEAR_BOUND_INPUTS,
        SLOT_CLEAR_BOUND_OUTPUTS, SLOT_CREATE_CANN_OPTIONS, SLOT_CREATE_CPU_MEMORY_INFO,
        SLOT_CREATE_CUDA_OPTIONS, SLOT_CREATE_ENV, SLOT_CREATE_IO_BINDING,
        SLOT_CREATE_SESSION_FROM_ARRAY, SLOT_CREATE_SESSION_OPTIONS, SLOT_CREATE_TENSOR_WITH_DATA,
        SLOT_CREATE_TRT_OPTIONS, SLOT_GET_BOUND_OUTPUT_VALUES, SLOT_GET_DEFAULT_ALLOCATOR,
        SLOT_GET_DIMENSIONS, SLOT_GET_DIMENSIONS_COUNT, SLOT_GET_ERROR_MESSAGE,
        SLOT_GET_TENSOR_ELEMENT_TYPE, SLOT_GET_TENSOR_MUTABLE_DATA,
        SLOT_GET_TENSOR_TYPE_AND_SHAPE, SLOT_RELEASE_CANN_OPTIONS, SLOT_RELEASE_CUDA_OPTIONS,
        SLOT_RELEASE_ENV, SLOT_RELEASE_IO_BINDING, SLOT_RELEASE_MEMORY_INFO, SLOT_RELEASE_SESSION,
        SLOT_RELEASE_SESSION_OPTIONS, SLOT_RELEASE_STATUS, SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO,
        SLOT_RELEASE_TRT_OPTIONS, SLOT_RELEASE_TYPE_INFO, SLOT_RELEASE_VALUE, SLOT_RUN,
        SLOT_RUN_WITH_BINDING, SLOT_SESSION_GET_INPUT_COUNT, SLOT_SESSION_GET_INPUT_NAME,
        SLOT_SESSION_GET_INPUT_TYPE_INFO, SLOT_SESSION_GET_OUTPUT_COUNT,
        SLOT_SESSION_GET_OUTPUT_NAME, SLOT_SESSION_GET_OUTPUT_TYPE_INFO, SLOT_SET_GRAPH_OPT_LEVEL,
        SLOT_SET_INTER_OP_THREADS, SLOT_SET_INTRA_OP_THREADS, SLOT_SYNCHRONIZE_BOUND_OUTPUTS,
        SLOT_UPDATE_CANN_OPTIONS, SLOT_UPDATE_CUDA_OPTIONS, SLOT_UPDATE_TRT_OPTIONS,
    };
}

#[cfg(test)]
mod tests {
    use super::{candidate_ort_paths, core_dtype_to_ort, ort_dtype_to_core};
    use infer_core::DataType;

    #[test]
    fn roundtrip_all_supported_dtypes_and_candidate_soname() {
        let paths = candidate_ort_paths();
        assert!(paths.iter().any(|p| p == "libonnxruntime.so"));

        for dt in [
            DataType::Fp32,
            DataType::Fp16,
            DataType::Fp64,
            DataType::Uint8,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Bool,
        ] {
            let ort = core_dtype_to_ort(dt);
            assert_eq!(ort_dtype_to_core(ort), Some(dt));
        }
        assert_eq!(ort_dtype_to_core(0), None);
    }
}
