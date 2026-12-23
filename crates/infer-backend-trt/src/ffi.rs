#![allow(non_camel_case_types, dead_code)]

use std::env;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

use infer_core::{DataType, InferError};
use parking_lot::Mutex;
use tracing::info;

pub const TRIDENT_TRT_ABI_VERSION: u32 = 1;
pub const TRIDENT_TRT_MAX_DIMS: usize = 8;
pub const TRIDENT_TRT_MAX_NAME_LEN: usize = 256;

pub const TRT_DTYPE_FP32: i32 = 0;
pub const TRT_DTYPE_FP16: i32 = 1;
pub const TRT_DTYPE_INT8: i32 = 2;
pub const TRT_DTYPE_INT32: i32 = 3;
pub const TRT_DTYPE_BOOL: i32 = 4;
pub const TRT_DTYPE_UINT8: i32 = 5;
pub const TRT_DTYPE_INT64: i32 = 6;
pub const TRT_DTYPE_FP64: i32 = 7;
pub const TRT_DTYPE_INT16: i32 = 8;

pub type TrtRuntime = c_void;
pub type TrtEngine = c_void;
pub type TrtContext = c_void;
pub type CudaEvent = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TrtTensorInfo {
    pub name: [c_char; TRIDENT_TRT_MAX_NAME_LEN],
    pub is_input: i32,
    pub dtype: i32,
    pub nb_dims: i32,
    pub dims: [i64; TRIDENT_TRT_MAX_DIMS],
    pub min_dims: [i64; TRIDENT_TRT_MAX_DIMS],
    pub opt_dims: [i64; TRIDENT_TRT_MAX_DIMS],
    pub max_dims: [i64; TRIDENT_TRT_MAX_DIMS],
    pub max_byte_size: u64,
}

impl Default for TrtTensorInfo {
    fn default() -> Self {
        Self {
            name: [0; TRIDENT_TRT_MAX_NAME_LEN],
            is_input: 0,
            dtype: -1,
            nb_dims: 0,
            dims: [0; TRIDENT_TRT_MAX_DIMS],
            min_dims: [0; TRIDENT_TRT_MAX_DIMS],
            opt_dims: [0; TRIDENT_TRT_MAX_DIMS],
            max_dims: [0; TRIDENT_TRT_MAX_DIMS],
            max_byte_size: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TrtSubmitInput {
    pub name: *const c_char,
    pub host_ptr: *const c_void,
    pub dev_ptr: *mut c_void,
    pub byte_size: usize,
    pub nb_dims: i32,
    pub dims: [i64; TRIDENT_TRT_MAX_DIMS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TrtSubmitOutput {
    pub name: *const c_char,
    pub host_ptr: *mut c_void,
    pub dev_ptr: *mut c_void,
    pub capacity_bytes: usize,
    pub out_nb_dims: i32,
    pub out_dims: [i64; TRIDENT_TRT_MAX_DIMS],
    pub out_byte_size: usize,
}

/// 运行期通过 `dlopen("libtrident_trt_shim.so")` 解析并缓存的 TensorRT C-ABI 符号表。
/// 编译期零 CUDA / TensorRT 依赖，单二进制可在无卡机器与 NVIDIA/类 TRT 集群通用。
pub struct TrtShimLib {
    _handle: *mut c_void,
    pub abi_version: unsafe extern "C" fn() -> u32,
    pub last_error: unsafe extern "C" fn() -> *const c_char,

    pub set_device: unsafe extern "C" fn(device_id: i32) -> i32,
    pub malloc_device: unsafe extern "C" fn(bytes: usize, out_ptr: *mut *mut c_void) -> i32,
    pub free_device: unsafe extern "C" fn(ptr: *mut c_void) -> i32,
    pub malloc_host: unsafe extern "C" fn(bytes: usize, out_ptr: *mut *mut c_void) -> i32,
    pub free_host: unsafe extern "C" fn(ptr: *mut c_void) -> i32,
    pub create_event: unsafe extern "C" fn(out_event: *mut *mut c_void) -> i32,
    pub destroy_event: unsafe extern "C" fn(event: *mut c_void) -> i32,
    pub sync_event: unsafe extern "C" fn(event: *mut c_void) -> i32,

    pub runtime_create: unsafe extern "C" fn(out_rt: *mut *mut TrtRuntime) -> i32,
    pub runtime_destroy: unsafe extern "C" fn(rt: *mut TrtRuntime),

    pub engine_load: unsafe extern "C" fn(
        rt: *mut TrtRuntime,
        device_id: i32,
        plan_data: *const c_void,
        plan_size: usize,
        profile_index: i32,
        out_engine: *mut *mut TrtEngine,
    ) -> i32,
    pub engine_destroy: unsafe extern "C" fn(engine: *mut TrtEngine),
    pub engine_num_profiles: unsafe extern "C" fn(engine: *const TrtEngine) -> i32,
    pub engine_num_tensors: unsafe extern "C" fn(engine: *const TrtEngine) -> i32,
    pub engine_tensor_info:
        unsafe extern "C" fn(engine: *const TrtEngine, index: i32, out_info: *mut TrtTensorInfo) -> i32,

    pub context_create: unsafe extern "C" fn(
        engine: *mut TrtEngine,
        device_id: i32,
        profile_index: i32,
        enable_cuda_graph: i32,
        out_ctx: *mut *mut TrtContext,
    ) -> i32,
    pub context_destroy: unsafe extern "C" fn(ctx: *mut TrtContext),
    pub context_sync: unsafe extern "C" fn(ctx: *mut TrtContext) -> i32,
    pub context_submit: unsafe extern "C" fn(
        ctx: *mut TrtContext,
        slot_id: i32,
        inputs: *const TrtSubmitInput,
        num_inputs: i32,
        outputs: *mut TrtSubmitOutput,
        num_outputs: i32,
        done_event: *mut c_void,
    ) -> i32,
}

unsafe impl Send for TrtShimLib {}
unsafe impl Sync for TrtShimLib {}

static TRT_SHIM: OnceLock<TrtShimLib> = OnceLock::new();
static TRT_LOAD_LOCK: Mutex<()> = Mutex::new(());

/// 获取已缓存的 `TrtShimLib`（首次调用时通过 `dlopen` 懒加载）
pub fn trt_shim() -> Result<&'static TrtShimLib, InferError> {
    if let Some(lib) = TRT_SHIM.get() {
        return Ok(lib);
    }
    let _guard = TRT_LOAD_LOCK.lock();
    if let Some(lib) = TRT_SHIM.get() {
        return Ok(lib);
    }
    let loaded = TrtShimLib::load()?;
    let _ = TRT_SHIM.set(loaded);
    Ok(TRT_SHIM.get().expect("TRT_SHIM just initialized"))
}

macro_rules! load_trt_sym {
    ($handle:expr, $sym:literal) => {{
        let sym_name = concat!($sym, "\0");
        let ptr = libc::dlsym($handle, sym_name.as_ptr() as *const c_char);
        if ptr.is_null() {
            let err = last_dlerror();
            return Err(InferError::Backend {
                message: format!("failed to resolve TensorRT shim symbol '{}': {}", $sym, err),
                recoverable: false,
            });
        }
        std::mem::transmute(ptr)
    }};
}

impl TrtShimLib {
    fn load() -> Result<Self, InferError> {
        let candidates = candidate_shim_paths();
        let mut errors = Vec::new();
        let mut opened: Option<(String, *mut c_void)> = None;

        for candidate in &candidates {
            let Ok(c_path) = CString::new(candidate.as_str()) else {
                continue;
            };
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
                    "unable to dlopen libtrident_trt_shim.so (build crates/infer-backend-trt/shim/build.sh or set TRIDENT_TRT_SHIM_PATH). Tried: {}",
                    errors.join(" | ")
                ),
                recoverable: false,
            });
        };

        let result = unsafe { Self::resolve_symbols(handle) };
        match result {
            Ok(lib) => {
                let abi = unsafe { (lib.abi_version)() };
                if abi != TRIDENT_TRT_ABI_VERSION {
                    unsafe {
                        libc::dlclose(handle);
                    }
                    return Err(InferError::Backend {
                        message: format!(
                            "TensorRT shim ABI mismatch: binary expects v{}, loaded '{}' has v{}",
                            TRIDENT_TRT_ABI_VERSION, loaded_from, abi
                        ),
                        recoverable: false,
                    });
                }
                info!(library = %loaded_from, abi_version = abi, "loaded TensorRT shim dynamic library");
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
    unsafe fn resolve_symbols(handle: *mut c_void) -> Result<Self, InferError> {
        Ok(Self {
            _handle: handle,
            abi_version: load_trt_sym!(handle, "trident_trt_abi_version"),
            last_error: load_trt_sym!(handle, "trident_trt_last_error"),
            set_device: load_trt_sym!(handle, "trident_trt_set_device"),
            malloc_device: load_trt_sym!(handle, "trident_trt_malloc_device"),
            free_device: load_trt_sym!(handle, "trident_trt_free_device"),
            malloc_host: load_trt_sym!(handle, "trident_trt_malloc_host"),
            free_host: load_trt_sym!(handle, "trident_trt_free_host"),
            create_event: load_trt_sym!(handle, "trident_trt_create_event"),
            destroy_event: load_trt_sym!(handle, "trident_trt_destroy_event"),
            sync_event: load_trt_sym!(handle, "trident_trt_sync_event"),
            runtime_create: load_trt_sym!(handle, "trident_trt_runtime_create"),
            runtime_destroy: load_trt_sym!(handle, "trident_trt_runtime_destroy"),
            engine_load: load_trt_sym!(handle, "trident_trt_engine_load"),
            engine_destroy: load_trt_sym!(handle, "trident_trt_engine_destroy"),
            engine_num_profiles: load_trt_sym!(handle, "trident_trt_engine_num_profiles"),
            engine_num_tensors: load_trt_sym!(handle, "trident_trt_engine_num_tensors"),
            engine_tensor_info: load_trt_sym!(handle, "trident_trt_engine_tensor_info"),
            context_create: load_trt_sym!(handle, "trident_trt_context_create"),
            context_destroy: load_trt_sym!(handle, "trident_trt_context_destroy"),
            context_sync: load_trt_sym!(handle, "trident_trt_context_sync"),
            context_submit: load_trt_sym!(handle, "trident_trt_context_submit"),
        })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_test_fns(
        abi_version: unsafe extern "C" fn() -> u32,
        last_error: unsafe extern "C" fn() -> *const c_char,
        set_device: unsafe extern "C" fn(i32) -> i32,
        malloc_device: unsafe extern "C" fn(usize, *mut *mut c_void) -> i32,
        free_device: unsafe extern "C" fn(*mut c_void) -> i32,
        malloc_host: unsafe extern "C" fn(usize, *mut *mut c_void) -> i32,
        free_host: unsafe extern "C" fn(*mut c_void) -> i32,
        create_event: unsafe extern "C" fn(*mut *mut c_void) -> i32,
        destroy_event: unsafe extern "C" fn(*mut c_void) -> i32,
        sync_event: unsafe extern "C" fn(*mut c_void) -> i32,
        runtime_create: unsafe extern "C" fn(*mut *mut TrtRuntime) -> i32,
        runtime_destroy: unsafe extern "C" fn(*mut TrtRuntime),
        engine_load: unsafe extern "C" fn(
            *mut TrtRuntime,
            i32,
            *const c_void,
            usize,
            i32,
            *mut *mut TrtEngine,
        ) -> i32,
        engine_destroy: unsafe extern "C" fn(*mut TrtEngine),
        engine_num_profiles: unsafe extern "C" fn(*const TrtEngine) -> i32,
        engine_num_tensors: unsafe extern "C" fn(*const TrtEngine) -> i32,
        engine_tensor_info: unsafe extern "C" fn(*const TrtEngine, i32, *mut TrtTensorInfo) -> i32,
        context_create: unsafe extern "C" fn(
            *mut TrtEngine,
            i32,
            i32,
            i32,
            *mut *mut TrtContext,
        ) -> i32,
        context_destroy: unsafe extern "C" fn(*mut TrtContext),
        context_sync: unsafe extern "C" fn(*mut TrtContext) -> i32,
        context_submit: unsafe extern "C" fn(
            *mut TrtContext,
            i32,
            *const TrtSubmitInput,
            i32,
            *mut TrtSubmitOutput,
            i32,
            *mut c_void,
        ) -> i32,
    ) -> Self {
        Self {
            _handle: std::ptr::null_mut(),
            abi_version,
            last_error,
            set_device,
            malloc_device,
            free_device,
            malloc_host,
            free_host,
            create_event,
            destroy_event,
            sync_event,
            runtime_create,
            runtime_destroy,
            engine_load,
            engine_destroy,
            engine_num_profiles,
            engine_num_tensors,
            engine_tensor_info,
            context_create,
            context_destroy,
            context_sync,
            context_submit,
        }
    }

    pub fn check(&self, code: i32, op: &str, recoverable: bool) -> Result<(), InferError> {
        if code == 0 {
            return Ok(());
        }
        let detail = unsafe {
            let ptr = (self.last_error)();
            if ptr.is_null() {
                "no recent TensorRT shim error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(InferError::Backend {
            message: format!("TRT {} failed (code={}): {}", op, code, detail),
            recoverable,
        })
    }
}

/// 构造按优先级排序的 `libtrident_trt_shim.so` 候选路径
pub fn candidate_shim_paths() -> Vec<String> {
    let mut paths = Vec::new();

    if let Ok(explicit) = env::var("TRIDENT_TRT_SHIM_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            paths.push(trimmed.to_string());
        }
    }

    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("libtrident_trt_shim.so");
            if sibling.exists() {
                paths.push(sibling.to_string_lossy().into_owned());
            }
        }
    }

    paths.push("libtrident_trt_shim.so".to_string());

    for default_path in [
        "/usr/local/lib/libtrident_trt_shim.so",
        "/usr/local/bin/libtrident_trt_shim.so",
        "/usr/lib/libtrident_trt_shim.so",
    ] {
        let p = PathBuf::from(default_path);
        if p.exists() && !paths.iter().any(|x| x == default_path) {
            paths.push(default_path.to_string());
        }
    }

    paths
}

pub fn trt_dtype_to_core(dt: i32) -> Option<DataType> {
    match dt {
        TRT_DTYPE_FP32 => Some(DataType::Fp32),
        TRT_DTYPE_FP16 => Some(DataType::Fp16),
        TRT_DTYPE_INT8 => Some(DataType::Int8),
        TRT_DTYPE_INT16 => Some(DataType::Int16),
        TRT_DTYPE_INT32 => Some(DataType::Int32),
        TRT_DTYPE_INT64 => Some(DataType::Int64),
        TRT_DTYPE_UINT8 => Some(DataType::Uint8),
        TRT_DTYPE_FP64 => Some(DataType::Fp64),
        TRT_DTYPE_BOOL => Some(DataType::Bool),
        _ => None,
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

#[cfg(test)]
mod tests {
    use super::{candidate_shim_paths, trt_dtype_to_core, TRT_DTYPE_FP16, TRT_DTYPE_FP32};
    use infer_core::DataType;

    #[test]
    fn candidates_always_include_default_soname() {
        let paths = candidate_shim_paths();
        assert!(paths.iter().any(|p| p == "libtrident_trt_shim.so"));
        assert_eq!(trt_dtype_to_core(TRT_DTYPE_FP32), Some(DataType::Fp32));
        assert_eq!(trt_dtype_to_core(TRT_DTYPE_FP16), Some(DataType::Fp16));
        assert_eq!(trt_dtype_to_core(-1), None);
    }
}
