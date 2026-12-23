#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::env;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

use infer_core::{DataType, InferError};
use parking_lot::Mutex;
use tracing::info;

pub type aclError = i32;
pub type aclrtContext = *mut c_void;
pub type aclrtStream = *mut c_void;
pub type aclrtEvent = *mut c_void;
pub type aclmdlDesc = c_void;
pub type aclmdlDataset = c_void;
pub type aclDataBuffer = c_void;

pub const ACL_SUCCESS: aclError = 0;
pub const ACL_MAX_DIM_CNT: usize = 128;
pub const ACL_MAX_TENSOR_NAME_LEN: usize = 128;
pub const ACL_MAX_BATCH_NUM: usize = 128;

/// 昇腾动态 Batch 模型自动注入的隐藏输入张量名
pub const ACL_DYNAMIC_TENSOR_NAME: &str = "ascend_mbatch_shape_data";

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum aclrtMemMallocPolicy {
    ACL_MEM_MALLOC_HUGE_FIRST = 0,
    ACL_MEM_MALLOC_HUGE_ONLY = 1,
    ACL_MEM_MALLOC_NORMAL_ONLY = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum aclrtMemcpyKind {
    ACL_MEMCPY_HOST_TO_HOST = 0,
    ACL_MEMCPY_HOST_TO_DEVICE = 1,
    ACL_MEMCPY_DEVICE_TO_HOST = 2,
    ACL_MEMCPY_DEVICE_TO_DEVICE = 3,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum aclDataType {
    ACL_DT_UNDEFINED = -1,
    ACL_FLOAT = 0,
    ACL_FLOAT16 = 1,
    ACL_INT8 = 2,
    ACL_INT32 = 3,
    ACL_UINT8 = 4,
    ACL_INT16 = 6,
    ACL_UINT16 = 7,
    ACL_UINT32 = 8,
    ACL_INT64 = 9,
    ACL_UINT64 = 10,
    ACL_DOUBLE = 11,
    ACL_BOOL = 12,
}

#[repr(C)]
#[derive(Clone)]
pub struct aclmdlIODims {
    pub name: [c_char; ACL_MAX_TENSOR_NAME_LEN],
    pub dimCount: usize,
    pub dims: [i64; ACL_MAX_DIM_CNT],
}

impl Default for aclmdlIODims {
    fn default() -> Self {
        Self {
            name: [0; ACL_MAX_TENSOR_NAME_LEN],
            dimCount: 0,
            dims: [0; ACL_MAX_DIM_CNT],
        }
    }
}

#[repr(C)]
#[derive(Clone)]
pub struct aclmdlBatch {
    pub batchCount: usize,
    pub batch: [u64; ACL_MAX_BATCH_NUM],
}

impl Default for aclmdlBatch {
    fn default() -> Self {
        Self {
            batchCount: 0,
            batch: [0; ACL_MAX_BATCH_NUM],
        }
    }
}

/// 运行期通过 `dlopen("libascendcl.so")` 解析并缓存的 AscendCL 函数指针表。
/// 编译期零 CANN 依赖，支持在任意 x86_64/ARM64 环境交叉构建并兼容 CANN 8.x / 9.0.0。
pub struct AscendLib {
    _handle: *mut c_void,
    pub aclInit: unsafe extern "C" fn(configPath: *const c_char) -> aclError,
    pub aclFinalize: unsafe extern "C" fn() -> aclError,
    pub aclGetRecentErrMsg: unsafe extern "C" fn() -> *const c_char,

    pub aclrtSetDevice: unsafe extern "C" fn(deviceId: i32) -> aclError,
    pub aclrtResetDevice: unsafe extern "C" fn(deviceId: i32) -> aclError,
    pub aclrtCreateContext:
        unsafe extern "C" fn(context: *mut aclrtContext, deviceId: i32) -> aclError,
    pub aclrtDestroyContext: unsafe extern "C" fn(context: aclrtContext) -> aclError,
    pub aclrtSetCurrentContext: unsafe extern "C" fn(context: aclrtContext) -> aclError,

    pub aclrtCreateStream: unsafe extern "C" fn(stream: *mut aclrtStream) -> aclError,
    pub aclrtDestroyStream: unsafe extern "C" fn(stream: aclrtStream) -> aclError,
    pub aclrtSynchronizeStream: unsafe extern "C" fn(stream: aclrtStream) -> aclError,

    pub aclrtCreateEvent: unsafe extern "C" fn(event: *mut aclrtEvent) -> aclError,
    pub aclrtDestroyEvent: unsafe extern "C" fn(event: aclrtEvent) -> aclError,
    pub aclrtRecordEvent:
        unsafe extern "C" fn(event: aclrtEvent, stream: aclrtStream) -> aclError,
    pub aclrtSynchronizeEvent: unsafe extern "C" fn(event: aclrtEvent) -> aclError,

    pub aclrtMalloc: unsafe extern "C" fn(
        devPtr: *mut *mut c_void,
        size: usize,
        policy: aclrtMemMallocPolicy,
    ) -> aclError,
    pub aclrtFree: unsafe extern "C" fn(devPtr: *mut c_void) -> aclError,
    pub aclrtMallocHost: unsafe extern "C" fn(hostPtr: *mut *mut c_void, size: usize) -> aclError,
    pub aclrtFreeHost: unsafe extern "C" fn(hostPtr: *mut c_void) -> aclError,
    pub aclrtMemcpyAsync: unsafe extern "C" fn(
        dst: *mut c_void,
        destMax: usize,
        src: *const c_void,
        count: usize,
        kind: aclrtMemcpyKind,
        stream: aclrtStream,
    ) -> aclError,

    pub aclmdlQuerySizeFromMem: unsafe extern "C" fn(
        model: *const c_void,
        modelSize: usize,
        workSize: *mut usize,
        weightSize: *mut usize,
    ) -> aclError,
    pub aclmdlLoadFromMemWithMem: unsafe extern "C" fn(
        model: *const c_void,
        modelSize: usize,
        modelId: *mut u32,
        workPtr: *mut c_void,
        workSize: usize,
        weightPtr: *mut c_void,
        weightSize: usize,
    ) -> aclError,
    pub aclmdlUnload: unsafe extern "C" fn(modelId: u32) -> aclError,

    pub aclmdlCreateDesc: unsafe extern "C" fn() -> *mut aclmdlDesc,
    pub aclmdlDestroyDesc: unsafe extern "C" fn(modelDesc: *mut aclmdlDesc) -> aclError,
    pub aclmdlGetDesc: unsafe extern "C" fn(modelDesc: *mut aclmdlDesc, modelId: u32) -> aclError,

    pub aclmdlGetNumInputs: unsafe extern "C" fn(modelDesc: *mut aclmdlDesc) -> usize,
    pub aclmdlGetNumOutputs: unsafe extern "C" fn(modelDesc: *mut aclmdlDesc) -> usize,
    pub aclmdlGetInputSizeByIndex:
        unsafe extern "C" fn(modelDesc: *mut aclmdlDesc, index: usize) -> usize,
    pub aclmdlGetOutputSizeByIndex:
        unsafe extern "C" fn(modelDesc: *mut aclmdlDesc, index: usize) -> usize,
    pub aclmdlGetInputNameByIndex:
        unsafe extern "C" fn(modelDesc: *const aclmdlDesc, index: usize) -> *const c_char,
    pub aclmdlGetOutputNameByIndex:
        unsafe extern "C" fn(modelDesc: *const aclmdlDesc, index: usize) -> *const c_char,
    pub aclmdlGetInputDataType:
        unsafe extern "C" fn(modelDesc: *const aclmdlDesc, index: usize) -> aclDataType,
    pub aclmdlGetOutputDataType:
        unsafe extern "C" fn(modelDesc: *const aclmdlDesc, index: usize) -> aclDataType,
    pub aclmdlGetInputDims: unsafe extern "C" fn(
        modelDesc: *const aclmdlDesc,
        index: usize,
        dims: *mut aclmdlIODims,
    ) -> aclError,
    pub aclmdlGetOutputDims: unsafe extern "C" fn(
        modelDesc: *const aclmdlDesc,
        index: usize,
        dims: *mut aclmdlIODims,
    ) -> aclError,
    pub aclmdlGetInputIndexByName: unsafe extern "C" fn(
        modelDesc: *const aclmdlDesc,
        name: *const c_char,
        index: *mut usize,
    ) -> aclError,
    pub aclmdlGetDynamicBatch:
        unsafe extern "C" fn(modelDesc: *const aclmdlDesc, batch: *mut aclmdlBatch) -> aclError,
    pub aclmdlSetDynamicBatchSize: unsafe extern "C" fn(
        modelId: u32,
        dataset: *mut aclmdlDataset,
        index: usize,
        batchSize: u64,
    ) -> aclError,

    pub aclmdlCreateDataset: unsafe extern "C" fn() -> *mut aclmdlDataset,
    pub aclmdlDestroyDataset: unsafe extern "C" fn(dataset: *const aclmdlDataset) -> aclError,
    pub aclmdlAddDatasetBuffer: unsafe extern "C" fn(
        dataset: *mut aclmdlDataset,
        dataBuffer: *mut aclDataBuffer,
    ) -> aclError,
    pub aclCreateDataBuffer:
        unsafe extern "C" fn(data: *mut c_void, size: usize) -> *mut aclDataBuffer,
    pub aclDestroyDataBuffer: unsafe extern "C" fn(dataBuffer: *const aclDataBuffer) -> aclError,
    pub aclmdlExecuteAsync: unsafe extern "C" fn(
        modelId: u32,
        input: *const aclmdlDataset,
        output: *mut aclmdlDataset,
        stream: aclrtStream,
    ) -> aclError,
}

// 动态库句柄与 C 函数指针在进程生命周期内只读常驻
unsafe impl Send for AscendLib {}
unsafe impl Sync for AscendLib {}

static ACL_LIB: OnceLock<AscendLib> = OnceLock::new();
static ACL_LOAD_LOCK: Mutex<()> = Mutex::new(());

/// 获取已缓存的 `AscendLib`（若未加载则执行一次 `dlopen`）
pub fn ascend_lib() -> Result<&'static AscendLib, InferError> {
    if let Some(lib) = ACL_LIB.get() {
        return Ok(lib);
    }
    let _guard = ACL_LOAD_LOCK.lock();
    if let Some(lib) = ACL_LIB.get() {
        return Ok(lib);
    }
    let loaded = AscendLib::load()?;
    let _ = ACL_LIB.set(loaded);
    Ok(ACL_LIB.get().expect("ACL_LIB just initialized"))
}

/// 若已加载过 `libascendcl.so` 则返回引用（供 `Drop` 安全调用，绝不触发新加载或 panic）
pub fn loaded_ascend_lib() -> Option<&'static AscendLib> {
    ACL_LIB.get()
}

macro_rules! load_sym {
    ($handle:expr, $name:ident) => {{
        let sym_name = concat!(stringify!($name), "\0");
        let ptr = libc::dlsym($handle, sym_name.as_ptr() as *const c_char);
        if ptr.is_null() {
            let err = last_dlerror();
            return Err(InferError::Backend {
                message: format!(
                    "failed to resolve AscendCL symbol '{}': {}",
                    stringify!($name),
                    err
                ),
                recoverable: false,
            });
        }
        std::mem::transmute(ptr)
    }};
}

impl AscendLib {
    fn load() -> Result<Self, InferError> {
        let candidates = candidate_library_paths();
        let mut errors = Vec::new();
        let mut opened: Option<(String, *mut c_void)> = None;

        for candidate in &candidates {
            let Ok(c_path) = CString::new(candidate.as_str()) else {
                continue;
            };
            // 使用 RTLD_NOW | RTLD_GLOBAL 提前暴露驱动/依赖缺失问题并确保 CANN 内部符号可见
            let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if !handle.is_null() {
                opened = Some((candidate.clone(), handle));
                break;
            }
            errors.push(format!("{}: {}", candidate, last_dlerror()));
        }

        let Some((loaded_from, handle)) = opened else {
            return Err(InferError::Backend {
                message: format!(
                    "unable to dlopen libascendcl.so (set TRIDENT_ASCEND_LIB_PATH or source CANN set_env.sh). Tried: {}",
                    errors.join(" | ")
                ),
                recoverable: false,
            });
        };

        let result = unsafe { Self::resolve_symbols(handle) };
        match result {
            Ok(lib) => {
                info!(library = %loaded_from, "loaded AscendCL dynamic library");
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
            aclInit: load_sym!(handle, aclInit),
            aclFinalize: load_sym!(handle, aclFinalize),
            aclGetRecentErrMsg: load_sym!(handle, aclGetRecentErrMsg),
            aclrtSetDevice: load_sym!(handle, aclrtSetDevice),
            aclrtResetDevice: load_sym!(handle, aclrtResetDevice),
            aclrtCreateContext: load_sym!(handle, aclrtCreateContext),
            aclrtDestroyContext: load_sym!(handle, aclrtDestroyContext),
            aclrtSetCurrentContext: load_sym!(handle, aclrtSetCurrentContext),
            aclrtCreateStream: load_sym!(handle, aclrtCreateStream),
            aclrtDestroyStream: load_sym!(handle, aclrtDestroyStream),
            aclrtSynchronizeStream: load_sym!(handle, aclrtSynchronizeStream),
            aclrtCreateEvent: load_sym!(handle, aclrtCreateEvent),
            aclrtDestroyEvent: load_sym!(handle, aclrtDestroyEvent),
            aclrtRecordEvent: load_sym!(handle, aclrtRecordEvent),
            aclrtSynchronizeEvent: load_sym!(handle, aclrtSynchronizeEvent),
            aclrtMalloc: load_sym!(handle, aclrtMalloc),
            aclrtFree: load_sym!(handle, aclrtFree),
            aclrtMallocHost: load_sym!(handle, aclrtMallocHost),
            aclrtFreeHost: load_sym!(handle, aclrtFreeHost),
            aclrtMemcpyAsync: load_sym!(handle, aclrtMemcpyAsync),
            aclmdlQuerySizeFromMem: load_sym!(handle, aclmdlQuerySizeFromMem),
            aclmdlLoadFromMemWithMem: load_sym!(handle, aclmdlLoadFromMemWithMem),
            aclmdlUnload: load_sym!(handle, aclmdlUnload),
            aclmdlCreateDesc: load_sym!(handle, aclmdlCreateDesc),
            aclmdlDestroyDesc: load_sym!(handle, aclmdlDestroyDesc),
            aclmdlGetDesc: load_sym!(handle, aclmdlGetDesc),
            aclmdlGetNumInputs: load_sym!(handle, aclmdlGetNumInputs),
            aclmdlGetNumOutputs: load_sym!(handle, aclmdlGetNumOutputs),
            aclmdlGetInputSizeByIndex: load_sym!(handle, aclmdlGetInputSizeByIndex),
            aclmdlGetOutputSizeByIndex: load_sym!(handle, aclmdlGetOutputSizeByIndex),
            aclmdlGetInputNameByIndex: load_sym!(handle, aclmdlGetInputNameByIndex),
            aclmdlGetOutputNameByIndex: load_sym!(handle, aclmdlGetOutputNameByIndex),
            aclmdlGetInputDataType: load_sym!(handle, aclmdlGetInputDataType),
            aclmdlGetOutputDataType: load_sym!(handle, aclmdlGetOutputDataType),
            aclmdlGetInputDims: load_sym!(handle, aclmdlGetInputDims),
            aclmdlGetOutputDims: load_sym!(handle, aclmdlGetOutputDims),
            aclmdlGetInputIndexByName: load_sym!(handle, aclmdlGetInputIndexByName),
            aclmdlGetDynamicBatch: load_sym!(handle, aclmdlGetDynamicBatch),
            aclmdlSetDynamicBatchSize: load_sym!(handle, aclmdlSetDynamicBatchSize),
            aclmdlCreateDataset: load_sym!(handle, aclmdlCreateDataset),
            aclmdlDestroyDataset: load_sym!(handle, aclmdlDestroyDataset),
            aclmdlAddDatasetBuffer: load_sym!(handle, aclmdlAddDatasetBuffer),
            aclCreateDataBuffer: load_sym!(handle, aclCreateDataBuffer),
            aclDestroyDataBuffer: load_sym!(handle, aclDestroyDataBuffer),
            aclmdlExecuteAsync: load_sym!(handle, aclmdlExecuteAsync),
        })
    }

    pub fn check(&self, code: aclError, op: &str, recoverable: bool) -> Result<(), InferError> {
        if code == ACL_SUCCESS {
            return Ok(());
        }
        let detail = unsafe {
            let ptr = (self.aclGetRecentErrMsg)();
            if ptr.is_null() {
                "no recent acl error message".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(InferError::Backend {
            message: format!("ACL {} failed (code={}): {}", op, code, detail),
            recoverable,
        })
    }
}

/// 构造按优先级排序的 `libascendcl.so` 候选路径（覆盖 CANN 9.0.0、CANN 8.x、Toolkit 与 NNRT）
pub fn candidate_library_paths() -> Vec<String> {
    let mut paths = Vec::new();

    if let Ok(explicit) = env::var("TRIDENT_ASCEND_LIB_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            paths.push(trimmed.to_string());
        }
    }

    // 优先通过系统 LD_LIBRARY_PATH（由容器 entrypoint source set_env.sh 注入）解析
    paths.push("libascendcl.so".to_string());

    let arch_subdir = if cfg!(target_arch = "aarch64") {
        "aarch64-linux"
    } else {
        "x86_64-linux"
    };

    for env_key in ["ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_HOME"] {
        if let Ok(base) = env::var(env_key) {
            let p = PathBuf::from(base.trim());
            for rel in [
                "lib64/libascendcl.so",
                "runtime/lib64/libascendcl.so",
                "acllib/lib64/libascendcl.so",
            ] {
                let candidate = p.join(rel);
                if candidate.exists() {
                    paths.push(candidate.to_string_lossy().into_owned());
                }
            }
            let arch_candidate = p.join(arch_subdir).join("lib64/libascendcl.so");
            if arch_candidate.exists() {
                paths.push(arch_candidate.to_string_lossy().into_owned());
            }
        }
    }

    // 常见默认安装路径（仅加入实际存在的文件，保持错误日志简洁）
    let defaults = [
        "/usr/local/Ascend/cann/lib64/libascendcl.so".to_string(),
        format!("/usr/local/Ascend/cann/{arch_subdir}/lib64/libascendcl.so"),
        "/usr/local/Ascend/cann-9.0.0/lib64/libascendcl.so".to_string(),
        format!("/usr/local/Ascend/cann-9.0.0/{arch_subdir}/lib64/libascendcl.so"),
        "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so".to_string(),
        "/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64/libascendcl.so".to_string(),
        "/usr/local/Ascend/nnrt/latest/runtime/lib64/libascendcl.so".to_string(),
        "/usr/local/Ascend/nnrt/latest/acllib/lib64/libascendcl.so".to_string(),
    ];
    for p in defaults {
        if PathBuf::from(&p).exists() && !paths.contains(&p) {
            paths.push(p);
        }
    }

    paths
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

pub fn acl_dtype_to_core(dt: aclDataType) -> Option<DataType> {
    match dt {
        aclDataType::ACL_FLOAT => Some(DataType::Fp32),
        aclDataType::ACL_FLOAT16 => Some(DataType::Fp16),
        aclDataType::ACL_INT8 => Some(DataType::Int8),
        aclDataType::ACL_INT16 => Some(DataType::Int16),
        aclDataType::ACL_INT32 => Some(DataType::Int32),
        aclDataType::ACL_INT64 => Some(DataType::Int64),
        aclDataType::ACL_UINT8 => Some(DataType::Uint8),
        aclDataType::ACL_DOUBLE => Some(DataType::Fp64),
        aclDataType::ACL_BOOL => Some(DataType::Bool),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::candidate_library_paths;

    #[test]
    fn candidates_always_include_default_soname() {
        let paths = candidate_library_paths();
        assert!(paths.iter().any(|p| p == "libascendcl.so"));
    }
}
