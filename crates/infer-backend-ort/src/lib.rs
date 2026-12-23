pub mod ffi;
pub mod instance;
pub mod model;

use std::collections::HashMap;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use infer_core::{ExecutionBackend, InferError, LoadedModel, ModelLoadOptions};
use parking_lot::Mutex;
use tracing::info;

use crate::ffi::{ort_lib, OrtEnv, OrtLib, ORT_LOGGING_LEVEL_WARNING};
use crate::model::OrtLoadedModel;

pub(crate) struct SharedOrtEnv {
    lib: &'static OrtLib,
    raw: *mut OrtEnv,
}

unsafe impl Send for SharedOrtEnv {}
unsafe impl Sync for SharedOrtEnv {}

impl SharedOrtEnv {
    pub(crate) fn as_ptr(&self) -> *const OrtEnv {
        self.raw as *const OrtEnv
    }
}

impl Drop for SharedOrtEnv {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (self.lib.release_env)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// 通用 ONNX Runtime 推理后端入口（运行期 `dlopen("libonnxruntime.so")` 懒加载，零 C++ shim）。
/// 通过 `parameters["execution_provider"]` 一套代码覆盖 NVIDIA CUDA/TRT、海光 DCU（ROCm/MIGraphX）、
/// 昇腾 CANN、OpenVINO、CPU 及厂商定制 EP（`custom:<ProviderName>`）。
#[derive(Default)]
pub struct OrtBackend {
    env: Mutex<Option<Arc<SharedOrtEnv>>>,
    device_locks: Mutex<HashMap<i32, Arc<Mutex<()>>>>,
}

impl OrtBackend {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_env(&self) -> Result<(&'static OrtLib, Arc<SharedOrtEnv>), InferError> {
        let lib = ort_lib()?;
        let mut guard = self.env.lock();
        if let Some(ref env) = *guard {
            return Ok((lib, Arc::clone(env)));
        }

        let mut raw: *mut OrtEnv = ptr::null_mut();
        unsafe {
            lib.check(
                (lib.create_env)(ORT_LOGGING_LEVEL_WARNING, c"trident-ort".as_ptr(), &mut raw),
                "CreateEnv",
                false,
            )?;
        }
        if raw.is_null() {
            return Err(InferError::Backend {
                message: "ORT CreateEnv returned null".into(),
                recoverable: false,
            });
        }
        let shared = Arc::new(SharedOrtEnv { lib, raw });
        *guard = Some(Arc::clone(&shared));
        info!(
            ort_version = %lib.version_string,
            "ONNX Runtime OrtEnv initialized"
        );
        Ok((lib, shared))
    }

    fn lock_for_device(&self, device_id: i32) -> Arc<Mutex<()>> {
        let mut guard = self.device_locks.lock();
        guard
            .entry(device_id)
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }
}

impl ExecutionBackend for OrtBackend {
    fn name(&self) -> &'static str {
        "onnxruntime"
    }

    fn load_model(
        &self,
        model_path: &Path,
        device_id: i32,
        options: &ModelLoadOptions,
    ) -> Result<Arc<dyn LoadedModel>, InferError> {
        let (lib, env) = self.ensure_env()?;
        let dev_lock = self.lock_for_device(device_id);
        let loaded = OrtLoadedModel::load(lib, env, model_path, device_id, dev_lock, options)?;
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::path::Path;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::time::{Duration, Instant};

    use bytes::Bytes;
    use infer_core::{
        DataType, DynamicBatchConfig, ExecutionBackend, InferError, InstanceGroupSpec,
        InstanceKind, LoadedModel, ModelLoadOptions, RequestInputs, TensorBuf, TensorDesc,
    };
    use infer_scheduler::ModelDispatcher;
    use parking_lot::Mutex;

    use crate::ffi::{
        test_slots, OrtAllocator, OrtEnv, OrtIoBinding, OrtLib, OrtMemoryInfo, OrtRunOptions,
        OrtSession, OrtSessionOptions, OrtStatus, OrtTensorTypeAndShapeInfo, OrtTypeInfo,
        OrtValue, ONNX_DTYPE_FLOAT,
    };
    use crate::model::{ExecutionProvider, OrtLoadedModel};

    use super::{OrtBackend, SharedOrtEnv};

    #[test]
    fn lazy_backend_constructs_without_ort_and_reports_missing_library_on_load() {
        let backend = OrtBackend::new();
        assert_eq!(backend.name(), "onnxruntime");

        let opts = ModelLoadOptions {
            model_name: "dummy_onnx".into(),
            model_version: "1".into(),
            declared_inputs: vec![],
            declared_outputs: vec![],
            max_batch_size: 1,
            dynamic_batching: None,
            instance_groups: vec![],
            default_model_filename: "model.onnx".into(),
            max_queue_size: 8,
            default_timeout_ms: 5000,
            share_weights: true,
            parameters: BTreeMap::new(),
        };

        let err = backend
            .load_model(Path::new("/nonexistent/model.onnx"), 0, &opts)
            .err()
            .expect("expected error without libonnxruntime.so or model");
        assert!(matches!(err, InferError::Backend { .. }));
    }

    // ==================== 进程内模拟 OrtApi vtable（无 libonnxruntime.so 全链路测试） ====================

    static LIVE_SESSIONS: AtomicUsize = AtomicUsize::new(0);
    static LIVE_IO_BINDINGS: AtomicUsize = AtomicUsize::new(0);
    static LIVE_MEM_INFOS: AtomicUsize = AtomicUsize::new(0);
    static LIVE_VALUES: AtomicUsize = AtomicUsize::new(0);
    static LIVE_SHAPE_INFOS: AtomicUsize = AtomicUsize::new(0);
    static APPENDED_GENERIC_EP: Mutex<Option<String>> = Mutex::new(None);
    static APPENDED_GENERIC_OPTS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

    struct FakeValue {
        dtype: c_int,
        shape: Vec<i64>,
        /// None 表示外部零拷贝输入视图；Some 表示输出自有缓冲
        owned: Option<Vec<u8>>,
        borrowed_ptr: *mut u8,
        borrowed_len: usize,
    }

    struct FakeShapeInfo {
        dtype: c_int,
        shape: Vec<i64>,
    }

    struct FakeIoBinding {
        bound_input: Option<*const FakeValue>,
        outputs: Vec<*mut FakeValue>,
    }

    unsafe extern "C" fn fk_get_err(_s: *const OrtStatus) -> *const c_char {
        c"fake ort err".as_ptr()
    }
    unsafe extern "C" fn fk_release_status(_s: *mut OrtStatus) {}
    unsafe extern "C" fn fk_create_env(
        _lvl: c_int,
        _id: *const c_char,
        out: *mut *mut OrtEnv,
    ) -> *mut OrtStatus {
        *out = Box::into_raw(Box::new(1u8)) as *mut OrtEnv;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_env(env: *mut OrtEnv) {
        if !env.is_null() {
            drop(Box::from_raw(env as *mut u8));
        }
    }
    unsafe extern "C" fn fk_create_sess_opts(out: *mut *mut OrtSessionOptions) -> *mut OrtStatus {
        *out = Box::into_raw(Box::new(2u8)) as *mut OrtSessionOptions;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_sess_opts(o: *mut OrtSessionOptions) {
        if !o.is_null() {
            drop(Box::from_raw(o as *mut u8));
        }
    }
    unsafe extern "C" fn fk_set_i32(_o: *mut OrtSessionOptions, _v: c_int) -> *mut OrtStatus {
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_add_cfg(
        _o: *mut OrtSessionOptions,
        _k: *const c_char,
        _v: *const c_char,
    ) -> *mut OrtStatus {
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_create_session(
        _env: *const OrtEnv,
        _data: *const c_void,
        _len: usize,
        _opts: *const OrtSessionOptions,
        out: *mut *mut OrtSession,
    ) -> *mut OrtStatus {
        *out = Box::into_raw(Box::new(3u8)) as *mut OrtSession;
        LIVE_SESSIONS.fetch_add(1, Ordering::AcqRel);
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_session(s: *mut OrtSession) {
        if !s.is_null() {
            drop(Box::from_raw(s as *mut u8));
            LIVE_SESSIONS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn fk_io_count(_s: *const OrtSession, out: *mut usize) -> *mut OrtStatus {
        *out = 1;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_io_type_info(
        _s: *const OrtSession,
        _idx: usize,
        out: *mut *mut OrtTypeInfo,
    ) -> *mut OrtStatus {
        let info = Box::new(FakeShapeInfo {
            dtype: ONNX_DTYPE_FLOAT,
            shape: vec![-1, 2],
        });
        *out = Box::into_raw(info) as *mut OrtTypeInfo;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_cast_tensor_info(
        ti: *const OrtTypeInfo,
        out: *mut *const OrtTensorTypeAndShapeInfo,
    ) -> *mut OrtStatus {
        *out = ti as *const OrtTensorTypeAndShapeInfo;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_type_info(ti: *mut OrtTypeInfo) {
        if !ti.is_null() {
            drop(Box::from_raw(ti as *mut FakeShapeInfo));
        }
    }
    unsafe extern "C" fn fk_elem_type(
        info: *const OrtTensorTypeAndShapeInfo,
        out: *mut c_int,
    ) -> *mut OrtStatus {
        *out = (*(info as *const FakeShapeInfo)).dtype;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_dims_count(
        info: *const OrtTensorTypeAndShapeInfo,
        out: *mut usize,
    ) -> *mut OrtStatus {
        *out = (*(info as *const FakeShapeInfo)).shape.len();
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_dims(
        info: *const OrtTensorTypeAndShapeInfo,
        out: *mut i64,
        len: usize,
    ) -> *mut OrtStatus {
        let s = &(*(info as *const FakeShapeInfo)).shape;
        ptr::copy_nonoverlapping(s.as_ptr(), out, len.min(s.len()));
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_val_shape(
        val: *const OrtValue,
        out: *mut *mut OrtTensorTypeAndShapeInfo,
    ) -> *mut OrtStatus {
        let v = &*(val as *const FakeValue);
        let info = Box::new(FakeShapeInfo {
            dtype: v.dtype,
            shape: v.shape.clone(),
        });
        *out = Box::into_raw(info) as *mut OrtTensorTypeAndShapeInfo;
        LIVE_SHAPE_INFOS.fetch_add(1, Ordering::AcqRel);
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_shape_info(info: *mut OrtTensorTypeAndShapeInfo) {
        if !info.is_null() {
            drop(Box::from_raw(info as *mut FakeShapeInfo));
            LIVE_SHAPE_INFOS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn fk_default_alloc(out: *mut *mut OrtAllocator) -> *mut OrtStatus {
        *out = 0x1000 as *mut OrtAllocator;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_alloc_free(_a: *mut OrtAllocator, p: *mut c_void) -> *mut OrtStatus {
        if !p.is_null() {
            // 仅测试：字符串通过 CString::into_raw，数组通过 libc::malloc
            // 用特殊标记区分会复杂，直接统一由 libc::malloc 分配名称和输出数组
            libc::free(p);
        }
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_in_name_c(
        _s: *const OrtSession,
        _idx: usize,
        _alloc: *mut OrtAllocator,
        out: *mut *mut c_char,
    ) -> *mut OrtStatus {
        let bytes = c"input".to_bytes_with_nul();
        let p = libc::malloc(bytes.len()) as *mut u8;
        ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        *out = p as *mut c_char;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_out_name_c(
        _s: *const OrtSession,
        _idx: usize,
        _alloc: *mut OrtAllocator,
        out: *mut *mut c_char,
    ) -> *mut OrtStatus {
        let bytes = c"output".to_bytes_with_nul();
        let p = libc::malloc(bytes.len()) as *mut u8;
        ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        *out = p as *mut c_char;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_cpu_mem_info(
        _a: c_int,
        _m: c_int,
        out: *mut *mut OrtMemoryInfo,
    ) -> *mut OrtStatus {
        *out = Box::into_raw(Box::new(4u8)) as *mut OrtMemoryInfo;
        LIVE_MEM_INFOS.fetch_add(1, Ordering::AcqRel);
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_mem_info(m: *mut OrtMemoryInfo) {
        if !m.is_null() {
            drop(Box::from_raw(m as *mut u8));
            LIVE_MEM_INFOS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn fk_create_tensor_with_data(
        _mem: *const OrtMemoryInfo,
        data: *mut c_void,
        data_len: usize,
        shape: *const i64,
        shape_len: usize,
        dtype: c_int,
        out: *mut *mut OrtValue,
    ) -> *mut OrtStatus {
        let dims = std::slice::from_raw_parts(shape, shape_len).to_vec();
        let val = Box::new(FakeValue {
            dtype,
            shape: dims,
            owned: None,
            borrowed_ptr: data as *mut u8,
            borrowed_len: data_len,
        });
        *out = Box::into_raw(val) as *mut OrtValue;
        LIVE_VALUES.fetch_add(1, Ordering::AcqRel);
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_tensor_mut_data(
        val: *mut OrtValue,
        out: *mut *mut c_void,
    ) -> *mut OrtStatus {
        let v = &mut *(val as *mut FakeValue);
        *out = match v.owned {
            Some(ref mut vec) => vec.as_mut_ptr() as *mut c_void,
            None => v.borrowed_ptr as *mut c_void,
        };
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_value(val: *mut OrtValue) {
        if !val.is_null() {
            drop(Box::from_raw(val as *mut FakeValue));
            LIVE_VALUES.fetch_sub(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn fk_run(
        _s: *mut OrtSession,
        _ro: *const OrtRunOptions,
        _in_n: *const *const c_char,
        _in_v: *const *const OrtValue,
        _in_l: usize,
        _out_n: *const *const c_char,
        _out_l: usize,
        _out_v: *mut *mut OrtValue,
    ) -> *mut OrtStatus {
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_create_iob(
        _s: *mut OrtSession,
        out: *mut *mut OrtIoBinding,
    ) -> *mut OrtStatus {
        let b = Box::new(FakeIoBinding {
            bound_input: None,
            outputs: Vec::new(),
        });
        *out = Box::into_raw(b) as *mut OrtIoBinding;
        LIVE_IO_BINDINGS.fetch_add(1, Ordering::AcqRel);
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_iob(b: *mut OrtIoBinding) {
        if !b.is_null() {
            drop(Box::from_raw(b as *mut FakeIoBinding));
            LIVE_IO_BINDINGS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn fk_bind_in(
        b: *mut OrtIoBinding,
        _name: *const c_char,
        val: *const OrtValue,
    ) -> *mut OrtStatus {
        (*(b as *mut FakeIoBinding)).bound_input = Some(val as *const FakeValue);
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_bind_out_dev(
        _b: *mut OrtIoBinding,
        _name: *const c_char,
        _mem: *const OrtMemoryInfo,
    ) -> *mut OrtStatus {
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_clear_in(b: *mut OrtIoBinding) {
        (*(b as *mut FakeIoBinding)).bound_input = None;
    }
    unsafe extern "C" fn fk_clear_out(b: *mut OrtIoBinding) {
        (*(b as *mut FakeIoBinding)).outputs.clear();
    }
    unsafe extern "C" fn fk_run_with_binding(
        _s: *mut OrtSession,
        _ro: *const OrtRunOptions,
        b: *const OrtIoBinding,
    ) -> *mut OrtStatus {
        let binding = &mut *(b as *mut FakeIoBinding);
        let inp = &*binding.bound_input.expect("input must be bound");
        let src = std::slice::from_raw_parts(inp.borrowed_ptr, inp.borrowed_len);
        // 模拟模型计算 y = x * 3.0 - 0.5
        let mut out_bytes = vec![0u8; src.len()];
        for (sc, dc) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out_bytes.as_chunks_mut::<4>().0.iter_mut())
        {
            let x = f32::from_le_bytes(*sc);
            *dc = (x * 3.0 - 0.5).to_le_bytes();
        }
        let out_val = Box::new(FakeValue {
            dtype: ONNX_DTYPE_FLOAT,
            shape: inp.shape.clone(),
            owned: Some(out_bytes),
            borrowed_ptr: ptr::null_mut(),
            borrowed_len: 0,
        });
        LIVE_VALUES.fetch_add(1, Ordering::AcqRel);
        binding.outputs = vec![Box::into_raw(out_val)];
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_sync_out(_b: *mut OrtIoBinding) -> *mut OrtStatus {
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_get_bound_out(
        b: *const OrtIoBinding,
        _alloc: *mut OrtAllocator,
        out_vals: *mut *mut *mut OrtValue,
        out_cnt: *mut usize,
    ) -> *mut OrtStatus {
        let binding = &mut *(b as *mut FakeIoBinding);
        let cnt = binding.outputs.len();
        let arr = libc::malloc(cnt * std::mem::size_of::<*mut OrtValue>()) as *mut *mut OrtValue;
        for (i, v) in binding.outputs.drain(..).enumerate() {
            *arr.add(i) = v as *mut OrtValue;
        }
        *out_vals = arr;
        *out_cnt = cnt;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_create_ep_opts(out: *mut *mut c_void) -> *mut OrtStatus {
        *out = Box::into_raw(Box::new(5u8)) as *mut c_void;
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_update_ep_opts(
        _o: *mut c_void,
        _k: *const *const c_char,
        _v: *const *const c_char,
        _n: usize,
    ) -> *mut OrtStatus {
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_release_ep_opts(o: *mut c_void) {
        if !o.is_null() {
            drop(Box::from_raw(o as *mut u8));
        }
    }
    unsafe extern "C" fn fk_append_ep_typed(
        _s: *mut OrtSessionOptions,
        _o: *const c_void,
    ) -> *mut OrtStatus {
        ptr::null_mut()
    }
    unsafe extern "C" fn fk_append_ep_generic(
        _s: *mut OrtSessionOptions,
        name: *const c_char,
        k: *const *const c_char,
        v: *const *const c_char,
        n: usize,
    ) -> *mut OrtStatus {
        *APPENDED_GENERIC_EP.lock() = Some(CStr::from_ptr(name).to_string_lossy().into_owned());
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            let ks = CStr::from_ptr(*k.add(i)).to_string_lossy().into_owned();
            let vs = CStr::from_ptr(*v.add(i)).to_string_lossy().into_owned();
            pairs.push((ks, vs));
        }
        *APPENDED_GENERIC_OPTS.lock() = pairs;
        ptr::null_mut()
    }

    fn fake_ort_lib() -> &'static OrtLib {
        static LIB: OnceLock<OrtLib> = OnceLock::new();
        LIB.get_or_init(|| {
            let mut tbl = vec![ptr::null::<c_void>(); test_slots::TOTAL_SLOTS];
            tbl[test_slots::SLOT_GET_ERROR_MESSAGE] = fk_get_err as *const c_void;
            tbl[test_slots::SLOT_RELEASE_STATUS] = fk_release_status as *const c_void;
            tbl[test_slots::SLOT_CREATE_ENV] = fk_create_env as *const c_void;
            tbl[test_slots::SLOT_RELEASE_ENV] = fk_release_env as *const c_void;
            tbl[test_slots::SLOT_CREATE_SESSION_OPTIONS] = fk_create_sess_opts as *const c_void;
            tbl[test_slots::SLOT_RELEASE_SESSION_OPTIONS] = fk_release_sess_opts as *const c_void;
            tbl[test_slots::SLOT_SET_GRAPH_OPT_LEVEL] = fk_set_i32 as *const c_void;
            tbl[test_slots::SLOT_SET_INTRA_OP_THREADS] = fk_set_i32 as *const c_void;
            tbl[test_slots::SLOT_SET_INTER_OP_THREADS] = fk_set_i32 as *const c_void;
            tbl[test_slots::SLOT_ADD_SESSION_CONFIG_ENTRY] = fk_add_cfg as *const c_void;
            tbl[test_slots::SLOT_CREATE_SESSION_FROM_ARRAY] = fk_create_session as *const c_void;
            tbl[test_slots::SLOT_RELEASE_SESSION] = fk_release_session as *const c_void;
            tbl[test_slots::SLOT_SESSION_GET_INPUT_COUNT] = fk_io_count as *const c_void;
            tbl[test_slots::SLOT_SESSION_GET_OUTPUT_COUNT] = fk_io_count as *const c_void;
            tbl[test_slots::SLOT_SESSION_GET_INPUT_NAME] = fk_in_name_c as *const c_void;
            tbl[test_slots::SLOT_SESSION_GET_OUTPUT_NAME] = fk_out_name_c as *const c_void;
            tbl[test_slots::SLOT_SESSION_GET_INPUT_TYPE_INFO] = fk_io_type_info as *const c_void;
            tbl[test_slots::SLOT_SESSION_GET_OUTPUT_TYPE_INFO] = fk_io_type_info as *const c_void;
            tbl[test_slots::SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO] =
                fk_cast_tensor_info as *const c_void;
            tbl[test_slots::SLOT_RELEASE_TYPE_INFO] = fk_release_type_info as *const c_void;
            tbl[test_slots::SLOT_GET_TENSOR_ELEMENT_TYPE] = fk_elem_type as *const c_void;
            tbl[test_slots::SLOT_GET_DIMENSIONS_COUNT] = fk_dims_count as *const c_void;
            tbl[test_slots::SLOT_GET_DIMENSIONS] = fk_dims as *const c_void;
            tbl[test_slots::SLOT_GET_TENSOR_TYPE_AND_SHAPE] = fk_val_shape as *const c_void;
            tbl[test_slots::SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO] =
                fk_release_shape_info as *const c_void;
            tbl[test_slots::SLOT_GET_DEFAULT_ALLOCATOR] = fk_default_alloc as *const c_void;
            tbl[test_slots::SLOT_ALLOCATOR_FREE] = fk_alloc_free as *const c_void;
            tbl[test_slots::SLOT_CREATE_CPU_MEMORY_INFO] = fk_cpu_mem_info as *const c_void;
            tbl[test_slots::SLOT_RELEASE_MEMORY_INFO] = fk_release_mem_info as *const c_void;
            tbl[test_slots::SLOT_CREATE_TENSOR_WITH_DATA] =
                fk_create_tensor_with_data as *const c_void;
            tbl[test_slots::SLOT_GET_TENSOR_MUTABLE_DATA] = fk_tensor_mut_data as *const c_void;
            tbl[test_slots::SLOT_RELEASE_VALUE] = fk_release_value as *const c_void;
            tbl[test_slots::SLOT_RUN] = fk_run as *const c_void;
            tbl[test_slots::SLOT_CREATE_IO_BINDING] = fk_create_iob as *const c_void;
            tbl[test_slots::SLOT_RELEASE_IO_BINDING] = fk_release_iob as *const c_void;
            tbl[test_slots::SLOT_BIND_INPUT] = fk_bind_in as *const c_void;
            tbl[test_slots::SLOT_BIND_OUTPUT_TO_DEVICE] = fk_bind_out_dev as *const c_void;
            tbl[test_slots::SLOT_CLEAR_BOUND_INPUTS] = fk_clear_in as *const c_void;
            tbl[test_slots::SLOT_CLEAR_BOUND_OUTPUTS] = fk_clear_out as *const c_void;
            tbl[test_slots::SLOT_RUN_WITH_BINDING] = fk_run_with_binding as *const c_void;
            tbl[test_slots::SLOT_GET_BOUND_OUTPUT_VALUES] = fk_get_bound_out as *const c_void;
            tbl[test_slots::SLOT_SYNCHRONIZE_BOUND_OUTPUTS] = fk_sync_out as *const c_void;
            tbl[test_slots::SLOT_CREATE_CUDA_OPTIONS] =
                fk_create_ep_opts as *const c_void;
            tbl[test_slots::SLOT_UPDATE_CUDA_OPTIONS] =
                fk_update_ep_opts as *const c_void;
            tbl[test_slots::SLOT_RELEASE_CUDA_OPTIONS] =
                fk_release_ep_opts as *const c_void;
            tbl[test_slots::SLOT_APPEND_EP_CUDA_V2] =
                fk_append_ep_typed as *const c_void;
            tbl[test_slots::SLOT_CREATE_TRT_OPTIONS] =
                fk_create_ep_opts as *const c_void;
            tbl[test_slots::SLOT_UPDATE_TRT_OPTIONS] =
                fk_update_ep_opts as *const c_void;
            tbl[test_slots::SLOT_RELEASE_TRT_OPTIONS] =
                fk_release_ep_opts as *const c_void;
            tbl[test_slots::SLOT_APPEND_EP_TRT_V2] =
                fk_append_ep_typed as *const c_void;
            tbl[test_slots::SLOT_CREATE_CANN_OPTIONS] =
                fk_create_ep_opts as *const c_void;
            tbl[test_slots::SLOT_UPDATE_CANN_OPTIONS] =
                fk_update_ep_opts as *const c_void;
            tbl[test_slots::SLOT_RELEASE_CANN_OPTIONS] =
                fk_release_ep_opts as *const c_void;
            tbl[test_slots::SLOT_APPEND_EP_CANN] =
                fk_append_ep_typed as *const c_void;
            tbl[test_slots::SLOT_APPEND_EP_GENERIC] = fk_append_ep_generic as *const c_void;

            unsafe { OrtLib::from_vtable(ptr::null_mut(), "1.18.0-fake".into(), tbl.as_ptr()).unwrap() }
        })
    }

    #[tokio::test]
    async fn ort_backend_shared_session_iobinding_dynamic_batch_and_zero_leaks() {
        let lib = fake_ort_lib();
        let mut raw_env: *mut OrtEnv = ptr::null_mut();
        unsafe {
            lib.check(
                (lib.create_env)(2, c"test".as_ptr(), &mut raw_env),
                "CreateEnv",
                false,
            )
            .unwrap();
        }
        let env = Arc::new(SharedOrtEnv { lib, raw: raw_env });

        let mut params = BTreeMap::new();
        params.insert("execution_provider".into(), "migraphx".into());
        params.insert("ort_use_iobinding".into(), "true".into());
        params.insert("ort_ep_option.migraphx_fp16_enable".into(), "1".into());

        let opts = ModelLoadOptions {
            model_name: "dcu_onnx".into(),
            model_version: "1".into(),
            declared_inputs: vec![TensorDesc {
                name: "input".into(),
                dtype: DataType::Fp32,
                dims: vec![2],
            }],
            declared_outputs: vec![TensorDesc {
                name: "output".into(),
                dtype: DataType::Fp32,
                dims: vec![2],
            }],
            max_batch_size: 4,
            dynamic_batching: Some(DynamicBatchConfig {
                preferred_batch_sizes: vec![1, 2, 4],
                max_queue_delay_us: 15_000,
                eager_dispatch_when_idle: false,
            }),
            instance_groups: vec![InstanceGroupSpec {
                kind: InstanceKind::Gpu,
                count: 2,
                device_ids: vec![0],
            }],
            default_model_filename: "model.onnx".into(),
            max_queue_size: 32,
            default_timeout_ms: 5000,
            share_weights: true,
            parameters: params,
        };

        let loaded = OrtLoadedModel::load_from_bytes(
            lib,
            env,
            b"fake-onnx-bytes",
            0,
            Arc::new(Mutex::new(())),
            &opts,
        )
        .unwrap();

        assert_eq!(loaded.provider(), &ExecutionProvider::MiGraphX);
        assert_eq!(
            APPENDED_GENERIC_EP.lock().as_deref(),
            Some("MIGraphX")
        );
        assert!(APPENDED_GENERIC_OPTS
            .lock()
            .contains(&("migraphx_fp16_enable".to_string(), "1".to_string())));

        let instances = vec![
            loaded.create_instance(0).unwrap(),
            loaded.create_instance(1).unwrap(),
        ];
        let meta = loaded.metadata().clone();
        drop(loaded);

        let dispatcher = Arc::new(ModelDispatcher::start(meta, instances).unwrap());
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut futs = Vec::new();
        for i in 0..6 {
            let d = Arc::clone(&dispatcher);
            let x0 = (i + 1) as f32;
            let x1 = -(i as f32) * 0.25;
            let mut raw = Vec::with_capacity(8);
            raw.extend_from_slice(&x0.to_le_bytes());
            raw.extend_from_slice(&x1.to_le_bytes());
            let req = RequestInputs {
                batch_size: 1,
                tensors: vec![TensorBuf {
                    dtype: DataType::Fp32,
                    shape: vec![1, 2],
                    data: Bytes::from(raw).into(),
                }],
            };
            futs.push(tokio::spawn(async move {
                let resp = d.infer(req, deadline).await.unwrap();
                let data = &resp.tensors[0].data;
                let y0 = f32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                let y1 = f32::from_le_bytes([data[4], data[5], data[6], data[7]]);
                (x0, x1, y0, y1)
            }));
        }

        for f in futs {
            let (x0, x1, y0, y1) = f.await.unwrap();
            assert!((y0 - (x0 * 3.0 - 0.5)).abs() < 1e-6);
            assert!((y1 - (x1 * 3.0 - 0.5)).abs() < 1e-6);
        }

        dispatcher.shutdown(Duration::from_secs(2)).await;
        drop(dispatcher);

        assert_eq!(LIVE_SESSIONS.load(Ordering::Acquire), 0);
        assert_eq!(LIVE_IO_BINDINGS.load(Ordering::Acquire), 0);
        assert_eq!(LIVE_MEM_INFOS.load(Ordering::Acquire), 0);
        assert_eq!(LIVE_VALUES.load(Ordering::Acquire), 0);
        assert_eq!(LIVE_SHAPE_INFOS.load(Ordering::Acquire), 0);
    }
}
