pub mod device;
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

use crate::ffi::{trt_shim, TrtRuntime, TrtShimLib};
use crate::model::TrtLoadedModel;

pub(crate) struct SharedTrtRuntime {
    lib: &'static TrtShimLib,
    raw: *mut TrtRuntime,
}

unsafe impl Send for SharedTrtRuntime {}
unsafe impl Sync for SharedTrtRuntime {}

impl SharedTrtRuntime {
    pub(crate) fn as_ptr(&self) -> *mut TrtRuntime {
        self.raw
    }
}

impl Drop for SharedTrtRuntime {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (self.lib.runtime_destroy)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// NVIDIA TensorRT（及类 TensorRT C-ABI 国产卡）推理后端入口。
/// 采用运行期 `dlopen("libtrident_trt_shim.so")` 懒加载，无 GPU/TensorRT 环境零开销。
#[derive(Default)]
pub struct TrtBackend {
    runtime: Mutex<Option<Arc<SharedTrtRuntime>>>,
    /// Per-Device 串行加载锁，保护 `deserializeCudaEngine` 与 `createExecutionContext`
    device_locks: Mutex<HashMap<i32, Arc<Mutex<()>>>>,
}

impl TrtBackend {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_runtime(&self) -> Result<(&'static TrtShimLib, Arc<SharedTrtRuntime>), InferError> {
        let lib = trt_shim()?;
        let mut guard = self.runtime.lock();
        if let Some(ref rt) = *guard {
            return Ok((lib, Arc::clone(rt)));
        }

        let mut raw: *mut TrtRuntime = ptr::null_mut();
        unsafe {
            lib.check((lib.runtime_create)(&mut raw), "runtime_create", false)?;
        }
        if raw.is_null() {
            return Err(InferError::Backend {
                message: "TRT runtime_create returned null".into(),
                recoverable: false,
            });
        }
        let shared = Arc::new(SharedTrtRuntime { lib, raw });
        *guard = Some(Arc::clone(&shared));
        info!("TensorRT IRuntime initialized via libtrident_trt_shim.so");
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

impl ExecutionBackend for TrtBackend {
    fn name(&self) -> &'static str {
        "tensorrt"
    }

    fn load_model(
        &self,
        model_path: &Path,
        device_id: i32,
        options: &ModelLoadOptions,
    ) -> Result<Arc<dyn LoadedModel>, InferError> {
        let (lib, runtime) = self.ensure_runtime()?;
        let dev_lock = self.lock_for_device(device_id);
        let loaded = TrtLoadedModel::load(lib, runtime, model_path, device_id, dev_lock, options)?;
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::{c_char, c_void};
    use std::path::Path;
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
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
        TrtContext, TrtEngine, TrtRuntime, TrtShimLib, TrtSubmitInput, TrtSubmitOutput,
        TrtTensorInfo, TRIDENT_TRT_ABI_VERSION, TRT_DTYPE_FP32,
    };
    use crate::model::TrtLoadedModel;

    use super::TrtBackend;

    #[test]
    fn lazy_backend_constructs_without_trt_and_reports_missing_shim_on_load() {
        let backend = TrtBackend::new();
        assert_eq!(backend.name(), "tensorrt");

        let opts = ModelLoadOptions {
            model_name: "dummy_trt".into(),
            model_version: "1".into(),
            declared_inputs: vec![],
            declared_outputs: vec![],
            max_batch_size: 1,
            dynamic_batching: None,
            instance_groups: vec![],
            default_model_filename: "model.plan".into(),
            max_queue_size: 8,
            default_timeout_ms: 5000,
            share_weights: true,
            parameters: BTreeMap::new(),
        };

        let err = backend
            .load_model(Path::new("/nonexistent/model.plan"), 0, &opts)
            .err()
            .expect("expected error without libtrident_trt_shim.so");
        assert!(matches!(err, InferError::Backend { .. }));
    }

    // ==================== 进程内模拟 TensorRT Shim（无 GPU 全链路测试） ====================

    static FAKE_LIVE_DEV_ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static FAKE_LIVE_HOST_ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static FAKE_LIVE_EVENTS: AtomicUsize = AtomicUsize::new(0);
    static FAKE_LIVE_CONTEXTS: AtomicUsize = AtomicUsize::new(0);
    static FAKE_LIVE_ENGINES: AtomicUsize = AtomicUsize::new(0);
    static FAKE_CUDA_GRAPH_FLAG: AtomicI32 = AtomicI32::new(-1);
    static FAKE_SUBMIT_COUNT: AtomicUsize = AtomicUsize::new(0);

    struct FakeEngineState {
        tensors: Vec<TrtTensorInfo>,
    }

    struct FakeContextState {
        slot_in_flight: [bool; 2],
    }

    unsafe extern "C" fn fake_abi() -> u32 {
        TRIDENT_TRT_ABI_VERSION
    }
    unsafe extern "C" fn fake_last_err() -> *const c_char {
        c"fake trt error".as_ptr()
    }
    unsafe extern "C" fn fake_set_device(_dev: i32) -> i32 {
        0
    }
    unsafe extern "C" fn fake_free_dev(ptr: *mut c_void) -> i32 {
        if !ptr.is_null() {
            libc::free(ptr);
            FAKE_LIVE_DEV_ALLOCS.fetch_sub(1, Ordering::AcqRel);
        }
        0
    }
    unsafe extern "C" fn fake_malloc_dev_c(bytes: usize, out: *mut *mut c_void) -> i32 {
        *out = libc::calloc(1, bytes.max(1));
        FAKE_LIVE_DEV_ALLOCS.fetch_add(1, Ordering::AcqRel);
        0
    }
    unsafe extern "C" fn fake_malloc_host(bytes: usize, out: *mut *mut c_void) -> i32 {
        *out = libc::calloc(1, bytes.max(1));
        FAKE_LIVE_HOST_ALLOCS.fetch_add(1, Ordering::AcqRel);
        0
    }
    unsafe extern "C" fn fake_free_host(ptr: *mut c_void) -> i32 {
        if !ptr.is_null() {
            libc::free(ptr);
            FAKE_LIVE_HOST_ALLOCS.fetch_sub(1, Ordering::AcqRel);
        }
        0
    }
    unsafe extern "C" fn fake_create_event(out: *mut *mut c_void) -> i32 {
        *out = Box::into_raw(Box::new(0u8)) as *mut c_void;
        FAKE_LIVE_EVENTS.fetch_add(1, Ordering::AcqRel);
        0
    }
    unsafe extern "C" fn fake_destroy_event(ev: *mut c_void) -> i32 {
        if !ev.is_null() {
            drop(Box::from_raw(ev as *mut u8));
            FAKE_LIVE_EVENTS.fetch_sub(1, Ordering::AcqRel);
        }
        0
    }
    unsafe extern "C" fn fake_sync_event(_ev: *mut c_void) -> i32 {
        0
    }
    unsafe extern "C" fn fake_rt_create(out: *mut *mut TrtRuntime) -> i32 {
        *out = Box::into_raw(Box::new(1u8)) as *mut TrtRuntime;
        0
    }
    unsafe extern "C" fn fake_rt_destroy(rt: *mut TrtRuntime) {
        if !rt.is_null() {
            drop(Box::from_raw(rt as *mut u8));
        }
    }

    fn make_tensor_info(
        name: &str,
        is_input: bool,
        dims: &[i64],
        min_dims: &[i64],
        max_dims: &[i64],
    ) -> TrtTensorInfo {
        let mut info = TrtTensorInfo::default();
        for (i, b) in name.as_bytes().iter().enumerate() {
            info.name[i] = *b as c_char;
        }
        info.is_input = i32::from(is_input);
        info.dtype = TRT_DTYPE_FP32;
        info.nb_dims = dims.len() as i32;
        let mut max_elems = 1u64;
        for (i, &d) in dims.iter().enumerate() {
            info.dims[i] = d;
            info.min_dims[i] = min_dims[i];
            info.opt_dims[i] = max_dims[i];
            info.max_dims[i] = max_dims[i];
            max_elems *= max_dims[i] as u64;
        }
        info.max_byte_size = max_elems * 4;
        info
    }

    unsafe extern "C" fn fake_engine_load(
        _rt: *mut TrtRuntime,
        _dev: i32,
        _data: *const c_void,
        _size: usize,
        _prof: i32,
        out_engine: *mut *mut TrtEngine,
    ) -> i32 {
        let state = Box::new(FakeEngineState {
            tensors: vec![
                make_tensor_info("input", true, &[-1, 2], &[1, 2], &[4, 2]),
                make_tensor_info("logits_0", false, &[-1, 2], &[1, 2], &[4, 2]),
            ],
        });
        *out_engine = Box::into_raw(state) as *mut TrtEngine;
        FAKE_LIVE_ENGINES.fetch_add(1, Ordering::AcqRel);
        0
    }
    unsafe extern "C" fn fake_engine_destroy(eng: *mut TrtEngine) {
        if !eng.is_null() {
            drop(Box::from_raw(eng as *mut FakeEngineState));
            FAKE_LIVE_ENGINES.fetch_sub(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn fake_num_profiles(_eng: *const TrtEngine) -> i32 {
        1
    }
    unsafe extern "C" fn fake_num_tensors(eng: *const TrtEngine) -> i32 {
        let s = &*(eng as *const FakeEngineState);
        s.tensors.len() as i32
    }
    unsafe extern "C" fn fake_tensor_info(
        eng: *const TrtEngine,
        idx: i32,
        out: *mut TrtTensorInfo,
    ) -> i32 {
        let s = &*(eng as *const FakeEngineState);
        *out = s.tensors[idx as usize];
        0
    }
    unsafe extern "C" fn fake_ctx_create(
        _eng: *mut TrtEngine,
        _dev: i32,
        _prof: i32,
        enable_graph: i32,
        out_ctx: *mut *mut TrtContext,
    ) -> i32 {
        FAKE_CUDA_GRAPH_FLAG.store(enable_graph, Ordering::Release);
        let ctx = Box::new(FakeContextState {
            slot_in_flight: [false; 2],
        });
        *out_ctx = Box::into_raw(ctx) as *mut TrtContext;
        FAKE_LIVE_CONTEXTS.fetch_add(1, Ordering::AcqRel);
        0
    }
    unsafe extern "C" fn fake_ctx_destroy(ctx: *mut TrtContext) {
        if !ctx.is_null() {
            drop(Box::from_raw(ctx as *mut FakeContextState));
            FAKE_LIVE_CONTEXTS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn fake_ctx_sync(_ctx: *mut TrtContext) -> i32 {
        0
    }
    unsafe extern "C" fn fake_ctx_submit(
        ctx: *mut TrtContext,
        slot_id: i32,
        inputs: *const TrtSubmitInput,
        num_inputs: i32,
        outputs: *mut TrtSubmitOutput,
        num_outputs: i32,
        _done_event: *mut c_void,
    ) -> i32 {
        let state = &mut *(ctx as *mut FakeContextState);
        state.slot_in_flight[slot_id as usize] = true;
        FAKE_SUBMIT_COUNT.fetch_add(1, Ordering::AcqRel);

        assert_eq!(num_inputs, 1);
        assert_eq!(num_outputs, 1);
        let inp = &*inputs;
        let out = &mut *outputs;

        // 模拟 H2D -> 计算(y = x * 2.0 + 1.0) -> D2H
        let src = std::slice::from_raw_parts(inp.host_ptr as *const u8, inp.byte_size);
        let dst = std::slice::from_raw_parts_mut(out.host_ptr as *mut u8, inp.byte_size);
        for (s_chunk, d_chunk) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            let v = f32::from_le_bytes(*s_chunk);
            let y = v * 2.0 + 1.0;
            *d_chunk = y.to_le_bytes();
        }
        out.out_nb_dims = inp.nb_dims;
        out.out_dims = inp.dims;
        out.out_byte_size = inp.byte_size;
        0
    }

    fn fake_shim_lib() -> &'static TrtShimLib {
        static LIB: OnceLock<TrtShimLib> = OnceLock::new();
        LIB.get_or_init(|| {
            TrtShimLib::from_test_fns(
                fake_abi,
                fake_last_err,
                fake_set_device,
                fake_malloc_dev_c,
                fake_free_dev,
                fake_malloc_host,
                fake_free_host,
                fake_create_event,
                fake_destroy_event,
                fake_sync_event,
                fake_rt_create,
                fake_rt_destroy,
                fake_engine_load,
                fake_engine_destroy,
                fake_num_profiles,
                fake_num_tensors,
                fake_tensor_info,
                fake_ctx_create,
                fake_ctx_destroy,
                fake_ctx_sync,
                fake_ctx_submit,
            )
        })
    }

    #[tokio::test]
    async fn trt_backend_full_double_buffered_pipeline_and_clean_raii_release() {
        let lib = fake_shim_lib();
        let mut params = BTreeMap::new();
        params.insert("enable_cuda_graph".into(), "true".into());
        params.insert("trt_profile_index".into(), "0".into());

        let opts = ModelLoadOptions {
            model_name: "trt_cls".into(),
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
            default_model_filename: "model.plan".into(),
            max_queue_size: 32,
            default_timeout_ms: 5000,
            share_weights: true,
            parameters: params,
        };

        let loaded = TrtLoadedModel::load_from_bytes(
            lib,
            None,
            b"fake-trt-plan-bytes",
            0,
            Arc::new(Mutex::new(())),
            0,
            true,
            &opts,
        )
        .unwrap();

        assert_eq!(loaded.supported_dynamic_batches(), &[1, 2, 3, 4]);
        assert_eq!(loaded.metadata().backend, "tensorrt");
        assert_eq!(loaded.output_bindings()[0].api_name, "output");
        assert_eq!(loaded.output_bindings()[0].trt_name, "logits_0");

        let instances = vec![
            loaded.create_instance(0).unwrap(),
            loaded.create_instance(1).unwrap(),
        ];
        let meta = loaded.metadata().clone();
        drop(loaded);

        let dispatcher = Arc::new(ModelDispatcher::start(meta, instances).unwrap());
        assert_eq!(FAKE_CUDA_GRAPH_FLAG.load(Ordering::Acquire), 1);

        // 并发发送 6 条不同样本请求，验证动态组批 + 双缓冲回包数值完全对齐 y = 2x + 1
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut futs = Vec::new();
        for i in 0..6 {
            let d = Arc::clone(&dispatcher);
            let x0 = (i + 1) as f32;
            let x1 = -(i as f32) - 0.5;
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
            assert!((y0 - (x0 * 2.0 + 1.0)).abs() < 1e-6);
            assert!((y1 - (x1 * 2.0 + 1.0)).abs() < 1e-6);
        }
        assert!(FAKE_SUBMIT_COUNT.load(Ordering::Acquire) >= 1);

        // 优雅停机后验证所有 CUDA Device/Pinned/Event/Context/Engine 句柄 100% 释放无泄漏
        dispatcher.shutdown(Duration::from_secs(2)).await;
        drop(dispatcher);

        assert_eq!(FAKE_LIVE_DEV_ALLOCS.load(Ordering::Acquire), 0);
        assert_eq!(FAKE_LIVE_HOST_ALLOCS.load(Ordering::Acquire), 0);
        assert_eq!(FAKE_LIVE_EVENTS.load(Ordering::Acquire), 0);
        assert_eq!(FAKE_LIVE_CONTEXTS.load(Ordering::Acquire), 0);
        assert_eq!(FAKE_LIVE_ENGINES.load(Ordering::Acquire), 0);
    }
}
