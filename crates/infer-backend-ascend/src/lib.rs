pub mod device;
pub mod ffi;
pub mod instance;
pub mod model;

use std::collections::HashMap;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use infer_core::{ExecutionBackend, InferError, LoadedModel, ModelLoadOptions};
use parking_lot::Mutex;
use tracing::info;

use crate::ffi::{ascend_lib, loaded_ascend_lib, AscendLib};
use crate::model::AscendLoadedModel;

static ACL_INITIALIZED: AtomicBool = AtomicBool::new(false);
static ACL_INIT_LOCK: Mutex<()> = Mutex::new(());

/// 昇腾 CANN ACL 后端入口（进程级单例，首次加载 `ascend` 模型时懒加载 `libascendcl.so`）
#[derive(Default)]
pub struct AscendBackend {
    /// Per-Device 串行加载锁，保护 `aclmdlLoadFromFileWithMem` 与 `SharedDeviceWeight`
    device_locks: Mutex<HashMap<i32, Arc<Mutex<()>>>>,
}

impl AscendBackend {
    /// 构造昇腾后端句柄（懒加载：不依赖宿主机已安装 CANN，无 `ascend` 模型时零开销）
    pub fn new() -> Self {
        Self::default()
    }

    /// 按需 `dlopen("libascendcl.so")` 并执行一次进程级 `aclInit(NULL)`
    fn ensure_initialized(&self) -> Result<&'static AscendLib, InferError> {
        let lib = ascend_lib()?;
        if ACL_INITIALIZED.load(Ordering::Acquire) {
            return Ok(lib);
        }
        let _guard = ACL_INIT_LOCK.lock();
        if !ACL_INITIALIZED.load(Ordering::Acquire) {
            unsafe {
                lib.check((lib.aclInit)(ptr::null()), "aclInit", false)?;
            }
            ACL_INITIALIZED.store(true, Ordering::Release);
            info!("AscendCL initialized via aclInit");
        }
        Ok(lib)
    }

    fn lock_for_device(&self, device_id: i32) -> Arc<Mutex<()>> {
        let mut guard = self.device_locks.lock();
        guard
            .entry(device_id)
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }
}

impl ExecutionBackend for AscendBackend {
    fn name(&self) -> &'static str {
        "ascend"
    }

    fn load_model(
        &self,
        model_path: &Path,
        device_id: i32,
        options: &ModelLoadOptions,
    ) -> Result<Arc<dyn LoadedModel>, InferError> {
        let lib = self.ensure_initialized()?;
        let dev_lock = self.lock_for_device(device_id);
        let loaded = AscendLoadedModel::load(lib, model_path, device_id, dev_lock, options)?;
        Ok(loaded)
    }
}

impl Drop for AscendBackend {
    fn drop(&mut self) {
        let Some(lib) = loaded_ascend_lib() else {
            return;
        };
        let devices: Vec<i32> = self.device_locks.lock().keys().copied().collect();
        for dev in devices {
            unsafe {
                let _ = (lib.aclrtResetDevice)(dev);
            }
        }
        if ACL_INITIALIZED.swap(false, Ordering::AcqRel) {
            unsafe {
                let _ = (lib.aclFinalize)();
            }
            info!("AscendCL finalized");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use infer_core::{ExecutionBackend, InferError, ModelLoadOptions};

    use super::AscendBackend;

    #[test]
    fn lazy_backend_constructs_without_cann_and_reports_missing_library_on_load() {
        let backend = AscendBackend::new();
        assert_eq!(backend.name(), "ascend");

        let opts = ModelLoadOptions {
            model_name: "dummy".into(),
            model_version: "1".into(),
            declared_inputs: vec![],
            declared_outputs: vec![],
            max_batch_size: 1,
            dynamic_batching: None,
            instance_groups: vec![],
            default_model_filename: "model.om".into(),
            max_queue_size: 8,
            default_timeout_ms: 5000,
            share_weights: true,
            parameters: BTreeMap::new(),
        };

        // 在未安装 CANN 的开发机上调用 load_model，应优雅返回 Backend 错误而非崩溃或链接失败
        let err = backend
            .load_model(Path::new("/nonexistent/model.om"), 0, &opts)
            .err()
            .expect("expected error without CANN or model file");
        assert!(matches!(err, InferError::Backend { .. }));
    }
}
