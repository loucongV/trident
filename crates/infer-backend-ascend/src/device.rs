use std::ffi::c_void;
use std::ptr;

use infer_core::InferError;
use tracing::warn;

use crate::ffi::{aclrtMemMallocPolicy, loaded_ascend_lib, AscendLib};

/// 同卡共享只读权重显存（通过 `Arc` 在所有同卡实例间共享，最后一个实例卸载后释放）
pub struct SharedDeviceWeight {
    device_id: i32,
    ptr: *mut c_void,
    size: usize,
}

// 原始设备指针在同卡多实例只读共享，仅在最后一个 Arc 引用归零（全部实例已 Unload）后释放
unsafe impl Send for SharedDeviceWeight {}
unsafe impl Sync for SharedDeviceWeight {}

impl SharedDeviceWeight {
    /// 分配同卡共享只读权重显存。
    ///
    /// # Safety
    /// 调用方必须已在当前线程绑定 `device_id` 对应的有效 ACL Context。
    pub unsafe fn alloc(
        lib: &'static AscendLib,
        device_id: i32,
        size: usize,
    ) -> Result<Self, InferError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if size > 0 {
            lib.check(
                (lib.aclrtMalloc)(
                    &mut ptr,
                    size,
                    aclrtMemMallocPolicy::ACL_MEM_MALLOC_HUGE_FIRST,
                ),
                "aclrtMalloc(weight)",
                false,
            )?;
        }
        Ok(Self {
            device_id,
            ptr,
            size,
        })
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// 在当前已绑定对应 Device Context 的线程中立即释放权重显存（避免 Drop 阶段重复创建 Context）
    ///
    /// # Safety
    /// 调用方必须已绑定对应 `device_id` 的有效 ACL Context 且无任何模型句柄引用此显存。
    pub unsafe fn free_in_thread(&mut self) {
        if !self.ptr.is_null() {
            if let Some(lib) = loaded_ascend_lib() {
                let code = (lib.aclrtFree)(self.ptr);
                if code != 0 {
                    warn!(
                        device = self.device_id,
                        code,
                        "aclrtFree(weight) in thread returned non-zero"
                    );
                }
            }
            self.ptr = ptr::null_mut();
            self.size = 0;
        }
    }
}

impl Drop for SharedDeviceWeight {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let Some(lib) = loaded_ascend_lib() else {
            return;
        };
        unsafe {
            // 优先在当前已绑定 Context 释放，若无有效 Context 再临时绑定对应 Device 释放
            if (lib.aclrtFree)(self.ptr) != 0 {
                let mut ctx = ptr::null_mut();
                if (lib.aclrtSetDevice)(self.device_id) == 0
                    && (lib.aclrtCreateContext)(&mut ctx, self.device_id) == 0
                {
                    let _ = (lib.aclrtSetCurrentContext)(ctx);
                    let code = (lib.aclrtFree)(self.ptr);
                    if code != 0 {
                        warn!(
                            device = self.device_id,
                            code,
                            "aclrtFree(weight) fallback returned non-zero"
                        );
                    }
                    let _ = (lib.aclrtDestroyContext)(ctx);
                }
            }
        }
        self.ptr = ptr::null_mut();
    }
}

/// 实例私有的 NPU Device 显存缓冲区
pub struct DeviceBuffer {
    ptr: *mut c_void,
    size: usize,
}

unsafe impl Send for DeviceBuffer {}

impl DeviceBuffer {
    pub fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            size: 0,
        }
    }

    /// 分配实例私有 NPU Device 显存。
    ///
    /// # Safety
    /// 调用方必须已在当前线程绑定有效的 ACL Context。
    pub unsafe fn alloc(
        lib: &'static AscendLib,
        size: usize,
        label: &str,
    ) -> Result<Self, InferError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if size > 0 {
            lib.check(
                (lib.aclrtMalloc)(
                    &mut ptr,
                    size,
                    aclrtMemMallocPolicy::ACL_MEM_MALLOC_HUGE_FIRST,
                ),
                label,
                false,
            )?;
        }
        Ok(Self { ptr, size })
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// 在实例所属线程显式释放显存（早于 Context 销毁）。
    ///
    /// # Safety
    /// 必须在绑定了与分配时一致的 ACL Context 线程中调用，且无在途异步拷贝引用此显存。
    pub unsafe fn free_in_thread(&mut self) {
        if !self.ptr.is_null() {
            if let Some(lib) = loaded_ascend_lib() {
                let _ = (lib.aclrtFree)(self.ptr);
            }
            self.ptr = ptr::null_mut();
            self.size = 0;
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe {
            self.free_in_thread();
        }
    }
}

/// 预分配的 Host Pinned 内存（配合 `aclrtMemcpyAsync` 避免每请求分配与分页拷贝）
pub struct PinnedHostBuffer {
    ptr: *mut c_void,
    size: usize,
}

unsafe impl Send for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// 分配 Host Pinned 内存。
    ///
    /// # Safety
    /// 调用方必须在 `aclInit` 完成且当前线程绑定有效 ACL Context 后调用。
    pub unsafe fn alloc(
        lib: &'static AscendLib,
        size: usize,
        label: &str,
    ) -> Result<Self, InferError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if size > 0 {
            lib.check((lib.aclrtMallocHost)(&mut ptr, size), label, false)?;
        }
        Ok(Self { ptr, size })
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.ptr.is_null() || self.size == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.size) }
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() || self.size == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.size) }
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// 在实例所属线程显式释放 Pinned 内存。
    ///
    /// # Safety
    /// 必须确保没有正在进行的异步 DMA/Stream 任务引用此 Host 缓冲区。
    pub unsafe fn free_in_thread(&mut self) {
        if !self.ptr.is_null() {
            if let Some(lib) = loaded_ascend_lib() {
                let _ = (lib.aclrtFreeHost)(self.ptr);
            }
            self.ptr = ptr::null_mut();
            self.size = 0;
        }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        unsafe {
            self.free_in_thread();
        }
    }
}
