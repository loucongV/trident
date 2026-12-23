use std::ffi::c_void;
use std::ptr;

use infer_core::InferError;

use crate::ffi::TrtShimLib;

/// GPU 显存缓冲区（RAII + 显式线程内释放）
pub struct CudaDeviceBuffer {
    lib: &'static TrtShimLib,
    ptr: *mut c_void,
    size: usize,
}

unsafe impl Send for CudaDeviceBuffer {}

impl CudaDeviceBuffer {
    /// 在当前绑定的 CUDA Device 上分配显存。
    ///
    /// # Safety
    /// 调用方必须在当前线程先调用 `set_device` 绑定目标 GPU。
    pub unsafe fn alloc(
        lib: &'static TrtShimLib,
        size: usize,
        label: &str,
    ) -> Result<Self, InferError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if size > 0 {
            lib.check((lib.malloc_device)(size, &mut ptr), label, false)?;
        }
        Ok(Self { lib, ptr, size })
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// 显式释放显存（早于上下文销毁）。
    ///
    /// # Safety
    /// 必须确保没有在途 CUDA Stream DMA 或计算引用该显存。
    pub unsafe fn free_in_thread(&mut self) {
        if !self.ptr.is_null() {
            let _ = (self.lib.free_device)(self.ptr);
            self.ptr = ptr::null_mut();
            self.size = 0;
        }
    }
}

impl Drop for CudaDeviceBuffer {
    fn drop(&mut self) {
        unsafe {
            self.free_in_thread();
        }
    }
}

/// 预分配的 Host Pinned 内存（`cudaHostAllocPortable`，配合 `cudaMemcpyAsync` 实现零分页拷贝）
pub struct CudaPinnedHostBuffer {
    lib: &'static TrtShimLib,
    ptr: *mut c_void,
    size: usize,
}

unsafe impl Send for CudaPinnedHostBuffer {}

impl CudaPinnedHostBuffer {
    /// 分配 Host Pinned 内存。
    ///
    /// # Safety
    /// 调用方必须确保 CUDA Runtime 已初始化且线程已绑定有效设备。
    pub unsafe fn alloc(
        lib: &'static TrtShimLib,
        size: usize,
        label: &str,
    ) -> Result<Self, InferError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if size > 0 {
            lib.check((lib.malloc_host)(size, &mut ptr), label, false)?;
        }
        Ok(Self { lib, ptr, size })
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

    /// 显式释放 Host Pinned 内存。
    ///
    /// # Safety
    /// 必须确保没有在途异步 DMA 引用该缓冲。
    pub unsafe fn free_in_thread(&mut self) {
        if !self.ptr.is_null() {
            let _ = (self.lib.free_host)(self.ptr);
            self.ptr = ptr::null_mut();
            self.size = 0;
        }
    }
}

impl Drop for CudaPinnedHostBuffer {
    fn drop(&mut self) {
        unsafe {
            self.free_in_thread();
        }
    }
}
