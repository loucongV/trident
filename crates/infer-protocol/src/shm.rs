use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::ptr;
use std::sync::Arc;

use bytes::Bytes;
use infer_core::{InferError, MetricsRegistry, RawByteView, TensorData};
use parking_lot::RwLock;
use tracing::{info, warn};

/// 已注册的共享内存区域元信息
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShmRegionInfo {
    pub name: String,
    pub key: String,
    pub offset: u64,
    pub byte_size: u64,
}

/// POSIX `/dev/shm` 映射区域（通过 `Arc` 保护生命周期，确保在途推理未结束前不执行 `munmap`）
pub struct ShmRegion {
    info: ShmRegionInfo,
    /// `mmap` 返回的页对齐基地址（用于 `munmap`）
    map_base: *mut c_void,
    map_len: usize,
    /// 对应注册 `offset` 的有效数据起始地址
    data_ptr: *mut u8,
    byte_size: usize,
}

// 共享内存由业务客户端与服务端按请求协议同步访问，区域地址与长度在生命周期内不可变
unsafe impl Send for ShmRegion {}
unsafe impl Sync for ShmRegion {}

impl ShmRegion {
    pub fn info(&self) -> &ShmRegionInfo {
        &self.info
    }

    pub fn byte_size(&self) -> usize {
        self.byte_size
    }

    /// 零拷贝读取共享内存指定区间：返回持有 `Arc<ShmRegion>` 的 `TensorData::Shared` 视图，
    /// 避免在协议层分配堆缓冲与多做一次整块 CPU `memcpy`。
    pub fn read_view(self: &Arc<Self>, offset: usize, len: usize) -> Result<TensorData, InferError> {
        let end = offset.checked_add(len).ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "shm region '{}' offset {} + size {} overflow",
                self.info.name, offset, len
            ))
        })?;
        if end > self.byte_size {
            return Err(InferError::InvalidArgument(format!(
                "shm region '{}' read out of bounds: offset {} + len {} > region size {}",
                self.info.name, offset, len, self.byte_size
            )));
        }
        if len == 0 {
            return Ok(TensorData::empty());
        }
        Ok(TensorData::Shared(Arc::new(ShmSliceView {
            region: Arc::clone(self),
            offset,
            len,
        })))
    }

    /// 边界检查后从共享内存读出指定区间字节（拷贝版，供测试或需要独立所有权时使用）
    pub fn read_bytes(&self, offset: usize, len: usize) -> Result<Bytes, InferError> {
        let end = offset.checked_add(len).ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "shm region '{}' offset {} + size {} overflow",
                self.info.name, offset, len
            ))
        })?;
        if end > self.byte_size {
            return Err(InferError::InvalidArgument(format!(
                "shm region '{}' read out of bounds: offset {} + len {} > region size {}",
                self.info.name, offset, len, self.byte_size
            )));
        }
        if len == 0 {
            return Ok(Bytes::new());
        }
        let mut out = vec![0u8; len];
        unsafe {
            ptr::copy_nonoverlapping(self.data_ptr.add(offset), out.as_mut_ptr(), len);
        }
        Ok(Bytes::from(out))
    }

    /// 边界检查后将推理输出写入指定共享内存区间
    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> Result<(), InferError> {
        let end = offset.checked_add(src.len()).ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "shm region '{}' write offset {} + size {} overflow",
                self.info.name,
                offset,
                src.len()
            ))
        })?;
        if end > self.byte_size {
            return Err(InferError::InvalidArgument(format!(
                "shm region '{}' write out of bounds: offset {} + len {} > region size {}",
                self.info.name,
                offset,
                src.len(),
                self.byte_size
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.data_ptr.add(offset), src.len());
        }
        Ok(())
    }
}

impl Drop for ShmRegion {
    fn drop(&mut self) {
        if !self.map_base.is_null() && self.map_len > 0 {
            let rc = unsafe { libc::munmap(self.map_base, self.map_len) };
            if rc != 0 {
                warn!(
                    region = %self.info.name,
                    errno = std::io::Error::last_os_error().raw_os_error(),
                    "munmap failed while dropping shm region"
                );
            }
            self.map_base = ptr::null_mut();
            self.data_ptr = ptr::null_mut();
            self.map_len = 0;
        }
    }
}

/// 零拷贝 SHM 只读切片视图（持有 `Arc<ShmRegion>` 保证生命周期内不发生 `munmap`）
struct ShmSliceView {
    region: Arc<ShmRegion>,
    offset: usize,
    len: usize,
}

impl std::fmt::Debug for ShmSliceView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmSliceView")
            .field("region", &self.region.info.name)
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

impl RawByteView for ShmSliceView {
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // `read_view` 已前置校验 `offset + len <= region.byte_size`
            unsafe { std::slice::from_raw_parts(self.region.data_ptr.add(self.offset), self.len) }
        }
    }
}

/// 并发安全的 System Shared Memory 注册表
pub struct ShmRegistry {
    regions: RwLock<HashMap<String, Arc<ShmRegion>>>,
    metrics: Option<Arc<MetricsRegistry>>,
}

impl Default for ShmRegistry {
    fn default() -> Self {
        Self::new(None)
    }
}

impl ShmRegistry {
    pub fn new(metrics: Option<Arc<MetricsRegistry>>) -> Self {
        Self {
            regions: RwLock::new(HashMap::new()),
            metrics,
        }
    }

    /// 注册并映射一段 POSIX System Shared Memory 区域
    pub fn register(
        &self,
        name: String,
        key: String,
        offset: u64,
        byte_size: u64,
    ) -> Result<(), InferError> {
        if name.is_empty() {
            return Err(InferError::InvalidArgument(
                "shared memory region name must not be empty".into(),
            ));
        }
        if byte_size == 0 {
            return Err(InferError::InvalidArgument(format!(
                "shared memory region '{}' byte_size must be > 0",
                name
            )));
        }

        // 校验 key 合法性，防止路径穿越
        let normalized_key = normalize_shm_key(&key)?;
        let region = map_posix_shm(&name, &key, &normalized_key, offset, byte_size)?;

        {
            let mut guard = self.regions.write();
            if guard.contains_key(&name) {
                return Err(InferError::InvalidArgument(format!(
                    "shared memory region '{}' is already registered",
                    name
                )));
            }
            guard.insert(name.clone(), Arc::new(region));
            self.update_metrics(&guard);
        }

        info!(
            region = %name,
            key = %key,
            offset,
            byte_size,
            "registered system shared memory region"
        );
        Ok(())
    }

    /// 取消注册共享内存区域；`name` 为空时清空全部注册项。
    /// 已在途的推理请求仍通过 `Arc<ShmRegion>` 保持映射有效直至完成，避免 `SIGSEGV`。
    pub fn unregister(&self, name: &str) -> Result<(), InferError> {
        let mut guard = self.regions.write();
        if name.is_empty() {
            let count = guard.len();
            guard.clear();
            self.update_metrics(&guard);
            info!(count, "unregistered all system shared memory regions");
            return Ok(());
        }

        if guard.remove(name).is_none() {
            return Err(InferError::ModelNotFound(format!(
                "shared memory region '{}'",
                name
            )));
        }
        self.update_metrics(&guard);
        info!(region = %name, "unregistered system shared memory region");
        Ok(())
    }

    /// 查询单个或全部共享内存区域状态
    pub fn status(&self, name: &str) -> Result<Vec<ShmRegionInfo>, InferError> {
        let guard = self.regions.read();
        if name.is_empty() {
            let mut list: Vec<ShmRegionInfo> =
                guard.values().map(|r| r.info().clone()).collect();
            list.sort_by(|a, b| a.name.cmp(&b.name));
            return Ok(list);
        }

        let region = guard.get(name).ok_or_else(|| {
            InferError::ModelNotFound(format!("shared memory region '{}'", name))
        })?;
        Ok(vec![region.info().clone()])
    }

    /// 获取共享内存区域句柄（持有 `Arc` lease 防止推理中被提前 `munmap`）
    pub fn get(&self, name: &str) -> Result<Arc<ShmRegion>, InferError> {
        self.regions
            .read()
            .get(name)
            .cloned()
            .ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "shared memory region '{}' is not registered",
                    name
                ))
            })
    }

    fn update_metrics(&self, regions: &HashMap<String, Arc<ShmRegion>>) {
        if let Some(ref m) = self.metrics {
            let total_bytes: u64 = regions.values().map(|r| r.info.byte_size).sum();
            m.set_shm_stats(regions.len() as u64, total_bytes);
        }
    }
}

fn normalize_shm_key(key: &str) -> Result<CString, InferError> {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return Err(InferError::InvalidArgument(
            "shared memory key must not be empty".into(),
        ));
    }
    let body = trimmed.strip_prefix('/').unwrap_or(trimmed);
    if body.is_empty() || body.contains('/') || body == "." || body == ".." {
        return Err(InferError::InvalidArgument(format!(
            "invalid POSIX shared memory key '{}'",
            key
        )));
    }
    let posix_name = format!("/{body}");
    CString::new(posix_name).map_err(|_| {
        InferError::InvalidArgument(format!("shared memory key '{}' contains NUL byte", key))
    })
}

fn map_posix_shm(
    name: &str,
    original_key: &str,
    posix_key: &CString,
    offset: u64,
    byte_size: u64,
) -> Result<ShmRegion, InferError> {
    let byte_size_usize = usize::try_from(byte_size).map_err(|_| {
        InferError::InvalidArgument(format!("shm byte_size {} overflows usize", byte_size))
    })?;
    let required_end = offset.checked_add(byte_size).ok_or_else(|| {
        InferError::InvalidArgument(format!(
            "shm offset {} + byte_size {} overflows u64",
            offset, byte_size
        ))
    })?;

    let fd = unsafe { libc::shm_open(posix_key.as_ptr(), libc::O_RDWR, 0o600) };
    if fd < 0 {
        return Err(InferError::InvalidArgument(format!(
            "shm_open('{}') failed: {}",
            original_key,
            std::io::Error::last_os_error()
        )));
    }

    // 检查底层 shm 对象实际大小，防止后续访问触发 SIGBUS
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    let fstat_rc = unsafe { libc::fstat(fd, &mut stat) };
    if fstat_rc != 0 {
        let err = std::io::Error::last_os_error();
        unsafe { libc::close(fd) };
        return Err(InferError::Internal(format!(
            "fstat on shm '{}' failed: {}",
            original_key, err
        )));
    }
    let actual_size = u64::try_from(stat.st_size).unwrap_or(0);
    if actual_size < required_end {
        unsafe { libc::close(fd) };
        return Err(InferError::InvalidArgument(format!(
            "shm '{}' size {} is smaller than offset {} + byte_size {}",
            original_key, actual_size, offset, byte_size
        )));
    }

    // 处理非页对齐 offset：向下对齐到系统页边界再计算偏移增量
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size_u64 = u64::try_from(page_size).unwrap_or(4096).max(1);
    let delta_u64 = offset % page_size_u64;
    let map_offset_u64 = offset - delta_u64;
    let delta = delta_u64 as usize;
    let map_len = delta.checked_add(byte_size_usize).ok_or_else(|| {
        unsafe { libc::close(fd) };
        InferError::InvalidArgument("shm mmap length overflow".into())
    })?;
    let map_offset = libc::off_t::try_from(map_offset_u64).map_err(|_| {
        unsafe { libc::close(fd) };
        InferError::InvalidArgument("shm mmap offset overflow".into())
    })?;

    let map_base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            map_offset,
        )
    };
    unsafe { libc::close(fd) };

    if map_base == libc::MAP_FAILED {
        return Err(InferError::Internal(format!(
            "mmap on shm '{}' failed: {}",
            original_key,
            std::io::Error::last_os_error()
        )));
    }

    let data_ptr = unsafe { (map_base as *mut u8).add(delta) };

    Ok(ShmRegion {
        info: ShmRegionInfo {
            name: name.to_string(),
            key: original_key.to_string(),
            offset,
            byte_size,
        },
        map_base,
        map_len,
        data_ptr,
        byte_size: byte_size_usize,
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use super::*;

    struct TestShmObject {
        key: String,
        c_key: CString,
    }

    impl TestShmObject {
        fn create(size: usize) -> Self {
            let key = format!(
                "/trident_test_shm_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            );
            let c_key = CString::new(key.clone()).unwrap();
            unsafe {
                let fd = libc::shm_open(
                    c_key.as_ptr(),
                    libc::O_CREAT | libc::O_RDWR,
                    0o600,
                );
                assert!(fd >= 0, "shm_open create failed");
                assert_eq!(libc::ftruncate(fd, size as libc::off_t), 0);
                libc::close(fd);
            }
            Self { key, c_key }
        }
    }

    impl Drop for TestShmObject {
        fn drop(&mut self) {
            unsafe {
                libc::shm_unlink(self.c_key.as_ptr());
            }
        }
    }

    #[test]
    fn register_non_page_aligned_read_write_and_delayed_unmap() {
        let backing = TestShmObject::create(8192);
        let reg = ShmRegistry::default();

        // 非页对齐 offset=64 测试
        reg.register("region_a".into(), backing.key.clone(), 64, 1024)
            .unwrap();
        let lease = reg.get("region_a").unwrap();
        lease.write_bytes(0, b"hello-trident").unwrap();
        assert_eq!(lease.read_bytes(0, 13).unwrap().as_ref(), b"hello-trident");

        // 越界读写必须前置拒绝
        assert!(lease.read_bytes(1020, 8).is_err());
        assert!(lease.write_bytes(1020, b"12345678").is_err());

        // 并发 Unregister 后，持有 Arc lease 的在途读写依然安全有效
        reg.unregister("region_a").unwrap();
        assert!(reg.get("region_a").is_err());
        assert_eq!(lease.read_bytes(0, 13).unwrap().as_ref(), b"hello-trident");
        drop(lease);
    }

    #[test]
    fn reject_path_traversal_and_oversized_region() {
        let backing = TestShmObject::create(128);
        let reg = ShmRegistry::default();
        assert!(reg.register("bad".into(), "../etc/passwd".into(), 0, 16).is_err());
        assert!(reg.register("too_big".into(), backing.key.clone(), 64, 128).is_err());
    }
}
