use std::fmt;
use std::ops::{Deref, Range};
use std::sync::Arc;

use bytes::Bytes;

use crate::{DataType, InferError};

/// 只读共享内存字节视图（由上层协议如 POSIX SHM 实现，内部持有 `Arc` 防止推理中被提前 `munmap`）
pub trait RawByteView: Send + Sync + fmt::Debug {
    fn as_slice(&self) -> &[u8];
}

/// 推理张量底层字节存储：
/// - `Bytes`：零拷贝网络缓冲（gRPC / HTTP Binary）
/// - `Shared`：直接引用 POSIX SHM `mmap` 视图，跳过中间堆分配与一次整块 CPU `memcpy`
#[derive(Clone)]
pub enum TensorData {
    Bytes(Bytes),
    Shared(Arc<dyn RawByteView>),
}

impl TensorData {
    pub fn empty() -> Self {
        Self::Bytes(Bytes::new())
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Bytes(b) => b.as_ref(),
            Self::Shared(v) => v.as_slice(),
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 零拷贝切片（对 `Bytes` 为 O(1) 引用计数切片；对 `Shared` 仅在需拆包时退化复制）
    pub fn slice(&self, range: Range<usize>) -> Self {
        match self {
            Self::Bytes(b) => Self::Bytes(b.slice(range)),
            Self::Shared(v) => Self::Bytes(Bytes::copy_from_slice(&v.as_slice()[range])),
        }
    }

    /// 转为 `Bytes`（`Bytes` 变体零拷贝 move）
    pub fn into_bytes(self) -> Bytes {
        match self {
            Self::Bytes(b) => b,
            Self::Shared(v) => Bytes::copy_from_slice(v.as_slice()),
        }
    }

    pub fn to_bytes(&self) -> Bytes {
        match self {
            Self::Bytes(b) => b.clone(),
            Self::Shared(v) => Bytes::copy_from_slice(v.as_slice()),
        }
    }
}

impl From<Bytes> for TensorData {
    fn from(value: Bytes) -> Self {
        Self::Bytes(value)
    }
}

impl From<Vec<u8>> for TensorData {
    fn from(value: Vec<u8>) -> Self {
        Self::Bytes(Bytes::from(value))
    }
}

impl Deref for TensorData {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl fmt::Debug for TensorData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(b) => write!(f, "TensorData::Bytes(len={})", b.len()),
            Self::Shared(v) => write!(f, "TensorData::Shared(len={})", v.as_slice().len()),
        }
    }
}

/// 单个输入或输出张量的静态描述
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    /// 对外暴露的 Triton 协议张量名称（如 `"input"` / `"output"`）
    pub name: String,
    pub dtype: DataType,
    /// `max_batch_size >= 1` 时不含 batch 维；`max_batch_size == 0` 时为完整 shape
    pub dims: Vec<i64>,
}

impl TensorDesc {
    /// 计算静态单样本（或无 batch 维度模型完整张量）的元素数。
    /// 若包含动态维度（`< 0`）则返回 `Ok(None)`。
    pub fn static_element_count(&self) -> Result<Option<usize>, InferError> {
        let mut total: usize = 1;
        for &d in &self.dims {
            if d < 0 {
                return Ok(None);
            }
            let dim = usize::try_from(d).map_err(|_| {
                InferError::InvalidArgument(format!("tensor '{}' has invalid dim {}", self.name, d))
            })?;
            total = total.checked_mul(dim).ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "tensor '{}' shape {:?} overflows element count",
                    self.name, self.dims
                ))
            })?;
        }
        Ok(Some(total))
    }

    /// 计算静态单样本字节数；含动态维度时返回 `Ok(None)`。
    pub fn static_byte_size(&self) -> Result<Option<usize>, InferError> {
        match self.static_element_count()? {
            Some(elems) => elems
                .checked_mul(self.dtype.byte_size())
                .map(Some)
                .ok_or_else(|| {
                    InferError::InvalidArgument(format!(
                        "tensor '{}' byte size overflow",
                        self.name
                    ))
                }),
            None => Ok(None),
        }
    }
}

/// 单个请求的张量字节缓冲（按模型声明顺序排列，避免热路径 HashMap 查找）
#[derive(Debug, Clone)]
pub struct TensorBuf {
    pub dtype: DataType,
    /// 包含 batch 维（若 `max_batch_size >= 1`）的完整运行时 shape
    pub shape: Vec<i64>,
    /// 连续小端原始字节（零拷贝网络 `Bytes` 或 SHM `mmap` 视图）
    pub data: TensorData,
}

impl TensorBuf {
    /// 计算运行时 shape 对应的预期字节数（防溢出）
    pub fn expected_byte_size(shape: &[i64], dtype: DataType) -> Result<usize, InferError> {
        let mut elems: usize = 1;
        for &d in shape {
            if d < 0 {
                return Err(InferError::InvalidArgument(format!(
                    "runtime tensor shape {:?} must not contain negative dimension",
                    shape
                )));
            }
            let dim = usize::try_from(d).map_err(|_| {
                InferError::InvalidArgument(format!("invalid runtime dimension {}", d))
            })?;
            elems = elems.checked_mul(dim).ok_or_else(|| {
                InferError::InvalidArgument(format!("tensor shape {:?} overflows usize", shape))
            })?;
        }
        elems.checked_mul(dtype.byte_size()).ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "tensor byte size overflows for shape {:?} dtype {}",
                shape, dtype
            ))
        })
    }
}

/// 单条推理输入（顺序严格对应 `ModelMetadata.inputs`）
#[derive(Debug, Clone)]
pub struct RequestInputs {
    /// `max_batch_size == 0` 时固定为 `1`
    pub batch_size: usize,
    pub tensors: Vec<TensorBuf>,
}

/// 传给 Backend 实例的整批输入
#[derive(Debug)]
pub struct BatchInput {
    /// 保留各请求原始 `TensorData` 切片，由 Backend 在拷入设备/PinnedHost 时一步拼批
    pub requests: Vec<RequestInputs>,
    /// 累加后的有效 batch 大小（`sum(request.batch_size)`）
    pub total_batch: usize,
}

/// Backend 返回的整批原始输出（顺序严格对应 `ModelMetadata.outputs`）
#[derive(Debug)]
pub struct BatchOutput {
    /// 每个输出张量的整批连续字节，调度层按各请求 `batch_size` 做 `Bytes::slice` 零拷贝拆分
    pub tensors: Vec<TensorBuf>,
}

#[cfg(test)]
mod tests {
    use super::{TensorBuf, TensorDesc};
    use crate::DataType;

    #[test]
    fn static_byte_size_handles_static_and_dynamic_dims() {
        let static_desc = TensorDesc {
            name: "input".into(),
            dtype: DataType::Fp32,
            dims: vec![3, 512, 512],
        };
        assert_eq!(static_desc.static_byte_size().unwrap(), Some(3 * 512 * 512 * 4));

        let dynamic_desc = TensorDesc {
            name: "input".into(),
            dtype: DataType::Fp16,
            dims: vec![-1, 64],
        };
        assert_eq!(dynamic_desc.static_byte_size().unwrap(), None);
    }

    #[test]
    fn runtime_byte_size_rejects_negative_and_overflow() {
        assert!(TensorBuf::expected_byte_size(&[1, -1, 3], DataType::Fp32).is_err());
        assert!(TensorBuf::expected_byte_size(&[i64::MAX, 2], DataType::Fp32).is_err());
        assert_eq!(
            TensorBuf::expected_byte_size(&[2, 3, 4], DataType::Fp16).unwrap(),
            48
        );
    }
}
