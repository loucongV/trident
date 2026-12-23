use std::fmt;

/// 推理张量元素数据类型（与 Triton v2 / KServe v2 数据类型对齐）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    Bool,
    Uint8,
    Int8,
    Int16,
    Int32,
    Int64,
    Fp16,
    Fp32,
    Fp64,
}

impl DataType {
    /// 单个元素占用的字节数
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::Uint8 | Self::Int8 => 1,
            Self::Int16 | Self::Fp16 => 2,
            Self::Int32 | Self::Fp32 => 4,
            Self::Int64 | Self::Fp64 => 8,
        }
    }

    /// 兼容解析 Triton 协议字符串（如 `"FP32"`）与 config.pbtxt 枚举名（如 `"TYPE_FP32"`）
    pub fn from_triton_str(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_uppercase();
        let stripped = normalized.strip_prefix("TYPE_").unwrap_or(&normalized);
        match stripped {
            "BOOL" => Some(Self::Bool),
            "UINT8" => Some(Self::Uint8),
            "INT8" => Some(Self::Int8),
            "INT16" => Some(Self::Int16),
            "INT32" => Some(Self::Int32),
            "INT64" => Some(Self::Int64),
            "FP16" => Some(Self::Fp16),
            "FP32" => Some(Self::Fp32),
            "FP64" => Some(Self::Fp64),
            _ => None,
        }
    }

    /// 返回 Triton v2 协议线格式名称（如 `"FP32"`）
    pub const fn as_triton_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::Uint8 => "UINT8",
            Self::Int8 => "INT8",
            Self::Int16 => "INT16",
            Self::Int32 => "INT32",
            Self::Int64 => "INT64",
            Self::Fp16 => "FP16",
            Self::Fp32 => "FP32",
            Self::Fp64 => "FP64",
        }
    }

    /// 返回 Triton config.pbtxt / ModelConfig 枚举名称（如 `"TYPE_FP32"`）
    pub const fn as_pbtxt_str(self) -> &'static str {
        match self {
            Self::Bool => "TYPE_BOOL",
            Self::Uint8 => "TYPE_UINT8",
            Self::Int8 => "TYPE_INT8",
            Self::Int16 => "TYPE_INT16",
            Self::Int32 => "TYPE_INT32",
            Self::Int64 => "TYPE_INT64",
            Self::Fp16 => "TYPE_FP16",
            Self::Fp32 => "TYPE_FP32",
            Self::Fp64 => "TYPE_FP64",
        }
    }
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_triton_str())
    }
}

#[cfg(test)]
mod tests {
    use super::DataType;

    #[test]
    fn parse_and_format_triton_dtypes() {
        let cases = [
            ("FP32", "TYPE_FP32", DataType::Fp32, 4),
            ("FP16", "TYPE_FP16", DataType::Fp16, 2),
            ("UINT8", "TYPE_UINT8", DataType::Uint8, 1),
            ("INT64", "TYPE_INT64", DataType::Int64, 8),
            ("BOOL", "TYPE_BOOL", DataType::Bool, 1),
        ];

        for (wire, pbtxt, expected, bytes) in cases {
            assert_eq!(DataType::from_triton_str(wire), Some(expected));
            assert_eq!(DataType::from_triton_str(pbtxt), Some(expected));
            assert_eq!(expected.as_triton_str(), wire);
            assert_eq!(expected.as_pbtxt_str(), pbtxt);
            assert_eq!(expected.byte_size(), bytes);
        }
        assert_eq!(DataType::from_triton_str("UNKNOWN"), None);
    }
}
