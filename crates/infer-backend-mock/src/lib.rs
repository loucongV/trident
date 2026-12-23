use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use infer_core::{
    BatchInput, BatchOutput, DataType, ExecutionBackend, InferError, LoadedModel, ModelInstance,
    ModelLoadOptions, ModelMetadata, TensorBuf, TensorDesc,
};
use tracing::debug;

/// Mock 输出模式（通过 `config.pbtxt` 的 `parameters["mock_mode"]` 控制）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MockMode {
    /// 当输出与对应输入同 shape/dtype 时原样回显，否则按确定性样本特征填充
    EchoOrDeterministic,
    /// 将本次实际执行的 `total_batch` 写入输出首个元素（便于端到端验证 Dynamic Batching 攒批大小）
    BatchSizeMarker,
}

/// 无硬件 Mock 后端：用于无 CANN 开发机与 CI 全链路集成测试、攒批与背压验证
#[derive(Debug, Default)]
pub struct MockBackend {
    load_count: AtomicUsize,
}

impl MockBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// 返回 `load_model` 被调用的总次数（用于断言同卡多实例共享权重只加载一次）
    pub fn load_count(&self) -> usize {
        self.load_count.load(Ordering::Acquire)
    }
}

impl ExecutionBackend for MockBackend {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn load_model(
        &self,
        _model_path: &Path,
        device_id: i32,
        options: &ModelLoadOptions,
    ) -> Result<Arc<dyn LoadedModel>, InferError> {
        if options.declared_inputs.is_empty() || options.declared_outputs.is_empty() {
            return Err(InferError::InvalidConfig(format!(
                "mock model '{}' must declare explicit input and output tensors in config.pbtxt",
                options.model_name
            )));
        }

        self.load_count.fetch_add(1, Ordering::AcqRel);

        let delay_ms = match options.parameters.get("mock_delay_ms") {
            Some(v) => v.trim().parse::<u64>().map_err(|e| {
                InferError::InvalidConfig(format!(
                    "mock model '{}' invalid mock_delay_ms '{}': {}",
                    options.model_name, v, e
                ))
            })?,
            None => 0,
        };

        let mode = match options.parameters.get("mock_mode").map(|s| s.trim()) {
            None | Some("echo") => MockMode::EchoOrDeterministic,
            Some("batch_size_marker") => MockMode::BatchSizeMarker,
            Some(other) => {
                return Err(InferError::InvalidConfig(format!(
                    "mock model '{}' unsupported mock_mode '{}' (expected 'echo' or 'batch_size_marker')",
                    options.model_name, other
                )));
            }
        };

        let dynamic_batches = options
            .dynamic_batching
            .as_ref()
            .map(|db| db.preferred_batch_sizes.clone())
            .unwrap_or_default();

        let metadata = ModelMetadata {
            name: options.model_name.clone(),
            version: options.model_version.clone(),
            backend: "mock".to_string(),
            max_batch_size: options.max_batch_size,
            inputs: options.declared_inputs.clone(),
            outputs: options.declared_outputs.clone(),
            dynamic_batching: options.dynamic_batching.clone(),
            instance_groups: options.instance_groups.clone(),
            default_model_filename: options.default_model_filename.clone(),
            max_queue_size: options.max_queue_size,
            default_timeout_ms: options.default_timeout_ms,
            parameters: options.parameters.clone(),
        };

        Ok(Arc::new(MockLoadedModel {
            device_id,
            metadata,
            dynamic_batches,
            delay: Duration::from_millis(delay_ms),
            mode,
        }))
    }
}

struct MockLoadedModel {
    device_id: i32,
    metadata: ModelMetadata,
    dynamic_batches: Vec<usize>,
    delay: Duration,
    mode: MockMode,
}

impl LoadedModel for MockLoadedModel {
    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn supported_dynamic_batches(&self) -> &[usize] {
        &self.dynamic_batches
    }

    fn create_instance(&self, instance_id: usize) -> Result<Box<dyn ModelInstance>, InferError> {
        Ok(Box::new(MockModelInstance {
            device_id: self.device_id,
            instance_id,
            metadata: self.metadata.clone(),
            delay: self.delay,
            mode: self.mode,
            initialized: false,
        }))
    }
}

struct MockModelInstance {
    device_id: i32,
    instance_id: usize,
    metadata: ModelMetadata,
    delay: Duration,
    mode: MockMode,
    initialized: bool,
}

impl ModelInstance for MockModelInstance {
    fn init_on_thread(&mut self) -> Result<(), InferError> {
        self.initialized = true;
        debug!(
            model = %self.metadata.name,
            device = self.device_id,
            instance = self.instance_id,
            "mock instance initialized on worker thread"
        );
        Ok(())
    }

    fn execute(&mut self, batch: &BatchInput) -> Result<BatchOutput, InferError> {
        if !self.initialized {
            return Err(InferError::Internal(
                "mock instance executed before init_on_thread".into(),
            ));
        }

        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }

        let mut outputs = Vec::with_capacity(self.metadata.outputs.len());
        for (out_idx, out_desc) in self.metadata.outputs.iter().enumerate() {
            let out_buf = build_mock_output(
                out_idx,
                out_desc,
                self.metadata.max_batch_size,
                batch,
                self.mode,
            )?;
            outputs.push(out_buf);
        }

        Ok(BatchOutput { tensors: outputs })
    }

    fn reset_on_thread(&mut self) -> Result<(), InferError> {
        self.initialized = true;
        Ok(())
    }

    fn shutdown_on_thread(&mut self) {
        self.initialized = false;
    }
}

fn build_mock_output(
    out_idx: usize,
    out_desc: &TensorDesc,
    max_batch_size: usize,
    batch: &BatchInput,
    mode: MockMode,
) -> Result<TensorBuf, InferError> {
    let mut shape = Vec::with_capacity(out_desc.dims.len() + 1);
    if max_batch_size > 0 {
        shape.push(batch.total_batch as i64);
    }
    shape.extend_from_slice(&out_desc.dims);

    let total_bytes = TensorBuf::expected_byte_size(&shape, out_desc.dtype)?;
    let sample_count = if max_batch_size > 0 {
        batch.total_batch
    } else {
        1
    };
    let sample_bytes = total_bytes / sample_count.max(1);

    // Echo 模式且对应输入形状/类型一致时，直接按请求顺序回显输入字节
    if mode == MockMode::EchoOrDeterministic {
        let can_echo = batch.requests.iter().all(|r| {
            r.tensors
                .get(out_idx)
                .map(|t| t.dtype == out_desc.dtype && t.data.len() == sample_bytes * r.batch_size)
                .unwrap_or(false)
        });
        if can_echo {
            let mut merged = BytesMut::with_capacity(total_bytes);
            for req in &batch.requests {
                merged.extend_from_slice(&req.tensors[out_idx].data);
            }
            return Ok(TensorBuf {
                dtype: out_desc.dtype,
                shape,
                data: merged.freeze().into(),
            });
        }
    }

    let mut buf = BytesMut::with_capacity(total_bytes);
    match mode {
        MockMode::BatchSizeMarker => {
            for _ in 0..sample_count {
                fill_sample_with_value(&mut buf, sample_bytes, out_desc.dtype, batch.total_batch as f32);
            }
        }
        MockMode::EchoOrDeterministic => {
            // 为每个样本写入源自对应请求输入首字节的确定性数值，验证多请求攒批与拆包无错位
            for req in &batch.requests {
                let first_in = &req.tensors[0];
                let in_stride = first_in.data.len() / req.batch_size.max(1);
                for s in 0..req.batch_size {
                    let seed_val = if in_stride >= 4 && first_in.dtype == DataType::Fp32 {
                        let off = s * in_stride;
                        f32::from_le_bytes([
                            first_in.data[off],
                            first_in.data[off + 1],
                            first_in.data[off + 2],
                            first_in.data[off + 3],
                        ]) + out_idx as f32
                    } else if in_stride > 0 {
                        first_in.data[s * in_stride] as f32 + out_idx as f32
                    } else {
                        out_idx as f32
                    };
                    fill_sample_with_value(&mut buf, sample_bytes, out_desc.dtype, seed_val);
                }
            }
        }
    }

    Ok(TensorBuf {
        dtype: out_desc.dtype,
        shape,
        data: Bytes::from(buf).into(),
    })
}

fn fill_sample_with_value(dst: &mut BytesMut, sample_bytes: usize, dtype: DataType, val: f32) {
    let elem_bytes = dtype.byte_size();
    let elems = sample_bytes / elem_bytes;
    match dtype {
        DataType::Fp32 => {
            let b = val.to_le_bytes();
            for _ in 0..elems {
                dst.extend_from_slice(&b);
            }
        }
        DataType::Fp64 => {
            let b = (val as f64).to_le_bytes();
            for _ in 0..elems {
                dst.extend_from_slice(&b);
            }
        }
        DataType::Int64 => {
            let b = (val as i64).to_le_bytes();
            for _ in 0..elems {
                dst.extend_from_slice(&b);
            }
        }
        DataType::Int32 => {
            let b = (val as i32).to_le_bytes();
            for _ in 0..elems {
                dst.extend_from_slice(&b);
            }
        }
        DataType::Int16 | DataType::Fp16 => {
            let b = (val as u16).to_le_bytes();
            for _ in 0..elems {
                dst.extend_from_slice(&b);
            }
        }
        DataType::Int8 | DataType::Uint8 | DataType::Bool => {
            let b = val as u8;
            for _ in 0..elems {
                dst.extend_from_slice(&[b]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use infer_core::{DataType, ExecutionBackend, InferError, ModelLoadOptions, TensorDesc};

    use super::MockBackend;

    fn base_options() -> ModelLoadOptions {
        ModelLoadOptions {
            model_name: "test_mock".into(),
            model_version: "1".into(),
            declared_inputs: vec![TensorDesc {
                name: "input".into(),
                dtype: DataType::Fp32,
                dims: vec![1],
            }],
            declared_outputs: vec![TensorDesc {
                name: "output".into(),
                dtype: DataType::Fp32,
                dims: vec![1],
            }],
            max_batch_size: 1,
            dynamic_batching: None,
            instance_groups: vec![],
            default_model_filename: "model.om".into(),
            max_queue_size: 8,
            default_timeout_ms: 5000,
            share_weights: true,
            parameters: BTreeMap::new(),
        }
    }

    #[test]
    fn reject_invalid_mock_mode_and_delay_params() {
        let backend = MockBackend::new();

        let mut bad_mode = base_options();
        bad_mode.parameters.insert("mock_mode".into(), "unknown".into());
        assert!(matches!(
            backend.load_model(Path::new("/tmp/x"), 0, &bad_mode),
            Err(InferError::InvalidConfig(_))
        ));

        let mut bad_delay = base_options();
        bad_delay.parameters.insert("mock_delay_ms".into(), "abc".into());
        assert!(matches!(
            backend.load_model(Path::new("/tmp/x"), 0, &bad_delay),
            Err(InferError::InvalidConfig(_))
        ));
    }
}
