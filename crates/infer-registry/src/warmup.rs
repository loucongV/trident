use std::fs;
use std::path::Path;

use bytes::Bytes;
use infer_config::DiscoveredModel;
use infer_core::{
    BatchInput, DataType, InferError, ModelMetadata, ModelWarmupSpec, RequestInputs, TensorBuf,
    WarmupInputData, WarmupPlan, WarmupSample,
};
use tracing::warn;

/// 根据用户配置物化启动预热计划：
/// 1. 若 `config.pbtxt` 显式声明了 `model_warmup`，严格按配置构建预热样本（任一校验或执行失败阻止就绪）；
/// 2. 否则仅在用户显式设置 `parameters["auto_warmup"] = "true"` 时按精选档位合成全零预热样本；
/// 3. 默认两者均未开启时返回空计划（与 Triton 默认行为完全一致，零额外冷启动开销）。
pub fn build_warmup_plan(
    model: &DiscoveredModel,
    metadata: &ModelMetadata,
    supported_dynamic_batches: &[usize],
) -> Result<WarmupPlan, InferError> {
    if !model.model_warmup.is_empty() {
        let mut samples = Vec::with_capacity(model.model_warmup.len());
        for spec in &model.model_warmup {
            samples.push(materialize_explicit_warmup(
                &model.model_dir,
                metadata,
                spec,
            )?);
        }
        return Ok(WarmupPlan {
            strict: true,
            samples,
        });
    }

    let auto_enabled = metadata
        .parameters
        .get("auto_warmup")
        .map(|raw| matches!(raw.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
        .unwrap_or(false);
    if !auto_enabled {
        return Ok(WarmupPlan::default());
    }

    // 含动态非-batch 维度（-1）时跳过自动合成，避免误猜非法分辨率导致模型启动失败
    if let Some(dyn_input) = metadata
        .inputs
        .iter()
        .find(|inp| inp.dims.iter().any(|&d| d < 0))
    {
        warn!(
            model = %metadata.name,
            input = %dyn_input.name,
            dims = ?dyn_input.dims,
            "skipping auto_warmup because input has dynamic inner dims; configure explicit model_warmup instead"
        );
        return Ok(WarmupPlan::default());
    }

    let batch_sizes = select_auto_warmup_batches(metadata, supported_dynamic_batches)?;
    let mut samples = Vec::with_capacity(batch_sizes.len());
    for bs in batch_sizes {
        let mut tensors = Vec::with_capacity(metadata.inputs.len());
        for inp in &metadata.inputs {
            let shape = full_shape(metadata.max_batch_size, bs, &inp.dims);
            let byte_size = TensorBuf::expected_byte_size(&shape, inp.dtype)?;
            tensors.push(TensorBuf {
                dtype: inp.dtype,
                shape,
                data: Bytes::from(vec![0u8; byte_size]).into(),
            });
        }
        let req_bs = if metadata.max_batch_size > 0 { bs } else { 1 };
        samples.push(WarmupSample {
            name: format!("auto_bs{}", req_bs),
            count: 1,
            batch: BatchInput {
                total_batch: req_bs,
                requests: vec![RequestInputs {
                    batch_size: req_bs,
                    tensors,
                }],
            },
        });
    }

    Ok(WarmupPlan {
        strict: false,
        samples,
    })
}

fn materialize_explicit_warmup(
    model_dir: &Path,
    metadata: &ModelMetadata,
    spec: &ModelWarmupSpec,
) -> Result<WarmupSample, InferError> {
    let effective_batch = if metadata.max_batch_size == 0 {
        if spec.batch_size > 1 {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' model_warmup '{}' batch_size {} must be 0 or 1 when max_batch_size=0",
                metadata.name, spec.name, spec.batch_size
            )));
        }
        1
    } else {
        let bs = if spec.batch_size == 0 {
            1
        } else {
            spec.batch_size
        };
        if bs > metadata.max_batch_size {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' model_warmup '{}' batch_size {} exceeds max_batch_size {}",
                metadata.name, spec.name, bs, metadata.max_batch_size
            )));
        }
        bs
    };

    let mut tensors = Vec::with_capacity(metadata.inputs.len());
    for (idx, expected) in metadata.inputs.iter().enumerate() {
        let inp_spec = spec.inputs.get(&expected.name).ok_or_else(|| {
            InferError::InvalidConfig(format!(
                "model '{}' model_warmup '{}' missing input '{}'",
                metadata.name, spec.name, expected.name
            ))
        })?;
        if inp_spec.data_type != expected.dtype {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' model_warmup '{}' input '{}' dtype mismatch: warmup has {}, model expects {}",
                metadata.name, spec.name, expected.name, inp_spec.data_type, expected.dtype
            )));
        }
        let shape = full_shape(metadata.max_batch_size, effective_batch, &inp_spec.dims);
        let byte_size = TensorBuf::expected_byte_size(&shape, inp_spec.data_type)?;

        let bytes = match &inp_spec.data {
            WarmupInputData::Zero => vec![0u8; byte_size],
            WarmupInputData::Random => {
                generate_deterministic_random(inp_spec.data_type, byte_size, idx as u64 + 1)
            }
            WarmupInputData::File(rel) => {
                let path = model_dir.join("warmup").join(rel);
                let raw = fs::read(&path).map_err(|e| {
                    InferError::InvalidConfig(format!(
                        "model '{}' model_warmup '{}' failed to read '{}': {}",
                        metadata.name,
                        spec.name,
                        path.display(),
                        e
                    ))
                })?;
                if raw.len() != byte_size {
                    return Err(InferError::InvalidConfig(format!(
                        "model '{}' model_warmup '{}' file '{}' byte size {} != expected {} for shape {:?} ({})",
                        metadata.name,
                        spec.name,
                        path.display(),
                        raw.len(),
                        byte_size,
                        shape,
                        inp_spec.data_type
                    )));
                }
                raw
            }
        };

        tensors.push(TensorBuf {
            dtype: inp_spec.data_type,
            shape,
            data: Bytes::from(bytes).into(),
        });
    }

    Ok(WarmupSample {
        name: spec.name.clone(),
        count: spec.count,
        batch: BatchInput {
            total_batch: effective_batch,
            requests: vec![RequestInputs {
                batch_size: effective_batch,
                tensors,
            }],
        },
    })
}

fn select_auto_warmup_batches(
    metadata: &ModelMetadata,
    supported_dynamic_batches: &[usize],
) -> Result<Vec<usize>, InferError> {
    if metadata.max_batch_size == 0 {
        return Ok(vec![1]);
    }

    if let Some(raw) = metadata.parameters.get("warmup_batch_sizes") {
        let mut custom = Vec::new();
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let bs = part.parse::<usize>().map_err(|e| {
                InferError::InvalidConfig(format!(
                    "model '{}' invalid warmup_batch_sizes '{}': {}",
                    metadata.name, part, e
                ))
            })?;
            if bs == 0 || bs > metadata.max_batch_size {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' warmup_batch_sizes {} out of range 1..={}",
                    metadata.name, bs, metadata.max_batch_size
                )));
            }
            custom.push(bs);
        }
        if !custom.is_empty() {
            custom.sort_unstable();
            custom.dedup();
            return Ok(custom);
        }
    }

    if !supported_dynamic_batches.is_empty() {
        let mut batches: Vec<usize> = supported_dynamic_batches
            .iter()
            .copied()
            .filter(|&b| b >= 1 && b <= metadata.max_batch_size)
            .collect();
        batches.sort_unstable();
        batches.dedup();
        if !batches.is_empty() {
            return Ok(batches);
        }
    }

    if let Some(ref db) = metadata.dynamic_batching {
        if !db.preferred_batch_sizes.is_empty() {
            let mut batches = vec![1];
            for &b in &db.preferred_batch_sizes {
                if b >= 1 && b <= metadata.max_batch_size {
                    batches.push(b);
                }
            }
            batches.sort_unstable();
            batches.dedup();
            return Ok(batches);
        }
    }

    let mut batches = vec![1, metadata.max_batch_size];
    batches.sort_unstable();
    batches.dedup();
    Ok(batches)
}

fn full_shape(max_batch_size: usize, batch_size: usize, inner_dims: &[i64]) -> Vec<i64> {
    if max_batch_size > 0 {
        let mut s = Vec::with_capacity(inner_dims.len() + 1);
        s.push(batch_size as i64);
        s.extend_from_slice(inner_dims);
        s
    } else {
        inner_dims.to_vec()
    }
}

/// 生成确定性有限数值，确保浮点类型为合法 `[-0.5, 0.5]`、布尔为 `0/1`
fn generate_deterministic_random(dtype: DataType, byte_size: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1);
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut out = vec![0u8; byte_size];
    match dtype {
        DataType::Fp32 => {
            for chunk in out.as_chunks_mut::<4>().0.iter_mut() {
                let unit = (next_u64() & 0xFFFF) as f32 / 65535.0 - 0.5;
                *chunk = unit.to_le_bytes();
            }
        }
        DataType::Fp64 => {
            for chunk in out.as_chunks_mut::<8>().0.iter_mut() {
                let unit = (next_u64() & 0xFFFF) as f64 / 65535.0 - 0.5;
                *chunk = unit.to_le_bytes();
            }
        }
        DataType::Fp16 => {
            // IEEE-754 binary16 有限值集合（0.0, 0.125, -0.125, 0.25, -0.25, 0.5, -0.5）
            const FP16_SAMPLES: [u16; 7] = [
                0x0000, 0x3000, 0xB000, 0x3400, 0xB400, 0x3800, 0xB800,
            ];
            for chunk in out.as_chunks_mut::<2>().0.iter_mut() {
                let bits = FP16_SAMPLES[(next_u64() as usize) % FP16_SAMPLES.len()];
                *chunk = bits.to_le_bytes();
            }
        }
        DataType::Bool => {
            for b in &mut out {
                *b = (next_u64() & 1) as u8;
            }
        }
        DataType::Uint8 | DataType::Int8 => {
            for b in &mut out {
                *b = (next_u64() % 64) as u8;
            }
        }
        DataType::Int16 => {
            for chunk in out.as_chunks_mut::<2>().0.iter_mut() {
                *chunk = ((next_u64() % 64) as i16).to_le_bytes();
            }
        }
        DataType::Int32 => {
            for chunk in out.as_chunks_mut::<4>().0.iter_mut() {
                *chunk = ((next_u64() % 64) as i32).to_le_bytes();
            }
        }
        DataType::Int64 => {
            for chunk in out.as_chunks_mut::<8>().0.iter_mut() {
                *chunk = ((next_u64() % 64) as i64).to_le_bytes();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use infer_config::{discover_single_model, LoadConfigOptions};
    use infer_core::{DynamicBatchConfig, InstanceGroupSpec, InstanceKind, TensorDesc};
    use tempfile::tempdir;

    use super::*;

    fn make_meta(max_batch_size: usize, dims: Vec<i64>, params: BTreeMap<String, String>) -> ModelMetadata {
        ModelMetadata {
            name: "demo".into(),
            version: "1".into(),
            backend: "mock".into(),
            max_batch_size,
            inputs: vec![TensorDesc {
                name: "input".into(),
                dtype: DataType::Fp32,
                dims,
            }],
            outputs: vec![TensorDesc {
                name: "output".into(),
                dtype: DataType::Fp32,
                dims: vec![4],
            }],
            dynamic_batching: Some(DynamicBatchConfig {
                preferred_batch_sizes: vec![2, 8],
                max_queue_delay_us: 0,
                eager_dispatch_when_idle: false,
            }),
            instance_groups: vec![InstanceGroupSpec {
                kind: InstanceKind::Cpu,
                count: 1,
                device_ids: vec![0],
            }],
            default_model_filename: "model.onnx".into(),
            max_queue_size: 16,
            default_timeout_ms: 5000,
            parameters: params,
        }
    }

    #[test]
    fn explicit_model_warmup_supports_zero_random_and_file() {
        let dir = tempdir().unwrap();
        let mdir = dir.path().join("demo");
        fs::create_dir_all(mdir.join("1")).unwrap();
        fs::create_dir_all(mdir.join("warmup")).unwrap();
        let raw_sample: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        fs::write(mdir.join("warmup/in.bin"), &raw_sample).unwrap();
        fs::write(
            mdir.join("config.pbtxt"),
            r#"
            name: "demo"
            backend: "mock"
            max_batch_size: 8
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 4 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 4 ] } ]
            model_warmup [
              {
                name: "zero_bs2"
                batch_size: 2
                count: 2
                inputs { key: "input" value: { data_type: TYPE_FP32 dims: [ 4 ] zero_data: true } }
              },
              {
                name: "rand_bs1"
                batch_size: 1
                inputs { key: "input" value: { data_type: TYPE_FP32 dims: [ 4 ] random_data: true } }
              },
              {
                name: "file_bs1"
                batch_size: 1
                inputs { key: "input" value: { data_type: TYPE_FP32 dims: [ 4 ] input_data_file: "in.bin" } }
              }
            ]
            "#,
        )
        .unwrap();

        let discovered =
            discover_single_model(dir.path(), "demo", &LoadConfigOptions::default()).unwrap();
        let meta = make_meta(8, vec![4], discovered.load_options.parameters.clone());
        let plan = build_warmup_plan(&discovered, &meta, &[]).unwrap();

        assert!(plan.strict);
        assert_eq!(plan.samples.len(), 3);
        assert_eq!(plan.samples[0].batch.total_batch, 2);
        assert_eq!(plan.samples[0].batch.requests[0].tensors[0].shape, vec![2, 4]);
        assert_eq!(plan.samples[0].batch.requests[0].tensors[0].data.len(), 32);

        // 随机浮点必须全部为有限数值（无 NaN/Inf）
        for c in plan.samples[1].batch.requests[0].tensors[0]
            .data
            .as_slice()
            .as_chunks::<4>()
            .0
        {
            let v = f32::from_le_bytes(*c);
            assert!(v.is_finite());
        }
        assert_eq!(
            plan.samples[2].batch.requests[0].tensors[0].data.as_slice(),
            raw_sample.as_slice()
        );
    }

    #[test]
    fn default_has_no_warmup_and_opt_in_auto_warmup_skips_dynamic_inner_dims() {
        let dir = tempdir().unwrap();
        let mdir = dir.path().join("demo");
        fs::create_dir_all(mdir.join("1")).unwrap();
        fs::write(
            mdir.join("config.pbtxt"),
            r#"
            name: "demo"
            backend: "mock"
            max_batch_size: 8
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 4 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 4 ] } ]
            "#,
        )
        .unwrap();

        let discovered =
            discover_single_model(dir.path(), "demo", &LoadConfigOptions::default()).unwrap();
        let default_meta = make_meta(8, vec![4], BTreeMap::new());
        let default_plan = build_warmup_plan(&discovered, &default_meta, &[]).unwrap();
        assert!(default_plan.is_empty());

        let mut auto_params = BTreeMap::new();
        auto_params.insert("auto_warmup".into(), "true".into());
        let auto_meta = make_meta(8, vec![4], auto_params.clone());
        let auto_plan = build_warmup_plan(&discovered, &auto_meta, &[]).unwrap();
        assert!(!auto_plan.strict);
        let batches: Vec<usize> = auto_plan
            .samples
            .iter()
            .map(|s| s.batch.total_batch)
            .collect();
        assert_eq!(batches, vec![1, 2, 8]);

        // 动态内维度（-1）安全跳过，不阻断启动
        let dyn_meta = make_meta(8, vec![-1, 4], auto_params);
        let dyn_plan = build_warmup_plan(&discovered, &dyn_meta, &[]).unwrap();
        assert!(dyn_plan.is_empty());
    }
}
