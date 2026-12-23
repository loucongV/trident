use std::collections::HashMap;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use infer_core::{DataType, InferError, ModelMetadata, RequestInputs, TensorBuf, TensorData, TensorDesc};

use crate::pb::infer_parameter::ParameterChoice;
use crate::pb::{InferParameter, InferTensorContents, ModelInferRequest};
use crate::shm::{ShmRegion, ShmRegistry};

/// 单个请求的 SHM 输出目标（在推理前已持有 `Arc<ShmRegion>` lease）
pub struct ShmOutputTarget {
    pub region_name: String,
    pub region: Arc<ShmRegion>,
    pub offset: usize,
    pub byte_size: usize,
}

/// 已解析的输出请求目标
pub struct ResolvedOutput {
    pub output_idx: usize,
    pub shm: Option<ShmOutputTarget>,
}

/// 校验并提取 `ModelInferRequest` 的全部输入张量（支持 raw、typed contents 与 System SHM）
pub fn parse_and_validate_inputs(
    metadata: &ModelMetadata,
    req: &ModelInferRequest,
    shm_registry: Option<&ShmRegistry>,
) -> Result<RequestInputs, InferError> {
    if req.inputs.len() != metadata.inputs.len() {
        return Err(InferError::InvalidArgument(format!(
            "model '{}' expects {} inputs, got {}",
            metadata.name,
            metadata.inputs.len(),
            req.inputs.len()
        )));
    }

    let shm_count = req
        .inputs
        .iter()
        .filter(|i| i.parameters.contains_key("shared_memory_region"))
        .count();
    let non_shm_count = req.inputs.len() - shm_count;

    let raw_len = req.raw_input_contents.len();
    let raw_indexed_by_all = raw_len > 0 && raw_len == req.inputs.len();
    let raw_indexed_by_non_shm = raw_len > 0 && raw_len == non_shm_count && shm_count > 0;
    if raw_len > 0 && !raw_indexed_by_all && !raw_indexed_by_non_shm {
        return Err(InferError::InvalidArgument(format!(
            "raw_input_contents length {} does not match inputs length {} (non-shm inputs {})",
            raw_len,
            req.inputs.len(),
            non_shm_count
        )));
    }

    let mut ordered: Vec<Option<TensorBuf>> = vec![None; metadata.inputs.len()];
    let mut resolved_batch: Option<usize> = None;
    let mut non_shm_cursor = 0usize;

    for (req_idx, input) in req.inputs.iter().enumerate() {
        let model_idx = metadata
            .inputs
            .iter()
            .position(|d| d.name == input.name)
            .ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "unknown input tensor '{}' for model '{}'",
                    input.name, metadata.name
                ))
            })?;

        if ordered[model_idx].is_some() {
            return Err(InferError::InvalidArgument(format!(
                "duplicate input tensor '{}'",
                input.name
            )));
        }

        let desc = &metadata.inputs[model_idx];
        let dtype = DataType::from_triton_str(&input.datatype).ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "input '{}' has unsupported datatype '{}'",
                input.name, input.datatype
            ))
        })?;
        if dtype != desc.dtype {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' expects datatype {}, got {}",
                input.name, desc.dtype, dtype
            )));
        }

        let batch = validate_input_shape(metadata.max_batch_size, desc, &input.shape)?;
        match resolved_batch {
            None => resolved_batch = Some(batch),
            Some(prev) if prev != batch => {
                return Err(InferError::InvalidArgument(format!(
                    "inconsistent batch size across inputs: expected {}, input '{}' has {}",
                    prev, input.name, batch
                )));
            }
            Some(_) => {}
        }

        let expected_bytes = TensorBuf::expected_byte_size(&input.shape, dtype)?;
        let data: TensorData = if let Some((region_name, offset, byte_size)) =
            extract_shm_params(&input.parameters, &input.name)?
        {
            let reg = shm_registry.ok_or_else(|| {
                InferError::InvalidArgument("system shared memory is not enabled".into())
            })?;
            if byte_size != expected_bytes {
                return Err(InferError::InvalidArgument(format!(
                    "input '{}' shared_memory_byte_size {} does not match expected {} bytes",
                    input.name, byte_size, expected_bytes
                )));
            }
            let region = reg.get(&region_name)?;
            // 零拷贝直读 SHM 映射视图，省去协议层堆拷贝
            region.read_view(offset, byte_size)?
        } else {
            let cur_non_shm = non_shm_cursor;
            non_shm_cursor += 1;

            if raw_indexed_by_all {
                req.raw_input_contents[req_idx].clone().into()
            } else if raw_indexed_by_non_shm {
                req.raw_input_contents[cur_non_shm].clone().into()
            } else if let Some(ref contents) = input.contents {
                encode_typed_contents(dtype, contents, &input.name)?.into()
            } else if expected_bytes == 0 {
                TensorData::empty()
            } else {
                return Err(InferError::InvalidArgument(format!(
                    "input '{}' missing raw_input_contents, contents, and shared_memory_region",
                    input.name
                )));
            }
        };

        if data.len() != expected_bytes {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' byte length mismatch: expected {} bytes for shape {:?} ({}), got {}",
                input.name,
                expected_bytes,
                input.shape,
                dtype,
                data.len()
            )));
        }

        ordered[model_idx] = Some(TensorBuf {
            dtype,
            shape: input.shape.clone(),
            data,
        });
    }

    let tensors = ordered
        .into_iter()
        .enumerate()
        .map(|(i, opt)| {
            opt.ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "missing required input tensor '{}'",
                    metadata.inputs[i].name
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(RequestInputs {
        batch_size: resolved_batch.unwrap_or(1),
        tensors,
    })
}

/// 校验并返回请求的输出目标列表（含前置持有的 SHM lease）；未指定 `outputs` 时默认返回全部模型输出
pub fn resolve_requested_outputs(
    metadata: &ModelMetadata,
    req: &ModelInferRequest,
    shm_registry: Option<&ShmRegistry>,
) -> Result<Vec<ResolvedOutput>, InferError> {
    if req.outputs.is_empty() {
        return Ok((0..metadata.outputs.len())
            .map(|output_idx| ResolvedOutput {
                output_idx,
                shm: None,
            })
            .collect());
    }

    let mut targets = Vec::with_capacity(req.outputs.len());
    for out in &req.outputs {
        let output_idx = metadata
            .outputs
            .iter()
            .position(|d| d.name == out.name)
            .ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "unknown requested output '{}' for model '{}'",
                    out.name, metadata.name
                ))
            })?;

        let shm = if let Some((region_name, offset, byte_size)) =
            extract_shm_params(&out.parameters, &out.name)?
        {
            let reg = shm_registry.ok_or_else(|| {
                InferError::InvalidArgument("system shared memory is not enabled".into())
            })?;
            let region = reg.get(&region_name)?;
            let end = offset.checked_add(byte_size).ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "output '{}' shared memory offset {} + byte_size {} overflow",
                    out.name, offset, byte_size
                ))
            })?;
            if end > region.byte_size() {
                return Err(InferError::InvalidArgument(format!(
                    "output '{}' shared memory target [{}..{}) exceeds region '{}' size {}",
                    out.name,
                    offset,
                    end,
                    region_name,
                    region.byte_size()
                )));
            }
            Some(ShmOutputTarget {
                region_name,
                region,
                offset,
                byte_size,
            })
        } else {
            None
        };

        targets.push(ResolvedOutput { output_idx, shm });
    }
    Ok(targets)
}

fn extract_shm_params(
    params: &HashMap<String, InferParameter>,
    tensor_name: &str,
) -> Result<Option<(String, usize, usize)>, InferError> {
    let Some(region_param) = params.get("shared_memory_region") else {
        return Ok(None);
    };
    let region_name = match &region_param.parameter_choice {
        Some(ParameterChoice::StringParam(s)) if !s.is_empty() => s.clone(),
        _ => {
            return Err(InferError::InvalidArgument(format!(
                "tensor '{}' parameter 'shared_memory_region' must be a non-empty string",
                tensor_name
            )));
        }
    };

    let byte_size_param = params.get("shared_memory_byte_size").ok_or_else(|| {
        InferError::InvalidArgument(format!(
            "tensor '{}' specifies shared_memory_region without shared_memory_byte_size",
            tensor_name
        ))
    })?;
    let byte_size = parse_usize_infer_param(
        byte_size_param,
        tensor_name,
        "shared_memory_byte_size",
    )?;

    let offset = match params.get("shared_memory_offset") {
        Some(p) => parse_usize_infer_param(p, tensor_name, "shared_memory_offset")?,
        None => 0,
    };

    Ok(Some((region_name, offset, byte_size)))
}

fn parse_usize_infer_param(
    param: &InferParameter,
    tensor_name: &str,
    key: &str,
) -> Result<usize, InferError> {
    match param.parameter_choice {
        Some(ParameterChoice::Int64Param(v)) if v >= 0 => usize::try_from(v).map_err(|_| {
            InferError::InvalidArgument(format!("tensor '{}' {} overflow", tensor_name, key))
        }),
        Some(ParameterChoice::Uint64Param(v)) => usize::try_from(v).map_err(|_| {
            InferError::InvalidArgument(format!("tensor '{}' {} overflow", tensor_name, key))
        }),
        _ => Err(InferError::InvalidArgument(format!(
            "tensor '{}' parameter '{}' must be a non-negative integer",
            tensor_name, key
        ))),
    }
}

pub(crate) fn validate_input_shape(
    max_batch_size: usize,
    desc: &TensorDesc,
    actual: &[i64],
) -> Result<usize, InferError> {
    if max_batch_size == 0 {
        if actual.len() != desc.dims.len() {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' expects shape {:?}, got {:?}",
                desc.name, desc.dims, actual
            )));
        }
        check_dims_match(&desc.name, &desc.dims, actual)?;
        return Ok(1);
    }

    if actual.len() != desc.dims.len() + 1 {
        return Err(InferError::InvalidArgument(format!(
            "input '{}' expects batched shape [-1, {:?}] (rank {}), got {:?} (rank {})",
            desc.name,
            desc.dims,
            desc.dims.len() + 1,
            actual,
            actual.len()
        )));
    }

    let batch = actual[0];
    if batch <= 0 || batch as usize > max_batch_size {
        return Err(InferError::InvalidArgument(format!(
            "input '{}' batch size {} out of valid range [1, {}]",
            desc.name, batch, max_batch_size
        )));
    }

    check_dims_match(&desc.name, &desc.dims, &actual[1..])?;
    Ok(batch as usize)
}

fn check_dims_match(name: &str, expected: &[i64], actual: &[i64]) -> Result<(), InferError> {
    for (axis, (&exp, &act)) in expected.iter().zip(actual.iter()).enumerate() {
        if act < 0 {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' axis {} has negative dim {}",
                name, axis, act
            )));
        }
        if exp >= 0 && exp != act {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' shape mismatch at axis {}: expected {}, got {} (expected {:?}, got {:?})",
                name, axis, exp, act, expected, actual
            )));
        }
    }
    Ok(())
}

/// 兼容非 raw 模式下客户端通过 `InferTensorContents` 发送的张量数据
fn encode_typed_contents(
    dtype: DataType,
    contents: &InferTensorContents,
    name: &str,
) -> Result<Bytes, InferError> {
    let mut buf = BytesMut::new();
    match dtype {
        DataType::Fp32 => {
            buf.reserve(contents.fp32_contents.len() * 4);
            for &v in &contents.fp32_contents {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        DataType::Fp64 => {
            buf.reserve(contents.fp64_contents.len() * 8);
            for &v in &contents.fp64_contents {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        DataType::Int32 => {
            buf.reserve(contents.int_contents.len() * 4);
            for &v in &contents.int_contents {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        DataType::Int64 => {
            buf.reserve(contents.int64_contents.len() * 8);
            for &v in &contents.int64_contents {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        DataType::Int16 => {
            buf.reserve(contents.int_contents.len() * 2);
            for &v in &contents.int_contents {
                let narrowed = i16::try_from(v).map_err(|_| {
                    InferError::InvalidArgument(format!(
                        "input '{}' INT16 value {} out of range",
                        name, v
                    ))
                })?;
                buf.extend_from_slice(&narrowed.to_le_bytes());
            }
        }
        DataType::Int8 => {
            buf.reserve(contents.int_contents.len());
            for &v in &contents.int_contents {
                let narrowed = i8::try_from(v).map_err(|_| {
                    InferError::InvalidArgument(format!(
                        "input '{}' INT8 value {} out of range",
                        name, v
                    ))
                })?;
                buf.extend_from_slice(&narrowed.to_le_bytes());
            }
        }
        DataType::Uint8 => {
            buf.reserve(contents.uint_contents.len());
            for &v in &contents.uint_contents {
                let narrowed = u8::try_from(v).map_err(|_| {
                    InferError::InvalidArgument(format!(
                        "input '{}' UINT8 value {} out of range",
                        name, v
                    ))
                })?;
                buf.extend_from_slice(&[narrowed]);
            }
        }
        DataType::Bool => {
            buf.reserve(contents.bool_contents.len());
            for &v in &contents.bool_contents {
                buf.extend_from_slice(&[u8::from(v)]);
            }
        }
        DataType::Fp16 => {
            // Triton gRPC 协议规定 FP16 必须走 raw_input_contents，InferTensorContents 无 fp16 字段
            return Err(InferError::InvalidArgument(format!(
                "input '{}' with datatype FP16 must be sent via raw_input_contents",
                name
            )));
        }
    }
    Ok(buf.freeze())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bytes::Bytes;
    use infer_core::{DataType, InstanceGroupSpec, InstanceKind, ModelMetadata, TensorDesc};

    use super::*;
    use crate::pb::model_infer_request::InferInputTensor;

    fn batched_meta() -> ModelMetadata {
        ModelMetadata {
            name: "aigc".into(),
            version: "1".into(),
            backend: "mock".into(),
            max_batch_size: 2,
            inputs: vec![TensorDesc {
                name: "input".into(),
                dtype: DataType::Fp32,
                dims: vec![2],
            }],
            outputs: vec![TensorDesc {
                name: "output".into(),
                dtype: DataType::Fp32,
                dims: vec![1],
            }],
            dynamic_batching: None,
            instance_groups: vec![InstanceGroupSpec {
                kind: InstanceKind::Cpu,
                count: 1,
                device_ids: vec![0],
            }],
            default_model_filename: "model.om".into(),
            max_queue_size: 8,
            default_timeout_ms: 5000,
            parameters: BTreeMap::new(),
        }
    }

    #[test]
    fn reject_batch_exceeding_max_batch_size_and_empty_payload() {
        let meta = batched_meta();
        let over_batch = ModelInferRequest {
            model_name: "aigc".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![3, 2],
                ..Default::default()
            }],
            raw_input_contents: vec![Bytes::from(vec![0u8; 3 * 2 * 4])],
            ..Default::default()
        };
        assert!(matches!(
            parse_and_validate_inputs(&meta, &over_batch, None),
            Err(InferError::InvalidArgument(_))
        ));

        let empty_payload = ModelInferRequest {
            model_name: "aigc".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![1, 2],
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(matches!(
            parse_and_validate_inputs(&meta, &empty_payload, None),
            Err(InferError::InvalidArgument(_))
        ));
    }

    #[test]
    fn accept_typed_fp32_contents_when_raw_is_empty() {
        let meta = batched_meta();
        let req = ModelInferRequest {
            model_name: "aigc".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![1, 2],
                contents: Some(InferTensorContents {
                    fp32_contents: vec![1.5, -2.25],
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let parsed = parse_and_validate_inputs(&meta, &req, None).unwrap();
        assert_eq!(parsed.batch_size, 1);
        assert_eq!(parsed.tensors[0].data.len(), 8);
    }
}
