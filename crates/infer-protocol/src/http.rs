use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::BytesMut;
use infer_core::{
    DataType, InferError, InstanceKind, ModelMetadata, ProtocolKind, RequestInputs, TensorBuf,
    TensorData,
};
use infer_registry::ModelRegistry;
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use tracing::debug;

use crate::grpc::prepend_batch_dim_if_batched;
use crate::shm::{ShmRegion, ShmRegistry};
use crate::validate::validate_input_shape;

const HEADER_INFERENCE_CONTENT_LENGTH: &str = "inference-header-content-length";

/// HTTP / REST v2 共享应用状态
#[derive(Clone)]
pub struct HttpAppState {
    pub registry: Arc<ModelRegistry>,
    pub shm: Arc<ShmRegistry>,
    pub server_name: String,
    pub server_version: String,
    pub shutting_down: Arc<AtomicBool>,
}

/// 构建 Triton/KServe v2 HTTP + Prometheus `/metrics` 路由
pub fn build_http_router(state: HttpAppState, max_body_bytes: usize) -> Router {
    Router::new()
        // K8s 探针与健康检查
        .route("/v2/health/live", get(health_live))
        .route("/v2/health/ready", get(health_ready))
        .route("/v2/models/:model/ready", get(model_ready_latest))
        .route(
            "/v2/models/:model/versions/:version/ready",
            get(model_ready_versioned),
        )
        // 元数据与配置
        .route("/v2", get(server_metadata))
        .route("/v2/models/:model", get(model_metadata_latest))
        .route(
            "/v2/models/:model/versions/:version",
            get(model_metadata_versioned),
        )
        .route("/v2/models/:model/config", get(model_config_latest))
        .route(
            "/v2/models/:model/versions/:version/config",
            get(model_config_versioned),
        )
        // 推理接口（支持 KServe JSON + Triton Binary Extension + System SHM）
        .route("/v2/models/:model/infer", post(model_infer_latest))
        .route(
            "/v2/models/:model/versions/:version/infer",
            post(model_infer_versioned),
        )
        // 模型仓库热加载 / 卸载
        .route("/v2/repository/index", post(repository_index))
        .route("/v2/repository/models/:model/load", post(repository_load))
        .route(
            "/v2/repository/models/:model/unload",
            post(repository_unload),
        )
        // System Shared Memory 控制面
        .route("/v2/systemsharedmemory/status", post(shm_status_all))
        .route(
            "/v2/systemsharedmemory/region/:name/status",
            post(shm_status_one),
        )
        .route(
            "/v2/systemsharedmemory/region/:name/register",
            post(shm_register),
        )
        .route(
            "/v2/systemsharedmemory/region/:name/unregister",
            post(shm_unregister_one),
        )
        .route(
            "/v2/systemsharedmemory/unregister",
            post(shm_unregister_all),
        )
        // Prometheus 指标
        .route("/metrics", get(prometheus_metrics))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state)
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

fn http_error(err: InferError) -> Response {
    let status = match &err {
        InferError::ModelNotFound(_) => StatusCode::NOT_FOUND,
        InferError::ModelNotReady(_) => StatusCode::SERVICE_UNAVAILABLE,
        InferError::InvalidArgument(_) | InferError::InvalidConfig(_) => StatusCode::BAD_REQUEST,
        InferError::QueueFull(_) => StatusCode::TOO_MANY_REQUESTS,
        InferError::DeadlineExceeded => StatusCode::GATEWAY_TIMEOUT,
        InferError::Backend { .. } | InferError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (
        status,
        Json(ErrorBody {
            error: err.to_string(),
        }),
    )
        .into_response()
}

async fn health_live() -> StatusCode {
    StatusCode::OK
}

async fn health_ready(State(state): State<HttpAppState>) -> StatusCode {
    let ready =
        !state.shutting_down.load(Ordering::Acquire) && state.registry.is_server_ready();
    if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn model_ready_latest(
    State(state): State<HttpAppState>,
    Path(model): Path<String>,
) -> StatusCode {
    model_ready_impl(&state, &model, "")
}

async fn model_ready_versioned(
    State(state): State<HttpAppState>,
    Path((model, version)): Path<(String, String)>,
) -> StatusCode {
    model_ready_impl(&state, &model, &version)
}

fn model_ready_impl(state: &HttpAppState, model: &str, version: &str) -> StatusCode {
    if state.shutting_down.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    let ready = state
        .registry
        .resolve(model, version)
        .map(|d| d.is_ready())
        .unwrap_or(false);
    if ready {
        StatusCode::OK
    } else {
        StatusCode::BAD_REQUEST
    }
}

#[derive(Serialize)]
struct ServerMetadataJson {
    name: String,
    version: String,
    extensions: Vec<&'static str>,
}

async fn server_metadata(State(state): State<HttpAppState>) -> Json<ServerMetadataJson> {
    Json(ServerMetadataJson {
        name: state.server_name,
        version: state.server_version,
        extensions: vec!["model_repository", "shared_memory", "binary_tensor_data"],
    })
}

#[derive(Serialize)]
struct TensorMetadataJson {
    name: String,
    datatype: String,
    shape: Vec<i64>,
}

#[derive(Serialize)]
struct ModelMetadataJson {
    name: String,
    versions: Vec<String>,
    platform: String,
    inputs: Vec<TensorMetadataJson>,
    outputs: Vec<TensorMetadataJson>,
}

async fn model_metadata_latest(
    State(state): State<HttpAppState>,
    Path(model): Path<String>,
) -> Response {
    model_metadata_impl(&state, &model, "")
}

async fn model_metadata_versioned(
    State(state): State<HttpAppState>,
    Path((model, version)): Path<(String, String)>,
) -> Response {
    model_metadata_impl(&state, &model, &version)
}

fn model_metadata_impl(state: &HttpAppState, model: &str, version: &str) -> Response {
    let dispatcher = match state.registry.resolve(model, version) {
        Ok(d) => d,
        Err(err) => return http_error(err),
    };
    let meta = dispatcher.metadata();
    let versions = state
        .registry
        .versions_of(&meta.name)
        .unwrap_or_else(|| vec![meta.version.clone()]);

    Json(ModelMetadataJson {
        name: meta.name.clone(),
        versions,
        platform: meta.backend.clone(),
        inputs: meta
            .inputs
            .iter()
            .map(|t| TensorMetadataJson {
                name: t.name.clone(),
                datatype: t.dtype.as_triton_str().to_string(),
                shape: prepend_batch_dim_if_batched(meta.max_batch_size, &t.dims),
            })
            .collect(),
        outputs: meta
            .outputs
            .iter()
            .map(|t| TensorMetadataJson {
                name: t.name.clone(),
                datatype: t.dtype.as_triton_str().to_string(),
                shape: prepend_batch_dim_if_batched(meta.max_batch_size, &t.dims),
            })
            .collect(),
    })
    .into_response()
}

#[derive(Serialize)]
struct ModelConfigJson {
    name: String,
    backend: String,
    max_batch_size: usize,
    default_model_filename: String,
    input: Vec<ModelIoConfigJson>,
    output: Vec<ModelIoConfigJson>,
    dynamic_batching: Option<DynamicBatchJson>,
    instance_group: Vec<InstanceGroupJson>,
    parameters: HashMap<String, ModelParamValueJson>,
}

#[derive(Serialize)]
struct ModelIoConfigJson {
    name: String,
    data_type: String,
    dims: Vec<i64>,
}

#[derive(Serialize)]
struct DynamicBatchJson {
    preferred_batch_size: Vec<usize>,
    max_queue_delay_microseconds: u64,
}

#[derive(Serialize)]
struct InstanceGroupJson {
    kind: &'static str,
    count: usize,
    gpus: Vec<i32>,
}

#[derive(Serialize)]
struct ModelParamValueJson {
    string_value: String,
}

async fn model_config_latest(
    State(state): State<HttpAppState>,
    Path(model): Path<String>,
) -> Response {
    model_config_impl(&state, &model, "")
}

async fn model_config_versioned(
    State(state): State<HttpAppState>,
    Path((model, version)): Path<(String, String)>,
) -> Response {
    model_config_impl(&state, &model, &version)
}

fn model_config_impl(state: &HttpAppState, model: &str, version: &str) -> Response {
    let dispatcher = match state.registry.resolve(model, version) {
        Ok(d) => d,
        Err(err) => return http_error(err),
    };
    let meta = dispatcher.metadata();
    Json(ModelConfigJson {
        name: meta.name.clone(),
        backend: meta.backend.clone(),
        max_batch_size: meta.max_batch_size,
        default_model_filename: meta.default_model_filename.clone(),
        input: meta
            .inputs
            .iter()
            .map(|t| ModelIoConfigJson {
                name: t.name.clone(),
                data_type: t.dtype.as_pbtxt_str().to_string(),
                dims: t.dims.clone(),
            })
            .collect(),
        output: meta
            .outputs
            .iter()
            .map(|t| ModelIoConfigJson {
                name: t.name.clone(),
                data_type: t.dtype.as_pbtxt_str().to_string(),
                dims: t.dims.clone(),
            })
            .collect(),
        dynamic_batching: meta.dynamic_batching.as_ref().map(|db| DynamicBatchJson {
            preferred_batch_size: db.preferred_batch_sizes.clone(),
            max_queue_delay_microseconds: db.max_queue_delay_us,
        }),
        instance_group: meta
            .instance_groups
            .iter()
            .map(|g| InstanceGroupJson {
                kind: match g.kind {
                    InstanceKind::Auto => "KIND_AUTO",
                    InstanceKind::Gpu => "KIND_GPU",
                    InstanceKind::Cpu => "KIND_CPU",
                },
                count: g.count,
                gpus: g.device_ids.clone(),
            })
            .collect(),
        parameters: meta
            .parameters
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    ModelParamValueJson {
                        string_value: v.clone(),
                    },
                )
            })
            .collect(),
    })
    .into_response()
}

#[derive(Deserialize)]
struct HttpInferRequest {
    #[serde(default)]
    id: String,
    inputs: Vec<HttpInferInput>,
    #[serde(default)]
    outputs: Vec<HttpInferRequestedOutput>,
}

#[derive(Deserialize)]
struct HttpInferInput {
    name: String,
    shape: Vec<i64>,
    datatype: String,
    #[serde(default)]
    parameters: JsonMap<String, JsonValue>,
    #[serde(default)]
    data: Option<JsonValue>,
}

#[derive(Deserialize)]
struct HttpInferRequestedOutput {
    name: String,
    #[serde(default)]
    parameters: JsonMap<String, JsonValue>,
}

#[derive(Serialize)]
struct HttpInferResponseHeader {
    model_name: String,
    model_version: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    id: String,
    outputs: Vec<HttpInferOutput>,
}

#[derive(Serialize)]
struct HttpInferOutput {
    name: String,
    datatype: String,
    shape: Vec<i64>,
    #[serde(skip_serializing_if = "JsonMap::is_empty")]
    parameters: JsonMap<String, JsonValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Vec<JsonValue>>,
}

struct HttpShmTarget {
    region_name: String,
    region: Arc<ShmRegion>,
    offset: usize,
    byte_size: usize,
}

struct HttpOutputSpec {
    output_idx: usize,
    binary: bool,
    shm: Option<HttpShmTarget>,
}

async fn model_infer_latest(
    State(state): State<HttpAppState>,
    Path(model): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    model_infer_impl(&state, &model, "", &headers, body).await
}

async fn model_infer_versioned(
    State(state): State<HttpAppState>,
    Path((model, version)): Path<(String, String)>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    model_infer_impl(&state, &model, &version, &headers, body).await
}

async fn model_infer_impl(
    state: &HttpAppState,
    model: &str,
    version: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Response {
    if state.shutting_down.load(Ordering::Acquire) {
        return http_error(InferError::ModelNotReady("server is shutting down".into()));
    }

    let start = Instant::now();
    let dispatcher = match state.registry.resolve(model, version) {
        Ok(d) => d,
        Err(err) => return http_error(err),
    };
    if !dispatcher.is_ready() {
        return http_error(InferError::ModelNotReady(model.to_string()));
    }

    let meta = dispatcher.metadata();
    let metrics = state.registry.metrics();

    // 支持 Triton Binary Tensor Data Extension（Inference-Header-Content-Length 请求头）
    let (json_slice, binary_tail, header_binary_mode) = match parse_binary_header_split(headers, &body) {
        Ok(v) => v,
        Err(err) => {
            metrics.record_invalid_input(&meta.name, &meta.version);
            metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
            return http_error(err);
        }
    };

    let req: HttpInferRequest = match serde_json::from_slice(&json_slice) {
        Ok(r) => r,
        Err(err) => {
            metrics.record_invalid_input(&meta.name, &meta.version);
            metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
            return http_error(InferError::InvalidArgument(format!(
                "invalid infer JSON body: {}",
                err
            )));
        }
    };

    let request_id = if !req.id.is_empty() {
        req.id.clone()
    } else {
        headers
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string()
    };

    let parsed_inputs = match parse_http_inputs(meta, &req, &binary_tail, &state.shm) {
        Ok(v) => v,
        Err(err) => {
            metrics.record_invalid_input(&meta.name, &meta.version);
            metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
            return http_error(err);
        }
    };

    let output_specs = match resolve_http_outputs(meta, &req, header_binary_mode, &state.shm) {
        Ok(v) => v,
        Err(err) => {
            metrics.record_invalid_input(&meta.name, &meta.version);
            metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
            return http_error(err);
        }
    };

    let deadline = Instant::now() + Duration::from_millis(meta.default_timeout_ms);
    debug!(
        model = %meta.name,
        version = %meta.version,
        batch = parsed_inputs.batch_size,
        request_id = %request_id,
        "submitting http infer request"
    );

    let infer_resp = match dispatcher.infer(parsed_inputs, deadline).await {
        Ok(r) => r,
        Err(err) => {
            metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
            return http_error(err);
        }
    };

    let mut out_headers = Vec::with_capacity(output_specs.len());
    let mut binary_payloads: Vec<Bytes> = Vec::new();
    let mut any_binary_output = false;

    for spec in output_specs {
        let desc = &meta.outputs[spec.output_idx];
        let Some(tensor) = infer_resp.tensors.get(spec.output_idx) else {
            metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
            return http_error(InferError::Internal(format!(
                "missing output tensor index {}",
                spec.output_idx
            )));
        };

        let mut params = JsonMap::new();
        let data_json = if let Some(shm_target) = spec.shm {
            if tensor.data.len() > shm_target.byte_size {
                metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
                return http_error(InferError::InvalidArgument(format!(
                    "output '{}' byte length {} exceeds shared_memory_byte_size {}",
                    desc.name,
                    tensor.data.len(),
                    shm_target.byte_size
                )));
            }
            if let Err(err) = shm_target.region.write_bytes(shm_target.offset, &tensor.data) {
                metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, false, start.elapsed());
                return http_error(err);
            }
            params.insert(
                "shared_memory_region".into(),
                JsonValue::String(shm_target.region_name),
            );
            params.insert(
                "shared_memory_offset".into(),
                JsonValue::from(shm_target.offset as u64),
            );
            params.insert(
                "shared_memory_byte_size".into(),
                JsonValue::from(tensor.data.len() as u64),
            );
            None
        } else if spec.binary {
            any_binary_output = true;
            params.insert(
                "binary_data_size".into(),
                JsonValue::from(tensor.data.len() as u64),
            );
            binary_payloads.push(tensor.data.to_bytes());
            None
        } else {
            match decode_bytes_to_json(tensor.dtype, &tensor.data) {
                Ok(arr) => Some(arr),
                Err(err) => {
                    metrics.record_request(
                        &meta.name,
                        &meta.version,
                        ProtocolKind::Http,
                        false,
                        start.elapsed(),
                    );
                    return http_error(err);
                }
            }
        };

        out_headers.push(HttpInferOutput {
            name: desc.name.clone(),
            datatype: tensor.dtype.as_triton_str().to_string(),
            shape: tensor.shape.clone(),
            parameters: params,
            data: data_json,
        });
    }

    let resp_header = HttpInferResponseHeader {
        model_name: meta.name.clone(),
        model_version: meta.version.clone(),
        id: request_id,
        outputs: out_headers,
    };

    metrics.record_request(&meta.name, &meta.version, ProtocolKind::Http, true, start.elapsed());

    if any_binary_output {
        let json_bytes = match serde_json::to_vec(&resp_header) {
            Ok(v) => v,
            Err(err) => return http_error(InferError::Internal(err.to_string())),
        };
        let header_len = json_bytes.len();
        let total_len = header_len + binary_payloads.iter().map(|b| b.len()).sum::<usize>();
        let mut combined = BytesMut::with_capacity(total_len);
        combined.extend_from_slice(&json_bytes);
        for chunk in binary_payloads {
            combined.extend_from_slice(&chunk);
        }

        let mut resp = Response::new(axum::body::Body::from(combined.freeze()));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/octet-stream"),
        );
        if let Ok(hv) = HeaderValue::from_str(&header_len.to_string()) {
            resp.headers_mut().insert(HEADER_INFERENCE_CONTENT_LENGTH, hv);
        }
        resp
    } else {
        (StatusCode::OK, Json(resp_header)).into_response()
    }
}

fn parse_binary_header_split(
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<(Bytes, Bytes, bool), InferError> {
    let Some(raw_len) = headers.get(HEADER_INFERENCE_CONTENT_LENGTH) else {
        return Ok((body.clone(), Bytes::new(), false));
    };
    let len_str = raw_len.to_str().map_err(|_| {
        InferError::InvalidArgument("invalid Inference-Header-Content-Length header".into())
    })?;
    let header_len: usize = len_str.trim().parse().map_err(|_| {
        InferError::InvalidArgument(format!(
            "invalid Inference-Header-Content-Length value '{}'",
            len_str
        ))
    })?;
    if header_len > body.len() {
        return Err(InferError::InvalidArgument(format!(
            "Inference-Header-Content-Length {} exceeds body length {}",
            header_len,
            body.len()
        )));
    }
    Ok((
        body.slice(0..header_len),
        body.slice(header_len..),
        true,
    ))
}

fn parse_http_inputs(
    meta: &ModelMetadata,
    req: &HttpInferRequest,
    binary_tail: &Bytes,
    shm_registry: &ShmRegistry,
) -> Result<RequestInputs, InferError> {
    if req.inputs.len() != meta.inputs.len() {
        return Err(InferError::InvalidArgument(format!(
            "model '{}' expects {} inputs, got {}",
            meta.name,
            meta.inputs.len(),
            req.inputs.len()
        )));
    }

    let mut ordered: Vec<Option<TensorBuf>> = vec![None; meta.inputs.len()];
    let mut resolved_batch: Option<usize> = None;
    let mut binary_cursor = 0usize;

    for input in &req.inputs {
        let model_idx = meta
            .inputs
            .iter()
            .position(|d| d.name == input.name)
            .ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "unknown input tensor '{}' for model '{}'",
                    input.name, meta.name
                ))
            })?;
        if ordered[model_idx].is_some() {
            return Err(InferError::InvalidArgument(format!(
                "duplicate input tensor '{}'",
                input.name
            )));
        }

        let desc = &meta.inputs[model_idx];
        let dtype = DataType::from_triton_str(&input.datatype).ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "input '{}' unsupported datatype '{}'",
                input.name, input.datatype
            ))
        })?;
        if dtype != desc.dtype {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' expects datatype {}, got {}",
                input.name, desc.dtype, dtype
            )));
        }

        let batch = validate_input_shape(meta.max_batch_size, desc, &input.shape)?;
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
            extract_json_shm_params(&input.parameters, &input.name)?
        {
            if byte_size != expected_bytes {
                return Err(InferError::InvalidArgument(format!(
                    "input '{}' shared_memory_byte_size {} != expected {}",
                    input.name, byte_size, expected_bytes
                )));
            }
            let region = shm_registry.get(&region_name)?;
            // 零拷贝直读 SHM 映射视图，省去协议层堆拷贝
            region.read_view(offset, byte_size)?
        } else if let Some(bin_size_val) = input.parameters.get("binary_data_size") {
            let bin_size = parse_json_usize(bin_size_val, &input.name, "binary_data_size")?;
            let end = binary_cursor.checked_add(bin_size).ok_or_else(|| {
                InferError::InvalidArgument("binary_data_size offset overflow".into())
            })?;
            if end > binary_tail.len() {
                return Err(InferError::InvalidArgument(format!(
                    "input '{}' binary_data_size {} exceeds remaining body bytes {}",
                    input.name,
                    bin_size,
                    binary_tail.len().saturating_sub(binary_cursor)
                )));
            }
            let slice = binary_tail.slice(binary_cursor..end);
            binary_cursor = end;
            slice.into()
        } else if let Some(ref json_data) = input.data {
            encode_json_data_to_bytes(dtype, json_data, &input.name)?.into()
        } else if expected_bytes == 0 {
            TensorData::empty()
        } else {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' missing data, binary_data_size, and shared_memory_region",
                input.name
            )));
        };

        if data.len() != expected_bytes {
            return Err(InferError::InvalidArgument(format!(
                "input '{}' byte length mismatch: expected {}, got {}",
                input.name,
                expected_bytes,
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
                    "missing required input '{}'",
                    meta.inputs[i].name
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(RequestInputs {
        batch_size: resolved_batch.unwrap_or(1),
        tensors,
    })
}

fn resolve_http_outputs(
    meta: &ModelMetadata,
    req: &HttpInferRequest,
    default_binary: bool,
    shm_registry: &ShmRegistry,
) -> Result<Vec<HttpOutputSpec>, InferError> {
    if req.outputs.is_empty() {
        return Ok((0..meta.outputs.len())
            .map(|output_idx| HttpOutputSpec {
                output_idx,
                binary: default_binary,
                shm: None,
            })
            .collect());
    }

    let mut specs = Vec::with_capacity(req.outputs.len());
    for out in &req.outputs {
        let output_idx = meta
            .outputs
            .iter()
            .position(|d| d.name == out.name)
            .ok_or_else(|| {
                InferError::InvalidArgument(format!(
                    "unknown requested output '{}' for model '{}'",
                    out.name, meta.name
                ))
            })?;

        let shm = if let Some((region_name, offset, byte_size)) =
            extract_json_shm_params(&out.parameters, &out.name)?
        {
            let region = shm_registry.get(&region_name)?;
            let end = offset.checked_add(byte_size).ok_or_else(|| {
                InferError::InvalidArgument("shm output offset overflow".into())
            })?;
            if end > region.byte_size() {
                return Err(InferError::InvalidArgument(format!(
                    "output '{}' shm range [{}..{}) exceeds region size {}",
                    out.name,
                    offset,
                    end,
                    region.byte_size()
                )));
            }
            Some(HttpShmTarget {
                region_name,
                region,
                offset,
                byte_size,
            })
        } else {
            None
        };

        let binary = out
            .parameters
            .get("binary_data")
            .and_then(|v| v.as_bool())
            .unwrap_or(default_binary);

        specs.push(HttpOutputSpec {
            output_idx,
            binary,
            shm,
        });
    }
    Ok(specs)
}

fn extract_json_shm_params(
    params: &JsonMap<String, JsonValue>,
    tensor_name: &str,
) -> Result<Option<(String, usize, usize)>, InferError> {
    let Some(region_val) = params.get("shared_memory_region") else {
        return Ok(None);
    };
    let region_name = region_val
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "tensor '{}' shared_memory_region must be non-empty string",
                tensor_name
            ))
        })?
        .to_string();

    let byte_size_val = params.get("shared_memory_byte_size").ok_or_else(|| {
        InferError::InvalidArgument(format!(
            "tensor '{}' missing shared_memory_byte_size",
            tensor_name
        ))
    })?;
    let byte_size = parse_json_usize(byte_size_val, tensor_name, "shared_memory_byte_size")?;
    let offset = match params.get("shared_memory_offset") {
        Some(v) => parse_json_usize(v, tensor_name, "shared_memory_offset")?,
        None => 0,
    };
    Ok(Some((region_name, offset, byte_size)))
}

fn parse_json_usize(val: &JsonValue, tensor: &str, key: &str) -> Result<usize, InferError> {
    val.as_u64()
        .and_then(|u| usize::try_from(u).ok())
        .ok_or_else(|| {
            InferError::InvalidArgument(format!(
                "tensor '{}' parameter '{}' must be non-negative integer",
                tensor, key
            ))
        })
}

fn encode_json_data_to_bytes(
    dtype: DataType,
    value: &JsonValue,
    name: &str,
) -> Result<Bytes, InferError> {
    let mut flat = Vec::new();
    flatten_json_array(value, &mut flat, name)?;
    let mut out = BytesMut::with_capacity(flat.len() * dtype.byte_size());

    for item in flat {
        match dtype {
            DataType::Fp32 => {
                let v = item.as_f64().ok_or_else(|| {
                    InferError::InvalidArgument(format!("input '{}' expects number for FP32", name))
                })? as f32;
                out.extend_from_slice(&v.to_le_bytes());
            }
            DataType::Fp64 => {
                let v = item.as_f64().ok_or_else(|| {
                    InferError::InvalidArgument(format!("input '{}' expects number for FP64", name))
                })?;
                out.extend_from_slice(&v.to_le_bytes());
            }
            DataType::Int64 => {
                let v = item.as_i64().ok_or_else(|| {
                    InferError::InvalidArgument(format!("input '{}' expects i64 for INT64", name))
                })?;
                out.extend_from_slice(&v.to_le_bytes());
            }
            DataType::Int32 => {
                let v = item
                    .as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::InvalidArgument(format!(
                            "input '{}' expects i32 for INT32",
                            name
                        ))
                    })?;
                out.extend_from_slice(&v.to_le_bytes());
            }
            DataType::Int16 => {
                let v = item
                    .as_i64()
                    .and_then(|n| i16::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::InvalidArgument(format!(
                            "input '{}' expects i16 for INT16",
                            name
                        ))
                    })?;
                out.extend_from_slice(&v.to_le_bytes());
            }
            DataType::Int8 => {
                let v = item
                    .as_i64()
                    .and_then(|n| i8::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::InvalidArgument(format!("input '{}' expects i8 for INT8", name))
                    })?;
                out.extend_from_slice(&v.to_le_bytes());
            }
            DataType::Uint8 => {
                let v = item
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::InvalidArgument(format!(
                            "input '{}' expects u8 for UINT8",
                            name
                        ))
                    })?;
                out.extend_from_slice(&[v]);
            }
            DataType::Bool => {
                let v = item.as_bool().ok_or_else(|| {
                    InferError::InvalidArgument(format!("input '{}' expects bool for BOOL", name))
                })?;
                out.extend_from_slice(&[u8::from(v)]);
            }
            DataType::Fp16 => {
                return Err(InferError::InvalidArgument(format!(
                    "input '{}' with datatype FP16 over HTTP must use binary_data_size or shared_memory_region",
                    name
                )));
            }
        }
    }
    Ok(out.freeze())
}

fn flatten_json_array<'a>(
    val: &'a JsonValue,
    out: &mut Vec<&'a JsonValue>,
    name: &str,
) -> Result<(), InferError> {
    match val {
        JsonValue::Array(items) => {
            for item in items {
                if item.is_array() {
                    flatten_json_array(item, out, name)?;
                } else {
                    out.push(item);
                }
            }
            Ok(())
        }
        _ => Err(InferError::InvalidArgument(format!(
            "input '{}' JSON 'data' field must be an array",
            name
        ))),
    }
}

fn decode_bytes_to_json(dtype: DataType, bytes: &[u8]) -> Result<Vec<JsonValue>, InferError> {
    let mut out = Vec::with_capacity(bytes.len() / dtype.byte_size());
    match dtype {
        DataType::Fp32 => {
            for chunk in bytes.as_chunks::<4>().0 {
                out.push(JsonValue::from(f32::from_le_bytes(*chunk) as f64));
            }
        }
        DataType::Fp64 => {
            for chunk in bytes.as_chunks::<8>().0 {
                out.push(JsonValue::from(f64::from_le_bytes(*chunk)));
            }
        }
        DataType::Int64 => {
            for chunk in bytes.as_chunks::<8>().0 {
                out.push(JsonValue::from(i64::from_le_bytes(*chunk)));
            }
        }
        DataType::Int32 => {
            for chunk in bytes.as_chunks::<4>().0 {
                out.push(JsonValue::from(i32::from_le_bytes(*chunk)));
            }
        }
        DataType::Int16 => {
            for chunk in bytes.as_chunks::<2>().0 {
                out.push(JsonValue::from(i16::from_le_bytes(*chunk)));
            }
        }
        DataType::Int8 => {
            for &b in bytes {
                out.push(JsonValue::from(b as i8));
            }
        }
        DataType::Uint8 => {
            for &b in bytes {
                out.push(JsonValue::from(b));
            }
        }
        DataType::Bool => {
            for &b in bytes {
                out.push(JsonValue::from(b != 0));
            }
        }
        DataType::Fp16 => {
            return Err(InferError::InvalidArgument(
                "FP16 output over HTTP requires binary_data=true or shared_memory_region".into(),
            ));
        }
    }
    Ok(out)
}

#[derive(Deserialize, Default)]
struct RepoIndexBody {
    #[serde(default)]
    ready: bool,
}

#[derive(Serialize)]
struct RepoIndexEntryJson {
    name: String,
    version: String,
    state: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    reason: String,
}

async fn repository_index(
    State(state): State<HttpAppState>,
    body: Bytes,
) -> Response {
    let req: RepoIndexBody = if body.is_empty() {
        RepoIndexBody::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(err) => {
                return http_error(InferError::InvalidArgument(format!(
                    "invalid repository index body: {}",
                    err
                )))
            }
        }
    };

    let list: Vec<RepoIndexEntryJson> = state
        .registry
        .index(req.ready)
        .into_iter()
        .map(|e| RepoIndexEntryJson {
            name: e.name,
            version: e.version,
            state: e.state,
            reason: e.reason,
        })
        .collect();
    (StatusCode::OK, Json(list)).into_response()
}

async fn repository_load(
    State(state): State<HttpAppState>,
    Path(model): Path<String>,
) -> Response {
    if state.shutting_down.load(Ordering::Acquire) {
        return http_error(InferError::ModelNotReady("server is shutting down".into()));
    }
    match state.registry.load_model(&model).await {
        Ok(()) => StatusCode::OK.into_response(),
        Err(err) => http_error(err),
    }
}

async fn repository_unload(
    State(state): State<HttpAppState>,
    Path(model): Path<String>,
) -> Response {
    match state.registry.unload_model(&model).await {
        Ok(()) => StatusCode::OK.into_response(),
        Err(err) => http_error(err),
    }
}

#[derive(Serialize)]
struct ShmStatusJson {
    name: String,
    key: String,
    offset: u64,
    byte_size: u64,
}

#[derive(Deserialize)]
struct ShmRegisterBody {
    key: String,
    #[serde(default)]
    offset: u64,
    byte_size: u64,
}

async fn shm_status_all(State(state): State<HttpAppState>) -> Response {
    shm_status_impl(&state, "")
}

async fn shm_status_one(
    State(state): State<HttpAppState>,
    Path(name): Path<String>,
) -> Response {
    shm_status_impl(&state, &name)
}

fn shm_status_impl(state: &HttpAppState, name: &str) -> Response {
    match state.shm.status(name) {
        Ok(list) => {
            let body: Vec<ShmStatusJson> = list
                .into_iter()
                .map(|r| ShmStatusJson {
                    name: r.name,
                    key: r.key,
                    offset: r.offset,
                    byte_size: r.byte_size,
                })
                .collect();
            (StatusCode::OK, Json(body)).into_response()
        }
        Err(err) => http_error(err),
    }
}

async fn shm_register(
    State(state): State<HttpAppState>,
    Path(name): Path<String>,
    Json(req): Json<ShmRegisterBody>,
) -> Response {
    match state.shm.register(name, req.key, req.offset, req.byte_size) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(err) => http_error(err),
    }
}

async fn shm_unregister_one(
    State(state): State<HttpAppState>,
    Path(name): Path<String>,
) -> Response {
    match state.shm.unregister(&name) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(err) => http_error(err),
    }
}

async fn shm_unregister_all(State(state): State<HttpAppState>) -> Response {
    match state.shm.unregister("") {
        Ok(()) => StatusCode::OK.into_response(),
        Err(err) => http_error(err),
    }
}

async fn prometheus_metrics(State(state): State<HttpAppState>) -> Response {
    let gauges = state.registry.gauge_snapshots();
    let payload = state.registry.metrics().render_prometheus(&gauges);
    let mut resp = Response::new(axum::body::Body::from(payload));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}
