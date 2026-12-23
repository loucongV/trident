use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use infer_core::{DataType, InferError, InstanceKind, ModelMetadata, ProtocolKind};
use infer_registry::ModelRegistry;
use tonic::{Request, Response, Status};
use tracing::debug;

use crate::pb::grpc_inference_service_server::{GrpcInferenceService, GrpcInferenceServiceServer};
use crate::pb::infer_parameter::ParameterChoice;
use crate::pb::repository_index_response::ModelIndex;
use crate::pb::system_shared_memory_status_response::RegionStatus;
use crate::pb::{
    model_infer_response::InferOutputTensor,
    model_metadata_response::TensorMetadata,
    DataType as PbDataType, InferParameter, ModelConfig, ModelConfigRequest, ModelConfigResponse,
    ModelDynamicBatching, ModelInferRequest, ModelInferResponse, ModelInput, ModelInstanceGroup,
    ModelMetadataRequest, ModelMetadataResponse, ModelOutput, ModelParameter, ModelReadyRequest,
    ModelReadyResponse, RepositoryIndexRequest, RepositoryIndexResponse,
    RepositoryModelLoadRequest, RepositoryModelLoadResponse, RepositoryModelUnloadRequest,
    RepositoryModelUnloadResponse, ServerLiveRequest, ServerLiveResponse, ServerMetadataRequest,
    ServerMetadataResponse, ServerReadyRequest, ServerReadyResponse,
    SystemSharedMemoryRegisterRequest, SystemSharedMemoryRegisterResponse,
    SystemSharedMemoryStatusRequest, SystemSharedMemoryStatusResponse,
    SystemSharedMemoryUnregisterRequest, SystemSharedMemoryUnregisterResponse,
};
use crate::shm::ShmRegistry;
use crate::timeout::resolve_deadline;
use crate::validate::{parse_and_validate_inputs, resolve_requested_outputs};

/// 默认 gRPC 收发单消息上限：64 MiB（避免 tonic 默认 4 MiB 拦截大尺寸图像 Batch）
pub const DEFAULT_MAX_GRPC_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// Triton v2 gRPC 服务实现（覆盖 Phase 1 核心 7 RPC + Phase 2 仓库热加载与 System SHM 6 RPC）
pub struct TritonGrpcService {
    registry: Arc<ModelRegistry>,
    shm: Arc<ShmRegistry>,
    server_name: String,
    server_version: String,
    shutting_down: Arc<AtomicBool>,
}

impl TritonGrpcService {
    pub fn new(
        registry: Arc<ModelRegistry>,
        shm: Arc<ShmRegistry>,
        server_name: impl Into<String>,
        server_version: impl Into<String>,
        shutting_down: Arc<AtomicBool>,
    ) -> Self {
        Self {
            registry,
            shm,
            server_name: server_name.into(),
            server_version: server_version.into(),
            shutting_down,
        }
    }
}

/// 包装为配置了大消息上限的 tonic `GrpcInferenceServiceServer`
pub fn build_grpc_service(
    service: TritonGrpcService,
    max_message_bytes: usize,
) -> GrpcInferenceServiceServer<TritonGrpcService> {
    GrpcInferenceServiceServer::new(service)
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_message_bytes)
}

#[tonic::async_trait]
impl GrpcInferenceService for TritonGrpcService {
    async fn server_live(
        &self,
        _request: Request<ServerLiveRequest>,
    ) -> Result<Response<ServerLiveResponse>, Status> {
        Ok(Response::new(ServerLiveResponse { live: true }))
    }

    async fn server_ready(
        &self,
        _request: Request<ServerReadyRequest>,
    ) -> Result<Response<ServerReadyResponse>, Status> {
        let ready =
            !self.shutting_down.load(Ordering::Acquire) && self.registry.is_server_ready();
        Ok(Response::new(ServerReadyResponse { ready }))
    }

    async fn model_ready(
        &self,
        request: Request<ModelReadyRequest>,
    ) -> Result<Response<ModelReadyResponse>, Status> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Ok(Response::new(ModelReadyResponse { ready: false }));
        }
        let req = request.into_inner();
        let ready = self
            .registry
            .resolve(&req.name, &req.version)
            .map(|d| d.is_ready())
            .unwrap_or(false);
        Ok(Response::new(ModelReadyResponse { ready }))
    }

    async fn server_metadata(
        &self,
        _request: Request<ServerMetadataRequest>,
    ) -> Result<Response<ServerMetadataResponse>, Status> {
        Ok(Response::new(ServerMetadataResponse {
            name: self.server_name.clone(),
            version: self.server_version.clone(),
            extensions: vec![
                "model_repository".to_string(),
                "shared_memory".to_string(),
                "binary_tensor_data".to_string(),
            ],
        }))
    }

    async fn model_metadata(
        &self,
        request: Request<ModelMetadataRequest>,
    ) -> Result<Response<ModelMetadataResponse>, Status> {
        let req = request.into_inner();
        let dispatcher = self
            .registry
            .resolve(&req.name, &req.version)
            .map_err(map_error)?;
        let meta = dispatcher.metadata();
        let versions = self
            .registry
            .versions_of(&meta.name)
            .unwrap_or_else(|| vec![meta.version.clone()]);

        let inputs = meta
            .inputs
            .iter()
            .map(|t| TensorMetadata {
                name: t.name.clone(),
                datatype: t.dtype.as_triton_str().to_string(),
                shape: prepend_batch_dim_if_batched(meta.max_batch_size, &t.dims),
            })
            .collect();

        let outputs = meta
            .outputs
            .iter()
            .map(|t| TensorMetadata {
                name: t.name.clone(),
                datatype: t.dtype.as_triton_str().to_string(),
                shape: prepend_batch_dim_if_batched(meta.max_batch_size, &t.dims),
            })
            .collect();

        Ok(Response::new(ModelMetadataResponse {
            name: meta.name.clone(),
            versions,
            platform: meta.backend.clone(),
            inputs,
            outputs,
        }))
    }

    async fn model_config(
        &self,
        request: Request<ModelConfigRequest>,
    ) -> Result<Response<ModelConfigResponse>, Status> {
        let req = request.into_inner();
        let dispatcher = self
            .registry
            .resolve(&req.name, &req.version)
            .map_err(map_error)?;
        let config = to_pb_model_config(dispatcher.metadata());
        Ok(Response::new(ModelConfigResponse {
            config: Some(config),
        }))
    }

    async fn model_infer(
        &self,
        request: Request<ModelInferRequest>,
    ) -> Result<Response<ModelInferResponse>, Status> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(Status::unavailable("server is shutting down"));
        }

        let start = Instant::now();
        let headers = request.metadata().clone();
        let req = request.into_inner();

        let dispatcher = self
            .registry
            .resolve(&req.model_name, &req.model_version)
            .map_err(map_error)?;
        if !dispatcher.is_ready() {
            return Err(Status::unavailable(format!(
                "model '{}' is not ready",
                req.model_name
            )));
        }

        let meta = dispatcher.metadata();
        let metrics = self.registry.metrics();

        let parsed_inputs = match parse_and_validate_inputs(meta, &req, Some(&self.shm)) {
            Ok(v) => v,
            Err(err) => {
                metrics.record_invalid_input(&meta.name, &meta.version);
                metrics.record_request(&meta.name, &meta.version, ProtocolKind::Grpc, false, start.elapsed());
                return Err(map_error(err));
            }
        };

        let requested_outputs = match resolve_requested_outputs(meta, &req, Some(&self.shm)) {
            Ok(v) => v,
            Err(err) => {
                metrics.record_invalid_input(&meta.name, &meta.version);
                metrics.record_request(&meta.name, &meta.version, ProtocolKind::Grpc, false, start.elapsed());
                return Err(map_error(err));
            }
        };

        let deadline = resolve_deadline(&headers, Duration::from_millis(meta.default_timeout_ms));

        debug!(
            model = %meta.name,
            version = %meta.version,
            batch = parsed_inputs.batch_size,
            request_id = %req.id,
            "submitting grpc infer request"
        );

        let infer_resp = match dispatcher.infer(parsed_inputs, deadline).await {
            Ok(r) => r,
            Err(err) => {
                metrics.record_request(&meta.name, &meta.version, ProtocolKind::Grpc, false, start.elapsed());
                return Err(map_error(err));
            }
        };

        let mut outputs = Vec::with_capacity(requested_outputs.len());
        let mut raw_output_contents = Vec::with_capacity(requested_outputs.len());
        for target in requested_outputs {
            let desc = &meta.outputs[target.output_idx];
            let tensor = infer_resp.tensors.get(target.output_idx).ok_or_else(|| {
                Status::internal(format!(
                    "missing output index {} in backend response",
                    target.output_idx
                ))
            })?;

            let mut out_params: HashMap<String, InferParameter> = HashMap::new();
            if let Some(shm_target) = target.shm {
                if tensor.data.len() > shm_target.byte_size {
                    metrics.record_request(
                        &meta.name,
                        &meta.version,
                        ProtocolKind::Grpc,
                        false,
                        start.elapsed(),
                    );
                    return Err(Status::invalid_argument(format!(
                        "output '{}' byte length {} exceeds requested shared_memory_byte_size {}",
                        desc.name,
                        tensor.data.len(),
                        shm_target.byte_size
                    )));
                }
                if let Err(err) = shm_target.region.write_bytes(shm_target.offset, &tensor.data) {
                    metrics.record_request(
                        &meta.name,
                        &meta.version,
                        ProtocolKind::Grpc,
                        false,
                        start.elapsed(),
                    );
                    return Err(map_error(err));
                }
                out_params.insert(
                    "shared_memory_region".to_string(),
                    InferParameter {
                        parameter_choice: Some(ParameterChoice::StringParam(
                            shm_target.region_name,
                        )),
                    },
                );
                out_params.insert(
                    "shared_memory_offset".to_string(),
                    InferParameter {
                        parameter_choice: Some(ParameterChoice::Int64Param(
                            shm_target.offset as i64,
                        )),
                    },
                );
                out_params.insert(
                    "shared_memory_byte_size".to_string(),
                    InferParameter {
                        parameter_choice: Some(ParameterChoice::Int64Param(
                            tensor.data.len() as i64,
                        )),
                    },
                );
                // 按 Triton 规范，输出写入 SHM 后 raw_output_contents 对应槽位为空字节
                raw_output_contents.push(Bytes::new());
            } else {
                raw_output_contents.push(tensor.data.to_bytes());
            }

            outputs.push(InferOutputTensor {
                name: desc.name.clone(),
                datatype: tensor.dtype.as_triton_str().to_string(),
                shape: tensor.shape.clone(),
                parameters: out_params,
                contents: None,
            });
        }

        metrics.record_request(&meta.name, &meta.version, ProtocolKind::Grpc, true, start.elapsed());

        Ok(Response::new(ModelInferResponse {
            model_name: meta.name.clone(),
            model_version: meta.version.clone(),
            id: req.id,
            parameters: Default::default(),
            outputs,
            raw_output_contents,
        }))
    }

    async fn repository_index(
        &self,
        request: Request<RepositoryIndexRequest>,
    ) -> Result<Response<RepositoryIndexResponse>, Status> {
        let req = request.into_inner();
        let models = self
            .registry
            .index(req.ready)
            .into_iter()
            .map(|e| ModelIndex {
                name: e.name,
                version: e.version,
                state: e.state,
                reason: e.reason,
            })
            .collect();
        Ok(Response::new(RepositoryIndexResponse { models }))
    }

    async fn repository_model_load(
        &self,
        request: Request<RepositoryModelLoadRequest>,
    ) -> Result<Response<RepositoryModelLoadResponse>, Status> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(Status::unavailable("server is shutting down"));
        }
        let req = request.into_inner();
        self.registry
            .load_model(&req.model_name)
            .await
            .map_err(map_error)?;
        Ok(Response::new(RepositoryModelLoadResponse {}))
    }

    async fn repository_model_unload(
        &self,
        request: Request<RepositoryModelUnloadRequest>,
    ) -> Result<Response<RepositoryModelUnloadResponse>, Status> {
        let req = request.into_inner();
        self.registry
            .unload_model(&req.model_name)
            .await
            .map_err(map_error)?;
        Ok(Response::new(RepositoryModelUnloadResponse {}))
    }

    async fn system_shared_memory_status(
        &self,
        request: Request<SystemSharedMemoryStatusRequest>,
    ) -> Result<Response<SystemSharedMemoryStatusResponse>, Status> {
        let req = request.into_inner();
        let infos = self.shm.status(&req.name).map_err(map_error)?;
        let mut regions = HashMap::with_capacity(infos.len());
        for info in infos {
            regions.insert(
                info.name.clone(),
                RegionStatus {
                    name: info.name,
                    key: info.key,
                    offset: info.offset,
                    byte_size: info.byte_size,
                },
            );
        }
        Ok(Response::new(SystemSharedMemoryStatusResponse { regions }))
    }

    async fn system_shared_memory_register(
        &self,
        request: Request<SystemSharedMemoryRegisterRequest>,
    ) -> Result<Response<SystemSharedMemoryRegisterResponse>, Status> {
        let req = request.into_inner();
        self.shm
            .register(req.name, req.key, req.offset, req.byte_size)
            .map_err(map_error)?;
        Ok(Response::new(SystemSharedMemoryRegisterResponse {}))
    }

    async fn system_shared_memory_unregister(
        &self,
        request: Request<SystemSharedMemoryUnregisterRequest>,
    ) -> Result<Response<SystemSharedMemoryUnregisterResponse>, Status> {
        let req = request.into_inner();
        self.shm.unregister(&req.name).map_err(map_error)?;
        Ok(Response::new(SystemSharedMemoryUnregisterResponse {}))
    }
}

pub(crate) fn prepend_batch_dim_if_batched(max_batch_size: usize, dims: &[i64]) -> Vec<i64> {
    if max_batch_size > 0 {
        let mut out = Vec::with_capacity(dims.len() + 1);
        out.push(-1);
        out.extend_from_slice(dims);
        out
    } else {
        dims.to_vec()
    }
}

fn to_pb_dtype(dtype: DataType) -> i32 {
    let pb = match dtype {
        DataType::Bool => PbDataType::TypeBool,
        DataType::Uint8 => PbDataType::TypeUint8,
        DataType::Int8 => PbDataType::TypeInt8,
        DataType::Int16 => PbDataType::TypeInt16,
        DataType::Int32 => PbDataType::TypeInt32,
        DataType::Int64 => PbDataType::TypeInt64,
        DataType::Fp16 => PbDataType::TypeFp16,
        DataType::Fp32 => PbDataType::TypeFp32,
        DataType::Fp64 => PbDataType::TypeFp64,
    };
    pb as i32
}

fn to_pb_model_config(meta: &ModelMetadata) -> ModelConfig {
    let input = meta
        .inputs
        .iter()
        .map(|t| ModelInput {
            name: t.name.clone(),
            data_type: to_pb_dtype(t.dtype),
            format: 0,
            dims: t.dims.clone(),
        })
        .collect();

    let output = meta
        .outputs
        .iter()
        .map(|t| ModelOutput {
            name: t.name.clone(),
            data_type: to_pb_dtype(t.dtype),
            dims: t.dims.clone(),
        })
        .collect();

    let dynamic_batching = meta.dynamic_batching.as_ref().map(|db| ModelDynamicBatching {
        preferred_batch_size: db
            .preferred_batch_sizes
            .iter()
            .map(|&b| b as i32)
            .collect(),
        max_queue_delay_microseconds: db.max_queue_delay_us,
    });

    let instance_group = meta
        .instance_groups
        .iter()
        .enumerate()
        .map(|(idx, g)| {
            let kind = match g.kind {
                InstanceKind::Auto => 0,
                InstanceKind::Gpu => 1,
                InstanceKind::Cpu => 2,
            };
            ModelInstanceGroup {
                name: format!("{}_{}", meta.name, idx),
                count: g.count as i32,
                gpus: g.device_ids.clone(),
                kind,
            }
        })
        .collect();

    let parameters = meta
        .parameters
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                ModelParameter {
                    string_value: v.clone(),
                },
            )
        })
        .collect();

    ModelConfig {
        name: meta.name.clone(),
        platform: String::new(),
        backend: meta.backend.clone(),
        max_batch_size: meta.max_batch_size as i32,
        input,
        output,
        instance_group,
        default_model_filename: meta.default_model_filename.clone(),
        dynamic_batching,
        parameters,
    }
}

fn map_error(err: InferError) -> Status {
    match err {
        InferError::ModelNotFound(msg) => Status::not_found(msg),
        InferError::ModelNotReady(msg) => Status::unavailable(msg),
        InferError::InvalidArgument(msg) | InferError::InvalidConfig(msg) => {
            Status::invalid_argument(msg)
        }
        InferError::QueueFull(msg) => {
            Status::resource_exhausted(format!("queue full for model '{}'", msg))
        }
        InferError::DeadlineExceeded => Status::deadline_exceeded("request deadline exceeded"),
        InferError::Backend { message, .. } => Status::internal(message),
        InferError::Internal(msg) => Status::internal(msg),
    }
}
