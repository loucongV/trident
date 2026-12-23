use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::ptr;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request as HttpRequest, StatusCode};
use bytes::{Bytes, BytesMut};
use infer_backend_mock::MockBackend;
use infer_config::LoadConfigOptions;
use infer_core::{ExecutionBackend, MetricsRegistry};
use infer_protocol::pb::grpc_inference_service_client::GrpcInferenceServiceClient;
use infer_protocol::pb::infer_parameter::ParameterChoice;
use infer_protocol::pb::model_infer_request::{InferInputTensor, InferRequestedOutputTensor};
use infer_protocol::pb::{
    InferParameter, ModelInferRequest, ModelMetadataRequest, ModelReadyRequest,
    RepositoryIndexRequest, RepositoryModelLoadRequest, RepositoryModelUnloadRequest,
    SystemSharedMemoryRegisterRequest, SystemSharedMemoryStatusRequest,
    SystemSharedMemoryUnregisterRequest,
};
use infer_protocol::{
    build_grpc_service, build_http_router, HttpAppState, ShmRegistry, TritonGrpcService,
    DEFAULT_MAX_GRPC_MESSAGE_BYTES,
};
use infer_registry::{ModelRegistry, ReloadStrategy};
use serde_json::Value as JsonValue;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tonic::transport::Server;
use tonic::Code;

struct PosixShmBacking {
    key: String,
    c_key: CString,
    ptr: *mut u8,
    size: usize,
}

impl PosixShmBacking {
    fn create(tag: &str, size: usize) -> Self {
        let key = format!(
            "/trident_e2e_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let c_key = CString::new(key.clone()).unwrap();
        let ptr = unsafe {
            let fd = libc::shm_open(c_key.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o600);
            assert!(fd >= 0, "shm_open failed");
            assert_eq!(libc::ftruncate(fd, size as libc::off_t), 0);
            let mapped = libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            assert_ne!(mapped, libc::MAP_FAILED);
            mapped as *mut u8
        };
        Self {
            key,
            c_key,
            ptr,
            size,
        }
    }

    fn write_f32s(&self, offset: usize, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert!(offset + bytes.len() <= self.size);
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset), bytes.len());
        }
    }

    fn read_f32s(&self, offset: usize, count: usize) -> Vec<f32> {
        let nbytes = count * 4;
        assert!(offset + nbytes <= self.size);
        let mut buf = vec![0u8; nbytes];
        unsafe {
            ptr::copy_nonoverlapping(self.ptr.add(offset), buf.as_mut_ptr(), nbytes);
        }
        buf.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }
}

impl Drop for PosixShmBacking {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.size);
            libc::shm_unlink(self.c_key.as_ptr());
        }
    }
}

fn str_param(v: &str) -> InferParameter {
    InferParameter {
        parameter_choice: Some(ParameterChoice::StringParam(v.to_string())),
    }
}

fn i64_param(v: i64) -> InferParameter {
    InferParameter {
        parameter_choice: Some(ParameterChoice::Int64Param(v)),
    }
}

async fn send_http_request(
    app: &axum::Router,
    req: HttpRequest<Body>,
) -> (StatusCode, axum::http::HeaderMap, Bytes) {
    use tower::ServiceExt;
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    (status, headers, body)
}

#[tokio::test]
async fn phase2_shm_hot_reload_http_v2_and_prometheus_metrics() {
    let repo_dir = tempfile::tempdir().unwrap();

    // 初始模型 echo_model (v1)
    let echo_dir = repo_dir.path().join("echo_model");
    fs::create_dir_all(echo_dir.join("1")).unwrap();
    fs::write(
        echo_dir.join("config.pbtxt"),
        r#"
        name: "echo_model"
        backend: "mock"
        max_batch_size: 4
        input [ { name: "input", data_type: TYPE_FP32, dims: [ 2 ] } ]
        output [ { name: "output", data_type: TYPE_FP32, dims: [ 2 ] } ]
        dynamic_batching { preferred_batch_size: [ 1, 2, 4 ] max_queue_delay_microseconds: 5000 }
        "#,
    )
    .unwrap();

    let metrics = Arc::new(MetricsRegistry::new());
    let shm = Arc::new(ShmRegistry::new(Some(Arc::clone(&metrics))));
    let mut backends: HashMap<String, Arc<dyn ExecutionBackend>> = HashMap::new();
    backends.insert("mock".to_string(), Arc::new(MockBackend::new()));

    let registry = Arc::new(
        ModelRegistry::load_repository_with_options(
            repo_dir.path(),
            backends,
            LoadConfigOptions { strict_config: true },
            ReloadStrategy::DrainThenLoad,
            Duration::from_secs(3),
            Arc::clone(&metrics),
        )
        .unwrap(),
    );

    let shutting_down = Arc::new(AtomicBool::new(false));

    // 启动真实 gRPC 监听
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming =
        tonic::transport::server::TcpIncoming::from_listener(listener, true, None).unwrap();
    let grpc_service = TritonGrpcService::new(
        Arc::clone(&registry),
        Arc::clone(&shm),
        "trident",
        "0.1.0",
        Arc::clone(&shutting_down),
    );
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let grpc_task = tokio::spawn(async move {
        Server::builder()
            .add_service(build_grpc_service(grpc_service, DEFAULT_MAX_GRPC_MESSAGE_BYTES))
            .serve_with_incoming_shutdown(incoming, async move {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });

    // 构建 HTTP v2 + /metrics 路由
    let http_app = build_http_router(
        HttpAppState {
            registry: Arc::clone(&registry),
            shm: Arc::clone(&shm),
            server_name: "trident".to_string(),
            server_version: "0.1.0".to_string(),
            shutting_down: Arc::clone(&shutting_down),
        },
        DEFAULT_MAX_GRPC_MESSAGE_BYTES,
    );

    let mut client = GrpcInferenceServiceClient::connect(format!("http://{}", addr))
        .await
        .unwrap();

    // ========== 1. System Shared Memory gRPC 全链路 ==========
    let shm_in = PosixShmBacking::create("in", 4096);
    let shm_out = PosixShmBacking::create("out", 4096);
    shm_in.write_f32s(0, &[7.25, -3.5]);

    client
        .system_shared_memory_register(SystemSharedMemoryRegisterRequest {
            name: "in_region".into(),
            key: shm_in.key.clone(),
            offset: 0,
            byte_size: 1024,
        })
        .await
        .unwrap();
    client
        .system_shared_memory_register(SystemSharedMemoryRegisterRequest {
            name: "out_region".into(),
            key: shm_out.key.clone(),
            offset: 64, // 验证非页对齐 offset 注册
            byte_size: 1024,
        })
        .await
        .unwrap();

    let status = client
        .system_shared_memory_status(SystemSharedMemoryStatusRequest { name: "".into() })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(status.regions.len(), 2);

    let mut in_params = HashMap::new();
    in_params.insert("shared_memory_region".into(), str_param("in_region"));
    in_params.insert("shared_memory_byte_size".into(), i64_param(8));
    in_params.insert("shared_memory_offset".into(), i64_param(0));

    let mut out_params = HashMap::new();
    out_params.insert("shared_memory_region".into(), str_param("out_region"));
    out_params.insert("shared_memory_byte_size".into(), i64_param(8));
    out_params.insert("shared_memory_offset".into(), i64_param(0));

    let shm_resp = client
        .model_infer(ModelInferRequest {
            model_name: "echo_model".into(),
            id: "shm-1".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![1, 2],
                parameters: in_params,
                contents: None,
            }],
            outputs: vec![InferRequestedOutputTensor {
                name: "output".into(),
                parameters: out_params,
            }],
            raw_input_contents: vec![],
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();

    // 输出写回 SHM 后，raw_output_contents 对应槽位必须为空字节
    assert!(shm_resp.raw_output_contents[0].is_empty());
    // out_region 注册时 offset=64，推理结果应精准落在 backing[64..72]
    assert_eq!(shm_out.read_f32s(64, 2), vec![7.25, -3.5]);

    // 越界 SHM 访问必须返回 INVALID_ARGUMENT
    let mut bad_out_params = HashMap::new();
    bad_out_params.insert("shared_memory_region".into(), str_param("out_region"));
    bad_out_params.insert("shared_memory_byte_size".into(), i64_param(2048));
    let oob_err = client
        .model_infer(ModelInferRequest {
            model_name: "echo_model".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![1, 2],
                ..Default::default()
            }],
            outputs: vec![InferRequestedOutputTensor {
                name: "output".into(),
                parameters: bad_out_params,
            }],
            raw_input_contents: vec![Bytes::from(vec![0u8; 8])],
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(oob_err.code(), Code::InvalidArgument);

    client
        .system_shared_memory_unregister(SystemSharedMemoryUnregisterRequest { name: "".into() })
        .await
        .unwrap();

    // ========== 2. 模型热加载、版本升级重载与卸载 ==========
    let idx = client
        .repository_index(RepositoryIndexRequest {
            repository_name: "".into(),
            ready: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(idx.models.len(), 1);

    // 运行期动态新增模型 hot_model 并加载
    let hot_dir = repo_dir.path().join("hot_model");
    fs::create_dir_all(hot_dir.join("1")).unwrap();
    fs::write(
        hot_dir.join("config.pbtxt"),
        r#"
        name: "hot_model"
        backend: "mock"
        max_batch_size: 2
        input [ { name: "input", data_type: TYPE_FP32, dims: [ 1 ] } ]
        output [ { name: "output", data_type: TYPE_FP32, dims: [ 1 ] } ]
        "#,
    )
    .unwrap();

    client
        .repository_model_load(RepositoryModelLoadRequest {
            repository_name: "".into(),
            model_name: "hot_model".into(),
            ..Default::default()
        })
        .await
        .unwrap();

    assert!(
        client
            .model_ready(ModelReadyRequest {
                name: "hot_model".into(),
                version: "".into(),
            })
            .await
            .unwrap()
            .into_inner()
            .ready
    );

    // 为 hot_model 新增版本 2 并热重载
    fs::create_dir_all(hot_dir.join("2")).unwrap();
    client
        .repository_model_load(RepositoryModelLoadRequest {
            repository_name: "".into(),
            model_name: "hot_model".into(),
            ..Default::default()
        })
        .await
        .unwrap();

    let hot_meta = client
        .model_metadata(ModelMetadataRequest {
            name: "hot_model".into(),
            version: "".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(hot_meta.versions, vec!["1", "2"]);

    // 卸载 hot_model
    client
        .repository_model_unload(RepositoryModelUnloadRequest {
            repository_name: "".into(),
            model_name: "hot_model".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        !client
            .model_ready(ModelReadyRequest {
                name: "hot_model".into(),
                version: "".into(),
            })
            .await
            .unwrap()
            .into_inner()
            .ready
    );

    // ========== 3. HTTP v2 JSON 推理 + Binary Extension 推理 + /metrics ==========
    let (status, _, _) = send_http_request(
        &http_app,
        HttpRequest::builder()
            .uri("/v2/health/ready")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // 3a. 标准 JSON 推理
    let json_req = serde_json::json!({
        "id": "http-json-1",
        "inputs": [{
            "name": "input",
            "shape": [1, 2],
            "datatype": "FP32",
            "data": [[4.5, 9.5]]
        }]
    });
    let (status, _, body) = send_http_request(
        &http_app,
        HttpRequest::builder()
            .method("POST")
            .uri("/v2/models/echo_model/infer")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&json_req).unwrap()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let parsed: JsonValue = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed["id"], "http-json-1");
    assert_eq!(parsed["outputs"][0]["data"], serde_json::json!([4.5, 9.5]));

    // 3b. Triton Binary Tensor Data Extension 推理
    let bin_header = serde_json::to_vec(&serde_json::json!({
        "id": "http-bin-1",
        "inputs": [{
            "name": "input",
            "shape": [1, 2],
            "datatype": "FP32",
            "parameters": { "binary_data_size": 8 }
        }],
        "outputs": [{
            "name": "output",
            "parameters": { "binary_data": true }
        }]
    }))
    .unwrap();
    let mut bin_body = BytesMut::with_capacity(bin_header.len() + 8);
    bin_body.extend_from_slice(&bin_header);
    bin_body.extend_from_slice(&12.5_f32.to_le_bytes());
    bin_body.extend_from_slice(&(-6.25_f32).to_le_bytes());

    let (status, resp_headers, resp_body) = send_http_request(
        &http_app,
        HttpRequest::builder()
            .method("POST")
            .uri("/v2/models/echo_model/infer")
            .header("inference-header-content-length", bin_header.len().to_string())
            .body(Body::from(bin_body.freeze()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp_header_len: usize = resp_headers
        .get("inference-header-content-length")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    let resp_meta: JsonValue = serde_json::from_slice(&resp_body[..resp_header_len]).unwrap();
    assert_eq!(resp_meta["outputs"][0]["parameters"]["binary_data_size"], 8);
    let raw_floats: Vec<f32> = resp_body[resp_header_len..]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    assert_eq!(raw_floats, vec![12.5, -6.25]);

    // 3c. 验证 Prometheus /metrics 指标内容
    let (status, _, metrics_body) = send_http_request(
        &http_app,
        HttpRequest::builder()
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let metrics_text = std::str::from_utf8(&metrics_body).unwrap();
    assert!(metrics_text.contains(
        "trident_infer_requests_total{model=\"echo_model\",version=\"1\",protocol=\"grpc\",status=\"ok\"} 1"
    ));
    assert!(metrics_text.contains(
        "trident_infer_requests_total{model=\"echo_model\",version=\"1\",protocol=\"http\",status=\"ok\"} 2"
    ));
    assert!(metrics_text.contains("trident_model_ready{model=\"echo_model\",version=\"1\"} 1"));
    assert!(metrics_text.contains("trident_infer_batch_size_count{model=\"echo_model\",version=\"1\"} 3"));
    assert!(metrics_text.contains("trident_shm_regions_active 0"));

    // 优雅收尾
    let _ = shutdown_tx.send(());
    let _ = grpc_task.await;
    registry.shutdown_all(Duration::from_secs(3)).await;
}
