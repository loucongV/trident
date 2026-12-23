use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use infer_backend_mock::MockBackend;
use infer_config::LoadConfigOptions;
use infer_core::ExecutionBackend;
use infer_protocol::pb::grpc_inference_service_client::GrpcInferenceServiceClient;
use infer_protocol::pb::model_infer_request::{InferInputTensor, InferRequestedOutputTensor};
use infer_protocol::pb::{
    ModelConfigRequest, ModelInferRequest, ModelMetadataRequest, ModelReadyRequest,
    ServerLiveRequest, ServerMetadataRequest, ServerReadyRequest,
};
use infer_protocol::{
    build_grpc_service, ShmRegistry, TritonGrpcService, DEFAULT_MAX_GRPC_MESSAGE_BYTES,
};
use infer_registry::ModelRegistry;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tonic::transport::Server;
use tonic::Code;

struct TestServer {
    addr: SocketAddr,
    mock_backend: Arc<MockBackend>,
    registry: Arc<ModelRegistry>,
    shutting_down: Arc<AtomicBool>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    server_task: Option<tokio::task::JoinHandle<()>>,
    _repo_dir: TempDir,
}

impl TestServer {
    async fn start() -> Self {
        let repo_dir = tempfile::tempdir().unwrap();

        // 模型 1：支持 Dynamic Batching (batch 1..2) + 同卡 2 实例（验证权重共享仅 load 一次）
        let aigc_dir = repo_dir.path().join("aigc_maxvit");
        fs::create_dir_all(aigc_dir.join("1")).unwrap();
        fs::write(
            aigc_dir.join("config.pbtxt"),
            r#"
            name: "aigc_maxvit"
            backend: "mock"
            max_batch_size: 2
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 2 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 1 ] } ]
            dynamic_batching {
              preferred_batch_size: [ 1, 2 ]
              max_queue_delay_microseconds: 30000
            }
            instance_group [ { count: 2, kind: KIND_GPU, gpus: [ 0 ] } ]
            parameters: { key: "mock_delay_ms" value: { string_value: "10" } }
            "#,
        )
        .unwrap();

        // 模型 2：多输出模型（模拟 RetinaFace 4 输出 + 按需输出过滤）
        let face_dir = repo_dir.path().join("face_detect");
        fs::create_dir_all(face_dir.join("1")).unwrap();
        fs::create_dir_all(face_dir.join("2")).unwrap();
        fs::write(
            face_dir.join("config.pbtxt"),
            r#"
            name: "face_detect"
            backend: "mock"
            max_batch_size: 4
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 4 ] } ]
            output [
              { name: "output", data_type: TYPE_FP32, dims: [ 2 ] },
              { name: "output2", data_type: TYPE_FP32, dims: [ 1 ] },
              { name: "output3", data_type: TYPE_FP32, dims: [ 2 ] },
              { name: "output4", data_type: TYPE_INT64, dims: [ 1 ] }
            ]
            "#,
        )
        .unwrap();

        // 模型 3：max_batch_size = 0 无 batch 维度模型
        let nobatch_dir = repo_dir.path().join("no_batch_model");
        fs::create_dir_all(nobatch_dir.join("1")).unwrap();
        fs::write(
            nobatch_dir.join("config.pbtxt"),
            r#"
            name: "no_batch_model"
            backend: "mock"
            max_batch_size: 0
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 3 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 3 ] } ]
            "#,
        )
        .unwrap();

        // 模型 4：Batch Size Marker（端到端验证两条并发 gRPC 请求确实在后端攒成 total_batch=2）
        let batch_marker_dir = repo_dir.path().join("batch_marker");
        fs::create_dir_all(batch_marker_dir.join("1")).unwrap();
        fs::write(
            batch_marker_dir.join("config.pbtxt"),
            r#"
            name: "batch_marker"
            backend: "mock"
            max_batch_size: 2
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 1 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 1 ] } ]
            dynamic_batching {
              preferred_batch_size: [ 1, 2 ]
              max_queue_delay_microseconds: 40000
            }
            instance_group [ { count: 1, kind: KIND_GPU, gpus: [ 0 ] } ]
            parameters: { key: "mock_mode" value: { string_value: "batch_size_marker" } }
            parameters: { key: "mock_delay_ms" value: { string_value: "25" } }
            "#,
        )
        .unwrap();

        // 模型 5：服务端默认超时小于执行耗时，验证精确返回 DEADLINE_EXCEEDED
        let slow_dir = repo_dir.path().join("slow_timeout");
        fs::create_dir_all(slow_dir.join("1")).unwrap();
        fs::write(
            slow_dir.join("config.pbtxt"),
            r#"
            name: "slow_timeout"
            backend: "mock"
            max_batch_size: 1
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 1 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 1 ] } ]
            parameters: { key: "mock_delay_ms" value: { string_value: "60" } }
            parameters: { key: "default_timeout_ms" value: { string_value: "10" } }
            "#,
        )
        .unwrap();

        let mock_backend = Arc::new(MockBackend::new());
        let mut backends: HashMap<String, Arc<dyn ExecutionBackend>> = HashMap::new();
        backends.insert(
            "mock".to_string(),
            Arc::clone(&mock_backend) as Arc<dyn ExecutionBackend>,
        );

        let registry = Arc::new(
            ModelRegistry::load_repository(
                repo_dir.path(),
                &backends,
                &LoadConfigOptions { strict_config: true },
            )
            .unwrap(),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let incoming = tokio_stream_from_listener(listener);

        let shutting_down = Arc::new(AtomicBool::new(false));
        let shm = Arc::new(ShmRegistry::new(Some(Arc::clone(registry.metrics()))));
        let service = TritonGrpcService::new(
            Arc::clone(&registry),
            shm,
            "trident",
            "0.1.0",
            Arc::clone(&shutting_down),
        );

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let flag_clone = Arc::clone(&shutting_down);
        let server_task = tokio::spawn(async move {
            Server::builder()
                .add_service(build_grpc_service(service, DEFAULT_MAX_GRPC_MESSAGE_BYTES))
                .serve_with_incoming_shutdown(incoming, async move {
                    let _ = shutdown_rx.await;
                    flag_clone.store(true, Ordering::Release);
                })
                .await
                .unwrap();
        });

        Self {
            addr,
            mock_backend,
            registry,
            shutting_down,
            shutdown_tx: Some(shutdown_tx),
            server_task: Some(server_task),
            _repo_dir: repo_dir,
        }
    }

    async fn client(&self) -> GrpcInferenceServiceClient<tonic::transport::Channel> {
        GrpcInferenceServiceClient::connect(format!("http://{}", self.addr))
            .await
            .unwrap()
            .max_decoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_BYTES)
            .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_BYTES)
    }

    async fn stop(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(task) = self.server_task.take() {
            let _ = task.await;
        }
        self.registry.shutdown_all(Duration::from_secs(3)).await;
    }
}

fn tokio_stream_from_listener(
    listener: TcpListener,
) -> tonic::transport::server::TcpIncoming {
    tonic::transport::server::TcpIncoming::from_listener(listener, true, None).unwrap()
}

fn encode_f32s(vals: &[f32]) -> Bytes {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Bytes::from(out)
}

fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

#[tokio::test]
async fn triton_v2_all_7_rpcs_dynamic_batching_and_shared_weight_load() {
    let srv = TestServer::start().await;

    // 断言同卡多实例权重共享：aigc(1次,2实例) + face_detect(v1+v2共2次) + no_batch(1次) + batch_marker(1次) + slow_timeout(1次) = 6次
    assert_eq!(srv.mock_backend.load_count(), 6);

    let mut client = srv.client().await;

    // 1. ServerLive / ServerReady / ServerMetadata
    assert!(client.server_live(ServerLiveRequest {}).await.unwrap().into_inner().live);
    assert!(client.server_ready(ServerReadyRequest {}).await.unwrap().into_inner().ready);
    let sm = client
        .server_metadata(ServerMetadataRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(sm.name, "trident");

    // 2. ModelReady / ModelMetadata / ModelConfig
    assert!(
        client
            .model_ready(ModelReadyRequest {
                name: "aigc_maxvit".into(),
                version: "".into(),
            })
            .await
            .unwrap()
            .into_inner()
            .ready
    );
    assert!(
        !client
            .model_ready(ModelReadyRequest {
                name: "not_exists".into(),
                version: "".into(),
            })
            .await
            .unwrap()
            .into_inner()
            .ready
    );

    let meta = client
        .model_metadata(ModelMetadataRequest {
            name: "aigc_maxvit".into(),
            version: "".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(meta.inputs[0].shape, vec![-1, 2]);
    assert_eq!(meta.outputs[0].shape, vec![-1, 1]);

    let cfg = client
        .model_config(ModelConfigRequest {
            name: "aigc_maxvit".into(),
            version: "".into(),
        })
        .await
        .unwrap()
        .into_inner()
        .config
        .unwrap();
    assert_eq!(cfg.max_batch_size, 2);
    assert_eq!(cfg.backend, "mock");

    // 3. 并发两条请求命中 Dynamic Batching 且按各自输入特征精准拆包
    let mut c1 = srv.client().await;
    let mut c2 = srv.client().await;
    let req1 = ModelInferRequest {
        model_name: "aigc_maxvit".into(),
        id: "req-1".into(),
        inputs: vec![InferInputTensor {
            name: "input".into(),
            datatype: "FP32".into(),
            shape: vec![1, 2],
            ..Default::default()
        }],
        outputs: vec![InferRequestedOutputTensor {
            name: "output".into(),
            ..Default::default()
        }],
        raw_input_contents: vec![encode_f32s(&[10.0, 0.0])],
        ..Default::default()
    };
    let req2 = ModelInferRequest {
        model_name: "aigc_maxvit".into(),
        id: "req-2".into(),
        inputs: vec![InferInputTensor {
            name: "input".into(),
            datatype: "FP32".into(),
            shape: vec![1, 2],
            ..Default::default()
        }],
        outputs: vec![InferRequestedOutputTensor {
            name: "output".into(),
            ..Default::default()
        }],
        raw_input_contents: vec![encode_f32s(&[25.0, 0.0])],
        ..Default::default()
    };

    let (r1, r2) = tokio::join!(c1.model_infer(req1), c2.model_infer(req2));
    let r1 = r1.unwrap().into_inner();
    let r2 = r2.unwrap().into_inner();
    assert_eq!(r1.id, "req-1");
    assert_eq!(decode_f32s(&r1.raw_output_contents[0]), vec![10.0]);
    assert_eq!(r2.id, "req-2");
    assert_eq!(decode_f32s(&r2.raw_output_contents[0]), vec![25.0]);

    // 4. 多版本路由（默认最新版本 2）与部分输出过滤
    let face_resp = client
        .model_infer(ModelInferRequest {
            model_name: "face_detect".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![2, 4],
                ..Default::default()
            }],
            outputs: vec![
                InferRequestedOutputTensor {
                    name: "output4".into(),
                    ..Default::default()
                },
                InferRequestedOutputTensor {
                    name: "output2".into(),
                    ..Default::default()
                },
            ],
            raw_input_contents: vec![encode_f32s(&[1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0])],
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(face_resp.model_version, "2");
    assert_eq!(face_resp.outputs.len(), 2);
    assert_eq!(face_resp.outputs[0].name, "output4");
    assert_eq!(face_resp.outputs[0].datatype, "INT64");
    assert_eq!(face_resp.outputs[1].name, "output2");

    // 5. max_batch_size == 0 精确维度回显与非法输入错误码校验
    let nobatch_resp = client
        .model_infer(ModelInferRequest {
            model_name: "no_batch_model".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![3],
                ..Default::default()
            }],
            raw_input_contents: vec![encode_f32s(&[3.5, 4.5, 5.5])],
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        decode_f32s(&nobatch_resp.raw_output_contents[0]),
        vec![3.5, 4.5, 5.5]
    );

    // Batch 超出 max_batch_size 返回 INVALID_ARGUMENT
    let err = client
        .model_infer(ModelInferRequest {
            model_name: "aigc_maxvit".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![3, 2],
                ..Default::default()
            }],
            raw_input_contents: vec![encode_f32s(&[0.0; 6])],
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);

    // 6. 端到端验证 Dynamic Batching 实际攒成 batch=2 + grpc-timeout 超时透传
    let mut b1 = srv.client().await;
    let mut b2 = srv.client().await;
    let bm_req = ModelInferRequest {
        model_name: "batch_marker".into(),
        inputs: vec![InferInputTensor {
            name: "input".into(),
            datatype: "FP32".into(),
            shape: vec![1, 1],
            ..Default::default()
        }],
        raw_input_contents: vec![encode_f32s(&[1.0])],
        ..Default::default()
    };
    let (br1, br2) = tokio::join!(b1.model_infer(bm_req.clone()), b2.model_infer(bm_req.clone()));
    assert_eq!(decode_f32s(&br1.unwrap().into_inner().raw_output_contents[0]), vec![2.0]);
    assert_eq!(decode_f32s(&br2.unwrap().into_inner().raw_output_contents[0]), vec![2.0]);

    // 模型默认超时触发服务端主动返回 DEADLINE_EXCEEDED
    let slow_err = client
        .model_infer(ModelInferRequest {
            model_name: "slow_timeout".into(),
            inputs: vec![InferInputTensor {
                name: "input".into(),
                datatype: "FP32".into(),
                shape: vec![1, 1],
                ..Default::default()
            }],
            raw_input_contents: vec![encode_f32s(&[1.0])],
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(slow_err.code(), Code::DeadlineExceeded);

    // 客户端带短 grpc-timeout 时快速中止，不挂起等待后端完成
    let mut short_timeout_req = tonic::Request::new(bm_req);
    short_timeout_req.set_timeout(Duration::from_millis(5));
    let timeout_err = client.model_infer(short_timeout_req).await.unwrap_err();
    assert!(matches!(
        timeout_err.code(),
        Code::DeadlineExceeded | Code::Cancelled
    ));

    // 标记摘流后 ServerReady 立刻返回 false
    srv.shutting_down.store(true, Ordering::Release);
    assert!(!client.server_ready(ServerReadyRequest {}).await.unwrap().into_inner().ready);

    srv.stop().await;
}
