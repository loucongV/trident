mod config;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use infer_backend_mock::MockBackend;
use infer_config::LoadConfigOptions;
use infer_core::{ExecutionBackend, MetricsRegistry};
use infer_protocol::{
    build_grpc_service, build_http_router, HttpAppState, ShmRegistry, TritonGrpcService,
};
use infer_registry::ModelRegistry;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tonic::transport::Server;
use tracing::{error, info};

use crate::config::ServerConfig;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_tracing();

    let cfg = ServerConfig::parse();
    let graceful_timeout = Duration::from_secs(cfg.graceful_timeout_secs);

    info!(
        grpc_addr = %cfg.grpc_addr,
        http_addr = %cfg.http_addr,
        model_repository = %cfg.model_repository.display(),
        max_grpc_message_bytes = cfg.max_grpc_message_bytes,
        reload_strategy = ?cfg.reload_strategy,
        strict_config = cfg.strict_config,
        "starting trident"
    );

    let metrics = Arc::new(MetricsRegistry::new());
    let shm = Arc::new(ShmRegistry::new(Some(Arc::clone(&metrics))));
    let backends = build_backends();
    let registry = Arc::new(ModelRegistry::load_repository_with_options(
        &cfg.model_repository,
        backends,
        LoadConfigOptions {
            strict_config: cfg.strict_config,
        },
        cfg.reload_strategy.into(),
        graceful_timeout,
        Arc::clone(&metrics),
    )?);

    let shutting_down = Arc::new(AtomicBool::new(false));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    // 绑定 HTTP 监听器（若端口冲突，先等待模型工作线程优雅退出再返回错误，避免底层 C++ 运行时析构竞争）
    let http_listener = match TcpListener::bind(cfg.http_addr).await {
        Ok(l) => l,
        Err(err) => {
            registry.shutdown_all(graceful_timeout).await;
            return Err(err.into());
        }
    };
    let http_router = build_http_router(
        HttpAppState {
            registry: Arc::clone(&registry),
            shm: Arc::clone(&shm),
            server_name: "trident".to_string(),
            server_version: env!("CARGO_PKG_VERSION").to_string(),
            shutting_down: Arc::clone(&shutting_down),
        },
        cfg.max_grpc_message_bytes,
    );

    let grpc_service = TritonGrpcService::new(
        Arc::clone(&registry),
        Arc::clone(&shm),
        "trident",
        env!("CARGO_PKG_VERSION"),
        Arc::clone(&shutting_down),
    );

    let mut grpc_shutdown_rx = shutdown_rx.clone();
    let mut http_shutdown_rx = shutdown_rx;

    // 统一监听 SIGTERM / Ctrl-C，收到后立刻标记 unready 摘流并广播给 gRPC + HTTP 服务端
    let signal_flag = Arc::clone(&shutting_down);
    let signal_task = tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        info!("received shutdown signal, marking server unready and draining");
        signal_flag.store(true, Ordering::Release);
        let _ = shutdown_tx.send(true);
    });

    info!(
        grpc_addr = %cfg.grpc_addr,
        http_addr = %cfg.http_addr,
        "Trident v2 gRPC + HTTP/Metrics servers listening"
    );

    // 调大 HTTP/2 初始流控窗口与单帧上限并开启 TCP_NODELAY（注意：不能同时开 http2_adaptive_window，
    // 否则 hyper 会把初始窗口重置回 64 KiB，导致 MB 级张量反复等待 WINDOW_UPDATE）
    let grpc_fut = Server::builder()
        .tcp_nodelay(true)
        .http2_adaptive_window(Some(false))
        .initial_connection_window_size(Some(32 * 1024 * 1024))
        .initial_stream_window_size(Some(16 * 1024 * 1024))
        .max_frame_size(Some(1024 * 1024))
        .add_service(build_grpc_service(grpc_service, cfg.max_grpc_message_bytes))
        .serve_with_shutdown(cfg.grpc_addr, async move {
            let _ = grpc_shutdown_rx.wait_for(|&v| v).await;
        });

    // 开启 TCP_NODELAY，避免 HTTP/1.1 Keep-Alive 小包推理响应触发 40ms Nagle 延迟
    let http_fut = axum::serve(http_listener, http_router)
        .tcp_nodelay(true)
        .with_graceful_shutdown(async move {
            let _ = http_shutdown_rx.wait_for(|&v| v).await;
        });

    let (grpc_res, http_res) = tokio::join!(grpc_fut, http_fut);
    signal_task.abort();

    if let Err(err) = grpc_res {
        error!(error = %err, "gRPC server exited with error");
    }
    if let Err(err) = http_res {
        error!(error = %err, "HTTP server exited with error");
    }

    registry.shutdown_all(graceful_timeout).await;
    let _ = shm.unregister("");
    info!("trident exited cleanly");
    Ok(())
}

fn build_backends() -> HashMap<String, Arc<dyn ExecutionBackend>> {
    let mut map: HashMap<String, Arc<dyn ExecutionBackend>> = HashMap::new();
    map.insert("mock".to_string(), Arc::new(MockBackend::new()));
    // 昇腾后端采用运行期 dlopen("libascendcl.so") 懒加载，仅在存在 backend="ascend" 模型时初始化
    map.insert(
        "ascend".to_string(),
        Arc::new(infer_backend_ascend::AscendBackend::new()),
    );
    // TensorRT 后端采用运行期 dlopen("libtrident_trt_shim.so") 懒加载，同时兼容 Triton 标准 platform="tensorrt_plan"
    let trt: Arc<dyn ExecutionBackend> = Arc::new(infer_backend_trt::TrtBackend::new());
    map.insert("tensorrt".to_string(), Arc::clone(&trt));
    map.insert("trt".to_string(), Arc::clone(&trt));
    map.insert("tensorrt_plan".to_string(), trt);
    // ONNX Runtime 后端采用运行期 dlopen("libonnxruntime.so") 懒加载（纯 C API，覆盖 CUDA/TRT/ROCm/MIGraphX/CANN/OpenVINO/CPU/Custom EP）
    let ort: Arc<dyn ExecutionBackend> = Arc::new(infer_backend_ort::OrtBackend::new());
    map.insert("onnxruntime".to_string(), Arc::clone(&ort));
    map.insert("ort".to_string(), Arc::clone(&ort));
    map.insert("onnxruntime_onnx".to_string(), ort);
    map
}

fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .init();
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
