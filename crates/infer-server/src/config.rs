use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use infer_protocol::DEFAULT_MAX_GRPC_MESSAGE_BYTES;
use infer_registry::ReloadStrategy;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliReloadStrategy {
    /// 先摘流卸载旧版本释放显存再加载新版本（显存紧张时推荐）
    DrainThenLoad,
    /// 先加载新版本再原子切换并排空旧版本（需双份权重显存）
    Swap,
}

impl From<CliReloadStrategy> for ReloadStrategy {
    fn from(value: CliReloadStrategy) -> Self {
        match value {
            CliReloadStrategy::DrainThenLoad => ReloadStrategy::DrainThenLoad,
            CliReloadStrategy::Swap => ReloadStrategy::Swap,
        }
    }
}

/// `trident` 启动参数（支持 CLI 与环境变量）
#[derive(Debug, Clone, Parser)]
#[command(
    name = "trident",
    version,
    about = "Trident — Triton v2 compatible Rust inference server"
)]
pub struct ServerConfig {
    /// 模型仓库根目录（Triton 目录规范）
    #[arg(long, env = "TRIDENT_MODEL_REPOSITORY")]
    pub model_repository: PathBuf,

    /// gRPC 监听地址
    #[arg(long, env = "TRIDENT_GRPC_ADDR", default_value = "0.0.0.0:8001")]
    pub grpc_addr: SocketAddr,

    /// HTTP/REST v2 与 Prometheus `/metrics` 监听地址
    #[arg(long, env = "TRIDENT_HTTP_ADDR", default_value = "0.0.0.0:8000")]
    pub http_addr: SocketAddr,

    /// gRPC / HTTP 单消息解码/编码最大字节数（默认 64 MiB）
    #[arg(
        long,
        env = "TRIDENT_MAX_GRPC_MESSAGE_BYTES",
        default_value_t = DEFAULT_MAX_GRPC_MESSAGE_BYTES
    )]
    pub max_grpc_message_bytes: usize,

    /// 热加载显存策略
    #[arg(
        long,
        env = "TRIDENT_RELOAD_STRATEGY",
        value_enum,
        default_value_t = CliReloadStrategy::DrainThenLoad
    )]
    pub reload_strategy: CliReloadStrategy,

    /// 优雅停机等待在途批次完成的最长时间（秒）
    #[arg(long, env = "TRIDENT_GRACEFUL_TIMEOUT_SECS", default_value_t = 30)]
    pub graceful_timeout_secs: u64,

    /// 严格配置模式：遇到未支持的 config.pbtxt 字段直接拒绝启动
    #[arg(long, env = "TRIDENT_STRICT_CONFIG", default_value_t = false)]
    pub strict_config: bool,
}
