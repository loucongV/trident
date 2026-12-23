use thiserror::Error;

/// 推理服务核心错误枚举，在协议层精确映射至 gRPC Status Code
#[derive(Debug, Error)]
pub enum InferError {
    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("model not ready: {0}")]
    ModelNotReady(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("queue full for model {0}")]
    QueueFull(String),

    #[error("request expired before execution")]
    DeadlineExceeded,

    #[error("backend execution failed (recoverable={recoverable}): {message}")]
    Backend {
        message: String,
        /// `false` 表示底层流/上下文可能已损坏，触发 Worker 在同线程调用 `reset_on_thread`
        recoverable: bool,
    },

    #[error("internal error: {0}")]
    Internal(String),
}
