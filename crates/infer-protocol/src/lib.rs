#[allow(clippy::result_large_err)]
pub mod pb {
    tonic::include_proto!("inference");
}

pub mod grpc;
pub mod http;
pub mod shm;
pub mod timeout;
pub mod validate;

pub use grpc::{build_grpc_service, TritonGrpcService, DEFAULT_MAX_GRPC_MESSAGE_BYTES};
pub use http::{build_http_router, HttpAppState};
pub use shm::{ShmRegion, ShmRegionInfo, ShmRegistry};
