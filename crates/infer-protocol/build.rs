use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 若宿主机未预装 protoc，自动回退到 vendored protoc，保证开发机与 CI 零外部依赖编译
    if std::env::var_os("PROTOC").is_none() {
        let protoc_path = protoc_bin_vendored::protoc_bin_path()?;
        std::env::set_var("PROTOC", protoc_path);
    }

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let proto_dir = manifest_dir.join("../../proto");
    let proto_file = proto_dir.join("grpc_service.proto");

    println!("cargo:rerun-if-changed={}", proto_file.display());

    tonic_build::configure()
        // 将 raw_input_contents / raw_output_contents 直接生成为 bytes::Bytes，避免协议层多余 Vec 拷贝
        .bytes([
            ".inference.ModelInferRequest.raw_input_contents",
            ".inference.ModelInferResponse.raw_output_contents",
        ])
        .compile_protos(&[proto_file], &[proto_dir])?;

    Ok(())
}
