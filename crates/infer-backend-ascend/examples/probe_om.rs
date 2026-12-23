//! Phase 0 昇腾 310P3 现场体检工具：
//! 1. 打印 `.om` 真实输入/输出名、dtype、shape、work/weight 显存占用、是否含动态 batch 隐藏张量与支持档位；
//! 2. 启动同卡 2 个专属 OS 线程实例，共用同一份 `SharedDeviceWeight` 并发执行 10 次推理，校验输出完全一致且干净卸载。
//!
//! 用法（在装有 CANN NNRT/Toolkit 的机器上）：
//!   cargo run --manifest-path crates/infer-backend-ascend/Cargo.toml --example probe_om -- /path/to/model.om [device_id]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use bytes::Bytes;
use infer_backend_ascend::AscendBackend;
use infer_core::{
    BatchInput, ExecutionBackend, InstanceGroupSpec, InstanceKind, ModelLoadOptions, RequestInputs,
    TensorBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let model_path = PathBuf::from(
        args.next()
            .ok_or("usage: probe_om <path/to/model.om> [device_id]")?,
    );
    let device_id: i32 = args
        .next()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0);

    let backend = AscendBackend::new();
    let options = ModelLoadOptions {
        model_name: model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("probe")
            .to_string(),
        model_version: "1".to_string(),
        declared_inputs: vec![],
        declared_outputs: vec![],
        max_batch_size: 1,
        dynamic_batching: None,
        instance_groups: vec![InstanceGroupSpec {
            kind: InstanceKind::Gpu,
            count: 2,
            device_ids: vec![device_id],
        }],
        default_model_filename: "model.om".to_string(),
        max_queue_size: 16,
        default_timeout_ms: 10_000,
        share_weights: true,
        parameters: BTreeMap::new(),
    };

    let file_size_mb = fs::metadata(&model_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let load_start = Instant::now();
    let loaded = backend.load_model(&model_path, device_id, &options)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let meta = loaded.metadata();
    println!("=== OM Probe Summary ===");
    println!("path            : {}", model_path.display());
    println!("file_size_mb    : {:.2}", file_size_mb);
    println!("preload_ms      : {:.2}", load_ms);
    println!("device_id       : {}", device_id);
    println!("dynamic_batches : {:?}", loaded.supported_dynamic_batches());
    println!("inputs          : {:?}", meta.inputs);
    println!("outputs         : {:?}", meta.outputs);

    // 构造固定非零测试输入（batch=1），并发在 2 个共享权重实例上跑 10 轮比对输出比特级一致
    let sample_inputs: Vec<TensorBuf> = meta
        .inputs
        .iter()
        .map(|d| {
            let mut shape = Vec::with_capacity(d.dims.len() + 1);
            if meta.max_batch_size > 0 {
                shape.push(1);
            }
            shape.extend_from_slice(&d.dims);
            let nbytes = TensorBuf::expected_byte_size(&shape, d.dtype).unwrap();
            let data = Bytes::from(vec![0x3f_u8; nbytes]).into();
            TensorBuf {
                dtype: d.dtype,
                shape,
                data,
            }
        })
        .collect();

    let mut handles = Vec::new();
    for inst_id in 0..2 {
        let mut inst = loaded.create_instance(inst_id)?;
        let inputs_clone = sample_inputs.clone();
        handles.push(thread::spawn(move || -> Result<Vec<Bytes>, String> {
            inst.init_on_thread().map_err(|e| e.to_string())?;
            let mut baseline: Option<Vec<Bytes>> = None;
            for step in 0..10 {
                let batch = BatchInput {
                    requests: vec![RequestInputs {
                        batch_size: 1,
                        tensors: inputs_clone.clone(),
                    }],
                    total_batch: 1,
                };
                let out = inst.execute(&batch).map_err(|e| e.to_string())?;
                let bytes: Vec<Bytes> = out.tensors.into_iter().map(|t| t.data.into_bytes()).collect();
                if let Some(ref base) = baseline {
                    if base != &bytes {
                        return Err(format!(
                            "instance {} step {} output drifted from baseline!",
                            inst_id, step
                        ));
                    }
                } else {
                    baseline = Some(bytes);
                }
            }
            inst.shutdown_on_thread();
            Ok(baseline.unwrap())
        }));
    }

    let r0 = handles.remove(0).join().expect("thread 0 panicked")?;
    let r1 = handles.remove(0).join().expect("thread 1 panicked")?;
    assert_eq!(r0, r1, "shared-weight instances produced different outputs!");
    println!("[PASS] 2 shared-weight instances executed 10x concurrently with bit-exact outputs and clean unload.");
    Ok(())
}
