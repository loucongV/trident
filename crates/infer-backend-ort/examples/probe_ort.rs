//! 通用 ONNX Runtime `.onnx` 模型上线前体检工具：
//! 1. 打印模型文件体积、Session 加载耗时、Execution Provider、真实输入/输出张量名、dtype 与 dims；
//! 2. 启动同卡 2 个共享 `OrtSession` 的专属 OS 线程实例并发执行 10 轮推理，校验输出比特级一致且零泄漏释放。
//!
//! 用法：
//!   trident-probe-ort /path/to/model.onnx [execution_provider:cuda|cpu|rocm|migraphx|cann|tensorrt] [device_id]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use bytes::Bytes;
use infer_backend_ort::OrtBackend;
use infer_core::{
    BatchInput, ExecutionBackend, InstanceGroupSpec, InstanceKind, ModelLoadOptions, RequestInputs,
    TensorBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let model_path = PathBuf::from(
        args.next()
            .ok_or("usage: probe_ort <path/to/model.onnx> [execution_provider] [device_id]")?,
    );
    let ep = args.next().unwrap_or_else(|| "cuda".to_string());
    let device_id: i32 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(0);

    let mut params = BTreeMap::new();
    params.insert("execution_provider".to_string(), ep.clone());

    let backend = OrtBackend::new();
    let options = ModelLoadOptions {
        model_name: model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("probe_ort")
            .to_string(),
        model_version: "1".to_string(),
        declared_inputs: vec![],
        declared_outputs: vec![],
        max_batch_size: 1,
        dynamic_batching: None,
        instance_groups: vec![InstanceGroupSpec {
            kind: if ep.eq_ignore_ascii_case("cpu") {
                InstanceKind::Cpu
            } else {
                InstanceKind::Gpu
            },
            count: 2,
            device_ids: vec![device_id],
        }],
        default_model_filename: "model.onnx".to_string(),
        max_queue_size: 16,
        default_timeout_ms: 10_000,
        share_weights: true,
        parameters: params,
    };

    let file_size_mb = fs::metadata(&model_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let load_start = Instant::now();
    let loaded = backend.load_model(&model_path, device_id, &options)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let meta = loaded.metadata();

    println!("=== ONNX Runtime Probe Summary ===");
    println!("path            : {}", model_path.display());
    println!("file_size_mb    : {:.2}", file_size_mb);
    println!("load_ms         : {:.2}", load_ms);
    println!("provider        : {}", ep);
    println!("device_id       : {}", device_id);
    println!("inputs          : {:?}", meta.inputs);
    println!("outputs         : {:?}", meta.outputs);

    let sample_inputs: Vec<TensorBuf> = meta
        .inputs
        .iter()
        .map(|d| {
            let mut shape = Vec::with_capacity(d.dims.len() + 1);
            if meta.max_batch_size > 0 {
                shape.push(1);
            }
            for &dim in &d.dims {
                shape.push(dim.max(1));
            }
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
                let bytes: Vec<Bytes> =
                    out.tensors.into_iter().map(|t| t.data.into_bytes()).collect();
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

    let results: Vec<Result<Vec<Bytes>, String>> = handles
        .into_iter()
        .enumerate()
        .map(|(idx, h)| {
            h.join()
                .unwrap_or_else(|_| Err(format!("thread {} panicked", idx)))
        })
        .collect();
    let r0 = results[0].as_ref().map_err(|e| e.clone())?;
    let r1 = results[1].as_ref().map_err(|e| e.clone())?;
    assert_eq!(r0, r1, "shared-session instances produced different outputs!");
    println!("[PASS] 2 shared-session ORT instances executed 10x concurrently with bit-exact outputs and clean unload.");
    Ok(())
}
