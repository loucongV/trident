use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use infer_core::{
    InferError, InstanceGroupSpec, InstanceKind, ModelLoadOptions, ModelWarmupSpec,
};

use crate::pbtxt::{parse_bool_param, parse_model_config_pbtxt, ParsedModelConfig};

const DEFAULT_MAX_QUEUE_SIZE: usize = 64;
const DEFAULT_TIMEOUT_MS: u64 = 30_000;

/// 仓库扫描选项
#[derive(Debug, Clone, Default)]
pub struct LoadConfigOptions {
    /// 为 `true` 时，遇到未支持的 `config.pbtxt` 字段直接失败
    pub strict_config: bool,
}

/// 单个模型版本号条目
#[derive(Debug, Clone)]
pub struct ModelVersionEntry {
    pub version: String,
    pub model_file: PathBuf,
}

/// 从 `model_repository` 扫描并校验通过的模型定义
#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub name: String,
    pub backend: String,
    pub model_dir: PathBuf,
    pub versions: Vec<ModelVersionEntry>,
    pub model_warmup: Vec<ModelWarmupSpec>,
    pub load_options: ModelLoadOptions,
}

/// 扫描 Triton 风格的 `model_repository` 目录并返回所有已校验的模型条目
pub fn discover_model_repository(
    repo_dir: &Path,
    options: &LoadConfigOptions,
) -> Result<Vec<DiscoveredModel>, InferError> {
    if !repo_dir.exists() || !repo_dir.is_dir() {
        return Err(InferError::InvalidConfig(format!(
            "model repository '{}' does not exist or is not a directory",
            repo_dir.display()
        )));
    }

    let mut entries: Vec<PathBuf> = fs::read_dir(repo_dir)
        .map_err(|e| {
            InferError::InvalidConfig(format!(
                "failed to read model repository '{}': {}",
                repo_dir.display(),
                e
            ))
        })?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();

    let mut models = Vec::new();
    for model_dir in entries {
        let dir_name = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                InferError::InvalidConfig(format!(
                    "non-UTF8 model directory '{}'",
                    model_dir.display()
                ))
            })?;
        // 忽略隐藏目录（如 .git）
        if dir_name.starts_with('.') {
            continue;
        }

        models.push(load_single_model_dir(dir_name, &model_dir, options)?);
    }

    Ok(models)
}

/// 按模型名称单独扫描并校验仓库中的单个模型目录（用于热加载）
pub fn discover_single_model(
    repo_dir: &Path,
    model_name: &str,
    options: &LoadConfigOptions,
) -> Result<DiscoveredModel, InferError> {
    if model_name.is_empty()
        || model_name.contains('/')
        || model_name.contains('\\')
        || model_name == "."
        || model_name == ".."
    {
        return Err(InferError::InvalidArgument(format!(
            "invalid model name '{}'",
            model_name
        )));
    }
    let model_dir = repo_dir.join(model_name);
    if !model_dir.exists() || !model_dir.is_dir() {
        return Err(InferError::ModelNotFound(model_name.to_string()));
    }
    load_single_model_dir(model_name, &model_dir, options)
}

fn load_single_model_dir(
    dir_name: &str,
    model_dir: &Path,
    options: &LoadConfigOptions,
) -> Result<DiscoveredModel, InferError> {
    let config_path = model_dir.join("config.pbtxt");
    if !config_path.exists() {
        return Err(InferError::InvalidConfig(format!(
            "model '{}' missing config.pbtxt at '{}'",
            dir_name,
            config_path.display()
        )));
    }

    let raw_pbtxt = fs::read_to_string(&config_path).map_err(|e| {
        InferError::InvalidConfig(format!(
            "failed to read '{}': {}",
            config_path.display(),
            e
        ))
    })?;

    let parsed = parse_model_config_pbtxt(&raw_pbtxt, options.strict_config)?;
    validate_and_build_model(dir_name, model_dir, parsed)
}

fn validate_and_build_model(
    dir_name: &str,
    model_dir: &Path,
    parsed: ParsedModelConfig,
) -> Result<DiscoveredModel, InferError> {
    let model_name = match parsed.name {
        Some(ref configured) if configured != dir_name => {
            return Err(InferError::InvalidConfig(format!(
                "model directory '{}' does not match config.pbtxt name '{}'",
                dir_name, configured
            )));
        }
        Some(configured) => configured,
        None => dir_name.to_string(),
    };

    // 校验输入/输出名唯一性
    ensure_unique_names(&model_name, "input", parsed.inputs.iter().map(|t| &t.name))?;
    ensure_unique_names(
        &model_name,
        "output",
        parsed.outputs.iter().map(|t| &t.name),
    )?;

    // 校验 max_batch_size 与 dynamic_batching 契约
    if let Some(ref db) = parsed.dynamic_batching {
        if parsed.max_batch_size == 0 {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' enables dynamic_batching but max_batch_size is 0",
                model_name
            )));
        }
        for &bs in &db.preferred_batch_sizes {
            if bs == 0 || bs > parsed.max_batch_size {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' preferred_batch_size {} exceeds max_batch_size {}",
                    model_name, bs, parsed.max_batch_size
                )));
            }
        }
    }

    let instance_groups = if parsed.instance_groups.is_empty() {
        vec![InstanceGroupSpec {
            kind: InstanceKind::Auto,
            count: 1,
            device_ids: vec![0],
        }]
    } else {
        parsed.instance_groups
    };

    let max_queue_size = parse_usize_param(
        &parsed.parameters,
        "max_queue_size",
        DEFAULT_MAX_QUEUE_SIZE,
    )?;
    if max_queue_size == 0 {
        return Err(InferError::InvalidConfig(format!(
            "model '{}' max_queue_size must be > 0",
            model_name
        )));
    }

    let default_timeout_ms = parse_u64_param(
        &parsed.parameters,
        "default_timeout_ms",
        DEFAULT_TIMEOUT_MS,
    )?;
    if default_timeout_ms == 0 {
        return Err(InferError::InvalidConfig(format!(
            "model '{}' default_timeout_ms must be > 0",
            model_name
        )));
    }

    let share_weights = match parsed.parameters.get("share_weights") {
        Some(raw) => parse_bool_param("share_weights", raw)?,
        None => true,
    };

    // 提前校验可选预热参数合法性（默认关闭，完全由用户选择）
    if let Some(raw) = parsed.parameters.get("auto_warmup") {
        let _ = parse_bool_param("auto_warmup", raw)?;
    }
    if let Some(raw) = parsed.parameters.get("warmup_batch_sizes") {
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let bs = part.parse::<usize>().map_err(|e| {
                InferError::InvalidConfig(format!(
                    "model '{}' invalid warmup_batch_sizes entry '{}': {}",
                    model_name, part, e
                ))
            })?;
            if bs == 0 || (parsed.max_batch_size > 0 && bs > parsed.max_batch_size) {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' warmup_batch_sizes entry {} out of range (max_batch_size={})",
                    model_name, bs, parsed.max_batch_size
                )));
            }
        }
    }

    // 校验显式 model_warmup 的 batch_size 范围
    for w in &parsed.model_warmup {
        if parsed.max_batch_size == 0 {
            if w.batch_size > 1 {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' model_warmup '{}' batch_size {} must be 0 or 1 when max_batch_size=0",
                    model_name, w.name, w.batch_size
                )));
            }
        } else if w.batch_size > parsed.max_batch_size {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' model_warmup '{}' batch_size {} exceeds max_batch_size {}",
                model_name, w.name, w.batch_size, parsed.max_batch_size
            )));
        }
    }

    let versions = discover_versions(
        &model_name,
        model_dir,
        &parsed.backend,
        &parsed.default_model_filename,
    )?;

    let latest_version = versions
        .last()
        .map(|v| v.version.clone())
        .ok_or_else(|| {
            InferError::InvalidConfig(format!(
                "model '{}' has no numeric version directory under '{}'",
                model_name,
                model_dir.display()
            ))
        })?;

    let load_options = ModelLoadOptions {
        model_name: model_name.clone(),
        model_version: latest_version,
        declared_inputs: parsed.inputs,
        declared_outputs: parsed.outputs,
        max_batch_size: parsed.max_batch_size,
        dynamic_batching: parsed.dynamic_batching,
        instance_groups,
        default_model_filename: parsed.default_model_filename,
        max_queue_size,
        default_timeout_ms,
        share_weights,
        parameters: parsed.parameters,
    };

    Ok(DiscoveredModel {
        name: model_name,
        backend: parsed.backend,
        model_dir: model_dir.to_path_buf(),
        versions,
        model_warmup: parsed.model_warmup,
        load_options,
    })
}

fn discover_versions(
    model_name: &str,
    model_dir: &Path,
    backend: &str,
    default_filename: &str,
) -> Result<Vec<ModelVersionEntry>, InferError> {
    let mut numeric_versions: Vec<(u64, String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(model_dir).map_err(|e| {
        InferError::InvalidConfig(format!(
            "failed to read model directory '{}': {}",
            model_dir.display(),
            e
        ))
    })? {
        let entry = entry.map_err(|e| InferError::InvalidConfig(e.to_string()))?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Ok(ver_num) = name.parse::<u64>() {
            if ver_num == 0 {
                continue;
            }
            let model_file = path.join(default_filename);
            // mock 后端允许目录无真实权重文件；真实硬件后端要求模型文件存在
            if backend != "mock" && !model_file.exists() {
                return Err(InferError::InvalidConfig(format!(
                    "model '{}' version '{}' missing weight file '{}'",
                    model_name,
                    name,
                    model_file.display()
                )));
            }
            numeric_versions.push((ver_num, name.to_string(), model_file));
        }
    }

    numeric_versions.sort_by_key(|(n, _, _)| *n);
    if numeric_versions.is_empty() {
        return Err(InferError::InvalidConfig(format!(
            "model '{}' has no valid numeric version subdirectories (e.g. '1/')",
            model_name
        )));
    }

    Ok(numeric_versions
        .into_iter()
        .map(|(_, version, model_file)| ModelVersionEntry {
            version,
            model_file,
        })
        .collect())
}

fn ensure_unique_names<'a>(
    model_name: &str,
    kind: &str,
    names: impl Iterator<Item = &'a String>,
) -> Result<(), InferError> {
    let mut seen = HashSet::new();
    for name in names {
        if !seen.insert(name) {
            return Err(InferError::InvalidConfig(format!(
                "model '{}' has duplicate {} tensor name '{}'",
                model_name, kind, name
            )));
        }
    }
    Ok(())
}

fn parse_usize_param(
    params: &std::collections::BTreeMap<String, String>,
    key: &str,
    default: usize,
) -> Result<usize, InferError> {
    match params.get(key) {
        Some(raw) => raw.trim().parse::<usize>().map_err(|e| {
            InferError::InvalidConfig(format!("invalid usize parameter '{}'='{}': {}", key, raw, e))
        }),
        None => Ok(default),
    }
}

fn parse_u64_param(
    params: &std::collections::BTreeMap<String, String>,
    key: &str,
    default: u64,
) -> Result<u64, InferError> {
    match params.get(key) {
        Some(raw) => raw.trim().parse::<u64>().map_err(|e| {
            InferError::InvalidConfig(format!("invalid u64 parameter '{}'='{}': {}", key, raw, e))
        }),
        None => Ok(default),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn discover_repository_sorts_versions_and_validates() {
        let dir = tempdir().unwrap();
        let model_dir = dir.path().join("aigc_maxvit");
        fs::create_dir_all(model_dir.join("1")).unwrap();
        fs::create_dir_all(model_dir.join("2")).unwrap();
        fs::write(model_dir.join("1/model.om"), b"v1").unwrap();
        fs::write(model_dir.join("2/model.om"), b"v2").unwrap();
        fs::write(
            model_dir.join("config.pbtxt"),
            r#"
            name: "aigc_maxvit"
            backend: "ascend"
            max_batch_size: 2
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 3, 512, 512 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 1 ] } ]
            dynamic_batching { preferred_batch_size: [ 1, 2 ] max_queue_delay_microseconds: 2500 }
            "#,
        )
        .unwrap();

        let models = discover_model_repository(dir.path(), &LoadConfigOptions::default()).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "aigc_maxvit");
        assert_eq!(models[0].versions.len(), 2);
        assert_eq!(models[0].versions[0].version, "1");
        assert_eq!(models[0].versions[1].version, "2");
        assert_eq!(models[0].load_options.max_queue_size, 64);
    }

    #[test]
    fn reject_dynamic_batching_when_max_batch_size_is_zero() {
        let dir = tempdir().unwrap();
        let model_dir = dir.path().join("bad_model");
        fs::create_dir_all(model_dir.join("1")).unwrap();
        fs::write(
            model_dir.join("config.pbtxt"),
            r#"
            name: "bad_model"
            backend: "mock"
            max_batch_size: 0
            input [ { name: "input", data_type: TYPE_FP32, dims: [ 1, 3 ] } ]
            output [ { name: "output", data_type: TYPE_FP32, dims: [ 1, 3 ] } ]
            dynamic_batching { preferred_batch_size: [ 1 ] max_queue_delay_microseconds: 1000 }
            "#,
        )
        .unwrap();

        let err = discover_model_repository(dir.path(), &LoadConfigOptions::default()).unwrap_err();
        assert!(matches!(err, InferError::InvalidConfig(_)));
    }
}
