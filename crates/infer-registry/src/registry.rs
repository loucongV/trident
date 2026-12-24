use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use infer_config::{
    discover_model_repository, discover_single_model, DiscoveredModel, LoadConfigOptions,
};
use infer_core::{
    ExecutionBackend, InferError, LoadedModel, MetricsRegistry, ModelGaugeSnapshot, ModelInstance,
};
use infer_scheduler::ModelDispatcher;
use parking_lot::RwLock;
use tokio::sync::Mutex as AsyncMutex;
use tracing::info;

use crate::warmup::build_warmup_plan;

/// 模型热加载显存策略
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReloadStrategy {
    /// 先摘流并卸载旧实例释放显存，再加载新版本（21.5GB 显存紧张时推荐默认，防双份权重 OOM）
    DrainThenLoad,
    /// 先加载新实例就绪再原子替换路由表并排空旧实例（平滑零中断，需要双份权重显存余量）
    Swap,
}

/// 仓库索引条目（对齐 Triton `RepositoryIndexResponse.ModelIndex`）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelIndexEntry {
    pub name: String,
    pub version: String,
    pub state: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ModelKey {
    name: String,
    version: String,
}

#[derive(Default)]
struct RegistryInner {
    dispatchers: HashMap<ModelKey, Arc<ModelDispatcher>>,
    /// 每个模型对应的有序版本列表（按数字升序），末尾为默认最新版本
    versions_by_name: HashMap<String, Vec<String>>,
}

/// 模型生命周期、版本路由与热加载控制中心
pub struct ModelRegistry {
    repo_dir: PathBuf,
    backends: HashMap<String, Arc<dyn ExecutionBackend>>,
    config_options: LoadConfigOptions,
    reload_strategy: ReloadStrategy,
    drain_timeout: Duration,
    metrics: Arc<MetricsRegistry>,
    inner: RwLock<RegistryInner>,
    /// 串行化热加载与卸载控制面，防止并发重入导致显存竞争或状态撕裂
    control_lock: AsyncMutex<()>,
}

impl ModelRegistry {
    /// 扫描并装载整个 `model_repository` 中的模型与版本
    pub fn load_repository(
        repo_dir: &Path,
        backends: &HashMap<String, Arc<dyn ExecutionBackend>>,
        config_options: &LoadConfigOptions,
    ) -> Result<Self, InferError> {
        Self::load_repository_with_options(
            repo_dir,
            backends.clone(),
            config_options.clone(),
            ReloadStrategy::DrainThenLoad,
            Duration::from_secs(15),
            Arc::new(MetricsRegistry::new()),
        )
    }

    /// 完整参数装载模型仓库（注入共享 `MetricsRegistry` 与热加载显存策略）
    pub fn load_repository_with_options(
        repo_dir: &Path,
        backends: HashMap<String, Arc<dyn ExecutionBackend>>,
        config_options: LoadConfigOptions,
        reload_strategy: ReloadStrategy,
        drain_timeout: Duration,
        metrics: Arc<MetricsRegistry>,
    ) -> Result<Self, InferError> {
        let discovered = discover_model_repository(repo_dir, &config_options)?;
        let mut inner = RegistryInner::default();

        for model in discovered {
            let built = build_model_dispatchers(&model, &backends, &metrics)?;
            insert_model_dispatchers(&mut inner, &model.name, built);
        }

        info!(
            models = inner.versions_by_name.len(),
            versions = inner.dispatchers.len(),
            repo = %repo_dir.display(),
            strategy = ?reload_strategy,
            "model repository loaded"
        );

        Ok(Self {
            repo_dir: repo_dir.to_path_buf(),
            backends,
            config_options,
            reload_strategy,
            drain_timeout,
            metrics,
            inner: RwLock::new(inner),
            control_lock: AsyncMutex::new(()),
        })
    }

    pub fn metrics(&self) -> &Arc<MetricsRegistry> {
        &self.metrics
    }

    /// 所有已注册模型至少有一个版本处于 Ready，且仓库非空时返回 `true`
    pub fn is_server_ready(&self) -> bool {
        let guard = self.inner.read();
        if guard.dispatchers.is_empty() {
            return false;
        }
        guard.dispatchers.values().all(|d| d.is_ready())
    }

    /// 查询某模型已加载的全部版本号（升序）
    pub fn versions_of(&self, name: &str) -> Option<Vec<String>> {
        self.inner.read().versions_by_name.get(name).cloned()
    }

    /// 路由至指定模型与版本；`version` 为空字符串时自动选择最大数字版本
    pub fn resolve(&self, name: &str, version: &str) -> Result<Arc<ModelDispatcher>, InferError> {
        let guard = self.inner.read();
        let target_ver = if version.is_empty() {
            guard
                .versions_by_name
                .get(name)
                .and_then(|vs| vs.last())
                .cloned()
                .ok_or_else(|| InferError::ModelNotFound(name.to_string()))?
        } else {
            version.to_string()
        };

        let key = ModelKey {
            name: name.to_string(),
            version: target_ver.clone(),
        };
        guard
            .dispatchers
            .get(&key)
            .cloned()
            .ok_or_else(|| InferError::ModelNotFound(format!("{}:{}", name, target_ver)))
    }

    /// 返回仓库中模型状态列表；`ready_only = true` 时仅返回就绪版本
    pub fn index(&self, ready_only: bool) -> Vec<ModelIndexEntry> {
        let guard = self.inner.read();
        let mut entries: Vec<ModelIndexEntry> = guard
            .dispatchers
            .iter()
            .filter_map(|(k, d)| {
                let ready = d.is_ready();
                if ready_only && !ready {
                    return None;
                }
                Some(ModelIndexEntry {
                    name: k.name.clone(),
                    version: k.version.clone(),
                    state: if ready {
                        "READY".to_string()
                    } else {
                        "UNAVAILABLE".to_string()
                    },
                    reason: String::new(),
                })
            })
            .collect();
        entries.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| compare_version_str(&a.version, &b.version))
        });
        entries
    }

    /// 采集当前全部已加载模型版本的 Gauge 快照（供 `/metrics` 使用）
    pub fn gauge_snapshots(&self) -> Vec<ModelGaugeSnapshot> {
        let guard = self.inner.read();
        let mut snaps: Vec<ModelGaugeSnapshot> = guard
            .dispatchers
            .iter()
            .map(|(k, d)| ModelGaugeSnapshot {
                name: k.name.clone(),
                version: k.version.clone(),
                ready: d.is_ready(),
                active_workers: d.stats().active_workers,
            })
            .collect();
        snaps.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| compare_version_str(&a.version, &b.version))
        });
        snaps
    }

    /// 热加载或重载指定模型（按 `reload_strategy` 控制显存峰值）
    pub async fn load_model(&self, model_name: &str) -> Result<(), InferError> {
        let _ctrl = self.control_lock.lock().await;
        // 先校验磁盘配置与版本文件合法性，避免配置错误时误卸载线上健康模型
        let discovered = discover_single_model(&self.repo_dir, model_name, &self.config_options)?;

        match self.reload_strategy {
            ReloadStrategy::DrainThenLoad => {
                // 先摘流卸载旧实例并彻底释放显存，再加载新版本
                let old = remove_model_dispatchers(&self.inner, model_name);
                for d in old {
                    d.shutdown(self.drain_timeout).await;
                }

                let built = build_model_dispatchers(&discovered, &self.backends, &self.metrics)?;
                {
                    let mut guard = self.inner.write();
                    insert_model_dispatchers(&mut guard, &discovered.name, built);
                }
            }
            ReloadStrategy::Swap => {
                // 先构建新实例至就绪态，再原子替换路由表，最后异步排空释放旧实例
                let built = build_model_dispatchers(&discovered, &self.backends, &self.metrics)?;
                let old = {
                    let mut guard = self.inner.write();
                    let removed = remove_model_dispatchers_locked(&mut guard, model_name);
                    insert_model_dispatchers(&mut guard, &discovered.name, built);
                    removed
                };
                for d in old {
                    d.shutdown(self.drain_timeout).await;
                }
            }
        }

        info!(
            model = %model_name,
            strategy = ?self.reload_strategy,
            "hot-loaded model"
        );
        Ok(())
    }

    /// 热卸载指定模型并等待在途请求优雅排空
    pub async fn unload_model(&self, model_name: &str) -> Result<(), InferError> {
        let _ctrl = self.control_lock.lock().await;
        let old = remove_model_dispatchers(&self.inner, model_name);
        if old.is_empty() {
            return Err(InferError::ModelNotFound(model_name.to_string()));
        }
        for d in old {
            d.shutdown(self.drain_timeout).await;
        }
        info!(model = %model_name, "unloaded model");
        Ok(())
    }

    /// 优雅停机：通知并等待全部模型调度器排空退出
    pub async fn shutdown_all(&self, timeout: Duration) {
        let all: Vec<Arc<ModelDispatcher>> = {
            let guard = self.inner.read();
            guard.dispatchers.values().cloned().collect()
        };

        for dispatcher in all {
            dispatcher.shutdown(timeout).await;
        }
    }
}

fn compare_version_str(a: &str, b: &str) -> std::cmp::Ordering {
    match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(na), Ok(nb)) => na.cmp(&nb),
        _ => a.cmp(b),
    }
}

fn remove_model_dispatchers(
    inner: &RwLock<RegistryInner>,
    model_name: &str,
) -> Vec<Arc<ModelDispatcher>> {
    let mut guard = inner.write();
    remove_model_dispatchers_locked(&mut guard, model_name)
}

fn remove_model_dispatchers_locked(
    inner: &mut RegistryInner,
    model_name: &str,
) -> Vec<Arc<ModelDispatcher>> {
    let Some(versions) = inner.versions_by_name.remove(model_name) else {
        return Vec::new();
    };
    let mut removed = Vec::with_capacity(versions.len());
    for ver in versions {
        let key = ModelKey {
            name: model_name.to_string(),
            version: ver,
        };
        if let Some(d) = inner.dispatchers.remove(&key) {
            removed.push(d);
        }
    }
    removed
}

fn insert_model_dispatchers(
    inner: &mut RegistryInner,
    model_name: &str,
    built: Vec<(String, Arc<ModelDispatcher>)>,
) {
    let mut versions = Vec::with_capacity(built.len());
    for (ver, dispatcher) in built {
        inner.dispatchers.insert(
            ModelKey {
                name: model_name.to_string(),
                version: ver.clone(),
            },
            dispatcher,
        );
        versions.push(ver);
    }
    inner
        .versions_by_name
        .insert(model_name.to_string(), versions);
}

fn build_model_dispatchers(
    model: &DiscoveredModel,
    backends: &HashMap<String, Arc<dyn ExecutionBackend>>,
    metrics: &Arc<MetricsRegistry>,
) -> Result<Vec<(String, Arc<ModelDispatcher>)>, InferError> {
    let backend = backends.get(&model.backend).ok_or_else(|| {
        InferError::InvalidConfig(format!(
            "model '{}' requests backend '{}', which is not enabled in this build",
            model.name, model.backend
        ))
    })?;

    let mut result = Vec::with_capacity(model.versions.len());
    for ver_entry in &model.versions {
        let mut opts = model.load_options.clone();
        opts.model_version = ver_entry.version.clone();

        // 同卡（同一 device_id）只调用一次 load_model，确保多实例共享同一份只读权重
        let mut loaded_by_device: BTreeMap<i32, Arc<dyn LoadedModel>> = BTreeMap::new();
        let mut instances: Vec<Box<dyn ModelInstance>> = Vec::new();
        let mut instance_seq = 0usize;

        for group in &opts.instance_groups {
            for &device_id in &group.device_ids {
                let loaded = if let Some(existing) = loaded_by_device.get(&device_id) {
                    Arc::clone(existing)
                } else {
                    let newly_loaded =
                        backend.load_model(&ver_entry.model_file, device_id, &opts)?;
                    loaded_by_device.insert(device_id, Arc::clone(&newly_loaded));
                    newly_loaded
                };

                for _ in 0..group.count {
                    instances.push(loaded.create_instance(instance_seq)?);
                    instance_seq += 1;
                }
            }
        }

        let first_loaded = loaded_by_device.values().next().ok_or_else(|| {
            InferError::InvalidConfig(format!(
                "model '{}:{}' has no device instances configured",
                model.name, ver_entry.version
            ))
        })?;
        let final_metadata = first_loaded.metadata().clone();
        let warmup_plan = Arc::new(build_warmup_plan(
            model,
            &final_metadata,
            first_loaded.supported_dynamic_batches(),
        )?);
        let model_metrics = metrics.model(&final_metadata.name, &final_metadata.version);

        let dispatcher = Arc::new(ModelDispatcher::start_with_warmup(
            final_metadata,
            instances,
            Some(model_metrics),
            warmup_plan,
        )?);
        result.push((ver_entry.version.clone(), dispatcher));

        info!(
            model = %model.name,
            version = %ver_entry.version,
            backend = %model.backend,
            instances = instance_seq,
            devices = loaded_by_device.len(),
            "loaded model version"
        );
    }

    Ok(result)
}
