use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::RwLock;

/// 推理延迟直方图桶上限（单位：秒，覆盖 0.5ms ~ 5s）
const LATENCY_BUCKETS_SEC: &[f64] = &[
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
];

/// Batch 大小直方图桶上限
const BATCH_BUCKETS: &[f64] = &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];

/// 无锁固定桶直方图（热路径仅原子加，无锁竞争）
pub struct AtomicHistogram {
    bounds: &'static [f64],
    /// 每个桶计数（最后一槽为 +Inf 累加器之外的独立桶，渲染时做前缀和）
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    /// 使用微秒或千分比整数累计避免浮点原子 CAS
    sum_scaled: AtomicU64,
    scale: f64,
}

impl AtomicHistogram {
    pub fn new(bounds: &'static [f64], scale: f64) -> Self {
        let mut buckets = Vec::with_capacity(bounds.len() + 1);
        for _ in 0..=bounds.len() {
            buckets.push(AtomicU64::new(0));
        }
        Self {
            bounds,
            buckets,
            count: AtomicU64::new(0),
            sum_scaled: AtomicU64::new(0),
            scale,
        }
    }

    pub fn observe(&self, value: f64) {
        let idx = self
            .bounds
            .iter()
            .position(|&b| value <= b)
            .unwrap_or(self.bounds.len());
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        let scaled = (value.max(0.0) * self.scale) as u64;
        self.sum_scaled.fetch_add(scaled, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, metric_name: &str, labels: &str) {
        let mut cumulative = 0u64;
        for (i, &bound) in self.bounds.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "{metric_name}_bucket{{{labels},le=\"{bound}\"}} {cumulative}"
            );
        }
        let total = self.count.load(Ordering::Relaxed);
        let sum = self.sum_scaled.load(Ordering::Relaxed) as f64 / self.scale;
        let _ = writeln!(out, "{metric_name}_bucket{{{labels},le=\"+Inf\"}} {total}");
        let _ = writeln!(out, "{metric_name}_sum{{{labels}}} {sum:.6}");
        let _ = writeln!(out, "{metric_name}_count{{{labels}}} {total}");
    }
}

/// 单个模型的执行与排队可观测指标
pub struct ModelMetrics {
    pub queue_duration: AtomicHistogram,
    pub exec_duration: AtomicHistogram,
    pub request_duration: AtomicHistogram,
    pub batch_size: AtomicHistogram,
    pub requests_ok_grpc: AtomicU64,
    pub requests_ok_http: AtomicU64,
    pub requests_err_grpc: AtomicU64,
    pub requests_err_http: AtomicU64,
    pub rejected_queue_full: AtomicU64,
    pub rejected_invalid_input: AtomicU64,
    pub dropped_expired: AtomicU64,
    pub dropped_cancelled: AtomicU64,
    pub backend_errors: AtomicU64,
}

impl Default for ModelMetrics {
    fn default() -> Self {
        Self {
            queue_duration: AtomicHistogram::new(LATENCY_BUCKETS_SEC, 1_000_000.0),
            exec_duration: AtomicHistogram::new(LATENCY_BUCKETS_SEC, 1_000_000.0),
            request_duration: AtomicHistogram::new(LATENCY_BUCKETS_SEC, 1_000_000.0),
            batch_size: AtomicHistogram::new(BATCH_BUCKETS, 1.0),
            requests_ok_grpc: AtomicU64::new(0),
            requests_ok_http: AtomicU64::new(0),
            requests_err_grpc: AtomicU64::new(0),
            requests_err_http: AtomicU64::new(0),
            rejected_queue_full: AtomicU64::new(0),
            rejected_invalid_input: AtomicU64::new(0),
            dropped_expired: AtomicU64::new(0),
            dropped_cancelled: AtomicU64::new(0),
            backend_errors: AtomicU64::new(0),
        }
    }
}

/// 模型实时运行状态快照（用于导出 Gauge）
#[derive(Debug, Clone)]
pub struct ModelGaugeSnapshot {
    pub name: String,
    pub version: String,
    pub ready: bool,
    pub active_workers: usize,
}

/// 上报请求指标时的协议类型（封闭枚举，避免裸字符串分支）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolKind {
    Grpc,
    Http,
}

/// 全局共享指标注册表（Prometheus Text Exposition Format 0.0.4）
#[derive(Default)]
pub struct MetricsRegistry {
    models: RwLock<BTreeMap<(String, String), Arc<ModelMetrics>>>,
    shm_regions_active: AtomicU64,
    shm_bytes_mapped: AtomicU64,
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn model(&self, name: &str, version: &str) -> Arc<ModelMetrics> {
        let key = (name.to_string(), version.to_string());
        if let Some(existing) = self.models.read().get(&key) {
            return Arc::clone(existing);
        }
        let mut guard = self.models.write();
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(ModelMetrics::default())),
        )
    }

    pub fn record_request(
        &self,
        name: &str,
        version: &str,
        protocol: ProtocolKind,
        ok: bool,
        dur: Duration,
    ) {
        let m = self.model(name, version);
        m.request_duration.observe(dur.as_secs_f64());
        match (protocol, ok) {
            (ProtocolKind::Grpc, true) => m.requests_ok_grpc.fetch_add(1, Ordering::Relaxed),
            (ProtocolKind::Grpc, false) => m.requests_err_grpc.fetch_add(1, Ordering::Relaxed),
            (ProtocolKind::Http, true) => m.requests_ok_http.fetch_add(1, Ordering::Relaxed),
            (ProtocolKind::Http, false) => m.requests_err_http.fetch_add(1, Ordering::Relaxed),
        };
    }

    pub fn record_invalid_input(&self, name: &str, version: &str) {
        self.model(name, version)
            .rejected_invalid_input
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_shm_stats(&self, regions: u64, bytes: u64) {
        self.shm_regions_active.store(regions, Ordering::Relaxed);
        self.shm_bytes_mapped.store(bytes, Ordering::Relaxed);
    }

    /// 渲染标准 Prometheus 0.0.4 文本指标
    pub fn render_prometheus(&self, gauges: &[ModelGaugeSnapshot]) -> String {
        let mut out = String::with_capacity(4096);

        let _ = writeln!(out, "# HELP trident_model_ready Whether a model version is ready (1=ready, 0=unready).");
        let _ = writeln!(out, "# TYPE trident_model_ready gauge");
        for g in gauges {
            let v = u8::from(g.ready);
            let _ = writeln!(
                out,
                "trident_model_ready{{model=\"{}\",version=\"{}\"}} {}",
                escape_label(&g.name),
                escape_label(&g.version),
                v
            );
        }

        let _ = writeln!(out, "# HELP trident_model_active_workers Number of active OS worker threads for a model version.");
        let _ = writeln!(out, "# TYPE trident_model_active_workers gauge");
        for g in gauges {
            let _ = writeln!(
                out,
                "trident_model_active_workers{{model=\"{}\",version=\"{}\"}} {}",
                escape_label(&g.name),
                escape_label(&g.version),
                g.active_workers
            );
        }

        let _ = writeln!(out, "# HELP trident_shm_regions_active Active registered POSIX shared memory regions.");
        let _ = writeln!(out, "# TYPE trident_shm_regions_active gauge");
        let _ = writeln!(
            out,
            "trident_shm_regions_active {}",
            self.shm_regions_active.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP trident_shm_bytes_mapped Total bytes mapped in active shared memory regions.");
        let _ = writeln!(out, "# TYPE trident_shm_bytes_mapped gauge");
        let _ = writeln!(
            out,
            "trident_shm_bytes_mapped {}",
            self.shm_bytes_mapped.load(Ordering::Relaxed)
        );

        let snapshot: Vec<((String, String), Arc<ModelMetrics>)> = self
            .models
            .read()
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();

        let _ = writeln!(out, "# HELP trident_infer_requests_total Total inference requests by protocol and status.");
        let _ = writeln!(out, "# TYPE trident_infer_requests_total counter");
        for ((name, ver), m) in &snapshot {
            let n = escape_label(name);
            let v = escape_label(ver);
            let _ = writeln!(out, "trident_infer_requests_total{{model=\"{n}\",version=\"{v}\",protocol=\"grpc\",status=\"ok\"}} {}", m.requests_ok_grpc.load(Ordering::Relaxed));
            let _ = writeln!(out, "trident_infer_requests_total{{model=\"{n}\",version=\"{v}\",protocol=\"grpc\",status=\"error\"}} {}", m.requests_err_grpc.load(Ordering::Relaxed));
            let _ = writeln!(out, "trident_infer_requests_total{{model=\"{n}\",version=\"{v}\",protocol=\"http\",status=\"ok\"}} {}", m.requests_ok_http.load(Ordering::Relaxed));
            let _ = writeln!(out, "trident_infer_requests_total{{model=\"{n}\",version=\"{v}\",protocol=\"http\",status=\"error\"}} {}", m.requests_err_http.load(Ordering::Relaxed));
        }

        let _ = writeln!(out, "# HELP trident_infer_rejected_total Rejected requests by reason.");
        let _ = writeln!(out, "# TYPE trident_infer_rejected_total counter");
        for ((name, ver), m) in &snapshot {
            let n = escape_label(name);
            let v = escape_label(ver);
            let _ = writeln!(out, "trident_infer_rejected_total{{model=\"{n}\",version=\"{v}\",reason=\"queue_full\"}} {}", m.rejected_queue_full.load(Ordering::Relaxed));
            let _ = writeln!(out, "trident_infer_rejected_total{{model=\"{n}\",version=\"{v}\",reason=\"invalid_input\"}} {}", m.rejected_invalid_input.load(Ordering::Relaxed));
        }

        let _ = writeln!(out, "# HELP trident_infer_dropped_expired_total Requests dropped due to deadline expiration before execution.");
        let _ = writeln!(out, "# TYPE trident_infer_dropped_expired_total counter");
        for ((name, ver), m) in &snapshot {
            let _ = writeln!(
                out,
                "trident_infer_dropped_expired_total{{model=\"{}\",version=\"{}\"}} {}",
                escape_label(name),
                escape_label(ver),
                m.dropped_expired.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# HELP trident_infer_dropped_cancelled_total Requests dropped because client disconnected.");
        let _ = writeln!(out, "# TYPE trident_infer_dropped_cancelled_total counter");
        for ((name, ver), m) in &snapshot {
            let _ = writeln!(
                out,
                "trident_infer_dropped_cancelled_total{{model=\"{}\",version=\"{}\"}} {}",
                escape_label(name),
                escape_label(ver),
                m.dropped_cancelled.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# HELP trident_infer_backend_errors_total Backend execution errors.");
        let _ = writeln!(out, "# TYPE trident_infer_backend_errors_total counter");
        for ((name, ver), m) in &snapshot {
            let _ = writeln!(
                out,
                "trident_infer_backend_errors_total{{model=\"{}\",version=\"{}\"}} {}",
                escape_label(name),
                escape_label(ver),
                m.backend_errors.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(out, "# HELP trident_infer_request_duration_seconds End-to-end request latency.");
        let _ = writeln!(out, "# TYPE trident_infer_request_duration_seconds histogram");
        for ((name, ver), m) in &snapshot {
            let labels = format!("model=\"{}\",version=\"{}\"", escape_label(name), escape_label(ver));
            m.request_duration
                .render(&mut out, "trident_infer_request_duration_seconds", &labels);
        }

        let _ = writeln!(out, "# HELP trident_infer_queue_duration_seconds Queue waiting latency before execution.");
        let _ = writeln!(out, "# TYPE trident_infer_queue_duration_seconds histogram");
        for ((name, ver), m) in &snapshot {
            let labels = format!("model=\"{}\",version=\"{}\"", escape_label(name), escape_label(ver));
            m.queue_duration
                .render(&mut out, "trident_infer_queue_duration_seconds", &labels);
        }

        let _ = writeln!(out, "# HELP trident_infer_exec_duration_seconds Pure backend batch execution latency.");
        let _ = writeln!(out, "# TYPE trident_infer_exec_duration_seconds histogram");
        for ((name, ver), m) in &snapshot {
            let labels = format!("model=\"{}\",version=\"{}\"", escape_label(name), escape_label(ver));
            m.exec_duration
                .render(&mut out, "trident_infer_exec_duration_seconds", &labels);
        }

        let _ = writeln!(out, "# HELP trident_infer_batch_size Executed batch size distribution.");
        let _ = writeln!(out, "# TYPE trident_infer_batch_size histogram");
        for ((name, ver), m) in &snapshot {
            let labels = format!("model=\"{}\",version=\"{}\"", escape_label(name), escape_label(ver));
            m.batch_size
                .render(&mut out, "trident_infer_batch_size", &labels);
        }

        out
    }
}

fn escape_label(raw: &str) -> String {
    raw.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{MetricsRegistry, ModelGaugeSnapshot, ProtocolKind};

    #[test]
    fn render_prometheus_includes_counters_gauges_and_histograms() {
        let reg = MetricsRegistry::new();
        reg.record_request(
            "aigc",
            "1",
            ProtocolKind::Grpc,
            true,
            Duration::from_millis(12),
        );
        reg.model("aigc", "1").batch_size.observe(2.0);
        reg.set_shm_stats(1, 4096);

        let text = reg.render_prometheus(&[ModelGaugeSnapshot {
            name: "aigc".into(),
            version: "1".into(),
            ready: true,
            active_workers: 2,
        }]);

        assert!(text.contains("trident_model_ready{model=\"aigc\",version=\"1\"} 1"));
        assert!(text.contains("trident_model_active_workers{model=\"aigc\",version=\"1\"} 2"));
        assert!(text.contains("trident_infer_requests_total{model=\"aigc\",version=\"1\",protocol=\"grpc\",status=\"ok\"} 1"));
        assert!(text.contains("trident_infer_batch_size_count{model=\"aigc\",version=\"1\"} 1"));
        assert!(text.contains("trident_shm_bytes_mapped 4096"));
    }
}
