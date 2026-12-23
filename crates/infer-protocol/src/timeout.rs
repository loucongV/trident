use std::time::{Duration, Instant};

use tonic::metadata::MetadataMap;

/// 解析 gRPC `grpc-timeout` metadata（遵循 gRPC HTTP2 规范：`H`/`M`/`S`/`m`/`u`/`n`）
pub fn parse_grpc_timeout(headers: &MetadataMap) -> Option<Duration> {
    let raw = headers.get("grpc-timeout")?.to_str().ok()?.trim();
    if raw.len() < 2 {
        return None;
    }
    let (digits, unit) = raw.split_at(raw.len() - 1);
    let value = digits.parse::<u64>().ok()?;

    let dur = match unit {
        "H" => Duration::from_secs(value.saturating_mul(3600)),
        "M" => Duration::from_secs(value.saturating_mul(60)),
        "S" => Duration::from_secs(value),
        "m" => Duration::from_millis(value),
        "u" => Duration::from_micros(value),
        "n" => Duration::from_nanos(value),
        _ => return None,
    };
    Some(dur)
}

/// 根据请求头超时与模型默认超时计算本次推理的绝对截止时间
pub fn resolve_deadline(headers: &MetadataMap, default_timeout: Duration) -> Instant {
    let timeout = parse_grpc_timeout(headers).unwrap_or(default_timeout);
    Instant::now() + timeout
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use tonic::metadata::{MetadataMap, MetadataValue};

    use super::parse_grpc_timeout;

    #[test]
    fn parse_standard_grpc_timeout_units() {
        let cases = [
            ("2H", Duration::from_secs(7200)),
            ("3M", Duration::from_secs(180)),
            ("5S", Duration::from_secs(5)),
            ("250m", Duration::from_millis(250)),
            ("1500u", Duration::from_micros(1500)),
            ("500n", Duration::from_nanos(500)),
        ];

        for (raw, expected) in cases {
            let mut map = MetadataMap::new();
            map.insert("grpc-timeout", MetadataValue::try_from(raw).unwrap());
            assert_eq!(parse_grpc_timeout(&map), Some(expected));
        }

        let mut bad = MetadataMap::new();
        bad.insert("grpc-timeout", MetadataValue::from_static("10X"));
        assert_eq!(parse_grpc_timeout(&bad), None);
    }
}
