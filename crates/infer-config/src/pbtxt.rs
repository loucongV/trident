use std::collections::BTreeMap;

use infer_core::{
    DataType, DynamicBatchConfig, InferError, InstanceGroupSpec, InstanceKind, ModelWarmupSpec,
    TensorDesc, WarmupInputData, WarmupInputSpec,
};
use tracing::warn;

/// 从 Triton `config.pbtxt` 解析出的原始配置结构
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedModelConfig {
    pub name: Option<String>,
    pub backend: String,
    pub max_batch_size: usize,
    pub default_model_filename: String,
    pub inputs: Vec<TensorDesc>,
    pub outputs: Vec<TensorDesc>,
    pub dynamic_batching: Option<DynamicBatchConfig>,
    pub instance_groups: Vec<InstanceGroupSpec>,
    pub model_warmup: Vec<ModelWarmupSpec>,
    pub parameters: BTreeMap<String, String>,
    /// 记录遇到但当前未实现的字段路径，便于告警或严格模式拒绝
    pub unknown_fields: Vec<String>,
}

/// 解析 Triton `config.pbtxt` 子集。
/// - `strict = false`：未知字段记录 `WARN` 日志并放行；
/// - `strict = true`：存在未知字段时直接返回 `InferError::InvalidConfig`。
pub fn parse_model_config_pbtxt(
    input: &str,
    strict: bool,
) -> Result<ParsedModelConfig, InferError> {
    let mut parser = Parser::new(input);
    let root = parser.parse_fields(None)?;

    let mut name = None;
    let mut backend = None;
    let mut platform = None;
    let mut max_batch_size: usize = 0;
    let mut default_model_filename: Option<String> = None;
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut dynamic_batching: Option<DynamicBatchConfig> = None;
    let mut instance_groups = Vec::new();
    let mut model_warmup = Vec::new();
    let mut parameters = BTreeMap::new();
    let mut unknown_fields = Vec::new();

    for (key, value) in root {
        match key.as_str() {
            "name" => name = Some(value.into_string("name")?),
            "backend" => backend = Some(value.into_string("backend")?),
            "platform" => platform = Some(value.into_string("platform")?),
            "max_batch_size" => {
                let v = value.into_i64("max_batch_size")?;
                if v < 0 {
                    return Err(InferError::InvalidConfig(format!(
                        "max_batch_size must be >= 0, got {}",
                        v
                    )));
                }
                max_batch_size = v as usize;
            }
            "default_model_filename" => {
                default_model_filename = Some(value.into_string("default_model_filename")?);
            }
            "input" => {
                for item in value.into_message_list("input")? {
                    inputs.push(parse_tensor_desc(item, "input", &mut unknown_fields)?);
                }
            }
            "output" => {
                for item in value.into_message_list("output")? {
                    outputs.push(parse_tensor_desc(item, "output", &mut unknown_fields)?);
                }
            }
            "dynamic_batching" => {
                let fields = value.into_message("dynamic_batching")?;
                dynamic_batching = Some(parse_dynamic_batching(fields, &mut unknown_fields)?);
            }
            "instance_group" => {
                for item in value.into_message_list("instance_group")? {
                    instance_groups.push(parse_instance_group(item, &mut unknown_fields)?);
                }
            }
            "model_warmup" => {
                for item in value.into_message_list("model_warmup")? {
                    model_warmup.push(parse_model_warmup(item, &mut unknown_fields)?);
                }
            }
            "parameters" => {
                for item in value.into_message_list("parameters")? {
                    let (k, v) = parse_parameter_entry(item, &mut unknown_fields)?;
                    parameters.insert(k, v);
                }
            }
            other => {
                unknown_fields.push(other.to_string());
            }
        }
    }

    if !unknown_fields.is_empty() {
        if strict {
            return Err(InferError::InvalidConfig(format!(
                "unsupported config.pbtxt fields in strict mode: {}",
                unknown_fields.join(", ")
            )));
        }
        warn!(
            fields = %unknown_fields.join(", "),
            "ignoring unsupported fields in config.pbtxt"
        );
    }

    // 应用扩展 parameters 到 dynamic_batching（若存在）
    if let Some(ref mut db) = dynamic_batching {
        if let Some(raw) = parameters.get("eager_dispatch_when_idle") {
            db.eager_dispatch_when_idle = parse_bool_param("eager_dispatch_when_idle", raw)?;
        }
    }

    let resolved_backend = backend
        .or(platform)
        .unwrap_or_else(|| "ascend".to_string());

    let default_model_filename = default_model_filename.unwrap_or_else(|| {
        match resolved_backend.as_str() {
            "tensorrt" | "trt" | "tensorrt_plan" => "model.plan".to_string(),
            "onnxruntime" | "ort" | "onnxruntime_onnx" => "model.onnx".to_string(),
            _ => "model.om".to_string(),
        }
    });

    Ok(ParsedModelConfig {
        name,
        backend: resolved_backend,
        max_batch_size,
        default_model_filename,
        inputs,
        outputs,
        dynamic_batching,
        instance_groups,
        model_warmup,
        parameters,
        unknown_fields,
    })
}

fn parse_tensor_desc(
    fields: Vec<(String, Value)>,
    section: &str,
    unknown_fields: &mut Vec<String>,
) -> Result<TensorDesc, InferError> {
    let mut name = None;
    let mut dtype = None;
    let mut dims = Vec::new();

    for (k, v) in fields {
        match k.as_str() {
            "name" => name = Some(v.into_string(&format!("{section}.name"))?),
            "data_type" => {
                let raw = v.into_ident_or_string(&format!("{section}.data_type"))?;
                dtype = Some(DataType::from_triton_str(&raw).ok_or_else(|| {
                    InferError::InvalidConfig(format!(
                        "unsupported {section}.data_type '{}'",
                        raw
                    ))
                })?);
            }
            "dims" => {
                for d in v.into_i64_list(&format!("{section}.dims"))? {
                    dims.push(d);
                }
            }
            "format" | "reshape" => {
                unknown_fields.push(format!("{section}.{k}"));
            }
            other => {
                unknown_fields.push(format!("{section}.{other}"));
            }
        }
    }

    let name = name
        .filter(|s| !s.is_empty())
        .ok_or_else(|| InferError::InvalidConfig(format!("{section}.name is required")))?;
    let dtype = dtype
        .ok_or_else(|| InferError::InvalidConfig(format!("{section}.data_type is required")))?;
    if dims.is_empty() {
        return Err(InferError::InvalidConfig(format!(
            "{section} '{name}' dims must not be empty"
        )));
    }

    Ok(TensorDesc { name, dtype, dims })
}

fn parse_dynamic_batching(
    fields: Vec<(String, Value)>,
    unknown_fields: &mut Vec<String>,
) -> Result<DynamicBatchConfig, InferError> {
    let mut preferred_batch_sizes = Vec::new();
    let mut max_queue_delay_us: u64 = 0;

    for (k, v) in fields {
        match k.as_str() {
            "preferred_batch_size" => {
                for b in v.into_i64_list("dynamic_batching.preferred_batch_size")? {
                    if b <= 0 {
                        return Err(InferError::InvalidConfig(format!(
                            "preferred_batch_size must be > 0, got {}",
                            b
                        )));
                    }
                    preferred_batch_sizes.push(b as usize);
                }
            }
            "max_queue_delay_microseconds" => {
                let d = v.into_i64("dynamic_batching.max_queue_delay_microseconds")?;
                if d < 0 {
                    return Err(InferError::InvalidConfig(format!(
                        "max_queue_delay_microseconds must be >= 0, got {}",
                        d
                    )));
                }
                max_queue_delay_us = d as u64;
            }
            other => unknown_fields.push(format!("dynamic_batching.{other}")),
        }
    }

    preferred_batch_sizes.sort_unstable();
    preferred_batch_sizes.dedup();

    Ok(DynamicBatchConfig {
        preferred_batch_sizes,
        max_queue_delay_us,
        eager_dispatch_when_idle: false,
    })
}

fn parse_instance_group(
    fields: Vec<(String, Value)>,
    unknown_fields: &mut Vec<String>,
) -> Result<InstanceGroupSpec, InferError> {
    let mut kind = InstanceKind::Auto;
    let mut count: usize = 1;
    let mut device_ids: Vec<i32> = Vec::new();

    for (k, v) in fields {
        match k.as_str() {
            "count" => {
                let c = v.into_i64("instance_group.count")?;
                if c <= 0 {
                    return Err(InferError::InvalidConfig(format!(
                        "instance_group.count must be > 0, got {}",
                        c
                    )));
                }
                count = c as usize;
            }
            "kind" => {
                let raw = v.into_ident_or_string("instance_group.kind")?;
                kind = match raw.as_str() {
                    "KIND_AUTO" => InstanceKind::Auto,
                    "KIND_GPU" => InstanceKind::Gpu,
                    "KIND_CPU" => InstanceKind::Cpu,
                    _ => {
                        return Err(InferError::InvalidConfig(format!(
                            "unsupported instance_group.kind '{}'",
                            raw
                        )))
                    }
                };
            }
            "gpus" => {
                for g in v.into_i64_list("instance_group.gpus")? {
                    let dev = i32::try_from(g).map_err(|_| {
                        InferError::InvalidConfig(format!("invalid gpu device id {}", g))
                    })?;
                    if dev < 0 {
                        return Err(InferError::InvalidConfig(format!(
                            "instance_group.gpus must be >= 0, got {}",
                            dev
                        )));
                    }
                    device_ids.push(dev);
                }
            }
            "name" => {}
            other => unknown_fields.push(format!("instance_group.{other}")),
        }
    }

    if device_ids.is_empty() {
        device_ids.push(0);
    }

    Ok(InstanceGroupSpec {
        kind,
        count,
        device_ids,
    })
}

fn parse_parameter_entry(
    fields: Vec<(String, Value)>,
    unknown_fields: &mut Vec<String>,
) -> Result<(String, String), InferError> {
    let mut key = None;
    let mut val = None;

    for (k, v) in fields {
        match k.as_str() {
            "key" => key = Some(v.into_string("parameters.key")?),
            "value" => {
                let inner = v.into_message("parameters.value")?;
                for (ik, iv) in inner {
                    match ik.as_str() {
                        "string_value" => {
                            val = Some(iv.into_string("parameters.value.string_value")?)
                        }
                        other => unknown_fields.push(format!("parameters.value.{other}")),
                    }
                }
            }
            other => unknown_fields.push(format!("parameters.{other}")),
        }
    }

    let key = key.ok_or_else(|| InferError::InvalidConfig("parameters.key is required".into()))?;
    let val = val.ok_or_else(|| {
        InferError::InvalidConfig(format!(
            "parameters['{}'].value.string_value is required",
            key
        ))
    })?;
    Ok((key, val))
}

fn parse_model_warmup(
    fields: Vec<(String, Value)>,
    unknown_fields: &mut Vec<String>,
) -> Result<ModelWarmupSpec, InferError> {
    let mut name: Option<String> = None;
    let mut batch_size: usize = 0;
    let mut count: usize = 1;
    let mut inputs = BTreeMap::new();

    for (k, v) in fields {
        match k.as_str() {
            "name" => name = Some(v.into_string("model_warmup.name")?),
            "batch_size" => {
                let b = v.into_i64("model_warmup.batch_size")?;
                if b < 0 {
                    return Err(InferError::InvalidConfig(format!(
                        "model_warmup.batch_size must be >= 0, got {}",
                        b
                    )));
                }
                batch_size = b as usize;
            }
            "count" => {
                let c = v.into_i64("model_warmup.count")?;
                if c <= 0 {
                    return Err(InferError::InvalidConfig(format!(
                        "model_warmup.count must be > 0, got {}",
                        c
                    )));
                }
                count = c as usize;
            }
            "inputs" => {
                for item in v.into_message_list("model_warmup.inputs")? {
                    let (in_name, spec) = parse_warmup_input_entry(item, unknown_fields)?;
                    if inputs.insert(in_name.clone(), spec).is_some() {
                        return Err(InferError::InvalidConfig(format!(
                            "duplicate model_warmup.inputs key '{}'",
                            in_name
                        )));
                    }
                }
            }
            other => unknown_fields.push(format!("model_warmup.{other}")),
        }
    }

    let name = name
        .filter(|s| !s.is_empty())
        .ok_or_else(|| InferError::InvalidConfig("model_warmup.name is required".into()))?;
    if inputs.is_empty() {
        return Err(InferError::InvalidConfig(format!(
            "model_warmup '{}' must declare at least one input",
            name
        )));
    }

    Ok(ModelWarmupSpec {
        name,
        batch_size,
        count,
        inputs,
    })
}

fn parse_warmup_input_entry(
    fields: Vec<(String, Value)>,
    unknown_fields: &mut Vec<String>,
) -> Result<(String, WarmupInputSpec), InferError> {
    let mut key: Option<String> = None;
    let mut val_fields: Option<Vec<(String, Value)>> = None;

    for (k, v) in fields {
        match k.as_str() {
            "key" => key = Some(v.into_string("model_warmup.inputs.key")?),
            "value" => val_fields = Some(v.into_message("model_warmup.inputs.value")?),
            other => unknown_fields.push(format!("model_warmup.inputs.{other}")),
        }
    }

    let key = key
        .filter(|s| !s.is_empty())
        .ok_or_else(|| InferError::InvalidConfig("model_warmup.inputs.key is required".into()))?;
    let inner = val_fields.ok_or_else(|| {
        InferError::InvalidConfig(format!("model_warmup.inputs['{}'].value is required", key))
    })?;

    let mut data_type: Option<DataType> = None;
    let mut dims: Vec<i64> = Vec::new();
    let mut zero_data = false;
    let mut random_data = false;
    let mut input_data_file: Option<String> = None;

    for (ik, iv) in inner {
        match ik.as_str() {
            "data_type" => {
                let raw = iv.into_ident_or_string("model_warmup.inputs.value.data_type")?;
                data_type = Some(DataType::from_triton_str(&raw).ok_or_else(|| {
                    InferError::InvalidConfig(format!(
                        "unsupported model_warmup.inputs['{}'].data_type '{}'",
                        key, raw
                    ))
                })?);
            }
            "dims" => {
                for d in iv.into_i64_list("model_warmup.inputs.value.dims")? {
                    if d < 0 {
                        return Err(InferError::InvalidConfig(format!(
                            "model_warmup.inputs['{}'].dims must be >= 0, got {}",
                            key, d
                        )));
                    }
                    dims.push(d);
                }
            }
            "zero_data" => {
                let raw = iv.into_ident_or_string("model_warmup.inputs.value.zero_data")?;
                zero_data = parse_bool_param("model_warmup.inputs.value.zero_data", &raw)?;
            }
            "random_data" => {
                let raw = iv.into_ident_or_string("model_warmup.inputs.value.random_data")?;
                random_data = parse_bool_param("model_warmup.inputs.value.random_data", &raw)?;
            }
            "input_data_file" => {
                let file = iv.into_string("model_warmup.inputs.value.input_data_file")?;
                if file.is_empty()
                    || file.contains('/')
                    || file.contains('\\')
                    || file == "."
                    || file == ".."
                    || file.contains("..")
                {
                    return Err(InferError::InvalidConfig(format!(
                        "invalid model_warmup.inputs['{}'].input_data_file '{}'",
                        key, file
                    )));
                }
                input_data_file = Some(file);
            }
            other => unknown_fields.push(format!("model_warmup.inputs.value.{other}")),
        }
    }

    let data_type = data_type.ok_or_else(|| {
        InferError::InvalidConfig(format!(
            "model_warmup.inputs['{}'].data_type is required",
            key
        ))
    })?;
    if dims.is_empty() {
        return Err(InferError::InvalidConfig(format!(
            "model_warmup.inputs['{}'].dims must not be empty",
            key
        )));
    }

    let source_count =
        usize::from(zero_data) + usize::from(random_data) + usize::from(input_data_file.is_some());
    if source_count > 1 {
        return Err(InferError::InvalidConfig(format!(
            "model_warmup.inputs['{}'] must specify at most one of zero_data, random_data, input_data_file",
            key
        )));
    }

    let data = if let Some(file) = input_data_file {
        WarmupInputData::File(file)
    } else if random_data {
        WarmupInputData::Random
    } else {
        WarmupInputData::Zero
    };

    Ok((
        key,
        WarmupInputSpec {
            data_type,
            dims,
            data,
        },
    ))
}

pub(crate) fn parse_bool_param(key: &str, raw: &str) -> Result<bool, InferError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(InferError::InvalidConfig(format!(
            "parameter '{}' expects bool, got '{}'",
            key, raw
        ))),
    }
}

#[derive(Debug)]
enum Value {
    String(String),
    Ident(String),
    Int(i64),
    List(Vec<Value>),
    Message(Vec<(String, Value)>),
}

impl Value {
    fn into_string(self, field: &str) -> Result<String, InferError> {
        match self {
            Value::String(s) => Ok(s),
            other => Err(InferError::InvalidConfig(format!(
                "field '{}' expects string, got {:?}",
                field, other
            ))),
        }
    }

    fn into_ident_or_string(self, field: &str) -> Result<String, InferError> {
        match self {
            Value::Ident(s) | Value::String(s) => Ok(s),
            other => Err(InferError::InvalidConfig(format!(
                "field '{}' expects enum/string, got {:?}",
                field, other
            ))),
        }
    }

    fn into_i64(self, field: &str) -> Result<i64, InferError> {
        match self {
            Value::Int(v) => Ok(v),
            other => Err(InferError::InvalidConfig(format!(
                "field '{}' expects integer, got {:?}",
                field, other
            ))),
        }
    }

    fn into_i64_list(self, field: &str) -> Result<Vec<i64>, InferError> {
        match self {
            Value::Int(v) => Ok(vec![v]),
            Value::List(items) => items.into_iter().map(|i| i.into_i64(field)).collect(),
            other => Err(InferError::InvalidConfig(format!(
                "field '{}' expects integer list, got {:?}",
                field, other
            ))),
        }
    }

    fn into_message(self, field: &str) -> Result<Vec<(String, Value)>, InferError> {
        match self {
            Value::Message(m) => Ok(m),
            other => Err(InferError::InvalidConfig(format!(
                "field '{}' expects message block {{ ... }}, got {:?}",
                field, other
            ))),
        }
    }

    fn into_message_list(self, field: &str) -> Result<Vec<Vec<(String, Value)>>, InferError> {
        match self {
            Value::Message(m) => Ok(vec![m]),
            Value::List(items) => items.into_iter().map(|i| i.into_message(field)).collect(),
            other => Err(InferError::InvalidConfig(format!(
                "field '{}' expects message or list of messages, got {:?}",
                field, other
            ))),
        }
    }
}

/// 轻量递归下降 Protobuf Text Format 解析器
struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let ch = self.peek()?;
        self.pos += 1;
        Some(ch)
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_ascii_whitespace() {
                self.pos += 1;
            } else if ch == b'#' {
                while let Some(c) = self.bump() {
                    if c == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn parse_fields(&mut self, closing: Option<u8>) -> Result<Vec<(String, Value)>, InferError> {
        let mut fields = Vec::new();
        loop {
            self.skip_ws_and_comments();
            match (self.peek(), closing) {
                (None, None) => break,
                (None, Some(c)) => {
                    return Err(InferError::InvalidConfig(format!(
                        "unexpected EOF, expected '{}'",
                        c as char
                    )));
                }
                (Some(b), Some(c)) if b == c => {
                    self.bump();
                    break;
                }
                _ => {}
            }

            let key = self.parse_ident()?;
            self.skip_ws_and_comments();
            if self.peek() == Some(b':') {
                self.bump();
                self.skip_ws_and_comments();
            }
            let value = self.parse_value()?;
            fields.push((key, value));

            self.skip_ws_and_comments();
            if matches!(self.peek(), Some(b',') | Some(b';')) {
                self.bump();
            }
        }
        Ok(fields)
    }

    fn parse_value(&mut self) -> Result<Value, InferError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some(b'{') => {
                self.bump();
                Ok(Value::Message(self.parse_fields(Some(b'}'))?))
            }
            Some(b'[') => {
                self.bump();
                let mut items = Vec::new();
                loop {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b']') {
                        self.bump();
                        break;
                    }
                    items.push(self.parse_value()?);
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b',') => {
                            self.bump();
                        }
                        Some(b']') => {
                            self.bump();
                            break;
                        }
                        other => {
                            return Err(InferError::InvalidConfig(format!(
                                "expected ',' or ']' in list at byte {}, got {:?}",
                                self.pos,
                                other.map(|b| b as char)
                            )));
                        }
                    }
                }
                Ok(Value::List(items))
            }
            Some(b'"') | Some(b'\'') => Ok(Value::String(self.parse_string()?)),
            Some(b'-') | Some(b'0'..=b'9') => Ok(Value::Int(self.parse_i64()?)),
            Some(_) => Ok(Value::Ident(self.parse_ident()?)),
            None => Err(InferError::InvalidConfig(
                "unexpected EOF while parsing value".into(),
            )),
        }
    }

    fn parse_ident(&mut self) -> Result<String, InferError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(InferError::InvalidConfig(format!(
                "expected identifier at byte {}",
                self.pos
            )));
        }
        Ok(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
    }

    fn parse_i64(&mut self) -> Result<i64, InferError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| {
            InferError::InvalidConfig(format!("invalid integer utf8 at byte {}: {}", start, e))
        })?;
        raw.parse::<i64>().map_err(|e| {
            InferError::InvalidConfig(format!("invalid integer '{}' at byte {}: {}", raw, start, e))
        })
    }

    fn parse_string(&mut self) -> Result<String, InferError> {
        let quote = self.bump().unwrap();
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            if ch == quote {
                return Ok(out);
            }
            if ch == b'\\' {
                let esc = self.bump().ok_or_else(|| {
                    InferError::InvalidConfig("unterminated escape sequence in string".into())
                })?;
                match esc {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'\\' => out.push('\\'),
                    b'"' => out.push('"'),
                    b'\'' => out.push('\''),
                    other => out.push(other as char),
                }
            } else {
                out.push(ch as char);
            }
        }
        Err(InferError::InvalidConfig(
            "unterminated string literal in config.pbtxt".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_standard_triton_config_pbtxt() {
        let raw = r#"
        # sample ascend model config
        name: "aigc_maxvit"
        backend: "ascend"
        max_batch_size: 2

        input [
          { name: "input", data_type: TYPE_FP32, dims: [ 3, 512, 512 ] }
        ]
        output [
          { name: "output", data_type: TYPE_FP32, dims: [ 1 ] }
        ]

        dynamic_batching {
          preferred_batch_size: [ 1, 2 ]
          max_queue_delay_microseconds: 2500
        }

        instance_group [
          { count: 2, kind: KIND_GPU, gpus: [ 0, 1 ] }
        ]

        parameters: {
          key: "max_queue_size"
          value: { string_value: "128" }
        }
        parameters: {
          key: "eager_dispatch_when_idle"
          value: { string_value: "true" }
        }
        "#;

        let cfg = parse_model_config_pbtxt(raw, true).unwrap();
        assert_eq!(cfg.name.as_deref(), Some("aigc_maxvit"));
        assert_eq!(cfg.backend, "ascend");
        assert_eq!(cfg.max_batch_size, 2);
        assert_eq!(cfg.inputs.len(), 1);
        assert_eq!(cfg.inputs[0].dims, vec![3, 512, 512]);
        assert_eq!(cfg.outputs[0].dtype, DataType::Fp32);

        let db = cfg.dynamic_batching.unwrap();
        assert_eq!(db.preferred_batch_sizes, vec![1, 2]);
        assert_eq!(db.max_queue_delay_us, 2500);
        assert!(db.eager_dispatch_when_idle);

        assert_eq!(cfg.instance_groups.len(), 1);
        assert_eq!(cfg.instance_groups[0].count, 2);
        assert_eq!(cfg.instance_groups[0].device_ids, vec![0, 1]);
        assert_eq!(
            cfg.parameters.get("max_queue_size").map(String::as_str),
            Some("128")
        );
    }

    #[test]
    fn parse_repeated_block_syntax_and_unknown_field_modes() {
        let raw = r#"
        name: "retinaface"
        backend: "mock"
        max_batch_size: 4
        input { name: "input" data_type: TYPE_FP32 dims: [ 3, 640, 640 ] }
        output { name: "output" data_type: TYPE_FP32 dims: [ 10, 4 ] }
        output { name: "output2" data_type: TYPE_FP32 dims: [ 10 ] }
        custom_unknown_knob: 42
        "#;

        assert!(parse_model_config_pbtxt(raw, true).is_err());

        let lenient = parse_model_config_pbtxt(raw, false).unwrap();
        assert_eq!(lenient.outputs.len(), 2);
        assert_eq!(lenient.unknown_fields, vec!["custom_unknown_knob"]);
    }

    #[test]
    fn tensorrt_platform_defaults_to_model_plan_filename() {
        let raw = r#"
        name: "resnet50"
        platform: "tensorrt_plan"
        max_batch_size: 8
        input [ { name: "input", data_type: TYPE_FP16, dims: [ 3, 224, 224 ] } ]
        output [ { name: "output", data_type: TYPE_FP16, dims: [ 1000 ] } ]
        "#;

        let cfg = parse_model_config_pbtxt(raw, true).unwrap();
        assert_eq!(cfg.backend, "tensorrt_plan");
        assert_eq!(cfg.default_model_filename, "model.plan");
    }

    #[test]
    fn onnxruntime_platform_defaults_to_model_onnx_filename() {
        let raw = r#"
        name: "face_detect_onnx"
        platform: "onnxruntime_onnx"
        max_batch_size: 8
        input [ { name: "input", data_type: TYPE_FP32, dims: [ 3, 224, 224 ] } ]
        output [ { name: "output", data_type: TYPE_FP32, dims: [ 2048 ] } ]
        "#;

        let cfg = parse_model_config_pbtxt(raw, true).unwrap();
        assert_eq!(cfg.backend, "onnxruntime_onnx");
        assert_eq!(cfg.default_model_filename, "model.onnx");
    }

    #[test]
    fn parse_triton_model_warmup_zero_random_and_file() {
        let raw = r#"
        name: "resnet50"
        platform: "onnxruntime_onnx"
        max_batch_size: 8
        input [ { name: "input", data_type: TYPE_FP32, dims: [ 3, 224, 224 ] } ]
        output [ { name: "output", data_type: TYPE_FP32, dims: [ 2048 ] } ]
        model_warmup [
          {
            name: "bs1_zero"
            batch_size: 1
            count: 2
            inputs {
              key: "input"
              value: {
                data_type: TYPE_FP32
                dims: [ 3, 224, 224 ]
                zero_data: true
              }
            }
          },
          {
            name: "bs8_random"
            batch_size: 8
            inputs {
              key: "input"
              value: {
                data_type: TYPE_FP32
                dims: [ 3, 224, 224 ]
                random_data: true
              }
            }
          }
        ]
        model_warmup {
          name: "bs1_file"
          batch_size: 1
          inputs {
            key: "input"
            value: {
              data_type: TYPE_FP32
              dims: [ 3, 224, 224 ]
              input_data_file: "sample.bin"
            }
          }
        }
        "#;

        let cfg = parse_model_config_pbtxt(raw, true).unwrap();
        assert_eq!(cfg.model_warmup.len(), 3);
        assert_eq!(cfg.model_warmup[0].name, "bs1_zero");
        assert_eq!(cfg.model_warmup[0].batch_size, 1);
        assert_eq!(cfg.model_warmup[0].count, 2);
        assert_eq!(cfg.model_warmup[0].inputs["input"].data, WarmupInputData::Zero);
        assert_eq!(cfg.model_warmup[1].batch_size, 8);
        assert_eq!(
            cfg.model_warmup[1].inputs["input"].data,
            WarmupInputData::Random
        );
        assert_eq!(
            cfg.model_warmup[2].inputs["input"].data,
            WarmupInputData::File("sample.bin".into())
        );

        // 冲突数据源必须显式拒绝
        let bad = r#"
        name: "bad"
        model_warmup {
          name: "conflict"
          inputs {
            key: "input"
            value: { data_type: TYPE_FP32 dims: [ 1 ] zero_data: true random_data: true }
          }
        }
        "#;
        assert!(parse_model_config_pbtxt(bad, true).is_err());
    }
}
