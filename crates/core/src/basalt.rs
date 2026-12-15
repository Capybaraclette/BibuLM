use crate::gguf::{GgufMetadata, TensorMemorySummary, infer_quant_from_filename};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use thiserror::Error;

const BASALT_MAGIC: &[u8; 8] = b"BASALTMF";
const BASALT_SUPPORTED_VERSION: u32 = 2;
const MAX_SECTIONS: u32 = 511;
const SECTION_ENTRY_BYTES: usize = 128;
const MAX_META_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TEMPLATE_BYTES: u64 = 1024 * 1024;
const MAX_TEMPLATE_PREVIEW_BYTES: usize = 64 * 1024;

#[derive(Debug, Error)]
pub enum BasaltError {
    #[error("I/O error reading .basalt file: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid .basalt magic header")]
    InvalidMagic,
    #[error("Unsupported .basalt container version: {0}")]
    UnsupportedVersion(u32),
    #[error("Malformed .basalt container: {0}")]
    Malformed(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasaltMetadata {
    pub path: PathBuf,
    pub version: u32,
    pub total_size_bytes: u64,
    pub name: Option<String>,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub parameter_count: Option<u64>,
    pub layer_count: Option<u32>,
    #[serde(default)]
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    #[serde(default)]
    pub head_count_kv_per_layer: Vec<u32>,
    #[serde(default)]
    pub key_length: Option<u32>,
    #[serde(default)]
    pub value_length: Option<u32>,
    #[serde(default)]
    pub key_length_swa: Option<u32>,
    #[serde(default)]
    pub value_length_swa: Option<u32>,
    #[serde(default)]
    pub sliding_window: Option<u32>,
    #[serde(default)]
    pub sliding_window_pattern_interval: Option<u32>,
    #[serde(default)]
    pub sliding_window_pattern_layers: Vec<bool>,
    #[serde(default)]
    pub shared_kv_layers: Option<u32>,
    #[serde(default)]
    pub kv_lora_rank: Option<u32>,
    #[serde(default)]
    pub key_length_mla: Option<u32>,
    #[serde(default)]
    pub value_length_mla: Option<u32>,
    #[serde(default)]
    pub rope_dimension_count: Option<u32>,
    #[serde(default)]
    pub full_attention_interval: Option<u32>,
    #[serde(default)]
    pub ssm_state_size: Option<u32>,
    #[serde(default)]
    pub ssm_conv_kernel: Option<u32>,
    #[serde(default)]
    pub ssm_inner_size: Option<u32>,
    #[serde(default)]
    pub ssm_group_count: Option<u32>,
    pub context_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub is_moe: bool,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub has_engram: bool,
    #[serde(default)]
    pub vision_bytes: u64,
    #[serde(default)]
    pub tensor_summary: TensorMemorySummary,
    pub supports_reasoning: bool,
    pub supports_reasoning_effort: bool,
    #[serde(default)]
    pub reasoning_effort_levels: Vec<String>,
    pub supports_enable_thinking: bool,
    pub supports_tools: bool,
    pub chat_template: Option<String>,
}

struct SectionSpan {
    name: String,
    offset: u64,
    bytes: u64,
}

/// Parses the 64 KiB header and `meta` / `chat_template.jinja` sections of a v2 `.basalt` pack.
pub fn parse_basalt_file(path: &Path) -> Result<BasaltMetadata, BasaltError> {
    let file = File::open(path)?;
    let actual_size = file.metadata()?.len();
    let mut reader = BufReader::new(file);

    let mut hdr = [0u8; 64];
    reader.read_exact(&mut hdr)?;
    if &hdr[0..8] != BASALT_MAGIC {
        return Err(BasaltError::InvalidMagic);
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if version != BASALT_SUPPORTED_VERSION {
        return Err(BasaltError::UnsupportedVersion(version));
    }
    let n_sections = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    if n_sections > MAX_SECTIONS {
        return Err(BasaltError::Malformed(format!(
            "section count {n_sections} exceeds {MAX_SECTIONS}"
        )));
    }
    let file_bytes = u64::from_le_bytes(hdr[16..24].try_into().unwrap());

    let mut sections = Vec::with_capacity(n_sections as usize);
    let mut section_names = HashSet::with_capacity(n_sections as usize);
    let mut entry_buf = [0u8; SECTION_ENTRY_BYTES];
    for _ in 0..n_sections {
        reader.read_exact(&mut entry_buf)?;
        let raw_name = &entry_buf[0..64];
        let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(64);
        let name = String::from_utf8_lossy(&raw_name[..nul]).into_owned();
        let offset = u64::from_le_bytes(entry_buf[64..72].try_into().unwrap());
        let bytes = u64::from_le_bytes(entry_buf[72..80].try_into().unwrap());
        section_names.insert(name.clone());
        sections.push(SectionSpan {
            name,
            offset,
            bytes,
        });
    }

    let has_vision = section_names
        .iter()
        .any(|s| s == "vision/mmproj" || s.starts_with("vision/"));
    let has_mtp = section_names.contains("mtp/dense") || section_names.contains("dspark/gguf");
    let has_experts_section = section_names.contains("experts");
    let has_engram = section_names.contains("engram");
    let experts_sec_bytes: u64 = sections
        .iter()
        .filter(|s| s.name == "experts")
        .map(|s| s.bytes)
        .sum();
    let vision_sec_bytes: u64 = sections
        .iter()
        .filter(|s| s.name == "vision/mmproj" || s.name.starts_with("vision/"))
        .map(|s| s.bytes)
        .sum();
    let mtp_sec_bytes: u64 = sections
        .iter()
        .filter(|s| s.name == "mtp/dense" || s.name == "dspark/gguf")
        .map(|s| s.bytes)
        .sum();
    let engram_sec_bytes: u64 = sections
        .iter()
        .filter(|s| s.name == "engram")
        .map(|s| s.bytes)
        .sum();
    let gguf_sec_bytes: u64 = sections
        .iter()
        .filter(|s| s.name == "gguf")
        .map(|s| s.bytes)
        .sum();

    let mut meta = BasaltMetadata {
        path: path.to_path_buf(),
        version,
        total_size_bytes: actual_size.max(file_bytes),
        name: None,
        architecture: None,
        quantization: infer_quant_from_filename(path).or_else(|| Some("BASALT".to_string())),
        parameter_count: None,
        layer_count: None,
        embedding_length: None,
        head_count: None,
        head_count_kv: None,
        head_count_kv_per_layer: Vec::new(),
        key_length: None,
        value_length: None,
        key_length_swa: None,
        value_length_swa: None,
        sliding_window: None,
        sliding_window_pattern_interval: None,
        sliding_window_pattern_layers: Vec::new(),
        shared_kv_layers: None,
        kv_lora_rank: None,
        key_length_mla: None,
        value_length_mla: None,
        rope_dimension_count: None,
        full_attention_interval: None,
        ssm_state_size: None,
        ssm_conv_kernel: None,
        ssm_inner_size: None,
        ssm_group_count: None,
        context_length: None,
        expert_count: None,
        expert_used_count: None,
        is_moe: has_experts_section,
        has_mtp,
        has_vision,
        has_engram,
        vision_bytes: vision_sec_bytes,
        tensor_summary: TensorMemorySummary::default(),
        supports_reasoning: false,
        supports_reasoning_effort: false,
        reasoning_effort_levels: Vec::new(),
        supports_enable_thinking: false,
        supports_tools: false,
        chat_template: None,
    };

    if let Some(span) = sections.iter().find(|s| s.name == "meta")
        && span.bytes > 0
        && span.bytes <= MAX_META_BYTES
        && span.offset.saturating_add(span.bytes) <= actual_size
    {
        reader.seek(SeekFrom::Start(span.offset))?;
        let mut buf = vec![0u8; span.bytes as usize];
        reader.read_exact(&mut buf)?;
        if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&buf) {
            apply_meta_json(&mut meta, &json);
        }
    }

    fold_section_sizes(
        &mut meta,
        experts_sec_bytes,
        mtp_sec_bytes,
        engram_sec_bytes,
        gguf_sec_bytes,
    );

    if let Some(span) = sections
        .iter()
        .find(|s| s.name == "tokenizer/chat_template.jinja")
        && span.bytes > 0
        && span.bytes <= MAX_TEMPLATE_BYTES
        && span.offset.saturating_add(span.bytes) <= actual_size
    {
        reader.seek(SeekFrom::Start(span.offset))?;
        let to_read = (span.bytes as usize).min(MAX_TEMPLATE_PREVIEW_BYTES);
        let mut buf = vec![0u8; to_read];
        reader.read_exact(&mut buf)?;
        let tpl = String::from_utf8_lossy(&buf).into_owned();
        let low = tpl.to_ascii_lowercase();
        meta.supports_reasoning_effort = low.contains("reasoning_effort");
        meta.reasoning_effort_levels = crate::gguf::extract_reasoning_effort_levels(&low);
        meta.supports_enable_thinking = low.contains("enable_thinking");
        meta.supports_reasoning = meta.supports_reasoning_effort
            || meta.supports_enable_thinking
            || low.contains("<think>")
            || low.contains("reasoning_content");
        meta.supports_tools = low.contains("tool_call") || low.contains("tools");
        meta.chat_template = Some(tpl);
    }

    Ok(meta)
}

fn apply_meta_json(meta: &mut BasaltMetadata, json: &serde_json::Value) {
    let gguf_kv = json.get("gguf_kv");
    meta.name = json
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| kv_str(gguf_kv, "general.name"));

    let arch = kv_str(gguf_kv, "general.architecture").or_else(|| {
        json.get("architecture")
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned)
    });
    meta.architecture = arch.clone();

    if let Some(ref arch_key) = arch {
        meta.context_length = kv_u32(gguf_kv, &format!("{arch_key}.context_length"));
        meta.layer_count = kv_u32(gguf_kv, &format!("{arch_key}.block_count"));
        meta.embedding_length = kv_u32(gguf_kv, &format!("{arch_key}.embedding_length"));
        meta.head_count = kv_u32(gguf_kv, &format!("{arch_key}.attention.head_count"));
        meta.head_count_kv_per_layer =
            kv_u32_vec(gguf_kv, &format!("{arch_key}.attention.head_count_kv"));
        meta.head_count_kv = kv_u32(gguf_kv, &format!("{arch_key}.attention.head_count_kv"))
            .or_else(|| {
                meta.head_count_kv_per_layer
                    .iter()
                    .copied()
                    .find(|&c| c > 0)
            });
        meta.sliding_window = kv_u32(gguf_kv, &format!("{arch_key}.attention.sliding_window"));
        meta.sliding_window_pattern_interval = kv_u32(
            gguf_kv,
            &format!("{arch_key}.attention.sliding_window_pattern"),
        );
        meta.sliding_window_pattern_layers = kv_bool_vec(
            gguf_kv,
            &format!("{arch_key}.attention.sliding_window_pattern"),
        );
        meta.shared_kv_layers = kv_u32(gguf_kv, &format!("{arch_key}.attention.shared_kv_layers"));
        meta.kv_lora_rank = kv_u32(gguf_kv, &format!("{arch_key}.attention.kv_lora_rank"));
        meta.key_length_mla = kv_u32(gguf_kv, &format!("{arch_key}.attention.key_length_mla"));
        meta.value_length_mla = kv_u32(gguf_kv, &format!("{arch_key}.attention.value_length_mla"));
        meta.rope_dimension_count = kv_u32(gguf_kv, &format!("{arch_key}.rope.dimension_count"));
        meta.full_attention_interval =
            kv_u32(gguf_kv, &format!("{arch_key}.full_attention_interval"));
        meta.ssm_state_size = kv_u32(gguf_kv, &format!("{arch_key}.ssm.state_size"));
        meta.ssm_conv_kernel = kv_u32(gguf_kv, &format!("{arch_key}.ssm.conv_kernel"));
        meta.ssm_inner_size = kv_u32(gguf_kv, &format!("{arch_key}.ssm.inner_size"));
        meta.ssm_group_count = kv_u32(gguf_kv, &format!("{arch_key}.ssm.group_count"));

        let base_key_len = kv_u32(gguf_kv, &format!("{arch_key}.attention.key_length"));
        let base_val_len = kv_u32(gguf_kv, &format!("{arch_key}.attention.value_length"));
        let full_key_len = kv_u32(gguf_kv, &format!("{arch_key}.attention.key_length_full"));
        let swa_key_len = kv_u32(gguf_kv, &format!("{arch_key}.attention.key_length_swa"));
        let swa_val_len = kv_u32(gguf_kv, &format!("{arch_key}.attention.value_length_swa"));

        if let Some(fk) = full_key_len {
            meta.key_length = Some(fk);
            meta.value_length = Some(fk);
            meta.key_length_swa = swa_key_len.or(base_key_len);
            meta.value_length_swa = swa_val_len.or(base_val_len).or(meta.key_length_swa);
        } else {
            meta.key_length = base_key_len;
            meta.value_length = base_val_len;
            meta.key_length_swa = swa_key_len;
            meta.value_length_swa = swa_val_len;
        }

        if meta.head_count_kv_per_layer.is_empty()
            && !meta.sliding_window_pattern_layers.is_empty()
            && let (Some(swa_kv), Some(full_kv)) = (
                meta.head_count_kv,
                kv_u32(gguf_kv, &format!("{arch_key}.attention.head_count_kv_full")),
            )
        {
            meta.head_count_kv_per_layer = meta
                .sliding_window_pattern_layers
                .iter()
                .map(|&is_swa| if is_swa { swa_kv } else { full_kv })
                .collect();
        }

        meta.expert_count = kv_u32(gguf_kv, &format!("{arch_key}.expert_count"));
        meta.expert_used_count = kv_u32(gguf_kv, &format!("{arch_key}.expert_used_count"));
        if meta.expert_count.is_some_and(|c| c > 0) {
            meta.is_moe = true;
        }
    }
    if json.get("assistant").is_some_and(|v| !v.is_null()) {
        meta.has_mtp = true;
    }
    meta.parameter_count = json
        .get("parameter_count")
        .and_then(|v| v.as_u64())
        .or_else(|| kv_u64(gguf_kv, "general.parameter_count"));

    if let Some(tensors) = json.get("tensors").and_then(|v| v.as_object()) {
        parse_basalt_tensors(meta, tensors);
    }

    if let Some(tpl) = kv_str(gguf_kv, "tokenizer.chat_template") {
        let low = tpl.to_ascii_lowercase();
        meta.supports_reasoning_effort |= low.contains("reasoning_effort");
        for level in crate::gguf::extract_reasoning_effort_levels(&low) {
            if !meta.reasoning_effort_levels.contains(&level) {
                meta.reasoning_effort_levels.push(level);
            }
        }
        meta.supports_enable_thinking |= low.contains("enable_thinking");
        meta.supports_reasoning |= meta.supports_reasoning_effort
            || meta.supports_enable_thinking
            || low.contains("<think>");
        meta.supports_tools |= low.contains("tool_call") || low.contains("tools");
        meta.chat_template = Some(tpl);
    }
}

fn parse_basalt_tensors(
    meta: &mut BasaltMetadata,
    tensors: &serde_json::Map<String, serde_json::Value>,
) {
    let mut sum = TensorMemorySummary::default();
    for (name, val) in tensors {
        let bytes = val.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        if let Some(shape) = val.get("shape").and_then(|v| v.as_array()) {
            let elems: u64 = shape
                .iter()
                .filter_map(|d| d.as_u64())
                .fold(1u64, |acc, d| acc.saturating_mul(d));
            if !shape.is_empty() {
                sum.total_parameters = sum.total_parameters.saturating_add(elems);
            }
        }
        if bytes == 0 {
            continue;
        }
        sum.total_tensor_bytes = sum.total_tensor_bytes.saturating_add(bytes);
        let low = name.to_ascii_lowercase();
        if low.starts_with("token_embd") {
            sum.token_embd_bytes = sum.token_embd_bytes.saturating_add(bytes);
        } else if low.starts_with("per_layer_token_embd") || low.starts_with("engram") {
            sum.per_layer_embd_bytes = sum.per_layer_embd_bytes.saturating_add(bytes);
        } else if low.starts_with("mtp.")
            || low.starts_with("nextn.")
            || low.starts_with("assistant.")
            || low.starts_with("drafter.")
            || low.contains(".nextn.")
        {
            meta.has_mtp = true;
            sum.non_layer_mtp_bytes = sum.non_layer_mtp_bytes.saturating_add(bytes);
        } else if let Some(after_blk) = low.strip_prefix("blk.")
            && let Some((idx_str, rest)) = after_blk.split_once('.')
            && let Ok(layer_idx) = idx_str.parse::<u32>()
        {
            if rest.contains("_exps") {
                *sum.per_layer_routed_expert_bytes
                    .entry(layer_idx)
                    .or_insert(0) += bytes;
            } else {
                *sum.per_layer_hot_bytes.entry(layer_idx).or_insert(0) += bytes;
            }
        } else {
            sum.non_layer_hot_bytes = sum.non_layer_hot_bytes.saturating_add(bytes);
        }
    }
    meta.tensor_summary = sum;
}

fn fold_section_sizes(
    meta: &mut BasaltMetadata,
    experts_sec_bytes: u64,
    mtp_sec_bytes: u64,
    engram_sec_bytes: u64,
    gguf_sec_bytes: u64,
) {
    let sum = &mut meta.tensor_summary;
    if experts_sec_bytes > 0 && sum.total_routed_expert_bytes() == 0 {
        let layers = meta.layer_count.unwrap_or(1).max(1);
        let per_layer = experts_sec_bytes / (layers as u64);
        let rem = experts_sec_bytes % (layers as u64);
        for i in 0..layers {
            let add = per_layer + if i == 0 { rem } else { 0 };
            sum.per_layer_routed_expert_bytes.insert(i, add);
        }
        sum.total_tensor_bytes = sum.total_tensor_bytes.saturating_add(experts_sec_bytes);
    }
    if mtp_sec_bytes > 0 && sum.total_mtp_bytes() == 0 {
        sum.non_layer_mtp_bytes = sum.non_layer_mtp_bytes.saturating_add(mtp_sec_bytes);
        sum.total_tensor_bytes = sum.total_tensor_bytes.saturating_add(mtp_sec_bytes);
    }
    if engram_sec_bytes > 0 && sum.per_layer_embd_bytes == 0 {
        sum.per_layer_embd_bytes = engram_sec_bytes;
        sum.total_tensor_bytes = sum.total_tensor_bytes.saturating_add(engram_sec_bytes);
    }
    if sum.total_tensor_bytes == 0 && gguf_sec_bytes > 0 {
        sum.non_layer_hot_bytes = gguf_sec_bytes;
        sum.total_tensor_bytes = gguf_sec_bytes;
    }
}

impl BasaltMetadata {
    /// Converts `.basalt` container metadata into a [`GgufMetadata`] struct for memory estimation.
    pub fn to_gguf_metadata(&self) -> GgufMetadata {
        GgufMetadata {
            path: self.path.clone(),
            shard_paths: vec![self.path.clone()],
            gguf_version: self.version,
            total_size_bytes: self.total_size_bytes,
            architecture: self.architecture.clone(),
            name: self.name.clone(),
            size_label: None,
            file_type: None,
            quantization: self.quantization.clone(),
            parameter_count: self.parameter_count.or_else(|| {
                (self.tensor_summary.total_parameters > 0)
                    .then_some(self.tensor_summary.total_parameters)
            }),
            block_count: self.layer_count,
            effective_block_count: self.layer_count,
            context_length: self.context_length,
            embedding_length: self.embedding_length,
            head_count: self.head_count,
            head_count_kv: self.head_count_kv,
            head_count_kv_per_layer: self.head_count_kv_per_layer.clone(),
            key_length: self.key_length,
            value_length: self.value_length,
            key_length_swa: self.key_length_swa,
            value_length_swa: self.value_length_swa,
            sliding_window: self.sliding_window,
            sliding_window_pattern_interval: self.sliding_window_pattern_interval,
            sliding_window_pattern_layers: self.sliding_window_pattern_layers.clone(),
            shared_kv_layers: self.shared_kv_layers,
            kv_lora_rank: self.kv_lora_rank,
            key_length_mla: self.key_length_mla,
            value_length_mla: self.value_length_mla,
            rope_dimension_count: self.rope_dimension_count,
            rope_freq_base: None,
            expert_count: self.expert_count,
            expert_used_count: self.expert_used_count,
            is_moe: self.is_moe,
            full_attention_interval: self.full_attention_interval,
            ssm_state_size: self.ssm_state_size,
            ssm_conv_kernel: self.ssm_conv_kernel,
            ssm_inner_size: self.ssm_inner_size,
            ssm_group_count: self.ssm_group_count,
            ssm_time_step_rank: None,
            nextn_predict_layers: if self.has_mtp { Some(1) } else { None },
            has_mtp: self.has_mtp,
            has_per_layer_embd: self.has_engram || self.tensor_summary.per_layer_embd_bytes > 0,
            ple_layers: Vec::new(),
            ple_ngram_size: None,
            attention_indexer_head_count: None,
            attention_indexer_key_length: None,
            attention_indexer_kpool: None,
            attention_indexer_source_layers: Vec::new(),
            chat_template: self.chat_template.clone(),
            supports_reasoning: self.supports_reasoning,
            supports_reasoning_effort: self.supports_reasoning_effort,
            reasoning_effort_levels: self.reasoning_effort_levels.clone(),
            supports_enable_thinking: self.supports_enable_thinking,
            supports_tools: self.supports_tools,
            is_embedding: false,
            tokenizer_model: None,
            tokenizer_pre: None,
            vocab_size: None,
            tensor_count: 0,
            tensor_summary: self.tensor_summary.clone(),
        }
    }
}

/// Returns the supported Basalt `--kv` cache formats for a given model architecture,
/// matching Basalt's model matrix (`fp16`, `fp8`, `int8`, `nvfp4`, `q4_0`, `k8v4`, `k8v5`).
pub fn basalt_supported_kv_formats(arch: Option<&str>) -> &'static [&'static str] {
    let low = arch.unwrap_or("").trim().to_ascii_lowercase();
    if low == "gemma4" || low.starts_with("gemma4") {
        &["fp16", "fp8"]
    } else if low.starts_with("deepseek") || low.starts_with("ernie") {
        &["fp8", "fp16"]
    } else if low.starts_with("hy4") {
        &["fp16", "fp8"]
    } else if low.starts_with("inkling") {
        &["fp16", "fp8", "int8", "nvfp4"]
    } else if low.starts_with("qwen4") {
        &["fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5"]
    } else if low.starts_with("qwen35")
        || low.starts_with("qwen36")
        || low.starts_with("qwen38")
        || low.starts_with("qwen")
    {
        &["fp16", "int8", "nvfp4", "k8v5"]
    } else if low.starts_with("glm") {
        &["fp16"]
    } else {
        &["fp16", "fp8", "int8", "nvfp4", "q4_0"]
    }
}

/// Returns the default `--kv` format used by Basalt when `--kv` is omitted for `arch`.
pub fn basalt_default_kv_format(arch: Option<&str>) -> &'static str {
    let low = arch.unwrap_or("").trim().to_ascii_lowercase();
    if low.starts_with("deepseek") || low.starts_with("ernie") {
        "fp8"
    } else {
        "fp16"
    }
}

fn kv_str(gguf_kv: Option<&serde_json::Value>, key: &str) -> Option<String> {
    gguf_kv?
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn kv_u32(gguf_kv: Option<&serde_json::Value>, key: &str) -> Option<u32> {
    gguf_kv?
        .get(key)?
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
}

fn kv_u64(gguf_kv: Option<&serde_json::Value>, key: &str) -> Option<u64> {
    gguf_kv?.get(key)?.as_u64()
}

fn kv_u32_vec(gguf_kv: Option<&serde_json::Value>, key: &str) -> Vec<u32> {
    gguf_kv
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect()
        })
        .unwrap_or_default()
}

fn kv_bool_vec(gguf_kv: Option<&serde_json::Value>, key: &str) -> Vec<bool> {
    gguf_kv
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|item| item.as_bool()).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use uuid::Uuid;

    pub fn build_test_basalt_bytes(meta_json: &str, chat_tpl: &str, sections: &[&str]) -> Vec<u8> {
        let header_bytes = 64 * 1024usize;
        let meta_offset = header_bytes as u64;
        let meta_bytes = meta_json.as_bytes();
        let tpl_offset = meta_offset + ((meta_bytes.len() + 4095) & !4095) as u64;
        let tpl_bytes = chat_tpl.as_bytes();
        let total_len = (tpl_offset as usize) + tpl_bytes.len();

        let mut buf = vec![0u8; total_len];
        buf[0..8].copy_from_slice(BASALT_MAGIC);
        buf[8..12].copy_from_slice(&BASALT_SUPPORTED_VERSION.to_le_bytes());
        let total_sections = 2 + sections.len() as u32;
        buf[12..16].copy_from_slice(&total_sections.to_le_bytes());
        buf[16..24].copy_from_slice(&(total_len as u64).to_le_bytes());

        let write_entry = |buf: &mut [u8], idx: usize, name: &str, off: u64, len: u64| {
            let base = 64 + idx * SECTION_ENTRY_BYTES;
            let nb = name.as_bytes();
            let copy_len = nb.len().min(63);
            buf[base..base + copy_len].copy_from_slice(&nb[..copy_len]);
            buf[base + 64..base + 72].copy_from_slice(&off.to_le_bytes());
            buf[base + 72..base + 80].copy_from_slice(&len.to_le_bytes());
        };

        write_entry(&mut buf, 0, "meta", meta_offset, meta_bytes.len() as u64);
        write_entry(
            &mut buf,
            1,
            "tokenizer/chat_template.jinja",
            tpl_offset,
            tpl_bytes.len() as u64,
        );
        for (i, sec) in sections.iter().enumerate() {
            write_entry(&mut buf, 2 + i, sec, 0, 0);
        }

        buf[meta_offset as usize..meta_offset as usize + meta_bytes.len()]
            .copy_from_slice(meta_bytes);
        buf[tpl_offset as usize..tpl_offset as usize + tpl_bytes.len()].copy_from_slice(tpl_bytes);
        buf
    }

    #[test]
    fn parses_v2_basalt_header_meta_and_capabilities() {
        let dir = std::env::temp_dir().join(format!("bibulm_basalt_parse_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("Qwen4-35B-A3B-NVFP4.basalt");
        let meta_json = serde_json::json!({
            "name": "Qwen4-35B-A3B",
            "gguf_kv": {
                "general.architecture": "qwen4moe",
                "qwen4moe.context_length": 262144,
                "qwen4moe.block_count": 48,
                "qwen4moe.attention.head_count": 32,
                "qwen4moe.attention.head_count_kv": 4,
                "qwen4moe.expert_count": 128,
                "qwen4moe.expert_used_count": 8
            }
        })
        .to_string();
        let tpl = "{% if enable_thinking %}<think>{% endif %}{% if tools %}tool_call{% endif %}";
        let bytes = build_test_basalt_bytes(
            &meta_json,
            tpl,
            &["experts", "vision/mmproj", "mtp/dense", "engram"],
        );
        File::create(&path).unwrap().write_all(&bytes).unwrap();

        let parsed = parse_basalt_file(&path).unwrap();
        assert_eq!(parsed.version, 2);
        assert_eq!(parsed.name.as_deref(), Some("Qwen4-35B-A3B"));
        assert_eq!(parsed.architecture.as_deref(), Some("qwen4moe"));
        assert_eq!(parsed.quantization.as_deref(), Some("NVFP4"));
        assert_eq!(parsed.context_length, Some(262144));
        assert_eq!(parsed.layer_count, Some(48));
        assert_eq!(parsed.head_count, Some(32));
        assert_eq!(parsed.head_count_kv, Some(4));
        assert_eq!(parsed.expert_count, Some(128));
        assert_eq!(parsed.expert_used_count, Some(8));
        assert!(parsed.is_moe);
        assert!(parsed.has_vision);
        assert!(parsed.has_mtp);
        assert!(parsed.has_engram);
        assert!(parsed.supports_enable_thinking);
        assert!(parsed.supports_reasoning);
        assert!(parsed.supports_tools);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_gemma4_basalt_tensors_and_converts_to_gguf_metadata() {
        let dir = std::env::temp_dir().join(format!("bibulm_basalt_gemma4_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("Gemma-4-12B-it-F8.basalt");
        let meta_json = serde_json::json!({
            "name": "Gemma 4 12B",
            "gguf_kv": {
                "general.architecture": "gemma4",
                "gemma4.context_length": 262144,
                "gemma4.block_count": 6,
                "gemma4.embedding_length": 3840,
                "gemma4.attention.head_count": 16,
                "gemma4.attention.head_count_kv": 8,
                "gemma4.attention.head_count_kv_full": 1,
                "gemma4.attention.key_length": 256,
                "gemma4.attention.key_length_full": 512,
                "gemma4.attention.sliding_window": 1024,
                "gemma4.attention.sliding_window_pattern": [true, true, true, true, true, false]
            },
            "assistant": {"source": "gemma4-12b-it-assistant"},
            "tensors": {
                "token_embd.weight": {"bytes": 2013265920u64, "shape": [3840, 262144]},
                "output.weight": {"bytes": 1006632960u64, "shape": [3840, 262144]},
                "blk.0.attn_q.weight": {"bytes": 250000000u64},
                "assistant.blk.0.weight": {"bytes": 128000000u64}
            }
        })
        .to_string();
        let bytes = build_test_basalt_bytes(&meta_json, "", &["gguf"]);
        File::create(&path).unwrap().write_all(&bytes).unwrap();

        let parsed = parse_basalt_file(&path).unwrap();
        assert_eq!(parsed.head_count_kv_per_layer, vec![8, 8, 8, 8, 8, 1]);
        assert_eq!(parsed.key_length, Some(512));
        assert_eq!(parsed.key_length_swa, Some(256));
        assert_eq!(parsed.tensor_summary.token_embd_bytes, 2013265920);
        assert_eq!(parsed.tensor_summary.non_layer_hot_bytes, 1006632960);
        assert_eq!(
            parsed.tensor_summary.per_layer_hot_bytes.get(&0),
            Some(&250000000)
        );
        assert_eq!(parsed.tensor_summary.non_layer_mtp_bytes, 128000000);
        assert!(parsed.has_mtp);

        let gguf = parsed.to_gguf_metadata();
        assert_eq!(gguf.head_count_kv_per_layer, vec![8, 8, 8, 8, 8, 1]);
        assert_eq!(gguf.key_length, Some(512));
        assert_eq!(gguf.key_length_swa, Some(256));
        assert_eq!(gguf.tensor_summary.token_embd_bytes, 2013265920);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn basalt_kv_matrix_matches_model_architectures() {
        assert_eq!(basalt_default_kv_format(Some("gemma4")), "fp16");
        assert_eq!(
            basalt_supported_kv_formats(Some("gemma4")),
            &["fp16", "fp8"]
        );
        assert_eq!(basalt_default_kv_format(Some("deepseek41")), "fp8");
        assert_eq!(
            basalt_supported_kv_formats(Some("deepseek41")),
            &["fp8", "fp16"]
        );
        assert_eq!(basalt_default_kv_format(Some("ernie55")), "fp8");
        assert_eq!(
            basalt_supported_kv_formats(Some("qwen4exp")),
            &["fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5"]
        );
        assert_eq!(
            basalt_supported_kv_formats(Some("inkling2")),
            &["fp16", "fp8", "int8", "nvfp4"]
        );
        assert_eq!(basalt_supported_kv_formats(Some("glm5next")), &["fp16"]);
    }
}
