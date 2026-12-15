use crate::gguf::{GgufMetadata, TensorMemorySummary, infer_quant_from_filename};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use thiserror::Error;

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_JSON_CONFIG_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CHAT_TEMPLATE_PREVIEW_BYTES: usize = 64 * 1024;

#[derive(Debug, Error)]
pub enum SafetensorsError {
    #[error("I/O error reading HuggingFace model directory: {0}")]
    Io(#[from] std::io::Error),
    #[error("Missing config.json in {0}")]
    MissingConfig(PathBuf),
    #[error("Invalid JSON in {0}: {1}")]
    InvalidJson(PathBuf, String),
    #[error("No .safetensors files found in {0}")]
    NoSafetensors(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HfSafetensorsMetadata {
    pub path: PathBuf,
    pub repo_id: Option<String>,
    pub total_size_bytes: u64,
    pub shard_count: usize,
    pub name: Option<String>,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub torch_dtype: Option<String>,
    pub quant_method: Option<String>,
    pub parameter_count: Option<u64>,
    pub layer_count: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    #[serde(default)]
    pub head_count_kv_per_layer: Vec<u32>,
    pub key_length: Option<u32>,
    pub value_length: Option<u32>,
    pub key_length_swa: Option<u32>,
    pub value_length_swa: Option<u32>,
    pub sliding_window: Option<u32>,
    pub sliding_window_pattern_interval: Option<u32>,
    #[serde(default)]
    pub sliding_window_pattern_layers: Vec<bool>,
    pub shared_kv_layers: Option<u32>,
    pub kv_lora_rank: Option<u32>,
    pub key_length_mla: Option<u32>,
    pub value_length_mla: Option<u32>,
    pub rope_dimension_count: Option<u32>,
    pub full_attention_interval: Option<u32>,
    pub ssm_state_size: Option<u32>,
    pub ssm_conv_kernel: Option<u32>,
    pub ssm_inner_size: Option<u32>,
    pub ssm_group_count: Option<u32>,
    pub context_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub is_moe: bool,
    pub has_mtp: bool,
    pub nextn_predict_layers: Option<u32>,
    pub has_vision: bool,
    pub has_engram: bool,
    pub ple_ngram_size: Option<u32>,
    pub attention_indexer_head_count: Option<u32>,
    pub attention_indexer_key_length: Option<u32>,
    pub attention_indexer_kpool: Option<u32>,
    #[serde(default)]
    pub attention_indexer_source_layers: Vec<u32>,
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
    pub is_embedding: bool,
    pub vocab_size: Option<u32>,
}

/// Returns `true` when `dir` looks like a local HuggingFace Safetensors model directory
/// (`config.json` + at least one `*.safetensors` or `model.safetensors.index.json`).
pub fn is_hf_safetensors_dir(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join("config.json").is_file() {
        return false;
    }
    if dir.join("model.safetensors.index.json").is_file() {
        return true;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        let p = e.path();
        p.is_file()
            && p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    })
}

/// Inspects a local HuggingFace model directory (`config.json` + `.safetensors` shard headers +
/// optional `tokenizer_config.json` / `chat_template.jinja`) without loading weight payloads.
pub fn parse_hf_model_dir(dir: &Path) -> Result<HfSafetensorsMetadata, SafetensorsError> {
    let config_path = dir.join("config.json");
    if !config_path.is_file() {
        return Err(SafetensorsError::MissingConfig(dir.to_path_buf()));
    }
    let config_meta = fs::metadata(&config_path)?;
    if config_meta.len() > MAX_JSON_CONFIG_BYTES {
        return Err(SafetensorsError::InvalidJson(
            config_path,
            "config.json exceeds 16 MiB".to_string(),
        ));
    }
    let config_raw = fs::read_to_string(&config_path)?;
    let config_val: serde_json::Value = serde_json::from_str(&config_raw)
        .map_err(|e| SafetensorsError::InvalidJson(config_path.clone(), e.to_string()))?;

    let mut safetensors_files: Vec<PathBuf> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    safetensors_files.sort();

    if safetensors_files.is_empty() && !dir.join("model.safetensors.index.json").is_file() {
        return Err(SafetensorsError::NoSafetensors(dir.to_path_buf()));
    }

    let mut total_size_bytes = 0u64;
    let mut sum = TensorMemorySummary::default();
    let mut parsed_any_header = false;
    let mut vision_bytes = 0u64;
    let mut detected_vision_tensor = false;
    let mut detected_engram_tensor = false;
    let mut detected_mtp_tensor = false;

    for sf in &safetensors_files {
        if let Ok(m) = fs::metadata(sf) {
            total_size_bytes = total_size_bytes.saturating_add(m.len());
        }
        if let Ok(header) = read_safetensors_header(sf) {
            parsed_any_header = true;
            accumulate_safetensors_header(
                &header,
                &mut sum,
                &mut vision_bytes,
                &mut detected_vision_tensor,
                &mut detected_engram_tensor,
                &mut detected_mtp_tensor,
            );
        }
    }

    if total_size_bytes == 0 {
        total_size_bytes = read_index_total_size(&dir.join("model.safetensors.index.json"));
    }

    let chat_template = read_dir_chat_template(dir);
    let fallback_name = infer_repo_or_name_from_dir(dir);
    let mut meta =
        parse_hf_config_json(&fallback_name, &config_val, total_size_bytes, chat_template);
    meta.path = dir.to_path_buf();
    meta.shard_count = safetensors_files.len().max(1);

    if parsed_any_header && sum.total_tensor_bytes > 0 {
        meta.tensor_summary = sum;
        if meta.parameter_count.is_none() && meta.tensor_summary.total_parameters > 0 {
            meta.parameter_count = Some(meta.tensor_summary.total_parameters);
        }
        if vision_bytes > 0 {
            meta.vision_bytes = vision_bytes;
        }
        meta.has_vision |= detected_vision_tensor;
        meta.has_engram |= detected_engram_tensor || meta.tensor_summary.per_layer_embd_bytes > 0;
        meta.has_mtp |= detected_mtp_tensor || meta.tensor_summary.total_mtp_bytes() > 0;
        if meta.tensor_summary.routed_expert_layer_count() > 0 {
            meta.is_moe = true;
        }
    }

    if meta.quantization.is_none() {
        meta.quantization = infer_quant_from_filename(dir);
    }

    Ok(meta)
}

/// Builds [`HfSafetensorsMetadata`] purely from a HuggingFace `config.json` payload and optional
/// total weight size + chat template (used for direct `hf://org/model` inspection before download).
pub fn parse_hf_config_json(
    model_id: &str,
    config: &serde_json::Value,
    total_size_bytes: u64,
    chat_template: Option<String>,
) -> HfSafetensorsMetadata {
    let text_cfg = config
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(config);
    let vision_cfg = config.get("vision_config").filter(|v| v.is_object());
    let quant_cfg = config
        .get("quantization_config")
        .or_else(|| text_cfg.get("quantization_config"))
        .filter(|v| v.is_object());

    let architecture = text_cfg
        .get("model_type")
        .or_else(|| config.get("model_type"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            config
                .get("architectures")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
        });

    let torch_dtype = text_cfg
        .get("torch_dtype")
        .or_else(|| text_cfg.get("dtype"))
        .or_else(|| config.get("torch_dtype"))
        .or_else(|| config.get("dtype"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let quant_method = quant_cfg
        .and_then(|q| q.get("quant_method"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let quantization = detect_hf_quant_label(
        model_id,
        quant_cfg,
        quant_method.as_deref(),
        torch_dtype.as_deref(),
    );

    let layer_count = json_u32(text_cfg, "num_hidden_layers")
        .or_else(|| json_u32(text_cfg, "n_layer"))
        .or_else(|| json_u32(text_cfg, "num_layers"));
    let embedding_length = json_u32(text_cfg, "hidden_size")
        .or_else(|| json_u32(text_cfg, "n_embd"))
        .or_else(|| json_u32(text_cfg, "d_model"));
    let head_count =
        json_u32(text_cfg, "num_attention_heads").or_else(|| json_u32(text_cfg, "n_head"));
    let head_count_kv = json_u32(text_cfg, "num_key_value_heads")
        .or_else(|| json_u32(text_cfg, "num_kv_heads"))
        .or(head_count);
    let context_length = json_u32(text_cfg, "max_position_embeddings")
        .or_else(|| json_u32(text_cfg, "max_seq_len"))
        .or_else(|| json_u32(text_cfg, "n_positions"))
        .or_else(|| json_u32(config, "max_position_embeddings"));
    let vocab_size = json_u32(text_cfg, "vocab_size").or_else(|| json_u32(config, "vocab_size"));

    let head_dim = json_u32(text_cfg, "head_dim").or_else(|| {
        let emb = embedding_length?;
        let heads = head_count?;
        (heads > 0).then_some(emb / heads)
    });
    let global_head_dim = json_u32(text_cfg, "global_head_dim");
    let (key_length, value_length, key_length_swa, value_length_swa) =
        if let Some(ghd) = global_head_dim {
            (Some(ghd), Some(ghd), head_dim, head_dim)
        } else {
            let kd = json_u32(text_cfg, "qk_head_dim")
                .or_else(|| json_u32(text_cfg, "v_head_dim"))
                .or(head_dim);
            let vd = json_u32(text_cfg, "v_head_dim").or(kd);
            (kd, vd, None, None)
        };

    let sliding_window = json_u32(text_cfg, "sliding_window");
    let sliding_window_pattern_interval = json_u32(text_cfg, "sliding_window_pattern")
        .or_else(|| json_u32(text_cfg, "full_attention_interval"));

    let mut head_count_kv_per_layer = Vec::new();
    let mut sliding_window_pattern_layers = Vec::new();
    let mut full_attention_interval = json_u32(text_cfg, "full_attention_interval");

    if let Some(layer_types) = text_cfg.get("layer_types").and_then(|v| v.as_array()) {
        let mut has_linear = false;
        let mut has_swa = false;
        let mut full_indices = Vec::new();
        for (idx, lt) in layer_types.iter().enumerate() {
            let s = lt.as_str().unwrap_or("").to_ascii_lowercase();
            if s.contains("linear")
                || s.contains("ssm")
                || s.contains("mamba")
                || s.contains("deltanet")
            {
                has_linear = true;
                head_count_kv_per_layer.push(0);
                sliding_window_pattern_layers.push(false);
            } else if s.contains("sliding") {
                has_swa = true;
                let swa_kv = json_u32(text_cfg, "num_key_value_heads")
                    .unwrap_or_else(|| head_count_kv.unwrap_or(8));
                head_count_kv_per_layer.push(swa_kv);
                sliding_window_pattern_layers.push(true);
            } else {
                full_indices.push(idx);
                let full_kv = json_u32(text_cfg, "num_global_key_value_heads")
                    .or(head_count_kv)
                    .unwrap_or(8);
                head_count_kv_per_layer.push(full_kv);
                sliding_window_pattern_layers.push(false);
            }
        }
        if !has_swa {
            sliding_window_pattern_layers.clear();
        }
        if !has_linear && !has_swa {
            head_count_kv_per_layer.clear();
        }
        if full_attention_interval.is_none()
            && has_linear
            && let (Some(&first), Some(n)) = (full_indices.first(), layer_count)
            && first > 0
            && (n as usize) > first
        {
            full_attention_interval = Some((first + 1) as u32);
        }
    }

    let shared_kv_layers = json_u32(text_cfg, "num_kv_shared_layers");
    let kv_lora_rank = json_u32(text_cfg, "kv_lora_rank");
    let key_length_mla = json_u32(text_cfg, "qk_nope_head_dim")
        .and_then(|nope| json_u32(text_cfg, "qk_rope_head_dim").map(|rope| nope + rope));
    let value_length_mla = json_u32(text_cfg, "v_head_dim");
    let rope_dimension_count =
        json_u32(text_cfg, "qk_rope_head_dim").or_else(|| json_u32(text_cfg, "rotary_dim"));

    // Linear attention / Gated DeltaNet / SSM state parameters (Qwen3.5 / Qwen4)
    let linear_key_heads = json_u32(text_cfg, "linear_num_key_heads");
    let linear_val_heads = json_u32(text_cfg, "linear_num_value_heads");
    let linear_k_dim = json_u32(text_cfg, "linear_key_head_dim");
    let linear_v_dim = json_u32(text_cfg, "linear_value_head_dim");
    let ssm_state_size = json_u32(text_cfg, "ssm_state_size").or(linear_k_dim);
    let ssm_conv_kernel =
        json_u32(text_cfg, "conv_kernel").or_else(|| json_u32(text_cfg, "linear_conv_kernel_dim"));
    let ssm_inner_size = json_u32(text_cfg, "ssm_inner_size").or_else(|| {
        let vh = linear_val_heads?;
        let vd = linear_v_dim?;
        Some(vh.saturating_mul(vd))
    });
    let ssm_group_count = json_u32(text_cfg, "ssm_group_count").or(linear_key_heads);

    let expert_count = json_u32(text_cfg, "num_experts")
        .or_else(|| json_u32(text_cfg, "n_routed_experts"))
        .or_else(|| json_u32(text_cfg, "num_local_experts"));
    let expert_used_count = json_u32(text_cfg, "num_experts_per_tok")
        .or_else(|| json_u32(text_cfg, "num_selected_experts"));
    let is_moe = expert_count.is_some_and(|c| c > 1);

    let nextn_predict_layers = json_u32(text_cfg, "num_nextn_predict_layers")
        .or_else(|| json_u32(text_cfg, "mtp_num_hidden_layers"))
        .or_else(|| json_u32(config, "num_nextn_predict_layers"));
    let has_mtp = nextn_predict_layers.is_some_and(|n| n > 0);

    let ngram_vocab = json_u64(text_cfg, "ngram_vocab_size_base")
        .or_else(|| json_u64(text_cfg, "engram_vocab_size"))
        .or_else(|| json_u64(text_cfg, "engram_compressed_vocab_size"));
    let ple_ngram_size =
        json_u32(text_cfg, "ngram_size").or_else(|| json_u32(text_cfg, "ple_ngram_size"));
    let has_ple_layer_ids = text_cfg
        .get("ple_layer_ids")
        .or_else(|| text_cfg.get("engram_layer_ids"))
        .or_else(|| config.get("ple_layer_ids"))
        .or_else(|| config.get("engram_layer_ids"))
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    let has_engram = ngram_vocab.is_some_and(|v| v > 0)
        || ple_ngram_size.is_some_and(|v| v > 0)
        || has_ple_layer_ids
        || json_u32(text_cfg, "hidden_size_per_layer_input").is_some();

    let attention_indexer_head_count =
        json_u32(text_cfg, "indexer_num_heads").or_else(|| json_u32(text_cfg, "index_n_heads"));
    let attention_indexer_key_length =
        json_u32(text_cfg, "indexer_head_dim").or_else(|| json_u32(text_cfg, "index_head_dim"));
    let attention_indexer_kpool =
        json_u32(text_cfg, "indexer_kpool").or_else(|| attention_indexer_head_count.map(|_| 4));

    let arch_low = architecture.as_deref().unwrap_or("").to_ascii_lowercase();
    let has_vision = vision_cfg.is_some()
        || arch_low.contains("vl")
        || config
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                arr.iter().filter_map(|v| v.as_str()).any(|a| {
                    let al = a.to_ascii_lowercase();
                    al.contains("conditionalgeneration")
                        || al.contains("vision")
                        || al.contains("vl")
                })
            });

    let is_embedding = config
        .get("architectures")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .any(|a| a.to_ascii_lowercase().contains("embedding"))
        });

    let mut supports_reasoning = arch_low.contains("qwen4")
        || arch_low.contains("qwen3")
        || arch_low.contains("deepseek")
        || arch_low.contains("gemma4")
        || arch_low.contains("glm")
        || arch_low.contains("kimi");
    let mut supports_reasoning_effort = false;
    let mut reasoning_effort_levels = Vec::new();
    let mut supports_enable_thinking = arch_low.contains("qwen");
    let mut supports_tools = true;

    if let Some(ref tpl) = chat_template {
        let low = tpl.to_ascii_lowercase();
        supports_reasoning_effort |= low.contains("reasoning_effort");
        reasoning_effort_levels = crate::gguf::extract_reasoning_effort_levels(&low);
        supports_enable_thinking |= low.contains("enable_thinking");
        supports_reasoning |= supports_reasoning_effort
            || supports_enable_thinking
            || low.contains("<think>")
            || low.contains("reasoning_content");
        supports_tools |= low.contains("tool_call") || low.contains("tools");
    }

    // Synthetic TensorMemorySummary fallback when inspecting remote HF config.json without local shard headers.
    let mut tensor_summary = TensorMemorySummary::default();
    if total_size_bytes > 0 {
        let bpe = estimate_weight_bpe(quantization.as_deref());
        let ple_bytes = if let Some(nv) = ngram_vocab.filter(|&v| v > 0) {
            let emb = embedding_length.unwrap_or(2048) as u64;
            let est = ((nv.saturating_mul(emb) as f64) * bpe) as u64;
            est.min(total_size_bytes.saturating_mul(70) / 100)
        } else {
            0
        };
        let mtp_bytes = if has_mtp {
            let emb = embedding_length.unwrap_or(2048) as u64;
            let layers = nextn_predict_layers.unwrap_or(1) as u64;
            let approx_block = ((emb * emb * 8) as f64 * bpe) as u64;
            approx_block
                .saturating_mul(layers)
                .min(total_size_bytes / 6)
        } else {
            0
        };
        let vis_bytes = if vision_cfg.is_some() {
            (480 * 1024 * 1024u64).min(total_size_bytes / 8)
        } else {
            0
        };
        let core_bytes = total_size_bytes
            .saturating_sub(ple_bytes)
            .saturating_sub(mtp_bytes)
            .saturating_sub(vis_bytes);
        tensor_summary.per_layer_embd_bytes = ple_bytes;
        tensor_summary.non_layer_mtp_bytes = mtp_bytes;
        tensor_summary.total_tensor_bytes = total_size_bytes;

        let n_layers = layer_count.unwrap_or(32).max(1);
        if is_moe {
            let active_ratio = match (expert_count, expert_used_count) {
                (Some(tot), Some(used)) if tot > used => {
                    let r = (used as f64 / tot as f64).clamp(0.08, 0.45);
                    (r + 0.14).clamp(0.18, 0.55)
                }
                _ => 0.25,
            };
            let hot_total = (core_bytes as f64 * active_ratio) as u64;
            let experts_total = core_bytes.saturating_sub(hot_total);
            let non_layer = hot_total / 10;
            let per_hot = (hot_total - non_layer) / (n_layers as u64);
            let per_exp = experts_total / (n_layers as u64);
            tensor_summary.non_layer_hot_bytes = non_layer;
            for i in 0..n_layers {
                tensor_summary.per_layer_hot_bytes.insert(i, per_hot);
                tensor_summary
                    .per_layer_routed_expert_bytes
                    .insert(i, per_exp);
            }
        } else {
            let non_layer = core_bytes / 12;
            let per_hot = (core_bytes - non_layer) / (n_layers as u64);
            tensor_summary.non_layer_hot_bytes = non_layer;
            for i in 0..n_layers {
                tensor_summary.per_layer_hot_bytes.insert(i, per_hot);
            }
        }
    }

    let clean_name = model_id.rsplit('/').next().unwrap_or(model_id).to_string();

    HfSafetensorsMetadata {
        path: PathBuf::from(format!("hf://{model_id}")),
        repo_id: if model_id.contains('/') {
            Some(model_id.to_string())
        } else {
            None
        },
        total_size_bytes,
        shard_count: 1,
        name: Some(clean_name),
        architecture,
        quantization,
        torch_dtype,
        quant_method,
        parameter_count: None,
        layer_count,
        embedding_length,
        head_count,
        head_count_kv,
        head_count_kv_per_layer,
        key_length,
        value_length,
        key_length_swa,
        value_length_swa,
        sliding_window,
        sliding_window_pattern_interval,
        sliding_window_pattern_layers,
        shared_kv_layers,
        kv_lora_rank,
        key_length_mla,
        value_length_mla,
        rope_dimension_count,
        full_attention_interval,
        ssm_state_size,
        ssm_conv_kernel,
        ssm_inner_size,
        ssm_group_count,
        context_length,
        expert_count,
        expert_used_count,
        is_moe,
        has_mtp,
        nextn_predict_layers,
        has_vision,
        has_engram,
        ple_ngram_size,
        attention_indexer_head_count,
        attention_indexer_key_length,
        attention_indexer_kpool,
        attention_indexer_source_layers: Vec::new(),
        vision_bytes: if vision_cfg.is_some() {
            (480 * 1024 * 1024u64).min(total_size_bytes / 8)
        } else {
            0
        },
        tensor_summary,
        supports_reasoning,
        supports_reasoning_effort,
        reasoning_effort_levels,
        supports_enable_thinking,
        supports_tools,
        chat_template,
        is_embedding,
        vocab_size,
    }
}

impl HfSafetensorsMetadata {
    /// Converts HuggingFace Safetensors metadata into a [`GgufMetadata`] struct for uniform UI & memory estimation.
    pub fn to_gguf_metadata(&self) -> GgufMetadata {
        GgufMetadata {
            path: self.path.clone(),
            shard_paths: vec![self.path.clone()],
            gguf_version: 0,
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
            nextn_predict_layers: self.nextn_predict_layers,
            has_mtp: self.has_mtp,
            has_per_layer_embd: self.has_engram || self.tensor_summary.per_layer_embd_bytes > 0,
            ple_layers: Vec::new(),
            ple_ngram_size: self.ple_ngram_size,
            attention_indexer_head_count: self.attention_indexer_head_count,
            attention_indexer_key_length: self.attention_indexer_key_length,
            attention_indexer_kpool: self.attention_indexer_kpool,
            attention_indexer_source_layers: self.attention_indexer_source_layers.clone(),
            chat_template: self.chat_template.clone(),
            supports_reasoning: self.supports_reasoning,
            supports_reasoning_effort: self.supports_reasoning_effort,
            reasoning_effort_levels: self.reasoning_effort_levels.clone(),
            supports_enable_thinking: self.supports_enable_thinking,
            supports_tools: self.supports_tools,
            is_embedding: self.is_embedding,
            tokenizer_model: None,
            tokenizer_pre: None,
            vocab_size: self.vocab_size,
            tensor_count: 0,
            tensor_summary: self.tensor_summary.clone(),
        }
    }
}

fn read_safetensors_header(
    path: &Path,
) -> Result<serde_json::Map<String, serde_json::Value>, SafetensorsError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut len_buf = [0u8; 8];
    reader.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0
        || header_len > MAX_SAFETENSORS_HEADER_BYTES
        || header_len.saturating_add(8) > file_len
    {
        return Err(SafetensorsError::InvalidJson(
            path.to_path_buf(),
            format!("invalid safetensors header length {header_len}"),
        ));
    }
    let mut buf = vec![0u8; header_len as usize];
    reader.read_exact(&mut buf)?;
    let val: serde_json::Value = serde_json::from_slice(&buf)
        .map_err(|e| SafetensorsError::InvalidJson(path.to_path_buf(), e.to_string()))?;
    match val {
        serde_json::Value::Object(map) => Ok(map),
        _ => Err(SafetensorsError::InvalidJson(
            path.to_path_buf(),
            "safetensors header is not a JSON object".to_string(),
        )),
    }
}

fn accumulate_safetensors_header(
    header: &serde_json::Map<String, serde_json::Value>,
    sum: &mut TensorMemorySummary,
    vision_bytes: &mut u64,
    detected_vision: &mut bool,
    detected_engram: &mut bool,
    detected_mtp: &mut bool,
) {
    for (name, val) in header {
        if name == "__metadata__" {
            continue;
        }
        let Some(obj) = val.as_object() else {
            continue;
        };
        let bytes = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                let start = arr.first()?.as_u64()?;
                let end = arr.get(1)?.as_u64()?;
                Some(end.saturating_sub(start))
            })
            .unwrap_or(0);
        if let Some(shape) = obj.get("shape").and_then(|v| v.as_array())
            && !shape.is_empty()
        {
            let elems = shape
                .iter()
                .filter_map(|d| d.as_u64())
                .fold(1u64, |acc, d| acc.saturating_mul(d));
            sum.total_parameters = sum.total_parameters.saturating_add(elems);
        }
        if bytes == 0 {
            continue;
        }
        sum.total_tensor_bytes = sum.total_tensor_bytes.saturating_add(bytes);
        let low = name.to_ascii_lowercase();

        if low.starts_with("visual.")
            || low.starts_with("vision_tower.")
            || low.starts_with("vision_model.")
            || low.contains("multi_modal_projector")
            || low.contains("mm_projector")
        {
            *detected_vision = true;
            *vision_bytes = vision_bytes.saturating_add(bytes);
        } else if low.contains("engram")
            || low.contains("ngram")
            || low.contains("per_layer_embed")
            || low.contains("per_layer_token_embd")
            || low.starts_with("ple_")
            || ((low.contains(".ple.") || low.contains("_ple_"))
                && !low.contains("conv")
                && !low.contains("proj"))
        {
            *detected_engram = true;
            sum.per_layer_embd_bytes = sum.per_layer_embd_bytes.saturating_add(bytes);
        } else if low.starts_with("mtp.")
            || low.starts_with("model.mtp.")
            || low.starts_with("nextn.")
            || low.contains(".mtp.")
            || low.contains(".nextn.")
            || low.starts_with("drafter.")
        {
            *detected_mtp = true;
            sum.non_layer_mtp_bytes = sum.non_layer_mtp_bytes.saturating_add(bytes);
        } else if low.contains("embed_tokens")
            || low.contains("tok_embeddings")
            || low.ends_with(".wte.weight")
        {
            sum.token_embd_bytes = sum.token_embd_bytes.saturating_add(bytes);
            sum.non_layer_hot_bytes = sum.non_layer_hot_bytes.saturating_add(bytes);
        } else if let Some(layer_idx) = extract_hf_layer_index(&low) {
            let is_routed_expert = (low.contains(".experts.")
                || low.contains("_exps")
                || low.contains(".block_sparse_moe.experts"))
                && !low.contains("shared_expert")
                && !low.contains("shared_experts");
            if is_routed_expert {
                let entry = sum
                    .per_layer_routed_expert_bytes
                    .entry(layer_idx)
                    .or_insert(0);
                *entry = entry.saturating_add(bytes);
            } else {
                let entry = sum.per_layer_hot_bytes.entry(layer_idx).or_insert(0);
                *entry = entry.saturating_add(bytes);
            }
        } else {
            sum.non_layer_hot_bytes = sum.non_layer_hot_bytes.saturating_add(bytes);
        }
    }
}

fn extract_hf_layer_index(low_name: &str) -> Option<u32> {
    for marker in ["layers.", "h.", "blocks.", "blk."] {
        if let Some((_, rest)) = low_name.split_once(marker)
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<u32>()
        {
            return Some(idx);
        }
    }
    None
}

fn read_index_total_size(index_path: &Path) -> u64 {
    let Ok(raw) = fs::read_to_string(index_path) else {
        return 0;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return 0;
    };
    val.get("metadata")
        .and_then(|m| m.get("total_size"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
}

fn read_dir_chat_template(dir: &Path) -> Option<String> {
    let jinja = dir.join("chat_template.jinja");
    if jinja.is_file()
        && let Ok(raw) = fs::read_to_string(&jinja)
    {
        return Some(raw.chars().take(MAX_CHAT_TEMPLATE_PREVIEW_BYTES).collect());
    }
    let tok_cfg = dir.join("tokenizer_config.json");
    if tok_cfg.is_file()
        && fs::metadata(&tok_cfg).is_ok_and(|m| m.len() <= MAX_JSON_CONFIG_BYTES)
        && let Ok(raw) = fs::read_to_string(&tok_cfg)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        if let Some(s) = val.get("chat_template").and_then(|v| v.as_str()) {
            return Some(s.chars().take(MAX_CHAT_TEMPLATE_PREVIEW_BYTES).collect());
        }
        if let Some(arr) = val.get("chat_template").and_then(|v| v.as_array())
            && let Some(first) = arr
                .first()
                .and_then(|item| item.get("template"))
                .and_then(|v| v.as_str())
        {
            return Some(
                first
                    .chars()
                    .take(MAX_CHAT_TEMPLATE_PREVIEW_BYTES)
                    .collect(),
            );
        }
    }
    None
}

fn infer_repo_or_name_from_dir(dir: &Path) -> String {
    // Handle HuggingFace Hub cache: `models--Org--Repo/snapshots/<hash>`
    let comps: Vec<String> = dir
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if let Some(pos) = comps.iter().position(|c| c.starts_with("models--")) {
        let stripped = comps[pos].trim_start_matches("models--");
        let parts: Vec<&str> = stripped.split("--").collect();
        if parts.len() >= 2 {
            return format!("{}/{}", parts[0], parts[1..].join("-"));
        }
    }
    dir.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

fn detect_hf_quant_label(
    model_id: &str,
    quant_cfg: Option<&serde_json::Value>,
    quant_method: Option<&str>,
    torch_dtype: Option<&str>,
) -> Option<String> {
    if let Some(method) = quant_method {
        let m = method.to_ascii_lowercase();
        let bits = quant_cfg.and_then(|q| json_u32(q, "bits"));
        if m.contains("nvfp4") || m == "modelopt" {
            let algo = quant_cfg
                .and_then(|q| q.get("quant_algo"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if algo.to_ascii_uppercase().contains("NVFP4") {
                return Some("NVFP4".to_string());
            }
            if algo.to_ascii_uppercase().contains("FP8") {
                return Some("FP8".to_string());
            }
        }
        if m.contains("fp8") || m == "fbgemm_fp8" {
            return Some("FP8".to_string());
        }
        if m.contains("mxfp4") {
            return Some("MXFP4".to_string());
        }
        if m == "awq" {
            return Some(format!("AWQ-{}bit", bits.unwrap_or(4)));
        }
        if m == "gptq" {
            return Some(format!("GPTQ-{}bit", bits.unwrap_or(4)));
        }
        if m == "bitsandbytes" {
            return Some(
                if quant_cfg
                    .and_then(|q| q.get("load_in_4bit"))
                    .and_then(|v| v.as_bool())
                    == Some(true)
                {
                    "BNB-4bit".to_string()
                } else {
                    "BNB-8bit".to_string()
                },
            );
        }
        if m == "compressed-tensors" {
            let low_name = model_id.to_ascii_lowercase();
            if low_name.contains("fp4") || low_name.contains("nvfp4") {
                return Some("NVFP4".to_string());
            }
            if low_name.contains("fp8") {
                return Some("FP8".to_string());
            }
            if low_name.contains("int4") || low_name.contains("w4a16") {
                return Some("INT4".to_string());
            }
            return Some("COMPRESSED".to_string());
        }
        return Some(method.to_ascii_uppercase());
    }
    let low_name = model_id.to_ascii_lowercase();
    if low_name.contains("nvfp4") {
        return Some("NVFP4".to_string());
    }
    if low_name.contains("mxfp4") {
        return Some("MXFP4".to_string());
    }
    if low_name.contains("fp8") {
        return Some("FP8".to_string());
    }
    if low_name.contains("awq") {
        return Some("AWQ".to_string());
    }
    if low_name.contains("gptq") {
        return Some("GPTQ".to_string());
    }
    match torch_dtype.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("bfloat16" | "bf16") => Some("BF16".to_string()),
        Some("float16" | "fp16") => Some("FP16".to_string()),
        Some("float32" | "fp32") => Some("FP32".to_string()),
        Some("float8_e4m3fn" | "fp8") => Some("FP8".to_string()),
        _ => None,
    }
}

fn estimate_weight_bpe(quant: Option<&str>) -> f64 {
    let q = quant.unwrap_or("").to_ascii_uppercase();
    if q.contains("FP4")
        || q.contains("AWQ")
        || q.contains("GPTQ")
        || q.contains("4BIT")
        || q.contains("INT4")
    {
        0.55
    } else if q.contains("FP8") || q.contains("8BIT") || q.contains("INT8") {
        1.0
    } else if q.contains("FP32") {
        4.0
    } else {
        2.0
    }
}

fn json_u32(val: &serde_json::Value, key: &str) -> Option<u32> {
    val.get(key)?.as_u64().and_then(|n| u32::try_from(n).ok())
}

fn json_u64(val: &serde_json::Value, key: &str) -> Option<u64> {
    val.get(key)?.as_u64()
}

/// Checks whether a set of paths contains unique shard filenames or nested paths.
pub fn unique_shard_count<'a>(names: impl IntoIterator<Item = &'a str>) -> usize {
    let set: HashSet<&str> = names.into_iter().collect();
    set.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use uuid::Uuid;

    fn build_safetensors_bytes(header_json: &str) -> Vec<u8> {
        let hb = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        out
    }

    #[test]
    fn parses_qwen4_35b_a3b_config_and_safetensors_headers() {
        let dir = std::env::temp_dir().join(format!("bibulm_st_qwen4_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        let mut layer_types = Vec::new();
        for i in 0..40 {
            if (i + 1) % 4 == 0 {
                layer_types.push("full_attention");
            } else {
                layer_types.push("linear_attention");
            }
        }
        let cfg = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "quantization_config": { "quant_method": "fp8" },
            "vision_config": { "hidden_size": 1152 },
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 1048576,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "num_nextn_predict_layers": 1,
                "ngram_vocab_size_base": 10000000,
                "ngram_size": 3,
                "indexer_num_heads": 4,
                "indexer_head_dim": 64,
                "layer_types": layer_types
            }
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        fs::write(
            dir.join("chat_template.jinja"),
            "{% if enable_thinking %}<think>{% endif %}{% if tools %}tool_call{% endif %}",
        )
        .unwrap();

        let header = serde_json::json!({
            "__metadata__": { "format": "pt" },
            "model.embed_tokens.weight": { "dtype": "BF16", "shape": [151936, 2048], "data_offsets": [0, 622329856] },
            "model.engram_table.weight": { "dtype": "F8_E4M3", "shape": [10000000, 1400], "data_offsets": [622329856, 14622329856u64] },
            "model.layers.0.self_attn.q_proj.weight": { "dtype": "F8_E4M3", "shape": [2048, 2048], "data_offsets": [0, 4194304] },
            "model.layers.0.mlp.experts.gate_up_proj": { "dtype": "F8_E4M3", "shape": [128, 2048, 1024], "data_offsets": [0, 268435456] },
            "mtp.layers.0.weight": { "dtype": "BF16", "shape": [2048, 2048], "data_offsets": [0, 100000000] },
            "visual.blocks.0.attn.weight": { "dtype": "BF16", "shape": [1152, 1152], "data_offsets": [0, 50000000] }
        });
        let sf_bytes = build_safetensors_bytes(&header.to_string());
        File::create(dir.join("model-00001-of-00001.safetensors"))
            .unwrap()
            .write_all(&sf_bytes)
            .unwrap();

        assert!(is_hf_safetensors_dir(&dir));
        let parsed = parse_hf_model_dir(&dir).unwrap();
        assert_eq!(parsed.architecture.as_deref(), Some("qwen4_moe_text"));
        assert_eq!(parsed.quantization.as_deref(), Some("FP8"));
        assert_eq!(parsed.layer_count, Some(40));
        assert_eq!(parsed.context_length, Some(1048576));
        assert_eq!(parsed.full_attention_interval, Some(4));
        assert_eq!(parsed.head_count_kv_per_layer.len(), 40);
        assert_eq!(parsed.head_count_kv_per_layer[0], 0);
        assert_eq!(parsed.head_count_kv_per_layer[3], 2);
        assert!(parsed.is_moe);
        assert!(parsed.has_vision);
        assert!(parsed.has_engram);
        assert!(parsed.has_mtp);
        assert!(parsed.supports_enable_thinking);
        assert!(parsed.supports_tools);
        assert_eq!(parsed.tensor_summary.per_layer_embd_bytes, 14_000_000_000);
        assert_eq!(parsed.tensor_summary.non_layer_mtp_bytes, 100_000_000);
        assert_eq!(parsed.vision_bytes, 50_000_000);
        assert_eq!(
            parsed.tensor_summary.per_layer_routed_expert_bytes.get(&0),
            Some(&268_435_456)
        );

        let gguf = parsed.to_gguf_metadata();
        assert!(gguf.has_per_layer_embd);
        assert!(gguf.has_mtp);
        assert_eq!(gguf.full_attention_interval, Some(4));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_remote_dense_13b_hf_config_json() {
        let cfg = serde_json::json!({
            "architectures": ["Qwen4ForCausalLM"],
            "model_type": "qwen4",
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 262144,
            "torch_dtype": "bfloat16"
        });
        let meta = parse_hf_config_json(
            "Qwen/Qwen4-13B-Instruct",
            &cfg,
            26 * 1024 * 1024 * 1024,
            None,
        );
        assert_eq!(meta.name.as_deref(), Some("Qwen4-13B-Instruct"));
        assert_eq!(meta.quantization.as_deref(), Some("BF16"));
        assert_eq!(meta.layer_count, Some(40));
        assert!(!meta.is_moe);
        assert_eq!(
            meta.tensor_summary.total_tensor_bytes,
            26 * 1024 * 1024 * 1024
        );
    }

    #[test]
    fn estimates_bf16_qwen4_35b_a3b_ple_bytes_and_ple_layer_ids() {
        let cfg = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "torch_dtype": "bfloat16",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "ple_layer_ids": [2],
                "ngram_vocab_size_base": 10_000_000u64,
                "max_position_embeddings": 1048576
            }
        });
        let meta = parse_hf_config_json("Qwen/Qwen4-35B-A3B", &cfg, 113_600_000_000, None);
        assert!(meta.has_engram);
        assert_eq!(meta.quantization.as_deref(), Some("BF16"));
        assert!(meta.tensor_summary.per_layer_embd_bytes >= 38_000_000_000);
    }
}
