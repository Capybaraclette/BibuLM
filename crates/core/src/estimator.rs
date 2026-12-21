use crate::{
    CliFlagValue, FlashAttentionMode, GgufMetadata, GuardrailLevel, KvQuantType, LoadConfig,
    MemoryComponentBreakdown, MoeOffloadMode, parse_gguf_tensor_summary,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

const MIB: f64 = 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    FullGpu,
    MoeHybrid,
    PartialOffload,
    CpuOnly,
    TooLarge,
}

/// Live memory headroom snapshot supplied to the estimator so pre-load fit checks
/// account for VRAM/RAM already occupied by the OS, desktop apps, or other loaded models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveMemoryContext {
    pub hardware_vram_total_mib: f64,
    pub current_vram_used_mib: f64,
    pub available_vram_mib: f64,
    pub hardware_ram_total_mib: f64,
    pub current_ram_used_mib: f64,
    pub available_ram_mib: f64,
    pub vram_sample_count: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEstimate {
    pub weights_vram_mib: f64,
    pub weights_ram_mib: f64,
    pub kv_cache_vram_mib: f64,
    pub kv_cache_ram_mib: f64,
    pub compute_vram_mib: f64,
    pub compute_ram_mib: f64,
    pub total_vram_mib: f64,
    pub total_ram_mib: f64,
    pub vram_utilization_pct: f64,
    pub ram_utilization_pct: f64,
    pub fit_verdict: FitVerdict,
    pub recommended_n_cpu_moe: Option<u32>,
    pub guardrail_warning: Option<String>,
    /// Detailed per-component VRAM & RAM breakdown (Dense, MoE Experts, MTP Heads, Vision, KV Cache, Compute).
    pub breakdown: MemoryComponentBreakdown,
    /// Total Vision (`mmproj`) footprint in MiB if enabled (shown even when Vision is disabled so user sees savings).
    pub vision_available_mib: f64,
    /// Total MTP / NextN head weights in the GGUF in MiB (shown even when MTP is disabled).
    pub mtp_available_mib: f64,
    /// Total Per-Layer / Engram embedding table size in MiB (including external `--ple`/`--shard` files).
    #[serde(default)]
    pub ple_available_mib: f64,
    /// Total dedicated GPU VRAM capacity (MiB) across enabled GPUs.
    #[serde(default)]
    pub hardware_vram_total_mib: f64,
    /// Rolling average VRAM currently consumed (MiB) by desktop/apps/other loaded models.
    #[serde(default)]
    pub current_vram_used_mib: f64,
    /// Real available VRAM (MiB) at model load time (`hardware_vram_total_mib - current_vram_used_mib`).
    #[serde(default)]
    pub available_vram_mib: f64,
    /// Total System RAM capacity (MiB).
    #[serde(default)]
    pub hardware_ram_total_mib: f64,
    /// Rolling average System RAM currently consumed (MiB).
    #[serde(default)]
    pub current_ram_used_mib: f64,
    /// Real available System RAM (MiB) at model load time.
    #[serde(default)]
    pub available_ram_mib: f64,
    /// Number of telemetry samples currently in the rolling VRAM average window.
    #[serde(default)]
    pub vram_sample_count: u32,
}

fn pad_kv_cells(cells: u64) -> u64 {
    if cells == 0 {
        0
    } else {
        cells.div_ceil(256) * 256
    }
}

fn layer_uses_swa(meta: &GgufMetadata, il: usize) -> bool {
    if !meta.sliding_window.is_some_and(|w| w > 0) {
        return false;
    }
    if !meta.sliding_window_pattern_layers.is_empty() {
        return meta
            .sliding_window_pattern_layers
            .get(il)
            .copied()
            .unwrap_or(false);
    }
    if let Some(pat) = meta.sliding_window_pattern_interval {
        return pat == 0 || !(il + 1).is_multiple_of(pat as usize);
    }
    // Architecture-specific interleaved SWA defaults used by llama.cpp when pattern key is omitted.
    match meta.architecture.as_deref() {
        Some("gemma2" | "gpt-oss" | "gptoss") => !(il + 1).is_multiple_of(2),
        Some("gemma3" | "gemma3n") => !(il + 1).is_multiple_of(6),
        Some("cohere2") => !(il + 1).is_multiple_of(4),
        _ => true,
    }
}

/// Computes accurate KV cache (+ SWA, shared-KV, MLA, and hybrid SSM/DeltaNet recurrent state)
/// bytes from GGUF metadata and LoadConfig, matching `llama.cpp` allocation rules.
pub fn estimate_kv_cache_bytes(meta: &GgufMetadata, config: &LoadConfig) -> f64 {
    let n_layers = meta.effective_layer_count().unwrap_or(32).max(1) as usize;
    let default_kv_heads = meta.head_count_kv.or(meta.head_count).unwrap_or(8);
    let default_head_dim_k = meta
        .key_length
        .or_else(|| {
            let embd = meta.embedding_length?;
            let heads = meta.head_count?;
            (heads > 0).then_some(embd / heads)
        })
        .unwrap_or(128) as f64;
    let default_head_dim_v = meta
        .value_length
        .map(|v| v as f64)
        .unwrap_or(default_head_dim_k);

    let k_bpe = config
        .cache_type_k
        .unwrap_or(KvQuantType::F16)
        .bytes_per_element();
    let v_bpe = config
        .cache_type_v
        .unwrap_or(KvQuantType::F16)
        .bytes_per_element();

    // In llama-server, `-c` (`ctx_size`) is always the total KV pool across all slots
    // (`n_ctx_seq = n_ctx / n_seq_max` when non-unified, `n_ctx_seq = n_ctx` when unified).
    let ctx = config.ctx_size as u64;
    let slots = config.parallel_slots.max(1) as u64;
    let ubatch = config.ubatch_size.max(256) as u64;
    let full_tokens = ctx as f64;

    let swa_full = matches!(
        config.cli_flags.get("--swa-full"),
        Some(CliFlagValue::Flag(true))
    ) || config
        .extra_args
        .iter()
        .any(|a| a.split_whitespace().any(|t| t == "--swa-full"));

    let swa_tokens = if let Some(n_swa) = meta.sliding_window.filter(|&w| w > 0)
        && !swa_full
    {
        let n_swa = n_swa as u64;
        if config.unified_kv_cache {
            pad_kv_cells(ctx.min(n_swa.saturating_mul(slots).saturating_add(ubatch))) as f64
        } else {
            let ctx_per_seq = (ctx / slots).max(1);
            (slots * pad_kv_cells(ctx_per_seq.min(n_swa.saturating_add(ubatch)))) as f64
        }
    } else {
        full_tokens
    };

    let has_ssm_meta = meta.ssm_state_size.is_some()
        || meta.ssm_inner_size.is_some()
        || meta.ssm_conv_kernel.is_some();
    let ssm_inner = meta
        .ssm_inner_size
        .unwrap_or_else(|| meta.embedding_length.unwrap_or(4096)) as f64;
    let ssm_state = meta.ssm_state_size.unwrap_or(128) as f64;
    let ssm_conv = meta.ssm_conv_kernel.unwrap_or(4).saturating_sub(1).max(1) as f64;
    let conv_channels = match meta.ssm_group_count {
        Some(g) if g > 0 => ssm_inner + 2.0 * (g as f64) * ssm_state,
        _ => ssm_inner * 3.0,
    };
    // Recurrent state matrix (S) + short conv state per SSM layer (F32), fixed per concurrent slot.
    let per_ssm_layer_bytes =
        (slots as f64) * (ssm_inner * ssm_state * 4.0 + conv_channels * ssm_conv * 4.0);

    let shared_kv = (meta.shared_kv_layers.unwrap_or(0) as usize).min(n_layers);
    let owned_kv_layers = n_layers - shared_kv;
    let full_attn_interval = meta.full_attention_interval.filter(|&i| i > 1);
    let use_mla_compressed = meta.kv_lora_rank.is_some_and(|r| r > 0)
        && config.flash_attention != FlashAttentionMode::Off;

    let indexer_layer_bytes = |il: Option<usize>, n_kv_heads: u32, dk: f64, is_swa: bool| -> f64 {
        let Some(layer_idx) = il else {
            return 0.0;
        };
        let has_explicit_layers = !meta.attention_indexer_source_layers.is_empty();
        let has_indexer_meta = meta.attention_indexer_key_length.is_some_and(|k| k > 0)
            || meta.attention_indexer_kpool.is_some_and(|kp| kp > 1);
        let uses_indexer = if has_explicit_layers {
            meta.attention_indexer_source_layers
                .contains(&(layer_idx as u32))
        } else {
            has_indexer_meta && !is_swa
        };
        if !uses_indexer {
            return 0.0;
        }
        let idx_bpe = k_bpe.max(1.0);
        if let Some(kl) = meta.attention_indexer_key_length.filter(|&k| k > 0) {
            let idx_heads = meta.attention_indexer_head_count.unwrap_or(1).max(1) as f64;
            let row_mult = if meta.attention_indexer_kpool.is_some_and(|kp| kp > 1) {
                2.0
            } else {
                1.0
            };
            full_tokens * idx_heads * (kl as f64) * row_mult * idx_bpe
        } else if meta.attention_indexer_kpool.is_some_and(|kp| kp > 1) {
            // Pooled K side-band plane (`indexer_kpool_row = 2`).
            full_tokens * (n_kv_heads as f64) * dk * idx_bpe
        } else {
            0.0
        }
    };

    let attn_layer_bytes = |il: Option<usize>, n_kv_heads: u32, is_swa: bool| -> f64 {
        let tokens = if is_swa { swa_tokens } else { full_tokens };
        if use_mla_compressed {
            let lora = meta.kv_lora_rank.unwrap_or(0) as f64;
            let rope_dim = meta.rope_dimension_count.unwrap_or(64) as f64;
            // MLA with Flash Attention caches compressed K latent + RoPE key; V is absorbed.
            return tokens * (lora + rope_dim) * k_bpe
                + indexer_layer_bytes(il, n_kv_heads, lora + rope_dim, is_swa);
        }
        let (dk, dv) = if meta.kv_lora_rank.is_some_and(|r| r > 0) {
            let dk = meta
                .key_length_mla
                .map(|v| v as f64)
                .unwrap_or(default_head_dim_k);
            let dv = meta
                .value_length_mla
                .map(|v| v as f64)
                .unwrap_or(default_head_dim_v);
            (dk, dv)
        } else if is_swa {
            let dk = meta
                .key_length_swa
                .map(|v| v as f64)
                .unwrap_or(default_head_dim_k);
            let dv = meta
                .value_length_swa
                .or(meta.key_length_swa)
                .map(|v| v as f64)
                .unwrap_or(default_head_dim_v);
            (dk, dv)
        } else {
            (default_head_dim_k, default_head_dim_v)
        };
        tokens * (n_kv_heads as f64) * (dk * k_bpe + dv * v_bpe)
            + indexer_layer_bytes(il, n_kv_heads, dk, is_swa)
    };

    let mut total_bytes = 0.0;
    for il in 0..n_layers {
        // Trailing shared-KV layers (e.g. Gemma 4 E2B/E4B) alias earlier KV buffers.
        if il >= owned_kv_layers {
            continue;
        }

        if !meta.head_count_kv_per_layer.is_empty() {
            let n_kv = meta
                .head_count_kv_per_layer
                .get(il)
                .copied()
                .unwrap_or(default_kv_heads);
            if n_kv == 0 {
                if has_ssm_meta {
                    total_bytes += per_ssm_layer_bytes;
                }
                continue;
            }
            total_bytes += attn_layer_bytes(Some(il), n_kv, layer_uses_swa(meta, il));
        } else if let Some(interval) = full_attn_interval {
            // Hybrid SSM / Gated DeltaNet + periodic full-attention architecture (e.g. Qwen3.5 / Qwen4).
            let interval_usize = interval as usize;
            let is_attn = if n_layers < interval_usize {
                il == n_layers - 1
            } else {
                (il + 1) % interval_usize == 0
            };
            if is_attn {
                total_bytes +=
                    attn_layer_bytes(Some(il), default_kv_heads, layer_uses_swa(meta, il));
            } else {
                total_bytes += per_ssm_layer_bytes;
            }
        } else {
            total_bytes += attn_layer_bytes(Some(il), default_kv_heads, layer_uses_swa(meta, il));
        }
    }

    // MTP draft context adds a small KV slice for the NextN prediction layers when active.
    if config.uses_native_mtp() && meta.has_mtp {
        let mtp_layers = meta
            .nextn_predict_layers
            .or_else(|| {
                let c = meta.tensor_summary.mtp_layer_count();
                (c > 0).then_some(c)
            })
            .unwrap_or(1) as f64;
        total_bytes += mtp_layers * attn_layer_bytes(None, default_kv_heads, false);
    }

    total_bytes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PleLazyMode {
    Auto,
    On,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PleOverride {
    ExplicitCpu,
    ExplicitGpu,
}

fn cli_flag_scalar<'a>(config: &'a LoadConfig, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(CliFlagValue::Value(v)) = config.cli_flags.get(*key) {
            return Some(v.as_str());
        }
    }
    None
}

fn extra_args_tokens(config: &LoadConfig) -> Vec<&str> {
    config
        .extra_args
        .iter()
        .flat_map(|s| s.split_whitespace())
        .collect()
}

fn extra_flag_last_value<'a>(tokens: &[&'a str], flags: &[&str]) -> Option<&'a str> {
    let mut found = None;
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        if flags.contains(&tok) {
            if let Some(&val) = tokens.get(i + 1) {
                found = Some(val);
                i += 2;
                continue;
            }
        } else {
            for f in flags {
                if let Some(rest) = tok.strip_prefix(f).and_then(|r| r.strip_prefix('=')) {
                    found = Some(rest);
                }
            }
        }
        i += 1;
    }
    found
}

fn collect_external_ple_shard_paths(config: &LoadConfig) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(ple) = &config.ple_path
        && !ple.as_os_str().is_empty()
    {
        paths.push(ple.clone());
    }

    let mut raw_values = Vec::new();
    for key in ["--shard", "--ple"] {
        match config.cli_flags.get(key) {
            Some(CliFlagValue::Value(v)) => raw_values.push(v.as_str()),
            Some(CliFlagValue::Repeatable(vs)) => {
                for v in vs {
                    raw_values.push(v.as_str());
                }
            }
            _ => {}
        }
    }
    let tokens = extra_args_tokens(config);
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok == "--shard" || tok == "--ple" {
            if let Some(&val) = tokens.get(i + 1) {
                raw_values.push(val);
                i += 2;
                continue;
            }
        } else if let Some(val) = tok
            .strip_prefix("--shard=")
            .or_else(|| tok.strip_prefix("--ple="))
        {
            raw_values.push(val);
        }
        i += 1;
    }

    paths.extend(
        raw_values
            .into_iter()
            .flat_map(|v| v.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from),
    );
    paths
}

fn is_ple_override_pattern(pattern: &str) -> bool {
    let low = pattern.to_ascii_lowercase();
    low.contains("per_layer_token_embd")
        || low.contains("ple_ngram_embd")
        || low.contains("engram")
        || low.contains("per_layer")
}

fn classify_ple_buffer(buffer: &str) -> Option<PleOverride> {
    let trimmed = buffer.trim();
    if trimmed.is_empty() {
        return None;
    }
    let upper = trimmed.to_ascii_uppercase();
    if upper.starts_with("CPU") || upper == "HOST" || upper.contains("_HOST") {
        Some(PleOverride::ExplicitCpu)
    } else {
        Some(PleOverride::ExplicitGpu)
    }
}

fn parse_ple_override(config: &LoadConfig, tokens: &[&str]) -> Option<PleOverride> {
    let mut found = None;
    if let MoeOffloadMode::CustomOverrides(rules) = &config.moe_offload {
        for r in rules {
            if is_ple_override_pattern(&r.pattern)
                && let Some(ov) = classify_ple_buffer(&r.buffer)
            {
                found = Some(ov);
            }
        }
    }

    let mut raw_rules = Vec::new();
    for key in ["--override-tensor", "-ot"] {
        match config.cli_flags.get(key) {
            Some(CliFlagValue::Value(v)) => raw_rules.push(v.as_str()),
            Some(CliFlagValue::Repeatable(vs)) => {
                for v in vs {
                    raw_rules.push(v.as_str());
                }
            }
            _ => {}
        }
    }
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok == "-ot" || tok == "--override-tensor" {
            if let Some(&val) = tokens.get(i + 1) {
                raw_rules.push(val);
                i += 2;
                continue;
            }
        } else if let Some(val) = tok
            .strip_prefix("-ot=")
            .or_else(|| tok.strip_prefix("--override-tensor="))
        {
            raw_rules.push(val);
        }
        i += 1;
    }

    for entry in raw_rules.into_iter().flat_map(|s| s.split(',')) {
        if let Some((pat, buf)) = entry.split_once('=')
            && is_ple_override_pattern(pat)
            && let Some(ov) = classify_ple_buffer(buf)
        {
            found = Some(ov);
        }
    }
    found
}

/// Computes `(ple_vram_mib, ple_ram_mib, ple_disk_mib, ple_available_mib)` for Per-Layer / Engram
/// n-gram embedding tables, matching `llama.cpp` `--lazy-mode`, `--load-mode`, `--shard`/`--ple`, and `-ot` rules.
fn estimate_ple_placement(
    meta: &GgufMetadata,
    config: &LoadConfig,
    ngl: u32,
    total_layers: u32,
) -> (f64, f64, f64, f64) {
    const LAZY_AUTO_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

    let mut ple_bytes = meta.tensor_summary.per_layer_embd_bytes;

    let mut seen_shards: HashSet<PathBuf> = meta
        .shard_paths
        .iter()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
        .collect();
    for ext_path in collect_external_ple_shard_paths(config) {
        if !ext_path.is_file() {
            continue;
        }
        let canon = fs::canonicalize(&ext_path).unwrap_or_else(|_| ext_path.clone());
        if !seen_shards.insert(canon) {
            continue;
        }
        let is_explicit_ple = config.ple_path.as_deref() == Some(ext_path.as_path());
        if let Ok(sum) = parse_gguf_tensor_summary(&ext_path) {
            let bytes = if sum.per_layer_embd_bytes > 0 {
                sum.per_layer_embd_bytes
            } else if is_explicit_ple
                && sum.per_layer_hot_bytes.is_empty()
                && sum.total_tensor_bytes > 0
            {
                sum.total_tensor_bytes
            } else {
                0
            };
            ple_bytes = ple_bytes.saturating_add(bytes);
        }
    }

    if ple_bytes == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let tokens = extra_args_tokens(config);
    let load_mode = cli_flag_scalar(config, &["--load-mode", "-lm"])
        .or_else(|| extra_flag_last_value(&tokens, &["--load-mode", "-lm"]));
    let mmap_enabled = match load_mode.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("none" | "mlock" | "dio") => false,
        Some("auto" | "mmap" | "mmap+mlock") => true,
        _ => {
            if tokens.contains(&"--no-mmap") || config.direct_io {
                false
            } else {
                config.use_mmap
            }
        }
    };

    let lazy_str = cli_flag_scalar(config, &["--lazy-mode", "-lzm"])
        .or_else(|| extra_flag_last_value(&tokens, &["--lazy-mode", "-lzm"]));
    let lazy_mode = match lazy_str.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("on") => PleLazyMode::On,
        Some("off") => PleLazyMode::Off,
        _ => PleLazyMode::Auto,
    };

    let explicit_override = parse_ple_override(config, &tokens);
    let ple_mib = ple_bytes as f64 / MIB;
    let is_lazy = mmap_enabled
        && match lazy_mode {
            PleLazyMode::On => true,
            PleLazyMode::Off => false,
            PleLazyMode::Auto => ple_bytes > LAZY_AUTO_THRESHOLD_BYTES,
        };

    match explicit_override {
        Some(PleOverride::ExplicitGpu) => (ple_mib, 0.0, 0.0, ple_mib),
        _ if is_lazy => (0.0, 0.0, ple_mib, ple_mib),
        Some(PleOverride::ExplicitCpu) => (0.0, ple_mib, 0.0, ple_mib),
        None if ngl == 0 => (0.0, ple_mib, 0.0, ple_mib),
        None if ngl >= total_layers => (ple_mib, 0.0, 0.0, ple_mib),
        None => (0.0, ple_mib, 0.0, ple_mib),
    }
}

/// Estimates Vision projector (`mmproj`) footprint (weights + vision graph scratch) from byte size in MiB.
pub fn estimate_vision_mib_from_bytes(bytes: u64) -> f64 {
    if bytes == 0 {
        return 0.0;
    }
    let weights_mib = bytes as f64 / MIB;
    let scratch_mib = (weights_mib * 0.18).clamp(48.0, 384.0);
    weights_mib + scratch_mib
}

/// Estimates Vision projector (`mmproj`) footprint (weights + vision graph scratch) in MiB.
pub fn estimate_vision_mib(mmproj_path: Option<&Path>) -> f64 {
    let Some(path) = mmproj_path.filter(|p| !p.as_os_str().is_empty()) else {
        return 0.0;
    };
    let bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    estimate_vision_mib_from_bytes(bytes)
}

/// Estimates compute / scratch buffer overhead in MiB.
pub fn estimate_compute_buffer_mib(meta: &GgufMetadata, config: &LoadConfig) -> f64 {
    let embd = meta.embedding_length.unwrap_or(4096) as f64;
    let batch = config.batch_size.max(512) as f64;
    let ubatch = config.ubatch_size.max(256) as f64;
    // Conservative empirical estimate matching ggml-cuda/vulkan compute graph allocation.
    let raw_mib = (embd * (batch + ubatch) * 4.0) / MIB * 1.35 + 220.0;
    raw_mib.clamp(256.0, 2048.0)
}

/// Estimates VRAM vs RAM usage for a GGUF model under a specific `LoadConfig`,
/// including a detailed per-component breakdown (Dense, MoE Experts, MTP Heads, Vision, KV Cache, Compute).
pub fn estimate_memory_usage(
    meta: &GgufMetadata,
    config: &LoadConfig,
    avail_vram_mib: f64,
    avail_ram_mib: f64,
    guardrail: GuardrailLevel,
) -> MemoryEstimate {
    estimate_memory_usage_with_context(
        meta,
        config,
        LiveMemoryContext {
            hardware_vram_total_mib: avail_vram_mib,
            current_vram_used_mib: 0.0,
            available_vram_mib: avail_vram_mib,
            hardware_ram_total_mib: avail_ram_mib,
            current_ram_used_mib: 0.0,
            available_ram_mib: avail_ram_mib,
            vram_sample_count: 0,
        },
        guardrail,
    )
}

/// Estimates VRAM vs RAM usage against real-time available VRAM/RAM headroom
/// (accounting for OS/app/other-model consumption measured via rolling telemetry average).
pub fn estimate_memory_usage_with_context(
    meta: &GgufMetadata,
    config: &LoadConfig,
    live_ctx: LiveMemoryContext,
    guardrail: GuardrailLevel,
) -> MemoryEstimate {
    estimate_memory_usage_with_sizes(meta, config, live_ctx, guardrail, None, None)
}

pub fn is_vllm_load_config(meta: &GgufMetadata, config: &LoadConfig) -> bool {
    if config.engine.as_deref() == Some("vllm") {
        return true;
    }
    if config
        .runtime_id
        .as_deref()
        .is_some_and(|r| r.to_ascii_lowercase().starts_with("vllm"))
    {
        return true;
    }
    let cfg_path_str = config.model_path.to_string_lossy();
    let meta_path_str = meta.path.to_string_lossy();
    cfg_path_str.starts_with("hf://")
        || meta_path_str.starts_with("hf://")
        || config.model_path.is_dir()
        || meta.path.is_dir()
}

/// Estimates VRAM vs RAM usage with optional pre-resolved `mmproj` and `draft` byte sizes
/// (used when estimating for a remote BibuLM Link peer whose paths are not local).
pub fn estimate_memory_usage_with_sizes(
    meta: &GgufMetadata,
    config: &LoadConfig,
    live_ctx: LiveMemoryContext,
    guardrail: GuardrailLevel,
    mmproj_size_bytes: Option<u64>,
    draft_size_bytes: Option<u64>,
) -> MemoryEstimate {
    let is_basalt = config
        .model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
        || meta
            .path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("basalt"));
    if is_basalt {
        return estimate_basalt_memory_usage(meta, config, live_ctx, guardrail, mmproj_size_bytes);
    }
    if is_vllm_load_config(meta, config) {
        return estimate_vllm_memory_usage(
            meta,
            config,
            live_ctx,
            guardrail,
            mmproj_size_bytes,
            draft_size_bytes,
        );
    }
    if crate::strata::is_strata_load_config(config) {
        return estimate_strata_memory_usage(meta, config, live_ctx, guardrail, mmproj_size_bytes);
    }
    let avail_vram_mib = live_ctx.available_vram_mib;
    let avail_ram_mib = live_ctx.available_ram_mib;
    let total_layers = meta.effective_layer_count().unwrap_or(32).max(1);
    let ngl = config.gpu_layers.unwrap_or(total_layers).min(total_layers);

    let (dense_vram_bytes, dense_ram_bytes, moe_vram_bytes, moe_ram_bytes) =
        if meta.tensor_summary.total_tensor_bytes > 0 {
            let mut dense_gpu = 0.0;
            let mut dense_cpu = 0.0;
            let mut moe_gpu = 0.0;
            let mut moe_cpu = 0.0;

            // Embeddings / output head / final norm
            if ngl >= total_layers {
                dense_gpu += meta.tensor_summary.non_layer_hot_bytes as f64;
            } else if ngl == 0 {
                dense_cpu += meta.tensor_summary.non_layer_hot_bytes as f64;
            } else {
                dense_cpu += meta.tensor_summary.non_layer_hot_bytes as f64 * 0.5;
                dense_gpu += meta.tensor_summary.non_layer_hot_bytes as f64 * 0.5;
            }

            // Per-layer dense/core weights (attention + shared experts + norms + dense FFN + routers)
            let first_gpu_layer = total_layers.saturating_sub(ngl);
            for (&layer_idx, &bytes) in &meta.tensor_summary.per_layer_hot_bytes {
                if layer_idx >= first_gpu_layer && ngl > 0 {
                    dense_gpu += bytes as f64;
                } else {
                    dense_cpu += bytes as f64;
                }
            }

            // Routed MoE expert tensors
            let moe_layers: Vec<(u32, u64)> = meta
                .tensor_summary
                .per_layer_routed_expert_bytes
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();

            match &config.moe_offload {
                MoeOffloadMode::FullGpu => {
                    for (layer_idx, bytes) in moe_layers {
                        if layer_idx >= first_gpu_layer && ngl > 0 {
                            moe_gpu += bytes as f64;
                        } else {
                            moe_cpu += bytes as f64;
                        }
                    }
                }
                MoeOffloadMode::AllExpertsCpu => {
                    for (_, bytes) in moe_layers {
                        moe_cpu += bytes as f64;
                    }
                }
                MoeOffloadMode::FirstNLayersExpertsCpu(n_cpu) => {
                    for (idx, (layer_idx, bytes)) in moe_layers.into_iter().enumerate() {
                        if (idx as u32) < *n_cpu || ngl == 0 || layer_idx < first_gpu_layer {
                            moe_cpu += bytes as f64;
                        } else {
                            moe_gpu += bytes as f64;
                        }
                    }
                }
                MoeOffloadMode::CustomOverrides(rules) => {
                    let any_cpu_moe = rules.iter().any(|r| {
                        r.buffer.to_ascii_uppercase().starts_with("CPU")
                            && (r.pattern.contains("exp") || r.pattern.contains("ffn"))
                    });
                    for (layer_idx, bytes) in moe_layers {
                        if any_cpu_moe || ngl == 0 || layer_idx < first_gpu_layer {
                            moe_cpu += bytes as f64;
                        } else {
                            moe_gpu += bytes as f64;
                        }
                    }
                }
            }

            (dense_gpu, dense_cpu, moe_gpu, moe_cpu)
        } else {
            let total_fallback = meta.total_size_bytes as f64;
            let ratio = (ngl as f64) / (total_layers as f64);
            (
                total_fallback * ratio,
                total_fallback * (1.0 - ratio),
                0.0,
                0.0,
            )
        };

    // MTP heads / Speculative draft model accounting
    let mtp_gguf_mib = meta.tensor_summary.total_mtp_bytes() as f64 / MIB;
    let mtp_available_mib = if mtp_gguf_mib > 0.0 {
        mtp_gguf_mib
    } else if meta.has_mtp {
        // Fallback estimate (~1 transformer block) if GGUF declared nextn_predict_layers without distinct tensors
        let avg_layer_mib = if !meta.tensor_summary.per_layer_hot_bytes.is_empty() {
            let sum: u64 = meta
                .tensor_summary
                .per_layer_hot_bytes
                .values()
                .copied()
                .sum();
            (sum as f64 / meta.tensor_summary.per_layer_hot_bytes.len() as f64) / MIB
        } else {
            0.0
        };
        avg_layer_mib * meta.nextn_predict_layers.unwrap_or(1) as f64
    } else {
        0.0
    };

    let (mtp_vram_mib, mtp_ram_mib) = if config.uses_native_mtp() && mtp_available_mib > 0.0 {
        let with_scratch = mtp_available_mib + 48.0;
        if ngl > 0 {
            (with_scratch, 0.0)
        } else {
            (0.0, with_scratch)
        }
    } else if config.uses_external_draft()
        && let Some(draft_path) = config
            .draft_model_path
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
    {
        let draft_mib = draft_size_bytes
            .unwrap_or_else(|| fs::metadata(draft_path).map(|m| m.len()).unwrap_or(0))
            as f64
            / MIB;
        if draft_mib > 0.0 {
            let draft_on_gpu = config.draft_gpu_layers.unwrap_or(99) > 0 && ngl > 0;
            if draft_on_gpu {
                (draft_mib, 0.0)
            } else {
                (0.0, draft_mib)
            }
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    // Vision projector (`mmproj`) accounting
    let vision_available_mib = if config
        .mmproj_path
        .as_deref()
        .is_some_and(|p| !p.as_os_str().is_empty())
    {
        mmproj_size_bytes
            .map(estimate_vision_mib_from_bytes)
            .unwrap_or_else(|| estimate_vision_mib(config.mmproj_path.as_deref()))
    } else {
        0.0
    };
    let (vision_vram_mib, vision_ram_mib) = if config.enable_vision && vision_available_mib > 0.0 {
        if config.offload_mmproj && ngl > 0 {
            (vision_available_mib, 0.0)
        } else {
            (0.0, vision_available_mib)
        }
    } else {
        (0.0, 0.0)
    };

    let kv_bytes = estimate_kv_cache_bytes(meta, config);
    let (kv_vram_mib, kv_ram_mib) = if config.offload_kv_cache && ngl > 0 {
        let kv_gpu_ratio = if ngl >= total_layers {
            1.0
        } else {
            (ngl as f64) / (total_layers as f64)
        };
        (
            (kv_bytes * kv_gpu_ratio) / MIB,
            (kv_bytes * (1.0 - kv_gpu_ratio)) / MIB,
        )
    } else {
        (0.0, kv_bytes / MIB)
    };

    let (ple_vram_mib, ple_ram_mib, ple_disk_mib, ple_available_mib) =
        estimate_ple_placement(meta, config, ngl, total_layers);

    let dense_vram_mib = dense_vram_bytes / MIB;
    let dense_ram_mib = dense_ram_bytes / MIB;
    let moe_experts_vram_mib = moe_vram_bytes / MIB;
    let moe_experts_ram_mib = moe_ram_bytes / MIB;

    let weights_vram_mib =
        dense_vram_mib + moe_experts_vram_mib + mtp_vram_mib + ple_vram_mib + vision_vram_mib;
    let weights_ram_mib =
        dense_ram_mib + moe_experts_ram_mib + mtp_ram_mib + ple_ram_mib + vision_ram_mib;

    let compute_mib = estimate_compute_buffer_mib(meta, config);
    let (compute_vram_mib, compute_ram_mib) = if ngl > 0 {
        let cpu_side = if weights_ram_mib > 1.0 { 180.0 } else { 48.0 };
        (compute_mib, cpu_side)
    } else {
        (0.0, compute_mib)
    };

    let breakdown = MemoryComponentBreakdown {
        dense_vram_mib,
        dense_ram_mib,
        moe_experts_vram_mib,
        moe_experts_ram_mib,
        mtp_vram_mib,
        mtp_ram_mib,
        ple_vram_mib,
        ple_ram_mib,
        ple_disk_mib,
        vision_vram_mib,
        vision_ram_mib,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: kv_ram_mib,
        compute_vram_mib,
        compute_ram_mib,
        source: "estimated_gguf".to_string(),
    };

    let total_vram_mib = breakdown.total_vram_mib();
    let total_ram_mib = breakdown.total_ram_mib();

    let vram_utilization_pct = if avail_vram_mib > 0.0 {
        (total_vram_mib / avail_vram_mib) * 100.0
    } else {
        0.0
    };
    let ram_utilization_pct = if avail_ram_mib > 0.0 {
        (total_ram_mib / avail_ram_mib) * 100.0
    } else {
        0.0
    };

    let recommended_n_cpu_moe = if meta.is_moe && avail_vram_mib > 0.0 {
        let headroom = if live_ctx.current_vram_used_mib > 0.0 {
            512.0
        } else {
            768.0
        };
        match auto_fit_moe_with_sizes(meta, config, avail_vram_mib, headroom, mmproj_size_bytes) {
            MoeOffloadMode::FirstNLayersExpertsCpu(n) => Some(n),
            MoeOffloadMode::AllExpertsCpu => Some(
                meta.tensor_summary
                    .routed_expert_layer_count()
                    .max(total_layers),
            ),
            _ => Some(0),
        }
    } else {
        None
    };

    let fit_verdict = if avail_vram_mib <= 0.0 || ngl == 0 {
        if total_ram_mib > avail_ram_mib && avail_ram_mib > 0.0 {
            FitVerdict::TooLarge
        } else {
            FitVerdict::CpuOnly
        }
    } else if total_vram_mib > avail_vram_mib * 1.02 || total_ram_mib > avail_ram_mib * 0.98 {
        FitVerdict::TooLarge
    } else if weights_ram_mib <= 1.0 && kv_ram_mib <= 1.0 {
        FitVerdict::FullGpu
    } else if meta.is_moe && ngl >= total_layers {
        FitVerdict::MoeHybrid
    } else {
        FitVerdict::PartialOffload
    };

    let guardrail_warning =
        evaluate_guardrail_warning(guardrail, &live_ctx, total_vram_mib, total_ram_mib);

    MemoryEstimate {
        weights_vram_mib,
        weights_ram_mib,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: kv_ram_mib,
        compute_vram_mib,
        compute_ram_mib,
        total_vram_mib,
        total_ram_mib,
        vram_utilization_pct,
        ram_utilization_pct,
        fit_verdict,
        recommended_n_cpu_moe,
        guardrail_warning,
        breakdown,
        vision_available_mib,
        mtp_available_mib,
        ple_available_mib,
        hardware_vram_total_mib: live_ctx.hardware_vram_total_mib,
        current_vram_used_mib: live_ctx.current_vram_used_mib,
        available_vram_mib: live_ctx.available_vram_mib,
        hardware_ram_total_mib: live_ctx.hardware_ram_total_mib,
        current_ram_used_mib: live_ctx.current_ram_used_mib,
        available_ram_mib: live_ctx.available_ram_mib,
        vram_sample_count: live_ctx.vram_sample_count,
    }
}

fn evaluate_guardrail_warning(
    guardrail: GuardrailLevel,
    live_ctx: &LiveMemoryContext,
    total_vram_mib: f64,
    total_ram_mib: f64,
) -> Option<String> {
    let avail_vram_mib = live_ctx.available_vram_mib;
    let avail_ram_mib = live_ctx.available_ram_mib;
    guardrail.thresholds().and_then(|(vram_max, ram_max)| {
        if avail_vram_mib > 0.0 && total_vram_mib > avail_vram_mib * vram_max {
            if live_ctx.current_vram_used_mib > 1.0 && live_ctx.hardware_vram_total_mib > 0.0 {
                Some(format!(
                    "Estimated VRAM ({:.2} GB) exceeds {:.0}% of currently available VRAM ({:.2} GB free of {:.2} GB total; {:.2} GB in use) — risk of WDDM shared memory spillover or OOM.",
                    total_vram_mib / 1024.0,
                    vram_max * 100.0,
                    avail_vram_mib / 1024.0,
                    live_ctx.hardware_vram_total_mib / 1024.0,
                    live_ctx.current_vram_used_mib / 1024.0,
                ))
            } else {
                Some(format!(
                    "Estimated VRAM ({:.2} GB) exceeds {:.0}% of dedicated VRAM ({:.2} GB) — risk of WDDM shared memory spillover or OOM.",
                    total_vram_mib / 1024.0,
                    vram_max * 100.0,
                    avail_vram_mib / 1024.0
                ))
            }
        } else if avail_ram_mib > 0.0 && total_ram_mib > avail_ram_mib * ram_max {
            if live_ctx.current_ram_used_mib > 1.0 && live_ctx.hardware_ram_total_mib > 0.0 {
                Some(format!(
                    "Estimated System RAM ({:.2} GB) exceeds {:.0}% of available RAM ({:.2} GB free of {:.2} GB total).",
                    total_ram_mib / 1024.0,
                    ram_max * 100.0,
                    avail_ram_mib / 1024.0,
                    live_ctx.hardware_ram_total_mib / 1024.0,
                ))
            } else {
                Some(format!(
                    "Estimated System RAM ({:.2} GB) exceeds {:.0}% of total RAM ({:.2} GB).",
                    total_ram_mib / 1024.0,
                    ram_max * 100.0,
                    avail_ram_mib / 1024.0
                ))
            }
        } else {
            None
        }
    })
}

fn estimate_basalt_memory_usage(
    meta: &GgufMetadata,
    config: &LoadConfig,
    live_ctx: LiveMemoryContext,
    guardrail: GuardrailLevel,
    mmproj_size_bytes: Option<u64>,
) -> MemoryEstimate {
    let avail_vram_mib = live_ctx.available_vram_mib;
    let avail_ram_mib = live_ctx.available_ram_mib;
    let tokens = extra_args_tokens(config);

    let kv_str = cli_flag_scalar(config, &["--kv"])
        .or_else(|| extra_flag_last_value(&tokens, &["--kv"]))
        .map(|s| s.trim().to_ascii_lowercase());
    let default_kv = crate::basalt_default_kv_format(meta.architecture.as_deref());
    let kv_q = match kv_str.as_deref().unwrap_or(default_kv) {
        "fp16" | "f16" => KvQuantType::F16,
        "int8" | "q8_0" => KvQuantType::Q8_0,
        "fp8" | "f8_e4m3" => KvQuantType::F8E4m3,
        "nvfp4" | "q4_0" | "k8v4" | "k8v5" => KvQuantType::Q4_0,
        _ => KvQuantType::F16,
    };

    let has_no_kv_pool = matches!(
        config.cli_flags.get("--no-kv-pool"),
        Some(CliFlagValue::Flag(true))
    ) || tokens.contains(&"--no-kv-pool");

    let mut kv_cfg = config.clone();
    kv_cfg.cache_type_k = Some(kv_q);
    kv_cfg.cache_type_v = Some(kv_q);
    kv_cfg.offload_kv_cache = true;
    kv_cfg.unified_kv_cache = true;
    kv_cfg.flash_attention = FlashAttentionMode::On;
    kv_cfg.parallel_slots = if has_no_kv_pool {
        config.parallel_slots.max(1)
    } else {
        1
    };

    let spec_disabled = cli_flag_scalar(config, &["--spec"])
        .or_else(|| extra_flag_last_value(&tokens, &["--spec"]))
        .is_some_and(|v| v.trim() == "0");

    let kv_vram_mib = (estimate_kv_cache_bytes(meta, &kv_cfg) * 1.15) / MIB;
    let kv_ram_mib = 0.0;

    let dense_ram_mib = meta.tensor_summary.token_embd_bytes as f64 / MIB;
    let dense_vram_mib = if meta.tensor_summary.total_tensor_bytes > 0 {
        meta.tensor_summary.total_hot_bytes() as f64 / MIB
    } else {
        (meta.total_size_bytes as f64 / MIB - dense_ram_mib).max(0.0)
    };

    let mtp_available_mib = meta.tensor_summary.total_mtp_bytes() as f64 / MIB;
    let (mtp_vram_mib, mtp_ram_mib) = if spec_disabled {
        (0.0, 0.0)
    } else {
        (mtp_available_mib, 0.0)
    };

    let vision_available_mib = mmproj_size_bytes.map(|b| b as f64 / MIB).unwrap_or(0.0);
    let (vision_vram_mib, vision_ram_mib) = if config.enable_vision && vision_available_mib > 0.0 {
        (0.0, vision_available_mib)
    } else {
        (0.0, 0.0)
    };

    let ple_ram_mib = meta.tensor_summary.per_layer_embd_bytes as f64 / MIB;
    let ple_available_mib = ple_ram_mib;

    let vram_reserve_mib = cli_flag_scalar(config, &["--vram-reserve-mib"])
        .or_else(|| extra_flag_last_value(&tokens, &["--vram-reserve-mib"]))
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|v| v.max(256.0))
        .unwrap_or(1024.0);
    let compute_vram_mib = vram_reserve_mib;
    let compute_ram_mib = 180.0;

    let total_experts_mib = meta.tensor_summary.total_routed_expert_bytes() as f64 / MIB;
    let vram_for_experts = (avail_vram_mib
        - (dense_vram_mib + mtp_vram_mib + kv_vram_mib + compute_vram_mib))
        .max(0.0);
    let moe_experts_vram_mib = total_experts_mib.min(vram_for_experts);
    let moe_experts_ram_mib = (total_experts_mib - moe_experts_vram_mib).max(0.0);

    let breakdown = MemoryComponentBreakdown {
        dense_vram_mib,
        dense_ram_mib,
        moe_experts_vram_mib,
        moe_experts_ram_mib,
        mtp_vram_mib,
        mtp_ram_mib,
        ple_vram_mib: 0.0,
        ple_ram_mib,
        ple_disk_mib: 0.0,
        vision_vram_mib,
        vision_ram_mib,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: kv_ram_mib,
        compute_vram_mib,
        compute_ram_mib,
        source: "estimated_basalt".to_string(),
    };

    let weights_vram_mib = dense_vram_mib + moe_experts_vram_mib + mtp_vram_mib + vision_vram_mib;
    let weights_ram_mib =
        dense_ram_mib + moe_experts_ram_mib + mtp_ram_mib + ple_ram_mib + vision_ram_mib;
    let total_vram_mib = breakdown.total_vram_mib();
    let total_ram_mib = breakdown.total_ram_mib();

    let vram_utilization_pct = if avail_vram_mib > 0.0 {
        (total_vram_mib / avail_vram_mib) * 100.0
    } else {
        0.0
    };
    let ram_utilization_pct = if avail_ram_mib > 0.0 {
        (total_ram_mib / avail_ram_mib) * 100.0
    } else {
        0.0
    };

    let fit_verdict = if avail_vram_mib <= 0.0 {
        if total_ram_mib > avail_ram_mib && avail_ram_mib > 0.0 {
            FitVerdict::TooLarge
        } else {
            FitVerdict::CpuOnly
        }
    } else if total_vram_mib > avail_vram_mib * 1.02 || total_ram_mib > avail_ram_mib * 0.98 {
        FitVerdict::TooLarge
    } else if moe_experts_ram_mib > 1.0 {
        FitVerdict::MoeHybrid
    } else {
        FitVerdict::FullGpu
    };

    let guardrail_warning =
        evaluate_guardrail_warning(guardrail, &live_ctx, total_vram_mib, total_ram_mib);

    MemoryEstimate {
        weights_vram_mib,
        weights_ram_mib,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: kv_ram_mib,
        compute_vram_mib,
        compute_ram_mib,
        total_vram_mib,
        total_ram_mib,
        vram_utilization_pct,
        ram_utilization_pct,
        fit_verdict,
        recommended_n_cpu_moe: None,
        guardrail_warning,
        breakdown,
        vision_available_mib,
        mtp_available_mib,
        ple_available_mib,
        hardware_vram_total_mib: live_ctx.hardware_vram_total_mib,
        current_vram_used_mib: live_ctx.current_vram_used_mib,
        available_vram_mib: live_ctx.available_vram_mib,
        hardware_ram_total_mib: live_ctx.hardware_ram_total_mib,
        current_ram_used_mib: live_ctx.current_ram_used_mib,
        available_ram_mib: live_ctx.available_ram_mib,
        vram_sample_count: live_ctx.vram_sample_count,
    }
}

/// Estimates Strata's 3-tier MoE placement:
/// - VRAM: dense core (attention, shared experts, norms, routers) + MTP + vision + KV cache + compute + adaptive hot-expert cache
/// - RAM: host-pinned pool for remaining experts (+ PLE if present)
/// - NVMe/disk: overflow if total experts exceed VRAM + RAM
fn estimate_strata_memory_usage(
    meta: &GgufMetadata,
    config: &LoadConfig,
    live_ctx: LiveMemoryContext,
    guardrail: GuardrailLevel,
    mmproj_size_bytes: Option<u64>,
) -> MemoryEstimate {
    let avail_vram_mib = live_ctx.available_vram_mib;
    let avail_ram_mib = live_ctx.available_ram_mib;
    let tokens = extra_args_tokens(config);

    let kv_str = cli_flag_scalar(config, &["--kv"])
        .or_else(|| extra_flag_last_value(&tokens, &["--kv"]))
        .map(|s| s.trim().to_ascii_lowercase());
    let kv_scale_from_f16 = match kv_str.as_deref().unwrap_or("auto") {
        "fp16" | "f16" => 1.0,
        "k8v4" => 0.375,
        "q4_0" => 0.25,
        // "int8" and "auto" (Strata defaults to quantized/int8-friendly KV on tight VRAM)
        _ => 0.5,
    };

    let mut kv_cfg = config.clone();
    kv_cfg.cache_type_k = Some(KvQuantType::F16);
    kv_cfg.cache_type_v = Some(KvQuantType::F16);
    kv_cfg.offload_kv_cache = true;
    kv_cfg.unified_kv_cache = true;
    kv_cfg.flash_attention = FlashAttentionMode::On;
    kv_cfg.parallel_slots = config.parallel_slots.max(1);
    let kv_vram_mib = (estimate_kv_cache_bytes(meta, &kv_cfg) * kv_scale_from_f16) / MIB;

    let (dense_vram_mib, total_moe_mib) = if meta.tensor_summary.total_tensor_bytes > 0 {
        (
            meta.tensor_summary.total_hot_bytes() as f64 / MIB,
            meta.tensor_summary.total_routed_expert_bytes() as f64 / MIB,
        )
    } else {
        let total_mib = meta.total_size_bytes as f64 / MIB;
        if meta.is_moe {
            (total_mib * 0.12, total_mib * 0.88)
        } else {
            (total_mib, 0.0)
        }
    };

    let mtp_available_mib = meta.tensor_summary.total_mtp_bytes() as f64 / MIB;
    let mtp_vram_mib = mtp_available_mib;

    let vision_available_mib = mmproj_size_bytes
        .filter(|&b| b > 0)
        .map(|b| b as f64 / MIB)
        .or_else(|| {
            config
                .mmproj_path
                .as_deref()
                .filter(|p| p.is_file())
                .and_then(|p| fs::metadata(p).ok())
                .map(|m| m.len() as f64 / MIB)
        })
        .unwrap_or(0.0);
    let vision_vram_mib = if config.enable_vision && vision_available_mib > 0.0 {
        vision_available_mib
    } else {
        0.0
    };

    let compute_vram_mib = 512.0;
    let compute_ram_mib = 256.0;
    let core_vram_mib =
        dense_vram_mib + mtp_vram_mib + vision_vram_mib + kv_vram_mib + compute_vram_mib;

    let vram_reserve_mib = cli_flag_scalar(config, &["--vram-reserve-mib"])
        .or_else(|| extra_flag_last_value(&tokens, &["--vram-reserve-mib"]))
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|v| v.max(256.0))
        .unwrap_or(1024.0);

    let expert_vram_budget = (avail_vram_mib - core_vram_mib - vram_reserve_mib).max(0.0);
    let moe_experts_vram_mib = total_moe_mib.min(expert_vram_budget);
    let remaining_moe_mib = (total_moe_mib - moe_experts_vram_mib).max(0.0);

    const LAZY_AUTO_THRESHOLD_MIB: f64 = 4096.0;
    let ple_available_mib = meta.tensor_summary.per_layer_embd_bytes as f64 / MIB;
    let (ple_ram_mib, ple_lazy_disk_mib) = if ple_available_mib > LAZY_AUTO_THRESHOLD_MIB {
        // Large Per-Layer / Engram lookup tables stay lazily mapped on SSD/disk rather than
        // consuming host RAM or GPU VRAM.
        (0.0, ple_available_mib)
    } else {
        let in_ram = ple_available_mib.min(avail_ram_mib.max(0.0));
        (in_ram, (ple_available_mib - in_ram).max(0.0))
    };
    let rem_ram_for_experts = (avail_ram_mib - ple_ram_mib - compute_ram_mib).max(0.0);
    let moe_experts_ram_mib = if avail_ram_mib > 0.0 {
        remaining_moe_mib.min(rem_ram_for_experts)
    } else {
        remaining_moe_mib
    };
    let nvme_spill_mib = (remaining_moe_mib - moe_experts_ram_mib).max(0.0);
    let ple_disk_mib = ple_lazy_disk_mib + nvme_spill_mib;

    let breakdown = MemoryComponentBreakdown {
        dense_vram_mib,
        dense_ram_mib: 0.0,
        moe_experts_vram_mib,
        moe_experts_ram_mib,
        mtp_vram_mib,
        mtp_ram_mib: 0.0,
        ple_vram_mib: 0.0,
        ple_ram_mib,
        ple_disk_mib,
        vision_vram_mib,
        vision_ram_mib: 0.0,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: 0.0,
        compute_vram_mib,
        compute_ram_mib,
        source: "estimated_strata".to_string(),
    };

    let weights_vram_mib = dense_vram_mib + moe_experts_vram_mib + mtp_vram_mib + vision_vram_mib;
    let weights_ram_mib = moe_experts_ram_mib + ple_ram_mib;
    let total_vram_mib = breakdown.total_vram_mib();
    let total_ram_mib = breakdown.total_ram_mib();

    let vram_utilization_pct = if avail_vram_mib > 0.0 {
        (total_vram_mib / avail_vram_mib) * 100.0
    } else {
        0.0
    };
    let ram_utilization_pct = if avail_ram_mib > 0.0 {
        (total_ram_mib / avail_ram_mib) * 100.0
    } else {
        0.0
    };

    let fit_verdict = if avail_vram_mib <= 0.0 {
        FitVerdict::CpuOnly
    } else if core_vram_mib > avail_vram_mib * 1.02 {
        FitVerdict::TooLarge
    } else if moe_experts_ram_mib > 1.0 || nvme_spill_mib > 1.0 {
        FitVerdict::MoeHybrid
    } else {
        FitVerdict::FullGpu
    };

    // Guardrails check core_vram_mib (required hot VRAM) against available VRAM so large MoEs
    // whose cold experts reside in host RAM / NVMe are not falsely blocked.
    let guardrail_warning =
        evaluate_guardrail_warning(guardrail, &live_ctx, core_vram_mib, total_ram_mib);

    MemoryEstimate {
        weights_vram_mib,
        weights_ram_mib,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: 0.0,
        compute_vram_mib,
        compute_ram_mib,
        total_vram_mib,
        total_ram_mib,
        vram_utilization_pct,
        ram_utilization_pct,
        fit_verdict,
        recommended_n_cpu_moe: None,
        guardrail_warning,
        breakdown,
        vision_available_mib,
        mtp_available_mib,
        ple_available_mib,
        hardware_vram_total_mib: live_ctx.hardware_vram_total_mib,
        current_vram_used_mib: live_ctx.current_vram_used_mib,
        available_vram_mib: live_ctx.available_vram_mib,
        hardware_ram_total_mib: live_ctx.hardware_ram_total_mib,
        current_ram_used_mib: live_ctx.current_ram_used_mib,
        available_ram_mib: live_ctx.available_ram_mib,
        vram_sample_count: live_ctx.vram_sample_count,
    }
}

fn vllm_flag_bool(config: &LoadConfig, tokens: &[&str], flag: &str) -> bool {
    matches!(config.cli_flags.get(flag), Some(CliFlagValue::Flag(true))) || tokens.contains(&flag)
}

fn vllm_flag_scalar<'a>(
    config: &'a LoadConfig,
    tokens: &[&'a str],
    keys: &[&str],
) -> Option<&'a str> {
    cli_flag_scalar(config, keys).or_else(|| extra_flag_last_value(tokens, keys))
}

fn estimate_vllm_weight_scale(
    meta: &GgufMetadata,
    quant_flag: Option<&str>,
    dtype_flag: Option<&str>,
) -> f64 {
    let existing_q = meta
        .quantization
        .as_deref()
        .unwrap_or("")
        .to_ascii_uppercase();
    let already_quantized = existing_q.contains("FP8")
        || existing_q.contains("FP4")
        || existing_q.contains("AWQ")
        || existing_q.contains("GPTQ")
        || existing_q.contains("4BIT")
        || existing_q.contains("INT4")
        || existing_q.contains("COMPRESSED");
    if already_quantized {
        return 1.0;
    }
    if let Some(q) = quant_flag.map(|s| s.trim().to_ascii_lowercase()) {
        if q.contains("fp8") || q == "fbgemm_fp8" || q == "torchao" {
            return 0.5;
        }
        if q.contains("bitsandbytes")
            || q.contains("awq")
            || q.contains("gptq")
            || q.contains("fp4")
            || q.contains("mxfp4")
        {
            return 0.28;
        }
    }
    if let Some(dt) = dtype_flag.map(|s| s.trim().to_ascii_lowercase())
        && (dt == "float32" || dt == "float")
    {
        return 2.0;
    }
    1.0
}

fn estimate_vllm_memory_usage(
    meta: &GgufMetadata,
    config: &LoadConfig,
    live_ctx: LiveMemoryContext,
    guardrail: GuardrailLevel,
    mmproj_size_bytes: Option<u64>,
    draft_size_bytes: Option<u64>,
) -> MemoryEstimate {
    let avail_vram_mib = live_ctx.available_vram_mib;
    let avail_ram_mib = live_ctx.available_ram_mib;
    let tokens = extra_args_tokens(config);

    let quant_flag = vllm_flag_scalar(config, &tokens, &["--quantization", "-q"]);
    let dtype_flag = vllm_flag_scalar(config, &tokens, &["--dtype"]);
    let weight_scale = estimate_vllm_weight_scale(meta, quant_flag, dtype_flag);

    let kv_dtype_str = vllm_flag_scalar(config, &tokens, &["--kv-cache-dtype"])
        .map(|s| s.trim().to_ascii_lowercase());
    let kv_q = match kv_dtype_str.as_deref().unwrap_or("auto") {
        "fp8" | "fp8_e4m3" | "fp8_e5m2" => KvQuantType::F8E4m3,
        "nvfp4" | "fp4" => KvQuantType::Q4_0,
        "fp32" | "float32" => KvQuantType::F32,
        _ => KvQuantType::F16,
    };

    let max_model_len_raw = vllm_flag_scalar(config, &tokens, &["--max-model-len"]);
    let effective_ctx = match max_model_len_raw.map(str::trim) {
        Some("auto") => meta.context_length.unwrap_or(32768),
        Some(v) => v.parse::<u32>().unwrap_or(config.ctx_size).max(256),
        None => {
            if config.ctx_size > 0 {
                config.ctx_size
            } else {
                meta.context_length.unwrap_or(32768)
            }
        }
    };

    let max_num_seqs = vllm_flag_scalar(config, &tokens, &["--max-num-seqs"])
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or_else(|| config.parallel_slots.max(1));

    let mut kv_cfg = config.clone();
    kv_cfg.ctx_size = effective_ctx;
    kv_cfg.parallel_slots = max_num_seqs.max(1);
    kv_cfg.cache_type_k = Some(kv_q);
    kv_cfg.cache_type_v = Some(kv_q);
    kv_cfg.offload_kv_cache = true;
    kv_cfg.unified_kv_cache = true;
    kv_cfg.flash_attention = FlashAttentionMode::On;

    // PagedAttention allocates 16-token blocks; ~5% fragmentation/block-table margin.
    let kv_vram_mib = (estimate_kv_cache_bytes(meta, &kv_cfg) * 1.05) / MIB;

    let swap_gib = vllm_flag_scalar(config, &tokens, &["--swap-space"])
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
        .max(0.0);
    let kv_offload_gib = vllm_flag_scalar(config, &tokens, &["--kv-offloading-size"])
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
        .max(0.0);
    let kv_ram_mib = (swap_gib + kv_offload_gib) * 1024.0;

    let (raw_dense_vram, raw_moe_vram) = if meta.tensor_summary.total_tensor_bytes > 0 {
        (
            (meta.tensor_summary.total_hot_bytes() as f64 * weight_scale) / MIB,
            (meta.tensor_summary.total_routed_expert_bytes() as f64 * weight_scale) / MIB,
        )
    } else {
        let tot = (meta.total_size_bytes as f64 * weight_scale) / MIB;
        if meta.is_moe {
            (tot * 0.28, tot * 0.72)
        } else {
            (tot, 0.0)
        }
    };

    let explicit_devices = config
        .devices
        .iter()
        .filter(|d| !d.trim().is_empty() && !d.eq_ignore_ascii_case("all"))
        .count();
    let tp = vllm_flag_scalar(config, &tokens, &["--tensor-parallel-size", "-tp"])
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or_else(|| explicit_devices.max(1) as f64)
        .max(1.0);
    let cpu_offload_gib = vllm_flag_scalar(config, &tokens, &["--cpu-offload-gb"])
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
        .max(0.0);
    let offload_mib = (cpu_offload_gib * 1024.0 * tp).min(raw_dense_vram + raw_moe_vram);

    // Offload routed MoE experts first when --cpu-offload-gb is requested, then dense weights.
    let moe_experts_ram_mib = offload_mib.min(raw_moe_vram);
    let moe_experts_vram_mib = (raw_moe_vram - moe_experts_ram_mib).max(0.0);
    let rem_offload = (offload_mib - moe_experts_ram_mib).max(0.0);
    let dense_ram_mib = rem_offload.min(raw_dense_vram);
    let dense_vram_mib = (raw_dense_vram - dense_ram_mib).max(0.0);

    // Qwen4 N-gram / PLE tables in vLLM reside in host CPU RAM unless disk_offload is enabled.
    let ple_available_mib = meta.tensor_summary.per_layer_embd_bytes as f64 / MIB;
    let engram_disk_offload = vllm_flag_scalar(config, &tokens, &["--engram-config"])
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
        .and_then(|v| v.get("disk_offload").and_then(|b| b.as_bool()))
        .unwrap_or(false);
    let (ple_ram_mib, ple_disk_mib) = if engram_disk_offload {
        (0.0, ple_available_mib)
    } else {
        (ple_available_mib, 0.0)
    };

    // Speculative decoding / MTP head accounting
    let spec_raw = vllm_flag_scalar(config, &tokens, &["--speculative-config"]);
    let spec_uses_mtp =
        config.mtp_enabled || spec_raw.is_some_and(|s| s.to_ascii_lowercase().contains("mtp"));
    let mtp_available_mib = meta.tensor_summary.total_mtp_bytes() as f64 / MIB;
    let (mtp_vram_mib, mtp_ram_mib) = if spec_uses_mtp && mtp_available_mib > 0.0 {
        (mtp_available_mib + 64.0, 0.0)
    } else if let Some(draft_b) = draft_size_bytes.filter(|&b| b > 0) {
        (draft_b as f64 / MIB, 0.0)
    } else if let Some(dp) = config
        .draft_model_path
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
    {
        let db = fs::metadata(dp).map(|m| m.len()).unwrap_or(0) as f64 / MIB;
        (db, 0.0)
    } else {
        (0.0, 0.0)
    };

    // Multimodal vision encoder (kept on GPU in vLLM unless --language-model-only)
    let language_only = vllm_flag_bool(config, &tokens, "--language-model-only");
    let vision_available_mib = mmproj_size_bytes
        .filter(|&b| b > 0)
        .map(|b| b as f64 / MIB)
        .unwrap_or(0.0);
    let (vision_vram_mib, vision_ram_mib) =
        if !language_only && config.enable_vision && vision_available_mib > 0.0 {
            (vision_available_mib, 0.0)
        } else {
            (0.0, 0.0)
        };

    // PyTorch runtime + CUDA graphs + FlashAttention/FlashInfer activation scratch
    let enforce_eager = vllm_flag_bool(config, &tokens, "--enforce-eager");
    let embd = meta.embedding_length.unwrap_or(4096) as f64;
    let max_batched = vllm_flag_scalar(config, &tokens, &["--max-num-batched-tokens"])
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(8192.0)
        .clamp(512.0, 32768.0);
    let act_mib = ((embd * max_batched * 4.0) / MIB * 0.45).clamp(256.0, 1280.0);
    let graph_mib = if enforce_eager { 256.0 } else { 768.0 };
    let compute_vram_mib = (act_mib + graph_mib) * tp.min(4.0).sqrt();
    let compute_ram_mib = 512.0 + if ple_ram_mib > 0.0 { 256.0 } else { 0.0 };

    let breakdown = MemoryComponentBreakdown {
        dense_vram_mib,
        dense_ram_mib,
        moe_experts_vram_mib,
        moe_experts_ram_mib,
        mtp_vram_mib,
        mtp_ram_mib,
        ple_vram_mib: 0.0,
        ple_ram_mib,
        ple_disk_mib,
        vision_vram_mib,
        vision_ram_mib,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: kv_ram_mib,
        compute_vram_mib,
        compute_ram_mib,
        source: "estimated_vllm".to_string(),
    };

    let weights_vram_mib = dense_vram_mib + moe_experts_vram_mib + mtp_vram_mib + vision_vram_mib;
    let weights_ram_mib =
        dense_ram_mib + moe_experts_ram_mib + mtp_ram_mib + ple_ram_mib + vision_ram_mib;
    let total_vram_mib = breakdown.total_vram_mib();
    let total_ram_mib = breakdown.total_ram_mib();

    let vram_utilization_pct = if avail_vram_mib > 0.0 {
        (total_vram_mib / avail_vram_mib) * 100.0
    } else {
        0.0
    };
    let ram_utilization_pct = if avail_ram_mib > 0.0 {
        (total_ram_mib / avail_ram_mib) * 100.0
    } else {
        0.0
    };

    let gpu_mem_util = vllm_flag_scalar(config, &tokens, &["--gpu-memory-utilization"])
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.90)
        .clamp(0.05, 1.0);
    let hw_vram = if live_ctx.hardware_vram_total_mib > 0.0 {
        live_ctx.hardware_vram_total_mib
    } else {
        avail_vram_mib
    };
    let vllm_budget_mib = hw_vram * gpu_mem_util;

    let fit_verdict = if avail_vram_mib <= 0.0
        || total_vram_mib > avail_vram_mib * 1.02
        || total_ram_mib > avail_ram_mib * 0.98
        || (vllm_budget_mib > 0.0 && total_vram_mib > vllm_budget_mib * 1.02)
    {
        FitVerdict::TooLarge
    } else if weights_ram_mib > 1.0 && meta.is_moe {
        FitVerdict::MoeHybrid
    } else if weights_ram_mib > 1.0 {
        FitVerdict::PartialOffload
    } else {
        FitVerdict::FullGpu
    };

    let mut guardrail_warning =
        evaluate_guardrail_warning(guardrail, &live_ctx, total_vram_mib, total_ram_mib);
    if guardrail_warning.is_none() && vllm_budget_mib > 0.0 {
        if total_vram_mib > vllm_budget_mib * 1.01 {
            guardrail_warning = Some(format!(
                "Estimated VRAM ({:.2} GB) exceeds vLLM --gpu-memory-utilization {:.2} budget ({:.2} GB). Raise --gpu-memory-utilization or lower --max-model-len.",
                total_vram_mib / 1024.0,
                gpu_mem_util,
                vllm_budget_mib / 1024.0,
            ));
        } else if avail_vram_mib > 0.0
            && live_ctx.current_vram_used_mib > 128.0
            && vllm_budget_mib > avail_vram_mib * 1.03
        {
            guardrail_warning = Some(format!(
                "vLLM --gpu-memory-utilization {:.2} requests {:.2} GB of total VRAM, but only {:.2} GB is currently free ({:.2} GB used by desktop/apps). Lower --gpu-memory-utilization to ~{:.2}.",
                gpu_mem_util,
                vllm_budget_mib / 1024.0,
                avail_vram_mib / 1024.0,
                live_ctx.current_vram_used_mib / 1024.0,
                (avail_vram_mib / hw_vram * 0.95).clamp(0.10, 0.95),
            ));
        }
    }

    MemoryEstimate {
        weights_vram_mib,
        weights_ram_mib,
        kv_cache_vram_mib: kv_vram_mib,
        kv_cache_ram_mib: kv_ram_mib,
        compute_vram_mib,
        compute_ram_mib,
        total_vram_mib,
        total_ram_mib,
        vram_utilization_pct,
        ram_utilization_pct,
        fit_verdict,
        recommended_n_cpu_moe: None,
        guardrail_warning,
        breakdown,
        vision_available_mib,
        mtp_available_mib,
        ple_available_mib,
        hardware_vram_total_mib: live_ctx.hardware_vram_total_mib,
        current_vram_used_mib: live_ctx.current_vram_used_mib,
        available_vram_mib: live_ctx.available_vram_mib,
        hardware_ram_total_mib: live_ctx.hardware_ram_total_mib,
        current_ram_used_mib: live_ctx.current_ram_used_mib,
        available_ram_mib: live_ctx.available_ram_mib,
        vram_sample_count: live_ctx.vram_sample_count,
    }
}

/// Computes the optimal `MoeOffloadMode` so attention, shared experts, embeddings, vision, MTP,
/// KV cache, compute buffer, and the maximum possible number of routed MoE expert layers fit inside
/// `avail_vram_mib - headroom_mib`.
pub fn auto_fit_moe(
    meta: &GgufMetadata,
    config: &LoadConfig,
    avail_vram_mib: f64,
    headroom_mib: f64,
) -> MoeOffloadMode {
    auto_fit_moe_with_sizes(meta, config, avail_vram_mib, headroom_mib, None)
}

/// Variant of [`auto_fit_moe`] accepting an optional pre-resolved `mmproj` byte size (for remote peers).
pub fn auto_fit_moe_with_sizes(
    meta: &GgufMetadata,
    config: &LoadConfig,
    avail_vram_mib: f64,
    headroom_mib: f64,
    mmproj_size_bytes: Option<u64>,
) -> MoeOffloadMode {
    let moe_layers: Vec<u64> = meta
        .tensor_summary
        .per_layer_routed_expert_bytes
        .values()
        .copied()
        .collect();
    if moe_layers.is_empty() {
        return MoeOffloadMode::FullGpu;
    }

    let target_vram_mib = (avail_vram_mib - headroom_mib).max(512.0);
    let hot_mib = meta.tensor_summary.total_hot_bytes() as f64 / MIB;
    let vision_mib = if config.enable_vision
        && config.offload_mmproj
        && config
            .mmproj_path
            .as_deref()
            .is_some_and(|p| !p.as_os_str().is_empty())
    {
        mmproj_size_bytes
            .map(estimate_vision_mib_from_bytes)
            .unwrap_or_else(|| estimate_vision_mib(config.mmproj_path.as_deref()))
    } else {
        0.0
    };
    let mtp_mib = if config.uses_native_mtp() && meta.tensor_summary.total_mtp_bytes() > 0 {
        meta.tensor_summary.total_mtp_bytes() as f64 / MIB + 48.0
    } else if config.uses_external_draft()
        && config.draft_gpu_layers.unwrap_or(99) > 0
        && let Some(draft_path) = config
            .draft_model_path
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
    {
        fs::metadata(draft_path).map(|m| m.len()).unwrap_or(0) as f64 / MIB
    } else {
        0.0
    };
    let kv_mib = if config.offload_kv_cache {
        estimate_kv_cache_bytes(meta, config) / MIB
    } else {
        0.0
    };
    let total_layers = meta.effective_layer_count().unwrap_or(32).max(1);
    let (ple_vram_mib, _, _, _) = estimate_ple_placement(meta, config, total_layers, total_layers);
    let compute_mib = estimate_compute_buffer_mib(meta, config);
    let fixed_vram_mib = hot_mib + ple_vram_mib + vision_mib + mtp_mib + kv_mib + compute_mib;

    let total_experts_mib = meta.tensor_summary.total_routed_expert_bytes() as f64 / MIB;
    if fixed_vram_mib + total_experts_mib <= target_vram_mib {
        return MoeOffloadMode::FullGpu;
    }

    if fixed_vram_mib >= target_vram_mib {
        return MoeOffloadMode::AllExpertsCpu;
    }

    // Remove routed expert layers starting from layer 0 (`--n-cpu-moe N`) until remaining fits.
    let mut current_vram = fixed_vram_mib + total_experts_mib;
    let mut n_cpu: u32 = 0;
    for layer_bytes in &moe_layers {
        if current_vram <= target_vram_mib {
            break;
        }
        current_vram -= (*layer_bytes as f64) / MIB;
        n_cpu += 1;
    }

    if n_cpu == 0 {
        MoeOffloadMode::FullGpu
    } else if n_cpu as usize >= moe_layers.len() {
        MoeOffloadMode::AllExpertsCpu
    } else {
        MoeOffloadMode::FirstNLayersExpertsCpu(n_cpu)
    }
}

/// Fast fit heuristic for HuggingFace GGUF quant files before downloading.
pub fn estimate_hf_file_fit(
    size_bytes: u64,
    is_moe: bool,
    avail_vram_bytes: u64,
    avail_ram_bytes: u64,
) -> FitVerdict {
    let size = size_bytes as f64;
    let vram = avail_vram_bytes as f64;
    let ram = avail_ram_bytes as f64;
    // Account for ~15% KV + compute overhead.
    let with_overhead = size * 1.15 + 512.0 * MIB;

    if vram > 0.0 && with_overhead <= vram * 0.94 {
        FitVerdict::FullGpu
    } else if is_moe && vram > 0.0 && size <= (vram * 0.85 + ram * 0.80) {
        FitVerdict::MoeHybrid
    } else if vram > 0.0 && size <= (vram * 0.85 + ram * 0.80) {
        FitVerdict::PartialOffload
    } else if size <= ram * 0.82 {
        FitVerdict::CpuOnly
    } else {
        FitVerdict::TooLarge
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TensorMemorySummary;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn sample_moe_meta() -> GgufMetadata {
        let mut per_layer_hot = BTreeMap::new();
        let mut per_layer_exp = BTreeMap::new();
        // 48 layers: ~40 MiB hot/layer (~1.92 GiB), ~320 MiB routed experts/layer (~15.36 GiB)
        for i in 0..48 {
            per_layer_hot.insert(i, 40 * 1024 * 1024);
            per_layer_exp.insert(i, 320 * 1024 * 1024);
        }
        let non_layer_hot = 600 * 1024 * 1024; // 600 MiB
        let total = non_layer_hot
            + per_layer_hot.values().sum::<u64>()
            + per_layer_exp.values().sum::<u64>();
        GgufMetadata {
            path: PathBuf::from("qwen3-30b-a3b.gguf"),
            shard_paths: vec![PathBuf::from("qwen3-30b-a3b.gguf")],
            gguf_version: 3,
            total_size_bytes: total,
            architecture: Some("qwen3moe".into()),
            name: Some("Qwen3-30B-A3B".into()),
            size_label: Some("30B-A3B".into()),
            file_type: Some(15),
            quantization: Some("Q4_K_M".into()),
            parameter_count: Some(30_000_000_000),
            block_count: Some(48),
            effective_block_count: Some(48),
            context_length: Some(131072),
            embedding_length: Some(2048),
            head_count: Some(32),
            head_count_kv: Some(4),
            head_count_kv_per_layer: Vec::new(),
            key_length: Some(128),
            value_length: Some(128),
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
            rope_freq_base: Some(1_000_000.0),
            expert_count: Some(128),
            expert_used_count: Some(8),
            is_moe: true,
            full_attention_interval: None,
            ssm_state_size: None,
            ssm_conv_kernel: None,
            ssm_inner_size: None,
            ssm_group_count: None,
            ssm_time_step_rank: None,
            nextn_predict_layers: None,
            has_mtp: false,
            has_per_layer_embd: false,
            ple_layers: Vec::new(),
            ple_ngram_size: None,
            attention_indexer_head_count: None,
            attention_indexer_key_length: None,
            attention_indexer_kpool: None,
            attention_indexer_source_layers: Vec::new(),
            chat_template: None,
            supports_reasoning: true,
            supports_reasoning_effort: false,
            reasoning_effort_levels: Vec::new(),
            supports_enable_thinking: true,
            supports_tools: true,
            is_embedding: false,
            tokenizer_model: None,
            tokenizer_pre: None,
            vocab_size: None,
            tensor_count: 500,
            tensor_summary: TensorMemorySummary {
                non_layer_hot_bytes: non_layer_hot,
                per_layer_hot_bytes: per_layer_hot,
                per_layer_routed_expert_bytes: per_layer_exp,
                per_layer_mtp_bytes: BTreeMap::new(),
                non_layer_mtp_bytes: 0,
                per_layer_embd_bytes: 0,
                token_embd_bytes: 0,
                total_tensor_bytes: total,
                total_parameters: 30_000_000_000,
            },
        }
    }

    #[test]
    fn estimator_tracks_dense_mtp_vision_and_kv_separately() {
        let mut meta = sample_moe_meta();
        meta.has_mtp = true;
        meta.nextn_predict_layers = Some(1);
        meta.tensor_summary
            .per_layer_mtp_bytes
            .insert(48, 512 * 1024 * 1024);

        // Create a temporary dummy mmproj file (~200 MiB? No, 10 MiB is enough to test non-zero size)
        let mmproj =
            std::env::temp_dir().join(format!("test_mmproj_{}.gguf", uuid::Uuid::new_v4()));
        fs::write(&mmproj, vec![0u8; 4 * 1024 * 1024]).unwrap();

        let mut cfg = LoadConfig::new("qwen3-30b-a3b.gguf");
        cfg.mmproj_path = Some(mmproj.clone());
        cfg.enable_vision = true;
        cfg.offload_mmproj = true;
        cfg.mtp_enabled = true;

        let est_on = estimate_memory_usage(&meta, &cfg, 24000.0, 64000.0, GuardrailLevel::Off);
        assert!(est_on.breakdown.dense_vram_mib > 2000.0);
        assert!(est_on.breakdown.moe_experts_vram_mib > 14000.0);
        assert!(est_on.breakdown.mtp_vram_mib > 500.0);
        assert!(est_on.breakdown.vision_vram_mib > 4.0);
        assert_eq!(est_on.breakdown.vision_ram_mib, 0.0);

        // Disable vision and MTP -> both drop to 0 MiB while available sizes remain reported
        cfg.enable_vision = false;
        cfg.mtp_enabled = false;
        let est_off = estimate_memory_usage(&meta, &cfg, 24000.0, 64000.0, GuardrailLevel::Off);
        assert_eq!(est_off.breakdown.vision_vram_mib, 0.0);
        assert_eq!(est_off.breakdown.vision_ram_mib, 0.0);
        assert_eq!(est_off.breakdown.mtp_vram_mib, 0.0);
        assert!(est_off.vision_available_mib > 4.0);
        assert!(est_off.mtp_available_mib > 500.0);

        let _ = fs::remove_file(&mmproj);
    }

    #[test]
    fn auto_fit_moe_calculates_exact_n_cpu_moe_for_16gb_vram() {
        let meta = sample_moe_meta();
        let mut cfg = LoadConfig::new("qwen3-30b-a3b.gguf");
        cfg.ctx_size = 32768;
        cfg.cache_type_k = Some(KvQuantType::Q8_0);
        cfg.cache_type_v = Some(KvQuantType::Q8_0);

        let avail_vram_mib = 15.89 * 1024.0; // RTX 5070 Ti
        let mode = auto_fit_moe(&meta, &cfg, avail_vram_mib, 768.0);
        match mode {
            MoeOffloadMode::FirstNLayersExpertsCpu(n) => {
                assert!(n > 0 && n < 48, "expected partial MoE offload, got {n}");
                cfg.moe_offload = MoeOffloadMode::FirstNLayersExpertsCpu(n);
                let est = estimate_memory_usage(
                    &meta,
                    &cfg,
                    avail_vram_mib,
                    31.16 * 1024.0,
                    GuardrailLevel::Relaxed,
                );
                assert!(est.total_vram_mib <= avail_vram_mib);
                assert_eq!(est.fit_verdict, FitVerdict::MoeHybrid);
                assert!(est.weights_ram_mib > 0.0);
            }
            other => panic!("expected FirstNLayersExpertsCpu, got {other:?}"),
        }
    }

    #[test]
    fn looped_transformer_uses_effective_layers_for_ngl_and_kv() {
        let mut meta = sample_moe_meta();
        meta.architecture = Some("inkling2_loop".into());
        meta.block_count = Some(24);
        meta.effective_block_count = Some(48);
        meta.tensor_summary
            .per_layer_hot_bytes
            .retain(|&k, _| k < 24);
        meta.tensor_summary
            .per_layer_routed_expert_bytes
            .retain(|&k, _| k < 24);

        let mut cfg_full = LoadConfig::new("inkling2.gguf");
        cfg_full.gpu_layers = Some(999);
        let est_full =
            estimate_memory_usage(&meta, &cfg_full, 24000.0, 32000.0, GuardrailLevel::Off);
        assert_eq!(est_full.weights_ram_mib, 0.0);
        assert_eq!(est_full.kv_cache_ram_mib, 0.0);
        assert!(est_full.weights_vram_mib > 0.0);

        // Passing -ngl 25 on a 48-effective-layer looped model leaves physical blocks on CPU
        let mut cfg_partial = LoadConfig::new("inkling2.gguf");
        cfg_partial.gpu_layers = Some(25);
        let est_partial =
            estimate_memory_usage(&meta, &cfg_partial, 24000.0, 32000.0, GuardrailLevel::Off);
        assert!(est_partial.weights_ram_mib > 0.0);
        assert!(est_partial.kv_cache_ram_mib > 0.0);
    }

    #[test]
    fn kv_cache_accounts_for_swa_shared_kv_and_per_layer_heads() {
        // Gemma-4-style hybrid: 30 layers, 5 full (2 KV heads, dim 512) + 25 SWA (8 KV heads, dim 256, window 1024)
        let mut meta = sample_moe_meta();
        meta.architecture = Some("gemma4".into());
        meta.block_count = Some(30);
        meta.effective_block_count = Some(30);
        meta.head_count = Some(16);
        meta.head_count_kv = Some(8);
        meta.head_count_kv_per_layer = (0..30)
            .map(|i| if (i + 1) % 6 == 0 { 2 } else { 8 })
            .collect();
        meta.key_length = Some(512);
        meta.value_length = Some(512);
        meta.key_length_swa = Some(256);
        meta.value_length_swa = Some(256);
        meta.sliding_window = Some(1024);
        meta.sliding_window_pattern_layers = (0..30).map(|i| (i + 1) % 6 != 0).collect();

        let mut cfg = LoadConfig::new("gemma4.gguf");
        cfg.ctx_size = 131072;
        cfg.ubatch_size = 512;
        cfg.cache_type_k = Some(KvQuantType::Q8_0);
        cfg.cache_type_v = Some(KvQuantType::Q8_0);

        let kv_gib = estimate_kv_cache_bytes(&meta, &cfg) / (1024.0 * 1024.0 * 1024.0);
        // 5 full * 131072 * 2 * 1024 * 1.0625 (~1.33 GiB) + 25 SWA * 1536 * 8 * 512 * 1.0625 (~0.16 GiB)
        assert!(
            kv_gib > 1.3 && kv_gib < 1.7,
            "expected ~1.49 GiB, got {kv_gib:.2}"
        );

        // `--swa-full` expands all 25 SWA layers to full 131072 context
        cfg.cli_flags
            .insert("--swa-full".to_string(), CliFlagValue::Flag(true));
        let kv_full_gib = estimate_kv_cache_bytes(&meta, &cfg) / (1024.0 * 1024.0 * 1024.0);
        assert!(
            kv_full_gib > 10.0,
            "expected >10 GiB with --swa-full, got {kv_full_gib:.2}"
        );

        // Shared KV layers reduce owned KV layers further (e.g. last 12 layers shared)
        cfg.cli_flags.clear();
        meta.shared_kv_layers = Some(12);
        let kv_shared_gib = estimate_kv_cache_bytes(&meta, &cfg) / (1024.0 * 1024.0 * 1024.0);
        assert!(kv_shared_gib < kv_gib * 0.7);
    }

    #[test]
    fn kv_cache_handles_mla_and_non_unified_multi_slot_without_multiplying_ctx() {
        let mut meta = sample_moe_meta();
        let mut cfg_u = LoadConfig::new("qwen3.gguf");
        cfg_u.ctx_size = 32768;
        cfg_u.parallel_slots = 4;
        cfg_u.unified_kv_cache = true;
        let mut cfg_s = cfg_u.clone();
        cfg_s.unified_kv_cache = false;

        // `-c` is total context in llama-server regardless of `-kvu`
        assert_eq!(
            estimate_kv_cache_bytes(&meta, &cfg_u),
            estimate_kv_cache_bytes(&meta, &cfg_s)
        );

        // MLA (DeepSeek2/GLM): compressed latent KV cache is much smaller than expanded GQA
        meta.head_count = Some(128);
        meta.head_count_kv = Some(128);
        meta.key_length = Some(192);
        meta.value_length = Some(128);
        meta.kv_lora_rank = Some(512);
        meta.rope_dimension_count = Some(64);
        cfg_u.flash_attention = FlashAttentionMode::Auto;
        let mla_fa_bytes = estimate_kv_cache_bytes(&meta, &cfg_u);
        cfg_u.flash_attention = FlashAttentionMode::Off;
        let mla_no_fa_bytes = estimate_kv_cache_bytes(&meta, &cfg_u);
        assert!(mla_fa_bytes * 20.0 < mla_no_fa_bytes);
    }

    #[test]
    fn external_draft_with_dspark_spec_type_accounts_for_draft_vram() {
        let meta = sample_moe_meta();
        let mut cfg = LoadConfig::new("inkling2-mini.gguf");
        cfg.mtp_enabled = true;
        cfg.mtp_spec_type = Some("draft-dspark".into());
        cfg.draft_model_path = Some("dspark-draft.gguf".into());

        let ctx = LiveMemoryContext {
            available_vram_mib: 24000.0,
            available_ram_mib: 64000.0,
            ..Default::default()
        };
        let est = estimate_memory_usage_with_sizes(
            &meta,
            &cfg,
            ctx,
            GuardrailLevel::Off,
            None,
            Some(512 * 1024 * 1024),
        );
        assert!(
            (est.breakdown.mtp_vram_mib - 512.0).abs() < 0.01,
            "expected ~512 MiB draft VRAM, got {}",
            est.breakdown.mtp_vram_mib
        );
        assert_eq!(est.breakdown.mtp_ram_mib, 0.0);
    }

    #[test]
    fn qwen4_engram_lazy_cpu_gpu_and_qsa_kv_estimation() {
        let mut meta = sample_moe_meta();
        meta.architecture = Some("qwen4".into());
        meta.name = Some("Qwen4-35B-A3B".into());
        meta.block_count = Some(40);
        meta.effective_block_count = Some(40);
        meta.head_count = Some(16);
        meta.head_count_kv = Some(2);
        meta.key_length = Some(256);
        meta.value_length = Some(256);
        meta.full_attention_interval = Some(4);
        meta.ssm_state_size = Some(128);
        meta.ssm_inner_size = Some(4096);
        meta.ssm_conv_kernel = Some(4);
        meta.ssm_group_count = Some(16);
        meta.has_per_layer_embd = true;
        meta.ple_layers = vec![2];
        meta.ple_ngram_size = Some(3);
        meta.attention_indexer_head_count = Some(4);
        meta.attention_indexer_key_length = Some(64);
        meta.attention_indexer_kpool = Some(4);

        // Shrink per-layer hot/MoE to realistic Qwen4-35B-A3B Q4 (~2.5 GiB hot, ~12.8 GiB routed)
        // and add a 14 GiB Engram table (> 4 GiB auto-lazy threshold).
        meta.tensor_summary.per_layer_hot_bytes.clear();
        meta.tensor_summary.per_layer_routed_expert_bytes.clear();
        for i in 0..40 {
            meta.tensor_summary
                .per_layer_hot_bytes
                .insert(i, 50 * 1024 * 1024);
            meta.tensor_summary
                .per_layer_routed_expert_bytes
                .insert(i, 320 * 1024 * 1024);
        }
        let engram_14g: u64 = 14 * 1024 * 1024 * 1024;
        meta.tensor_summary.per_layer_embd_bytes = engram_14g;
        meta.tensor_summary.total_tensor_bytes = meta.tensor_summary.non_layer_hot_bytes
            + meta
                .tensor_summary
                .per_layer_hot_bytes
                .values()
                .sum::<u64>()
            + meta
                .tensor_summary
                .per_layer_routed_expert_bytes
                .values()
                .sum::<u64>()
            + engram_14g;

        // 1. Default config (use_mmap=true, implicit --lazy-mode auto):
        // 14 GiB > 4 GiB -> lazy disk-streamed; 0 VRAM, 0 RAM, ~14 GiB ple_disk_mib.
        let mut cfg = LoadConfig::new("qwen4-35b-a3b.gguf");
        cfg.ctx_size = 32768;
        let est_auto = estimate_memory_usage(&meta, &cfg, 16000.0, 32000.0, GuardrailLevel::Off);
        assert_eq!(est_auto.breakdown.ple_vram_mib, 0.0);
        assert_eq!(est_auto.breakdown.ple_ram_mib, 0.0);
        assert!((est_auto.breakdown.ple_disk_mib - 14.0 * 1024.0).abs() < 0.01);
        assert!((est_auto.ple_available_mib - 14.0 * 1024.0).abs() < 0.01);
        // auto_fit_moe must NOT treat the lazy 14 GiB Engram as fixed VRAM
        assert!(matches!(
            auto_fit_moe(&meta, &cfg, 16000.0, 768.0),
            MoeOffloadMode::FirstNLayersExpertsCpu(_)
        ));

        // QSA indexer cache adds measurable KV overhead vs no-indexer Qwen3.5 baseline
        let kv_with_idx = estimate_kv_cache_bytes(&meta, &cfg);
        let mut meta_no_idx = meta.clone();
        meta_no_idx.attention_indexer_head_count = None;
        meta_no_idx.attention_indexer_key_length = None;
        meta_no_idx.attention_indexer_kpool = None;
        let kv_without_idx = estimate_kv_cache_bytes(&meta_no_idx, &cfg);
        assert!(kv_with_idx > kv_without_idx);

        // 2. --lazy-mode off + -ot per_layer_token_embd=CPU -> resident in RAM
        let mut cfg_cpu = cfg.clone();
        cfg_cpu
            .cli_flags
            .insert("--lazy-mode".into(), CliFlagValue::Value("off".into()));
        cfg_cpu.moe_offload = MoeOffloadMode::CustomOverrides(vec![crate::TensorOverride {
            pattern: "per_layer_token_embd".into(),
            buffer: "CPU".into(),
        }]);
        let est_cpu = estimate_memory_usage(&meta, &cfg_cpu, 16000.0, 32000.0, GuardrailLevel::Off);
        assert_eq!(est_cpu.breakdown.ple_vram_mib, 0.0);
        assert!((est_cpu.breakdown.ple_ram_mib - 14.0 * 1024.0).abs() < 0.01);
        assert_eq!(est_cpu.breakdown.ple_disk_mib, 0.0);

        // 3. -ot per_layer_token_embd=CUDA0 -> explicit GPU placement overrides lazy-mode
        let mut cfg_gpu = cfg.clone();
        cfg_gpu
            .extra_args
            .push("-ot per_layer_token_embd=CUDA0".into());
        let est_gpu = estimate_memory_usage(&meta, &cfg_gpu, 16000.0, 32000.0, GuardrailLevel::Off);
        assert!((est_gpu.breakdown.ple_vram_mib - 14.0 * 1024.0).abs() < 0.01);
        assert_eq!(est_gpu.breakdown.ple_ram_mib, 0.0);
        assert_eq!(est_gpu.breakdown.ple_disk_mib, 0.0);

        // 4. Small PLE (<= 4 GiB, e.g. 2 GiB): resident on auto, lazy-disk when --lazy-mode on
        let mut meta_small_ple = meta.clone();
        meta_small_ple.tensor_summary.per_layer_embd_bytes = 2 * 1024 * 1024 * 1024;
        let est_small_auto =
            estimate_memory_usage(&meta_small_ple, &cfg, 24000.0, 32000.0, GuardrailLevel::Off);
        assert!((est_small_auto.breakdown.ple_vram_mib - 2048.0).abs() < 0.01);
        assert_eq!(est_small_auto.breakdown.ple_disk_mib, 0.0);

        let mut cfg_lazy_on = cfg.clone();
        cfg_lazy_on
            .cli_flags
            .insert("--lazy-mode".into(), CliFlagValue::Value("on".into()));
        let est_small_on = estimate_memory_usage(
            &meta_small_ple,
            &cfg_lazy_on,
            24000.0,
            32000.0,
            GuardrailLevel::Off,
        );
        assert_eq!(est_small_on.breakdown.ple_vram_mib, 0.0);
        assert!((est_small_on.breakdown.ple_disk_mib - 2048.0).abs() < 0.01);

        // 5. External --ple <temp_engram.gguf> shard is parsed when main GGUF has 0 PLE bytes
        let ext_path =
            std::env::temp_dir().join(format!("test_ext_engram_{}.gguf", uuid::Uuid::new_v4()));
        let mut ext_data = Vec::new();
        ext_data.extend_from_slice(b"GGUF");
        ext_data.extend_from_slice(&3u32.to_le_bytes());
        ext_data.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        ext_data.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
        let tname = "per_layer_token_embd.weight";
        ext_data.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        ext_data.extend_from_slice(tname.as_bytes());
        ext_data.extend_from_slice(&2u32.to_le_bytes());
        ext_data.extend_from_slice(&256u64.to_le_bytes());
        ext_data.extend_from_slice(&1024u64.to_le_bytes());
        ext_data.extend_from_slice(&20u32.to_le_bytes()); // IQ4_NL (18 bytes / 32 elems)
        ext_data.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&ext_path, &ext_data).unwrap();

        let mut meta_no_ple = meta.clone();
        meta_no_ple.tensor_summary.per_layer_embd_bytes = 0;
        let mut cfg_ext = cfg.clone();
        cfg_ext.cli_flags.insert(
            "--ple".into(),
            CliFlagValue::Value(ext_path.to_string_lossy().into_owned()),
        );
        let est_ext = estimate_memory_usage(
            &meta_no_ple,
            &cfg_ext,
            24000.0,
            32000.0,
            GuardrailLevel::Off,
        );
        let expected_ext_mib = (256 * 1024 / 32 * 18) as f64 / MIB;
        assert!((est_ext.ple_available_mib - expected_ext_mib).abs() < 0.001);
        assert!((est_ext.breakdown.ple_vram_mib - expected_ext_mib).abs() < 0.001);

        // 6. Structured LoadConfig.ple_path is also picked up by estimate_memory_usage
        let mut cfg_ple_field = cfg.clone();
        cfg_ple_field.ple_path = Some(ext_path.clone());
        let est_field = estimate_memory_usage(
            &meta_no_ple,
            &cfg_ple_field,
            24000.0,
            32000.0,
            GuardrailLevel::Off,
        );
        let _ = fs::remove_file(&ext_path);
        assert!((est_field.ple_available_mib - expected_ext_mib).abs() < 0.001);
        assert!((est_field.breakdown.ple_vram_mib - expected_ext_mib).abs() < 0.001);
    }

    #[test]
    fn estimates_basalt_gemma4_12b_vram_and_ram_and_flags_tight_ctx() {
        let mut per_layer_hot = BTreeMap::new();
        // ~10.48 GiB across 48 layers + ~1.0 GiB output head => ~11.48 GiB dense VRAM
        let per_layer_bytes = (10730u64 * 1024 * 1024) / 48;
        for il in 0..48u32 {
            per_layer_hot.insert(il, per_layer_bytes);
        }
        let token_embd_bytes = 2013265920u64; // ~1920 MiB (~1.88 GiB)
        let non_layer_hot_bytes = 1024u64 * 1024 * 1024;
        let mtp_bytes = 128u64 * 1024 * 1024;

        let mut meta = sample_moe_meta();
        meta.path = PathBuf::from("Gemma-4-12B-it-F8.basalt");
        meta.architecture = Some("gemma4".into());
        meta.block_count = Some(48);
        meta.effective_block_count = Some(48);
        meta.head_count = Some(16);
        meta.head_count_kv = Some(8);
        meta.head_count_kv_per_layer = (0..48)
            .map(|i| if (i + 1) % 6 == 0 { 1 } else { 8 })
            .collect();
        meta.key_length = Some(512);
        meta.value_length = Some(512);
        meta.key_length_swa = Some(256);
        meta.value_length_swa = Some(256);
        meta.sliding_window = Some(1024);
        meta.sliding_window_pattern_layers = (0..48).map(|i| (i + 1) % 6 != 0).collect();
        meta.is_moe = false;
        meta.has_mtp = true;
        meta.nextn_predict_layers = Some(1);
        meta.tensor_summary = TensorMemorySummary {
            non_layer_hot_bytes,
            per_layer_hot_bytes: per_layer_hot,
            per_layer_routed_expert_bytes: BTreeMap::new(),
            per_layer_mtp_bytes: BTreeMap::new(),
            non_layer_mtp_bytes: mtp_bytes,
            per_layer_embd_bytes: 0,
            token_embd_bytes,
            total_tensor_bytes: non_layer_hot_bytes
                + per_layer_bytes * 48
                + mtp_bytes
                + token_embd_bytes,
            total_parameters: 12_000_000_000,
        };

        let mut cfg = LoadConfig::new("Gemma-4-12B-it-F8.basalt");
        cfg.ctx_size = 32768;

        // With 13500 MiB free VRAM (e.g. 16 GiB card with desktop apps), ctx=32768 exceeds free VRAM
        let est_32k =
            estimate_memory_usage(&meta, &cfg, 13500.0, 32000.0, GuardrailLevel::Balanced);
        assert_eq!(est_32k.breakdown.source, "estimated_basalt");
        assert!((est_32k.breakdown.dense_ram_mib - 1920.0).abs() < 2.0);
        assert!(est_32k.breakdown.dense_vram_mib > 11700.0);
        assert!(est_32k.kv_cache_vram_mib > 1000.0);
        assert_eq!(est_32k.fit_verdict, FitVerdict::TooLarge);
        assert!(est_32k.guardrail_warning.is_some());

        // Dropping --max-context to 8192 or setting --kv int8 shrinks KV significantly
        cfg.ctx_size = 8192;
        let est_8k = estimate_memory_usage(&meta, &cfg, 16000.0, 32000.0, GuardrailLevel::Balanced);
        assert!(est_8k.kv_cache_vram_mib < est_32k.kv_cache_vram_mib * 0.65);

        cfg.cli_flags
            .insert("--kv".into(), CliFlagValue::Value("int8".into()));
        let est_int8 =
            estimate_memory_usage(&meta, &cfg, 16000.0, 32000.0, GuardrailLevel::Balanced);
        assert!(est_int8.kv_cache_vram_mib < est_8k.kv_cache_vram_mib * 0.65);
    }

    #[test]
    fn estimates_vllm_qwen4_35b_a3b_with_cpu_ngram_nvfp4_kv_and_mtp() {
        let mut meta = sample_moe_meta();
        meta.path = PathBuf::from("hf://Qwen/Qwen4-35B-A3B-FP8");
        meta.architecture = Some("qwen4_moe_text".into());
        meta.name = Some("Qwen4-35B-A3B-FP8".into());
        meta.quantization = Some("FP8".into());
        meta.block_count = Some(40);
        meta.effective_block_count = Some(40);
        meta.head_count = Some(16);
        meta.head_count_kv = Some(2);
        meta.key_length = Some(256);
        meta.value_length = Some(256);
        meta.full_attention_interval = Some(4);
        meta.ssm_state_size = Some(128);
        meta.ssm_inner_size = Some(4096);
        meta.ssm_conv_kernel = Some(4);
        meta.ssm_group_count = Some(16);
        meta.has_per_layer_embd = true;
        meta.has_mtp = true;
        meta.nextn_predict_layers = Some(1);
        meta.attention_indexer_head_count = Some(4);
        meta.attention_indexer_key_length = Some(64);
        meta.attention_indexer_kpool = Some(4);

        meta.tensor_summary.per_layer_hot_bytes.clear();
        meta.tensor_summary.per_layer_routed_expert_bytes.clear();
        for i in 0..40 {
            meta.tensor_summary
                .per_layer_hot_bytes
                .insert(i, 60 * 1024 * 1024);
            meta.tensor_summary
                .per_layer_routed_expert_bytes
                .insert(i, 300 * 1024 * 1024);
        }
        meta.tensor_summary.per_layer_embd_bytes = 14 * 1024 * 1024 * 1024;
        meta.tensor_summary.non_layer_mtp_bytes = 2 * 1024 * 1024 * 1024;

        let mut cfg = LoadConfig::new("hf://Qwen/Qwen4-35B-A3B-FP8");
        cfg.engine = Some("vllm".into());
        cfg.ctx_size = 65536;
        cfg.mtp_enabled = true;
        cfg.cli_flags.insert(
            "--kv-cache-dtype".into(),
            CliFlagValue::Value("nvfp4".into()),
        );
        cfg.cli_flags.insert(
            "--gpu-memory-utilization".into(),
            CliFlagValue::Value("0.90".into()),
        );

        let est = estimate_memory_usage(&meta, &cfg, 24576.0, 65536.0, GuardrailLevel::Balanced);
        assert_eq!(est.breakdown.source, "estimated_vllm");
        // N-gram / PLE stays in RAM under vLLM
        assert_eq!(est.breakdown.ple_vram_mib, 0.0);
        assert!((est.breakdown.ple_ram_mib - 14.0 * 1024.0).abs() < 1.0);
        // MTP module stays in VRAM when enabled
        assert!(est.breakdown.mtp_vram_mib > 2048.0);

        // --enforce-eager lowers compute graph overhead
        let mut cfg_eager = cfg.clone();
        cfg_eager
            .cli_flags
            .insert("--enforce-eager".into(), CliFlagValue::Flag(true));
        let est_eager = estimate_memory_usage(
            &meta,
            &cfg_eager,
            24576.0,
            65536.0,
            GuardrailLevel::Balanced,
        );
        assert!(est_eager.compute_vram_mib < est.compute_vram_mib);

        // --cpu-offload-gb moves weights from VRAM to RAM
        let mut cfg_offload = cfg.clone();
        cfg_offload
            .cli_flags
            .insert("--cpu-offload-gb".into(), CliFlagValue::Value("4".into()));
        let est_off = estimate_memory_usage(
            &meta,
            &cfg_offload,
            24576.0,
            65536.0,
            GuardrailLevel::Balanced,
        );
        assert!(est_off.weights_vram_mib < est.weights_vram_mib - 3000.0);
        assert!(est_off.weights_ram_mib > est.weights_ram_mib + 3000.0);

        // --engram-config '{"disk_offload": true}' moves PLE/N-gram from RAM to disk
        let mut cfg_disk = cfg.clone();
        cfg_disk.cli_flags.insert(
            "--engram-config".into(),
            CliFlagValue::Value(r#"{"disk_offload": true}"#.into()),
        );
        let est_disk =
            estimate_memory_usage(&meta, &cfg_disk, 24576.0, 65536.0, GuardrailLevel::Balanced);
        assert_eq!(est_disk.breakdown.ple_ram_mib, 0.0);
        assert!((est_disk.breakdown.ple_disk_mib - 14.0 * 1024.0).abs() < 1.0);
    }

    #[test]
    fn estimates_strata_three_tier_moe_fit_on_12gb_vram_and_64gb_ram() {
        let mut meta = sample_moe_meta();
        meta.architecture = Some("qwen3next".into());
        meta.name = Some("Qwen3.8-Flash-Next-IQ3_S".into());
        meta.tensor_summary.non_layer_hot_bytes = 512 * 1024 * 1024;
        meta.tensor_summary.per_layer_hot_bytes.clear();
        meta.tensor_summary.per_layer_routed_expert_bytes.clear();
        for i in 0..48 {
            meta.tensor_summary
                .per_layer_hot_bytes
                .insert(i, 96 * 1024 * 1024); // ~4.5 GiB dense core
            meta.tensor_summary
                .per_layer_routed_expert_bytes
                .insert(i, 900 * 1024 * 1024); // ~42.2 GiB routed experts
        }
        meta.tensor_summary.non_layer_mtp_bytes = 256 * 1024 * 1024;

        let mut cfg = LoadConfig::new("Qwen3.8-Flash-Next-IQ3_S.gguf");
        cfg.engine = Some("strata".into());
        cfg.ctx_size = 32768;

        let est = estimate_memory_usage(&meta, &cfg, 12288.0, 65536.0, GuardrailLevel::Strict);
        assert_eq!(est.breakdown.source, "estimated_strata");
        assert_eq!(est.fit_verdict, FitVerdict::MoeHybrid);
        assert!(est.guardrail_warning.is_none());
        assert!(est.breakdown.moe_experts_vram_mib > 0.0);
        assert!(est.breakdown.moe_experts_ram_mib > 30_000.0);
        assert!(est.total_vram_mib <= 12288.0);
    }

    #[test]
    fn strata_keeps_large_engram_table_on_ssd_not_ram_or_vram() {
        let mut meta = sample_moe_meta();
        meta.architecture = Some("qwen4exp".into());
        meta.name = Some("Qwen4-35B-A3B-GSQ-RCO".into());
        meta.has_per_layer_embd = true;
        meta.tensor_summary.non_layer_hot_bytes = 512 * 1024 * 1024;
        meta.tensor_summary.per_layer_hot_bytes.clear();
        meta.tensor_summary.per_layer_routed_expert_bytes.clear();
        for i in 0..40 {
            meta.tensor_summary
                .per_layer_hot_bytes
                .insert(i, 56 * 1024 * 1024);
            meta.tensor_summary
                .per_layer_routed_expert_bytes
                .insert(i, 280 * 1024 * 1024);
        }
        // 38 GiB Engram / PLE table (> 4 GiB lazy threshold)
        meta.tensor_summary.per_layer_embd_bytes = 38 * 1024 * 1024 * 1024;

        let mut cfg = LoadConfig::new("Qwen4-35B-A3B-GSQ-RCO.gguf");
        cfg.engine = Some("strata".into());
        cfg.ctx_size = 131072;

        let est = estimate_memory_usage(&meta, &cfg, 14_000.0, 20_000.0, GuardrailLevel::Off);
        assert_eq!(est.breakdown.source, "estimated_strata");
        assert_eq!(est.breakdown.ple_vram_mib, 0.0);
        assert_eq!(est.breakdown.ple_ram_mib, 0.0);
        assert!((est.breakdown.ple_disk_mib - 38.0 * 1024.0).abs() < 1.0);
    }
}
