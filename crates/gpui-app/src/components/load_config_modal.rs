//! 1:1 port of `ui/src/components/LoadConfigModal.tsx`, styled through [`BibuTheme`] and reusing
//! [`crate::components::load_config`], [`crate::components::llama_flags_catalog_panel`],
//! [`crate::components::primitives`], and [`crate::components::widgets`].
//!
//! Supports all four inference engines (`llama.cpp`, `Strata`, `vLLM`, `Basalt`) and both local
//! and remote (BibuLM Link) targets, including live VRAM/RAM estimation, guardrail force override,
//! named load-config presets CRUD, MoE offloading & Auto-Fit, Speculative / MTP decoding with
//! draft tokenizer compatibility checking, Chat Template & Reasoning controls, full CLI flags
//! catalog, live CLI command preview / manual override, and `Esc` / `Ctrl+Enter` shortcuts.

// gpui callbacks are single-threaded by design (`Window`/`App` are `!Send`).
#![allow(clippy::arc_with_non_send_sync)]

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use gpui::prelude::FluentBuilder;
use gpui::{
    AnyElement, App, AppContext, ClipboardItem, Context, Div, Entity, EventEmitter, FocusHandle,
    FontWeight, InteractiveElement, IntoElement, KeyDownEvent, ParentElement, Render, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Window, div, px, transparent_black,
};
use gpui_component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_component::slider::{SliderEvent, SliderState};

use bibulm_core::{
    AppSettings, CliFlagValue, DraftCompatibilityReport, FlashAttentionMode, GuardrailLevel,
    InstalledRuntimeRecord, KvQuantType, LoadConfig, MemoryEstimate, MoeOffloadMode,
    ReasoningConfig, RopeScalingType, SplitMode, TensorOverride,
};
use bibulm_hardware::SystemHardwareProfile;
use bibulm_link::{RemoteDraftCandidate, RemoteModelInspectResponse, RemotePeer};
use bibulm_models::LocalModelEntry;
use bibulm_runtime::DiscoveredCliFlag;

use crate::backend::{AppState, service_core, service_link, service_models};
use crate::components::llama_flags_catalog_panel::{
    LlamaFlagsCatalogEvent, LlamaFlagsCatalogPanel, RuntimeEngine,
};
use crate::components::load_config::field_primitives::{
    KV_QUANT_OPTIONS, OptionPickAction, WindowAction, apple_select, btn_secondary_sm,
    checkbox_accent, file_name_only, float_field, number_field, numeric_input_fixed,
};
use crate::components::load_config::memory_preview_card::{
    MemoryPreviewCardProps, render_memory_preview_card,
};
use crate::components::load_config::moe_offload_section::{
    MoeOffloadSectionProps, render_moe_offload_section, tensor_overrides_editor,
};
use crate::components::load_config::reasoning_section::{
    ReasoningSectionProps, render_reasoning_section,
};
use crate::components::load_config::speculative_section::{
    SpeculativeSectionProps, render_speculative_section,
};
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_accent, badge_amber, badge_green, badge_teal, btn_ghost,
    btn_primary, btn_secondary, card_inset, icon_svg, modal_backdrop, sheet_container,
    toggle_switch,
};
use crate::components::widgets::{
    input_value, mono_font, new_input, new_slider, new_textarea, set_input_value, set_slider_value,
    set_textarea_value, spawn_tokio, styled_input, styled_slider, textarea_value,
};
use crate::format::{format_bytes, format_mib};
use crate::theme::{BibuTheme, c_hex, c_rgba};

type SelectCallback = Arc<dyn Fn(Option<String>, &mut Window, &mut App)>;

/// Events emitted by [`LoadConfigModal`] to its host view.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum LoadConfigModalEvent {
    /// The user dismissed the modal without loading (`Cancel`, close button, or `Escape`).
    Cancel,
    /// The user confirmed loading with the configured parameters (button or `Ctrl+Enter`).
    ConfirmLoad {
        config: LoadConfig,
        remember: bool,
        force_override: bool,
    },
}

impl EventEmitter<LoadConfigModalEvent> for LoadConfigModal {}

/// Remote BibuLM Link target passed when opening [`LoadConfigModal`] for a peer model.
#[derive(Debug, Clone)]
pub struct RemoteLoadTarget {
    pub peer: RemotePeer,
    pub inspect: RemoteModelInspectResponse,
}

/// Unified runtime descriptor covering both local [`InstalledRuntimeRecord`]s and remote
/// `RemoteRuntimeSummary` entries.
#[derive(Debug, Clone)]
struct RuntimeChoice {
    id: String,
    tag: String,
    backend: String,
    display_name: String,
    server_exe: String,
}

impl From<&InstalledRuntimeRecord> for RuntimeChoice {
    fn from(r: &InstalledRuntimeRecord) -> Self {
        Self {
            id: r.id.clone(),
            tag: r.tag.clone(),
            backend: r.backend.clone(),
            display_name: r.display_name.clone(),
            server_exe: r.server_exe.clone(),
        }
    }
}

/// Stashed CLI overrides preserved when switching between `llama.cpp` and `Strata`.
#[derive(Debug, Clone, Default)]
struct EngineCliOverrides {
    cli_flags: BTreeMap<String, CliFlagValue>,
    extra_args: Vec<String>,
    custom_cli_args: Option<String>,
}

const STRATA_SUPPORTED_CLI_FLAGS: &[&str] = &[
    "--kv",
    "--context",
    "--model",
    "--family",
    "--vision",
    "--parallel",
    "--tune",
    "--preset",
    "--save-preset",
    "--set",
    "--no-api-key",
    "--plan",
    "--vram-reserve-mib",
    "--spec",
];

const CTX_PRESETS: [u32; 6] = [4096, 8192, 16384, 32768, 65536, 131072];

fn filter_strata_cli_flags(
    flags: &BTreeMap<String, CliFlagValue>,
) -> BTreeMap<String, CliFlagValue> {
    let allowed: HashSet<&str> = STRATA_SUPPORTED_CLI_FLAGS.iter().copied().collect();
    flags
        .iter()
        .filter(|(k, _)| allowed.contains(k.trim()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn is_basalt_rt(rt: &RuntimeChoice) -> bool {
    let backend = rt.backend.to_lowercase();
    let exe = rt.server_exe.to_lowercase();
    let id = rt.id.to_lowercase();
    backend.starts_with("basalt")
        || id.starts_with("basalt-")
        || exe.ends_with("basalt.exe")
        || exe.ends_with("/basalt")
        || exe.ends_with("\\basalt")
        || exe == "basalt"
}

fn is_vllm_rt(rt: &RuntimeChoice) -> bool {
    let backend = rt.backend.to_lowercase();
    let exe = rt.server_exe.to_lowercase();
    let id = rt.id.to_lowercase();
    backend.starts_with("vllm") || id.starts_with("vllm-") || exe.starts_with("docker://")
}

fn is_strata_rt(rt: &RuntimeChoice) -> bool {
    let backend = rt.backend.to_lowercase();
    let exe = rt.server_exe.to_lowercase();
    let id = rt.id.to_lowercase();
    backend.starts_with("strata")
        || id.starts_with("strata-")
        || exe.ends_with("strata.exe")
        || exe.ends_with("strata.cmd")
        || exe.ends_with("/strata")
        || exe.ends_with("\\strata")
}

fn is_vllm_model(model: &LocalModelEntry) -> bool {
    let fmt = model.format.to_lowercase();
    let p = model.path.to_string_lossy().to_lowercase();
    fmt == "safetensors" || fmt == "vllm_hf" || p.starts_with("hf://")
}

fn is_basalt_model(model: &LocalModelEntry) -> bool {
    model.format.eq_ignore_ascii_case("basalt")
        || model
            .path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
}

fn is_strata_recommended(model: &LocalModelEntry) -> bool {
    let fmt = model.format.to_lowercase();
    (fmt.is_empty() || fmt == "gguf") && model.strata_recommended
}

#[derive(Debug, Clone, Copy)]
struct VllmGpuCaps {
    has_nvidia: bool,
    sm_major: Option<u32>,
    sm_minor: Option<u32>,
}

impl VllmGpuCaps {
    fn from_profile(profile: &SystemHardwareProfile) -> Self {
        let nv = profile
            .gpus
            .iter()
            .find(|g| g.is_blackwell_sm12x())
            .or_else(|| profile.gpus.iter().find(|g| g.vendor == "NVIDIA"));
        Self {
            has_nvidia: nv.is_some(),
            sm_major: nv.and_then(|g| g.compute_capability_major),
            sm_minor: nv.and_then(|g| g.compute_capability_minor),
        }
    }

    fn from_remote(inspect: &RemoteModelInspectResponse) -> Self {
        Self {
            has_nvidia: inspect.has_nvidia,
            sm_major: inspect.nvidia_sm_major,
            sm_minor: inspect.nvidia_sm_minor,
        }
    }
}

fn supports_vllm_nvfp4_kv(caps: Option<VllmGpuCaps>) -> bool {
    caps.is_some_and(|c| {
        c.has_nvidia
            && (c.sm_major == Some(10) || (c.sm_major == Some(12) && c.sm_minor == Some(0)))
    })
}

fn supports_vllm_fp8_kv(caps: Option<VllmGpuCaps>) -> bool {
    caps.is_some_and(|c| {
        c.has_nvidia
            && (c.sm_major.unwrap_or(0) >= 9
                || (c.sm_major == Some(8) && c.sm_minor.unwrap_or(0) >= 9))
    })
}

fn qwen4_default_kv_dtype(arch: Option<&str>, caps: Option<VllmGpuCaps>) -> &'static str {
    match caps {
        Some(c) => {
            bibulm_core::vllm_default_kv_dtype_for_gpu(arch, c.has_nvidia, c.sm_major, c.sm_minor)
        }
        None => "auto",
    }
}

struct KvMeta {
    default_kv: &'static str,
    options: Vec<(&'static str, &'static str)>,
}

fn strata_kv_options() -> KvMeta {
    KvMeta {
        default_kv: "auto",
        options: vec![
            ("auto", "auto (Strata default)"),
            ("int8", "int8 (recommended)"),
            ("q4_0", "q4_0 (half memory)"),
            ("k8v4", "k8v4 (tight VRAM)"),
            ("fp16", "fp16 (full precision)"),
        ],
    }
}

fn vllm_kv_options(arch: Option<&str>, gpu_caps: Option<VllmGpuCaps>) -> KvMeta {
    let arch_low = arch.unwrap_or("").trim().to_lowercase();
    let fp8_ok = supports_vllm_fp8_kv(gpu_caps);
    if arch_low.starts_with("qwen4") {
        let default_kv = qwen4_default_kv_dtype(arch, gpu_caps);
        KvMeta {
            default_kv,
            options: vec![
                ("nvfp4", "nvfp4 (Blackwell SM100/SM120)"),
                ("fp8", if fp8_ok { "fp8 (recommended)" } else { "fp8" }),
                ("fp8_e4m3", "fp8_e4m3"),
                ("auto", "auto (model dtype)"),
                ("bfloat16", "bfloat16"),
            ],
        }
    } else {
        KvMeta {
            default_kv: "auto",
            options: vec![
                ("auto", "auto (model dtype)"),
                ("fp8", "fp8 (half KV VRAM)"),
                ("fp8_e4m3", "fp8_e4m3"),
                ("fp8_e5m2", "fp8_e5m2"),
                ("nvfp4", "nvfp4 (Blackwell SM100/SM120)"),
                ("bfloat16", "bfloat16"),
            ],
        }
    }
}

fn basalt_kv_options(arch: Option<&str>) -> KvMeta {
    let arch = arch.unwrap_or("").trim().to_lowercase();
    if arch.starts_with("gemma4") || arch.starts_with("hy4") {
        KvMeta {
            default_kv: "fp16",
            options: vec![("fp16", "fp16 (default)"), ("fp8", "fp8")],
        }
    } else if arch.starts_with("deepseek") || arch.starts_with("ernie") {
        KvMeta {
            default_kv: "fp8",
            options: vec![("fp8", "fp8 (default)"), ("fp16", "fp16")],
        }
    } else if arch.starts_with("inkling") {
        KvMeta {
            default_kv: "fp16",
            options: vec![
                ("fp16", "fp16 (default)"),
                ("fp8", "fp8"),
                ("int8", "int8"),
                ("nvfp4", "nvfp4"),
            ],
        }
    } else if arch.starts_with("qwen4") {
        KvMeta {
            default_kv: "fp16",
            options: vec![
                ("fp16", "fp16 (default)"),
                ("int8", "int8 (recommended)"),
                ("nvfp4", "nvfp4"),
                ("q4_0", "q4_0"),
                ("k8v4", "k8v4"),
                ("k8v5", "k8v5"),
            ],
        }
    } else if arch.starts_with("qwen") {
        KvMeta {
            default_kv: "fp16",
            options: vec![
                ("fp16", "fp16 (default)"),
                ("int8", "int8 (recommended)"),
                ("nvfp4", "nvfp4"),
                ("k8v5", "k8v5"),
            ],
        }
    } else if arch.starts_with("glm") {
        KvMeta {
            default_kv: "fp16",
            options: vec![("fp16", "fp16 (default)")],
        }
    } else {
        KvMeta {
            default_kv: "fp16",
            options: vec![
                ("fp16", "fp16 (default)"),
                ("fp8", "fp8"),
                ("int8", "int8"),
                ("nvfp4", "nvfp4"),
                ("q4_0", "q4_0"),
            ],
        }
    }
}

fn default_load_config_for_model(
    model: &LocalModelEntry,
    default_offload_kv_cache: bool,
    gpu_caps: Option<VllmGpuCaps>,
    available_runtimes: &[RuntimeChoice],
) -> LoadConfig {
    let is_basalt = is_basalt_model(model);
    let is_vllm = is_vllm_model(model);
    let use_strata_default = !is_basalt
        && !is_vllm
        && is_strata_recommended(model)
        && available_runtimes.iter().any(is_strata_rt);
    let max_ctx = model.max_context_length.unwrap_or(32768);
    let arch = model.architecture.as_deref().unwrap_or("").to_lowercase();

    let mut vllm_flags = BTreeMap::new();
    if is_vllm {
        vllm_flags.insert(
            "--gpu-memory-utilization".to_string(),
            CliFlagValue::Value("0.90".to_string()),
        );
        vllm_flags.insert(
            "--enable-prefix-caching".to_string(),
            CliFlagValue::Flag(true),
        );
        vllm_flags.insert("--trust-remote-code".to_string(), CliFlagValue::Flag(true));
        if arch.starts_with("qwen4") {
            let qwen4_kv = qwen4_default_kv_dtype(model.architecture.as_deref(), gpu_caps);
            if qwen4_kv != "auto" {
                vllm_flags.insert(
                    "--kv-cache-dtype".to_string(),
                    CliFlagValue::Value(qwen4_kv.to_string()),
                );
            }
            vllm_flags.insert(
                "--attention-config.indexer_kv_dtype".to_string(),
                CliFlagValue::Value("fp8".to_string()),
            );
            vllm_flags.insert(
                "--disable-flashinfer-autotune".to_string(),
                CliFlagValue::Flag(true),
            );
            if model.supports_reasoning {
                vllm_flags.insert(
                    "--reasoning-parser".to_string(),
                    CliFlagValue::Value("qwen4".to_string()),
                );
            }
            if model.supports_tools {
                vllm_flags.insert(
                    "--enable-auto-tool-choice".to_string(),
                    CliFlagValue::Flag(true),
                );
                vllm_flags.insert(
                    "--tool-call-parser".to_string(),
                    CliFlagValue::Value("qwen4".to_string()),
                );
            }
            if model.has_mtp {
                vllm_flags.insert(
                    "--speculative-config".to_string(),
                    CliFlagValue::Value(
                        serde_json::json!({
                            "method": "mtp",
                            "num_speculative_tokens": 3,
                            "index_share_for_mtp_iteration": true,
                        })
                        .to_string(),
                    ),
                );
            }
        } else if arch.starts_with("qwen3") {
            if model.supports_reasoning {
                vllm_flags.insert(
                    "--reasoning-parser".to_string(),
                    CliFlagValue::Value("qwen3".to_string()),
                );
            }
            if model.supports_tools {
                vllm_flags.insert(
                    "--enable-auto-tool-choice".to_string(),
                    CliFlagValue::Flag(true),
                );
                vllm_flags.insert(
                    "--tool-call-parser".to_string(),
                    CliFlagValue::Value("qwen3_xml".to_string()),
                );
            }
        } else if arch.starts_with("gemma4") {
            if model.supports_reasoning {
                vllm_flags.insert(
                    "--reasoning-parser".to_string(),
                    CliFlagValue::Value("gemma4".to_string()),
                );
            }
            if model.supports_tools {
                vllm_flags.insert(
                    "--enable-auto-tool-choice".to_string(),
                    CliFlagValue::Flag(true),
                );
                vllm_flags.insert(
                    "--tool-call-parser".to_string(),
                    CliFlagValue::Value("gemma4".to_string()),
                );
            }
        } else if arch.starts_with("deepseek") {
            if model.supports_reasoning {
                vllm_flags.insert(
                    "--reasoning-parser".to_string(),
                    CliFlagValue::Value("deepseek_r1".to_string()),
                );
            }
            if model.supports_tools {
                vllm_flags.insert(
                    "--enable-auto-tool-choice".to_string(),
                    CliFlagValue::Flag(true),
                );
                vllm_flags.insert(
                    "--tool-call-parser".to_string(),
                    CliFlagValue::Value("deepseek_v3".to_string()),
                );
            }
        }
    }

    let first_strata_id = if use_strata_default {
        available_runtimes
            .iter()
            .find(|r| is_strata_rt(r))
            .map(|r| r.id.clone())
    } else {
        None
    };

    let ctx_size = if is_vllm {
        65536.min(max_ctx)
    } else if is_basalt {
        8192.min(max_ctx)
    } else if use_strata_default {
        32768.min(max_ctx)
    } else {
        16384.min(max_ctx)
    };

    let engine = if is_vllm {
        Some("vllm".to_string())
    } else if is_basalt {
        Some("basalt".to_string())
    } else if use_strata_default {
        Some("strata".to_string())
    } else {
        None
    };

    let kv_default = if is_basalt || is_vllm || use_strata_default {
        None
    } else {
        Some(KvQuantType::Q8_0)
    };

    LoadConfig {
        model_path: model.path.clone(),
        model_alias: Some(model.id.clone()),
        runtime_id: first_strata_id,
        engine,
        enable_vision: if is_basalt || is_vllm {
            model.supports_vision
        } else {
            model.mmproj_path.is_some()
        },
        mmproj_path: model.mmproj_path.clone(),
        offload_mmproj: true,
        ple_path: model.ple_path.clone(),
        ctx_size,
        batch_size: 2048,
        ubatch_size: 512,
        parallel_slots: if is_vllm { 8 } else { 1 },
        unified_kv_cache: true,
        cache_ram_mib: None,
        context_shift: None,
        gpu_layers: Some(999),
        moe_offload: MoeOffloadMode::FullGpu,
        auto_fit: None,
        fit_ctx: None,
        fit_target_mib: None,
        threads: None,
        threads_batch: None,
        devices: Vec::new(),
        split_mode: None,
        main_gpu: None,
        tensor_split: None,
        offload_kv_cache: default_offload_kv_cache,
        flash_attention: FlashAttentionMode::On,
        cache_type_k: kv_default,
        cache_type_v: kv_default,
        use_mmap: true,
        use_mlock: false,
        direct_io: false,
        rope_scaling: None,
        rope_freq_base: None,
        rope_freq_scale: None,
        yarn_ext_factor: None,
        yarn_attn_factor: None,
        yarn_beta_fast: None,
        yarn_beta_slow: None,
        jinja: true,
        chat_template_override: None,
        chat_template_file: None,
        reasoning: ReasoningConfig::default(),
        mtp_enabled: false,
        mtp_spec_type: None,
        draft_model_path: None,
        draft_gpu_layers: None,
        draft_max: if model.has_mtp { Some(3) } else { None },
        draft_min: None,
        draft_p_min: None,
        seed: None,
        embeddings: model.is_embedding,
        cli_flags: vllm_flags,
        extra_args: Vec::new(),
        custom_cli_args: None,
        sampling_defaults: None,
    }
}

fn kv_quant_from_str(s: &str) -> Option<KvQuantType> {
    match s {
        "f32" => Some(KvQuantType::F32),
        "f16" => Some(KvQuantType::F16),
        "bf16" => Some(KvQuantType::Bf16),
        "f8_e4m3" => Some(KvQuantType::F8E4m3),
        "q8_0" => Some(KvQuantType::Q8_0),
        "q5_1" => Some(KvQuantType::Q5_1),
        "q5_0" => Some(KvQuantType::Q5_0),
        "q4_1" => Some(KvQuantType::Q4_1),
        "q4_0" => Some(KvQuantType::Q4_0),
        "iq4_nl" => Some(KvQuantType::Iq4Nl),
        _ => None,
    }
}

fn kv_quant_to_str(q: Option<KvQuantType>) -> &'static str {
    match q {
        Some(v) => v.as_cli_str(),
        None => "",
    }
}

fn merge_saved_config(
    defaults: &LoadConfig,
    saved: &LoadConfig,
    model_path: &Path,
    llama_stash: &mut Option<EngineCliOverrides>,
) -> LoadConfig {
    let upgrade_legacy_to_strata =
        defaults.engine.as_deref() == Some("strata") && saved.engine.is_none();
    let resolved_engine = if upgrade_legacy_to_strata {
        Some("strata".to_string())
    } else {
        saved.engine.clone().or_else(|| defaults.engine.clone())
    };
    if upgrade_legacy_to_strata {
        *llama_stash = Some(EngineCliOverrides {
            cli_flags: saved.cli_flags.clone(),
            extra_args: saved.extra_args.clone(),
            custom_cli_args: saved.custom_cli_args.clone(),
        });
    }
    let mut merged = saved.clone();
    merged.model_path = model_path.to_path_buf();
    merged.mmproj_path = saved
        .mmproj_path
        .clone()
        .or_else(|| defaults.mmproj_path.clone());
    merged.ple_path = saved.ple_path.clone().or_else(|| defaults.ple_path.clone());
    merged.engine = resolved_engine.clone();
    merged.runtime_id = if upgrade_legacy_to_strata {
        defaults.runtime_id.clone()
    } else {
        saved
            .runtime_id
            .clone()
            .or_else(|| defaults.runtime_id.clone())
    };
    if upgrade_legacy_to_strata {
        merged.cache_type_k = None;
        merged.cache_type_v = None;
        merged.cli_flags = BTreeMap::new();
        merged.extra_args = Vec::new();
        merged.custom_cli_args = None;
    } else if resolved_engine.as_deref() == Some("strata") {
        merged.cli_flags = filter_strata_cli_flags(&saved.cli_flags);
    }
    merged
}

/// Modal dialog for configuring model load parameters across `llama.cpp`, `Strata`, `vLLM`, and
/// `Basalt` backends (local or remote Link peer).
pub struct LoadConfigModal {
    state: Arc<AppState>,
    model: LocalModelEntry,
    local_models: Vec<LocalModelEntry>,
    runtimes: Vec<InstalledRuntimeRecord>,
    settings: AppSettings,
    #[allow(dead_code)]
    cpu_logical_cores: usize,
    hw_profile: Option<SystemHardwareProfile>,
    remote_peer: Option<RemotePeer>,
    remote_inspect: Option<RemoteModelInspectResponse>,

    config: LoadConfig,
    remember_preset: bool,
    force_override: bool,
    show_advanced: bool,

    // Async state
    estimate: Option<MemoryEstimate>,
    estimate_gen: u64,
    resetting_vram_avg: bool,
    cli_preview: String,
    copied_cli: bool,
    discovered_flags: Vec<DiscoveredCliFlag>,
    compat_report: Option<DraftCompatibilityReport>,
    last_compat_draft_path: Option<String>,
    template_preview_open: bool,
    template_file_preview: Option<String>,
    template_preview_error: Option<String>,
    last_preview_template_path: Option<String>,

    // Engine CLI stash when toggling llama.cpp <-> Strata
    llama_cli_stash: Option<EngineCliOverrides>,
    strata_cli_stash: Option<EngineCliOverrides>,

    // Single open inline dropdown across the entire modal
    open_select: Option<String>,

    // Focus handle for Esc / Ctrl+Enter
    focus_handle: FocusHandle,

    // Embedded full flags catalog panel (created lazily / kept synced per engine)
    flags_panel_engine: Option<RuntimeEngine>,
    flags_panel: Option<Entity<LlamaFlagsCatalogPanel>>,
    flags_panel_sub: Option<Subscription>,

    // Core & backend widgets
    ctx_input: Entity<InputState>,
    ctx_slider: Entity<SliderState>,
    ngl_input: Entity<InputState>,
    ngl_slider: Entity<SliderState>,
    threads_input: Entity<InputState>,
    threads_batch_input: Entity<InputState>,
    batch_size_input: Entity<InputState>,
    ubatch_size_input: Entity<InputState>,
    parallel_slots_input: Entity<InputState>,
    cache_ram_input: Entity<InputState>,
    fit_ctx_input: Entity<InputState>,
    fit_target_input: Entity<InputState>,
    model_alias_input: Entity<InputState>,
    seed_input: Entity<InputState>,
    rope_freq_base_input: Entity<InputState>,
    rope_freq_scale_input: Entity<InputState>,
    yarn_ext_input: Entity<InputState>,
    yarn_attn_input: Entity<InputState>,
    yarn_beta_fast_input: Entity<InputState>,
    yarn_beta_slow_input: Entity<InputState>,
    tensor_split_input: Entity<InputState>,
    main_gpu_input: Entity<InputState>,
    devices_input: Entity<InputState>,
    extra_args_input: Entity<InputState>,
    custom_cli_textarea: Entity<TextareaState>,

    // vLLM-specific widgets
    vllm_gpu_mem_input: Entity<InputState>,
    vllm_tp_input: Entity<InputState>,
    vllm_cpu_offload_input: Entity<InputState>,
    vllm_kv_offload_size_input: Entity<InputState>,
    vllm_spec_config_input: Entity<InputState>,

    // Basalt-specific widgets
    basalt_spec_input: Entity<InputState>,

    // MoE offload widgets
    moe_expert_count_input: Entity<InputState>,
    moe_expert_slider: Entity<SliderState>,
    moe_override_pattern_inputs: Vec<Entity<InputState>>,
    moe_override_buffer_inputs: Vec<Entity<InputState>>,
    moe_override_subs: Vec<Subscription>,

    // Speculative widgets
    draft_max_input: Entity<InputState>,
    draft_min_input: Entity<InputState>,
    draft_p_min_input: Entity<InputState>,
    draft_gpu_layers_input: Entity<InputState>,

    // Reasoning widgets
    template_override_input: Entity<InputState>,
    budget_input: Entity<InputState>,
    budget_message_input: Entity<InputState>,

    // Guard against re-entrant widget syncs
    suppress_widget_events: bool,
    // Set by async callbacks without `&mut Window`; drained at start of `render`.
    pending_sync: bool,

    _subscriptions: Vec<Subscription>,
}

impl LoadConfigModal {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        state: Arc<AppState>,
        model: LocalModelEntry,
        local_models: Vec<LocalModelEntry>,
        runtimes: Vec<InstalledRuntimeRecord>,
        settings: AppSettings,
        cpu_logical_cores: usize,
        hw_profile: Option<SystemHardwareProfile>,
        remote_target: Option<RemoteLoadTarget>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut llama_cli_stash = None;
        let (remote_peer, remote_inspect, config) = match remote_target {
            Some(rt) => {
                let choices: Vec<RuntimeChoice> = rt
                    .inspect
                    .runtimes
                    .iter()
                    .map(|r| RuntimeChoice {
                        id: r.id.clone(),
                        tag: r.tag.clone(),
                        backend: r.backend.clone(),
                        display_name: r.display_name.clone(),
                        server_exe: String::new(),
                    })
                    .collect();
                let defaults = default_load_config_for_model(
                    &model,
                    rt.inspect.default_offload_kv_cache,
                    Some(VllmGpuCaps::from_remote(&rt.inspect)),
                    &choices,
                );
                let mut cfg = rt
                    .inspect
                    .active_load_config
                    .as_ref()
                    .or(rt.inspect.saved_preset.as_ref())
                    .map(|base| {
                        merge_saved_config(&defaults, base, &model.path, &mut llama_cli_stash)
                    })
                    .unwrap_or(defaults);
                cfg.custom_cli_args = None;
                (Some(rt.peer), Some(rt.inspect), cfg)
            }
            None => {
                let choices: Vec<RuntimeChoice> =
                    runtimes.iter().map(RuntimeChoice::from).collect();
                let defaults = default_load_config_for_model(
                    &model,
                    settings.default_offload_kv_cache,
                    hw_profile.as_ref().map(VllmGpuCaps::from_profile),
                    &choices,
                );
                let cfg = service_core::get_model_preset(&state, model.id.clone())
                    .ok()
                    .flatten()
                    .map(|saved| {
                        merge_saved_config(&defaults, &saved, &model.path, &mut llama_cli_stash)
                    })
                    .unwrap_or(defaults);
                (None, None, cfg)
            }
        };

        let max_ctx = model.max_context_length.unwrap_or(131072).max(512);
        let max_layers = model.layer_count.unwrap_or(64) + 1;
        let max_moe_layers = model
            .routed_expert_layers
            .max(model.layer_count.unwrap_or(48))
            .max(1);

        let ctx_input = new_input(window, cx, "8192");
        let ctx_slider = new_slider(cx, 512.0, max_ctx as f32, 512.0, config.ctx_size as f32);
        let ngl_input = new_input(window, cx, "999");
        let ngl_slider = new_slider(
            cx,
            0.0,
            max_layers as f32,
            1.0,
            config.gpu_layers.unwrap_or(max_layers).min(max_layers) as f32,
        );
        let threads_input = new_input(
            window,
            cx,
            &format!("Auto ({})", (cpu_logical_cores / 2).max(1)),
        );
        let threads_batch_input = new_input(window, cx, &format!("Auto ({cpu_logical_cores})"));
        let batch_size_input = new_input(window, cx, "2048");
        let ubatch_size_input = new_input(window, cx, "512");
        let parallel_slots_input = new_input(window, cx, "1");
        let cache_ram_input = new_input(window, cx, "Default (8192)");
        let fit_ctx_input = new_input(window, cx, "4096");
        let fit_target_input = new_input(window, cx, "1024");
        let model_alias_input = new_input(window, cx, &model.id);
        let seed_input = new_input(window, cx, "Random");
        let rope_freq_base_input = new_input(window, cx, "Auto");
        let rope_freq_scale_input = new_input(window, cx, "Auto");
        let yarn_ext_input = new_input(window, cx, "-1.0");
        let yarn_attn_input = new_input(window, cx, "-1.0");
        let yarn_beta_fast_input = new_input(window, cx, "-1.0");
        let yarn_beta_slow_input = new_input(window, cx, "-1.0");
        let tensor_split_input = new_input(window, cx, "e.g. 3,1");
        let main_gpu_input = new_input(window, cx, "0");
        let devices_input = new_input(window, cx, "e.g. CUDA0,CUDA1 or none");
        let extra_args_input = new_input(window, cx, "e.g. --swa-full --no-warmup --prio 2");
        let custom_cli_textarea = new_textarea(
            window,
            cx,
            4,
            "-m path/to/model.gguf -c 16384 -ngl 999 -ctk q8_0 -ctv q8_0 --metrics",
        );

        let vllm_gpu_mem_input = new_input(window, cx, "0.90");
        let vllm_tp_input = new_input(window, cx, "1");
        let vllm_cpu_offload_input = new_input(window, cx, "0");
        let vllm_kv_offload_size_input = new_input(window, cx, "0 (off)");
        let vllm_spec_config_input = new_input(
            window,
            cx,
            r#"{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}"#,
        );
        let basalt_spec_input = new_input(window, cx, "Model default (0=off)");

        let moe_expert_count_input = new_input(window, cx, "0");
        let moe_init = match config.moe_offload {
            MoeOffloadMode::FirstNLayersExpertsCpu(n) => n.min(max_moe_layers) as f32,
            _ => 0.0,
        };
        let moe_expert_slider = new_slider(cx, 0.0, max_moe_layers as f32, 1.0, moe_init);

        let draft_max_input = new_input(window, cx, if model.has_mtp { "3" } else { "Auto" });
        let draft_min_input = new_input(window, cx, "Auto");
        let draft_p_min_input = new_input(window, cx, "Auto");
        let draft_gpu_layers_input = new_input(window, cx, "Auto");

        let template_override_input = new_input(
            window,
            cx,
            "Optional built-in name (e.g. chatml, llama3) or leave empty for GGUF template",
        );
        let budget_input = new_input(window, cx, "-1 unlimited / 0 off");
        let budget_message_input = new_input(
            window,
            cx,
            "Optional message injected when reasoning budget is reached…",
        );

        let mut modal = Self {
            state,
            model,
            local_models,
            runtimes,
            settings,
            cpu_logical_cores,
            hw_profile,
            remote_peer,
            remote_inspect,
            config,
            remember_preset: true,
            force_override: false,
            show_advanced: false,
            estimate: None,
            estimate_gen: 0,
            resetting_vram_avg: false,
            cli_preview: String::new(),
            copied_cli: false,
            discovered_flags: Vec::new(),
            compat_report: None,
            last_compat_draft_path: None,
            template_preview_open: false,
            template_file_preview: None,
            template_preview_error: None,
            last_preview_template_path: None,
            llama_cli_stash,
            strata_cli_stash: None,
            open_select: None,
            focus_handle: cx.focus_handle(),
            flags_panel_engine: None,
            flags_panel: None,
            flags_panel_sub: None,
            ctx_input,
            ctx_slider,
            ngl_input,
            ngl_slider,
            threads_input,
            threads_batch_input,
            batch_size_input,
            ubatch_size_input,
            parallel_slots_input,
            cache_ram_input,
            fit_ctx_input,
            fit_target_input,
            model_alias_input,
            seed_input,
            rope_freq_base_input,
            rope_freq_scale_input,
            yarn_ext_input,
            yarn_attn_input,
            yarn_beta_fast_input,
            yarn_beta_slow_input,
            tensor_split_input,
            main_gpu_input,
            devices_input,
            extra_args_input,
            custom_cli_textarea,
            vllm_gpu_mem_input,
            vllm_tp_input,
            vllm_cpu_offload_input,
            vllm_kv_offload_size_input,
            vllm_spec_config_input,
            basalt_spec_input,
            moe_expert_count_input,
            moe_expert_slider,
            moe_override_pattern_inputs: Vec::new(),
            moe_override_buffer_inputs: Vec::new(),
            moe_override_subs: Vec::new(),
            draft_max_input,
            draft_min_input,
            draft_p_min_input,
            draft_gpu_layers_input,
            template_override_input,
            budget_input,
            budget_message_input,
            suppress_widget_events: false,
            pending_sync: false,
            _subscriptions: Vec::new(),
        };

        modal.auto_select_engine_runtime();
        modal.sync_widgets_from_config(window, cx);
        modal.observe_widgets(window, cx);
        modal.schedule_estimate_and_preview(false, cx);
        modal.refresh_draft_compat(cx);
        modal.focus_handle.focus(window, cx);
        modal
    }

    // -- Derived state helpers --------------------------------------------------

    fn effective_runtimes(&self) -> Vec<RuntimeChoice> {
        if let Some(inspect) = &self.remote_inspect {
            inspect
                .runtimes
                .iter()
                .map(|r| RuntimeChoice {
                    id: r.id.clone(),
                    tag: r.tag.clone(),
                    backend: r.backend.clone(),
                    display_name: r.display_name.clone(),
                    server_exe: String::new(),
                })
                .collect()
        } else {
            self.runtimes.iter().map(RuntimeChoice::from).collect()
        }
    }

    #[allow(dead_code)]
    fn effective_cpu_cores(&self) -> usize {
        self.remote_inspect
            .as_ref()
            .map(|r| r.cpu_logical_cores as usize)
            .unwrap_or(self.cpu_logical_cores)
            .max(1)
    }

    fn effective_guardrail(&self) -> GuardrailLevel {
        self.remote_inspect
            .as_ref()
            .map(|r| r.guardrail_level)
            .unwrap_or(self.settings.guardrail_level)
    }

    fn effective_limit_dedicated_vram(&self) -> bool {
        self.remote_inspect
            .as_ref()
            .map(|r| r.limit_offload_to_dedicated_vram)
            .unwrap_or(self.settings.limit_offload_to_dedicated_vram)
    }

    fn effective_gpu_caps(&self) -> Option<VllmGpuCaps> {
        self.remote_inspect
            .as_ref()
            .map(VllmGpuCaps::from_remote)
            .or_else(|| self.hw_profile.as_ref().map(VllmGpuCaps::from_profile))
    }

    fn effective_draft_models(&self) -> Vec<RemoteDraftCandidate> {
        if let Some(inspect) = &self.remote_inspect {
            inspect.draft_models.clone()
        } else {
            self.local_models
                .iter()
                .filter(|m| m.path != self.model.path)
                .map(|m| RemoteDraftCandidate {
                    id: m.id.clone(),
                    display_name: m.display_name.clone(),
                    path: m.path.to_string_lossy().into_owned(),
                    quantization: m.quantization.clone(),
                    size_bytes: m.size_bytes,
                })
                .collect()
        }
    }

    fn max_ctx(&self) -> u32 {
        self.model.max_context_length.unwrap_or(131072).max(512)
    }

    fn max_layers(&self) -> u32 {
        self.model.layer_count.unwrap_or(64) + 1
    }

    fn max_moe_layers(&self) -> u32 {
        self.model
            .routed_expert_layers
            .max(self.model.layer_count.unwrap_or(48))
            .max(1)
    }

    fn selected_runtime(&self, runtimes: &[RuntimeChoice]) -> Option<RuntimeChoice> {
        if let Some(id) = self.config.runtime_id.as_deref()
            && let Some(rt) = runtimes.iter().find(|r| r.id == id)
        {
            return Some(rt.clone());
        }
        let is_vllm_m = is_vllm_model(&self.model);
        let is_basalt_m = is_basalt_model(&self.model);
        let engine = self.config.engine.as_deref();
        runtimes
            .iter()
            .find(|r| {
                if is_vllm_m || engine == Some("vllm") {
                    is_vllm_rt(r)
                } else if is_basalt_m || engine == Some("basalt") {
                    is_basalt_rt(r)
                } else if engine == Some("strata") {
                    is_strata_rt(r)
                } else {
                    !is_basalt_rt(r) && !is_vllm_rt(r) && !is_strata_rt(r)
                }
            })
            .cloned()
    }

    fn engine_flags(&self) -> (bool, bool, bool, bool, bool, bool) {
        let runtimes = self.effective_runtimes();
        let selected = self.selected_runtime(&runtimes);
        resolve_engine_flags(&self.model, &self.config, selected.as_ref(), &runtimes)
    }

    fn is_blocked_by_guardrail(&self) -> bool {
        if self.force_override {
            return false;
        }
        let Some(est) = &self.estimate else {
            return false;
        };
        let guardrail = self.effective_guardrail();
        let vram_exceeds = self.effective_limit_dedicated_vram()
            && matches!(guardrail, GuardrailLevel::Balanced | GuardrailLevel::Strict)
            && est.available_vram_mib > 0.0
            && est.total_vram_mib > est.available_vram_mib * 1.02;
        (guardrail == GuardrailLevel::Strict && est.guardrail_warning.is_some()) || vram_exceeds
    }

    fn auto_select_engine_runtime(&mut self) {
        let runtimes = self.effective_runtimes();
        if self.config.runtime_id.is_none() {
            if is_vllm_model(&self.model) {
                if let Some(m) = runtimes.iter().find(|r| is_vllm_rt(r)) {
                    self.config.runtime_id = Some(m.id.clone());
                    self.config.engine = Some("vllm".to_string());
                }
            } else if is_basalt_model(&self.model)
                && let Some(m) = runtimes.iter().find(|r| is_basalt_rt(r))
            {
                self.config.runtime_id = Some(m.id.clone());
            }
        }
        if is_basalt_model(&self.model)
            && let Some(CliFlagValue::Value(raw_kv)) = self.config.cli_flags.get("--kv")
        {
            let kv_meta = basalt_kv_options(self.model.architecture.as_deref());
            if !kv_meta.options.iter().any(|(v, _)| *v == raw_kv.as_str()) {
                self.config.cli_flags.remove("--kv");
                self.config.cache_type_k = None;
                self.config.cache_type_v = None;
            }
        }
    }

    // -- Flag helpers -----------------------------------------------------------

    fn get_flag_val(&self, flag: &str) -> String {
        match self.config.cli_flags.get(flag) {
            Some(CliFlagValue::Value(v)) => v.clone(),
            _ => String::new(),
        }
    }

    fn get_flag_bool(&self, flag: &str) -> bool {
        matches!(
            self.config.cli_flags.get(flag),
            Some(CliFlagValue::Flag(true))
        )
    }

    fn set_vllm_flag(
        &mut self,
        flag: &str,
        value: Option<CliFlagValue>,
        clear_other: Option<&str>,
        cx: &mut Context<Self>,
    ) {
        if let Some(other) = clear_other {
            self.config.cli_flags.remove(other);
        }
        match value {
            Some(CliFlagValue::Flag(false)) | None => {
                self.config.cli_flags.remove(flag);
            }
            Some(CliFlagValue::Value(ref s)) if s.is_empty() => {
                self.config.cli_flags.remove(flag);
            }
            Some(v) => {
                self.config.cli_flags.insert(flag.to_string(), v);
            }
        }
        self.config.engine = Some("vllm".to_string());
        self.on_config_mutated(true, cx);
    }

    // -- Mutation & async triggers ----------------------------------------------

    fn on_config_mutated(&mut self, debounce: bool, cx: &mut Context<Self>) {
        self.schedule_estimate_and_preview(debounce, cx);
        self.refresh_draft_compat(cx);
        self.refresh_template_preview(cx);
        cx.notify();
    }

    fn apply_external_config(
        &mut self,
        next: LoadConfig,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.config = next;
        self.sync_widgets_from_config(window, cx);
        self.on_config_mutated(true, cx);
    }

    fn schedule_estimate_and_preview(&mut self, debounce: bool, cx: &mut Context<Self>) {
        self.estimate_gen = self.estimate_gen.wrapping_add(1);
        let gen_id = self.estimate_gen;
        let state = self.state.clone();
        let config = self.config.clone();
        let gguf = self.model.gguf.clone();
        let model_id = self.model.id.clone();
        let mmproj_sz = self.model.mmproj_size_bytes;
        let remote_ctx = self.remote_inspect.as_ref().map(|insp| {
            let draft_sz = config.draft_model_path.as_ref().and_then(|p| {
                let s = p.to_string_lossy();
                insp.draft_models
                    .iter()
                    .find(|d| d.path == s.as_ref())
                    .map(|d| d.size_bytes)
            });
            (insp.live_memory, insp.guardrail_level, draft_sz)
        });

        let (tx, rx) = tokio::sync::oneshot::channel();
        let state_rt = state.clone();
        state_rt.rt_handle.spawn(async move {
            if debounce {
                tokio::time::sleep(Duration::from_millis(80)).await;
            }
            let est = if let Some(gguf) = gguf {
                if let Some((live_mem, guardrail, draft_sz)) = remote_ctx {
                    service_models::estimate_model_memory_with_context(
                        gguf,
                        config.clone(),
                        live_mem,
                        guardrail,
                        mmproj_sz,
                        draft_sz,
                    )
                    .await
                    .ok()
                } else {
                    service_models::estimate_model_memory(
                        &state,
                        gguf,
                        config.clone(),
                        Some(model_id),
                    )
                    .await
                    .ok()
                }
            } else {
                None
            };
            let cli = service_models::preview_llama_cli(&state, config)
                .await
                .unwrap_or_default();
            let _ = tx.send((est, cli));
        });

        cx.spawn(async move |this, cx| {
            if let Ok((est, cli)) = rx.await {
                let _ = this.update(cx, |modal, cx| {
                    if modal.estimate_gen == gen_id {
                        if est.is_some() {
                            modal.estimate = est;
                        }
                        modal.cli_preview = cli;
                        cx.notify();
                    }
                });
            }
        })
        .detach();
    }

    fn discover_flags_if_needed(&mut self, cx: &mut Context<Self>) {
        if !self.show_advanced {
            return;
        }
        let state = self.state.clone();
        let runtime_id = self.config.runtime_id.clone();
        let remote_peer_id = self.remote_peer.as_ref().map(|p| p.node_id.clone());
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                match remote_peer_id {
                    Some(pid) => {
                        service_link::remote_discover_runtime_flags(&state, pid, runtime_id)
                            .await
                            .unwrap_or_default()
                    }
                    None => service_models::discover_runtime_flags(&state, runtime_id)
                        .await
                        .unwrap_or_default(),
                }
            },
            |modal, flags, cx| {
                modal.discovered_flags = flags.clone();
                if let Some(panel) = &modal.flags_panel {
                    panel.update(cx, |p, cx| p.set_discovered_flags(flags, cx));
                }
                cx.notify();
            },
        );
    }

    fn ensure_flags_panel(
        &mut self,
        engine: RuntimeEngine,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.flags_panel_engine == Some(engine) && self.flags_panel.is_some() {
            return;
        }
        let state = self.state.clone();
        let cli_flags = self.config.cli_flags.clone();
        let discovered = self.discovered_flags.clone();
        let panel = cx.new(|cx| {
            LlamaFlagsCatalogPanel::new(state, engine, cli_flags, discovered, window, cx)
        });
        let sub = cx.subscribe_in(
            &panel,
            window,
            move |this, _panel, event: &LlamaFlagsCatalogEvent, _window, cx| {
                let LlamaFlagsCatalogEvent::Changed(next_flags) = event;
                this.config.cli_flags = next_flags.clone();
                if engine == RuntimeEngine::Vllm {
                    this.config.engine = Some("vllm".to_string());
                }
                this.pending_sync = true;
                this.on_config_mutated(true, cx);
            },
        );
        self.flags_panel_engine = Some(engine);
        self.flags_panel = Some(panel);
        self.flags_panel_sub = Some(sub);
    }

    fn refresh_draft_compat(&mut self, cx: &mut Context<Self>) {
        let draft_path = self
            .config
            .draft_model_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        if draft_path == self.last_compat_draft_path {
            return;
        }
        self.last_compat_draft_path = draft_path.clone();
        let Some(draft_path) = draft_path else {
            self.compat_report = None;
            return;
        };
        if self.remote_peer.is_some() {
            self.compat_report = None;
            return;
        }
        let main_path = self.model.path.to_string_lossy().into_owned();
        let state = self.state.clone();
        let expected = draft_path.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_models::check_draft_model_compatibility(main_path, draft_path)
                    .await
                    .ok()
            },
            move |modal, report, cx| {
                if modal.last_compat_draft_path.as_deref() == Some(expected.as_str()) {
                    modal.compat_report = report;
                    cx.notify();
                }
            },
        );
    }

    fn refresh_template_preview(&mut self, cx: &mut Context<Self>) {
        if !self.template_preview_open || self.remote_peer.is_some() {
            return;
        }
        let path = self
            .config
            .chat_template_file
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        if path == self.last_preview_template_path {
            return;
        }
        self.last_preview_template_path = path.clone();
        let Some(path) = path else {
            self.template_file_preview = None;
            self.template_preview_error = None;
            return;
        };
        let state = self.state.clone();
        let expected = path.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_models::read_text_file_preview(&state, path).await },
            move |modal, result, cx| {
                if modal.last_preview_template_path.as_deref() == Some(expected.as_str()) {
                    match result {
                        Ok(text) => {
                            modal.template_file_preview = Some(text);
                            modal.template_preview_error = None;
                        }
                        Err(err) => {
                            modal.template_file_preview = None;
                            modal.template_preview_error = Some(err);
                        }
                    }
                    cx.notify();
                }
            },
        );
    }

    fn handle_auto_fit_moe(&mut self, cx: &mut Context<Self>) {
        let Some(gguf) = self.model.gguf.clone() else {
            return;
        };
        let state = self.state.clone();
        let config = self.config.clone();
        let model_id = self.model.id.clone();
        let mmproj_sz = self.model.mmproj_size_bytes;
        let remote_live = self.remote_inspect.as_ref().map(|i| i.live_memory);

        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                match remote_live {
                    Some(live) => service_models::compute_auto_fit_moe_with_context(
                        gguf, config, live, mmproj_sz,
                    )
                    .await
                    .ok(),
                    None => {
                        service_models::compute_auto_fit_moe(&state, gguf, config, Some(model_id))
                            .await
                            .ok()
                    }
                }
            },
            |modal, mode, cx| {
                if let Some(mode) = mode {
                    modal.config.gpu_layers = Some(999);
                    modal.config.auto_fit = if matches!(mode, MoeOffloadMode::FullGpu) {
                        None
                    } else {
                        Some(false)
                    };
                    modal.config.moe_offload = mode;
                    modal.pending_sync = true;
                    modal.on_config_mutated(true, cx);
                }
            },
        );
    }

    fn handle_reset_vram_avg(&mut self, cx: &mut Context<Self>) {
        self.resetting_vram_avg = true;
        cx.notify();
        let state = self.state.clone();
        let remote_info = self
            .remote_peer
            .as_ref()
            .map(|p| (p.node_id.clone(), self.model.id.clone()));

        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                match remote_info {
                    Some((peer_id, model_id)) => {
                        service_link::remote_inspect_model(&state, peer_id, model_id)
                            .await
                            .ok()
                    }
                    None => {
                        let _ = service_core::reset_vram_usage_average(&state).await;
                        None
                    }
                }
            },
            |modal, refreshed, cx| {
                if let Some(insp) = refreshed {
                    modal.remote_inspect = Some(insp);
                }
                modal.resetting_vram_avg = false;
                modal.schedule_estimate_and_preview(false, cx);
                cx.notify();
            },
        );
    }

    fn handle_browse_mmproj(&mut self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(|| {
                    rfd::FileDialog::new()
                        .set_title("Select Vision Projector (mmproj*.gguf)")
                        .add_filter("GGUF Projector", &["gguf"])
                        .pick_file()
                })
                .await
                .ok()
                .flatten()
            },
            |modal, path, cx| {
                if let Some(path) = path {
                    modal.config.mmproj_path = Some(path);
                    modal.config.enable_vision = true;
                    modal.on_config_mutated(true, cx);
                }
            },
        );
    }

    fn handle_browse_ple(&mut self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(|| {
                    rfd::FileDialog::new()
                        .set_title("Select N-gram / PLE Table (*.gguf)")
                        .add_filter("GGUF N-gram / PLE Table", &["gguf"])
                        .pick_file()
                })
                .await
                .ok()
                .flatten()
            },
            |modal, path, cx| {
                if let Some(path) = path {
                    modal.config.ple_path = Some(path);
                    modal.on_config_mutated(true, cx);
                }
            },
        );
    }

    fn handle_browse_template(&mut self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(|| {
                    rfd::FileDialog::new()
                        .set_title("Select Chat Template")
                        .add_filter("Chat Templates", &["jinja", "j2", "tmpl", "txt", "json"])
                        .pick_file()
                })
                .await
                .ok()
                .flatten()
            },
            |modal, path, cx| {
                if let Some(path) = path {
                    modal.config.chat_template_file = Some(path);
                    modal.config.chat_template_override = None;
                    modal.config.jinja = true;
                    modal.last_preview_template_path = None;
                    modal.pending_sync = true;
                    modal.on_config_mutated(true, cx);
                }
            },
        );
    }

    fn handle_edit_cli_manually(&mut self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        let config = self.config.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_models::format_llama_cli_args(&state, config)
                    .await
                    .unwrap_or_default()
            },
            |modal, raw, cx| {
                modal.config.custom_cli_args = Some(raw);
                modal.pending_sync = true;
                modal.on_config_mutated(false, cx);
            },
        );
    }

    fn handle_copy_cli(&mut self, cx: &mut Context<Self>) {
        let text = self
            .config
            .custom_cli_args
            .clone()
            .unwrap_or_else(|| self.cli_preview.clone());
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.copied_cli = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1500))
                .await;
            let _ = this.update(cx, |modal, cx| {
                modal.copied_cli = false;
                cx.notify();
            });
        })
        .detach();
    }

    // -- Engine switching (llama.cpp <-> Strata) --------------------------------

    fn switch_to_llama_cpp(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (_, _, is_strata, _, _, _) = self.engine_flags();
        if !is_strata {
            return;
        }
        self.strata_cli_stash = Some(EngineCliOverrides {
            cli_flags: self.config.cli_flags.clone(),
            extra_args: self.config.extra_args.clone(),
            custom_cli_args: self.config.custom_cli_args.clone(),
        });
        let restored = self.llama_cli_stash.clone().unwrap_or_default();
        let runtimes = self.effective_runtimes();
        let llama_rt = runtimes
            .iter()
            .find(|r| {
                Some(r.id.as_str()) == self.settings.active_runtime_id.as_deref()
                    && !is_strata_rt(r)
                    && !is_basalt_rt(r)
                    && !is_vllm_rt(r)
            })
            .or_else(|| {
                runtimes
                    .iter()
                    .find(|r| !is_strata_rt(r) && !is_basalt_rt(r) && !is_vllm_rt(r))
            });
        let mut next_flags = restored.cli_flags;
        next_flags.remove("--kv");
        self.config.engine = Some("llama.cpp".to_string());
        self.config.runtime_id = llama_rt.map(|r| r.id.clone());
        self.config.cache_type_k = Some(self.config.cache_type_k.unwrap_or(KvQuantType::Q8_0));
        self.config.cache_type_v = Some(self.config.cache_type_v.unwrap_or(KvQuantType::Q8_0));
        self.config.cli_flags = next_flags;
        self.config.extra_args = restored.extra_args;
        self.config.custom_cli_args = restored.custom_cli_args;
        self.sync_widgets_from_config(window, cx);
        self.discover_flags_if_needed(cx);
        self.on_config_mutated(false, cx);
    }

    fn switch_to_strata(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (_, _, is_strata, _, _, _) = self.engine_flags();
        if is_strata {
            return;
        }
        self.llama_cli_stash = Some(EngineCliOverrides {
            cli_flags: self.config.cli_flags.clone(),
            extra_args: self.config.extra_args.clone(),
            custom_cli_args: self.config.custom_cli_args.clone(),
        });
        let restored = self.strata_cli_stash.clone().unwrap_or_default();
        let runtimes = self.effective_runtimes();
        let strata_rt = runtimes.iter().find(|r| is_strata_rt(r));
        self.config.engine = Some("strata".to_string());
        self.config.runtime_id = strata_rt.map(|r| r.id.clone());
        self.config.cache_type_k = None;
        self.config.cache_type_v = None;
        self.config.cli_flags = filter_strata_cli_flags(&restored.cli_flags);
        self.config.extra_args = restored.extra_args;
        self.config.custom_cli_args = restored.custom_cli_args;
        self.sync_widgets_from_config(window, cx);
        self.on_config_mutated(false, cx);
    }

    // -- Widget mirroring & subscriptions ---------------------------------------

    fn sync_widgets_from_config(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.suppress_widget_events = true;
        let max_ctx = self.max_ctx();
        let max_layers = self.max_layers();
        let max_moe = self.max_moe_layers();

        set_input_value(
            &self.ctx_input,
            self.config.ctx_size.to_string(),
            window,
            cx,
        );
        set_slider_value(
            &self.ctx_slider,
            self.config.ctx_size.clamp(512, max_ctx) as f32,
            window,
            cx,
        );
        let ngl = self.config.gpu_layers.unwrap_or(999);
        set_input_value(&self.ngl_input, ngl.to_string(), window, cx);
        set_slider_value(&self.ngl_slider, ngl.min(max_layers) as f32, window, cx);
        set_input_value(
            &self.threads_input,
            opt_to_str(self.config.threads),
            window,
            cx,
        );
        set_input_value(
            &self.threads_batch_input,
            opt_to_str(self.config.threads_batch),
            window,
            cx,
        );
        set_input_value(
            &self.batch_size_input,
            self.config.batch_size.to_string(),
            window,
            cx,
        );
        set_input_value(
            &self.ubatch_size_input,
            self.config.ubatch_size.to_string(),
            window,
            cx,
        );
        set_input_value(
            &self.parallel_slots_input,
            self.config.parallel_slots.to_string(),
            window,
            cx,
        );
        set_input_value(
            &self.cache_ram_input,
            opt_to_str(self.config.cache_ram_mib),
            window,
            cx,
        );
        set_input_value(
            &self.fit_ctx_input,
            opt_to_str(self.config.fit_ctx),
            window,
            cx,
        );
        set_input_value(
            &self.fit_target_input,
            opt_to_str(self.config.fit_target_mib),
            window,
            cx,
        );
        set_input_value(
            &self.model_alias_input,
            self.config.model_alias.clone().unwrap_or_default(),
            window,
            cx,
        );
        set_input_value(&self.seed_input, opt_to_str(self.config.seed), window, cx);
        set_input_value(
            &self.rope_freq_base_input,
            opt_f32_to_str(self.config.rope_freq_base),
            window,
            cx,
        );
        set_input_value(
            &self.rope_freq_scale_input,
            opt_f32_to_str(self.config.rope_freq_scale),
            window,
            cx,
        );
        set_input_value(
            &self.yarn_ext_input,
            opt_f32_to_str(self.config.yarn_ext_factor),
            window,
            cx,
        );
        set_input_value(
            &self.yarn_attn_input,
            opt_f32_to_str(self.config.yarn_attn_factor),
            window,
            cx,
        );
        set_input_value(
            &self.yarn_beta_fast_input,
            opt_f32_to_str(self.config.yarn_beta_fast),
            window,
            cx,
        );
        set_input_value(
            &self.yarn_beta_slow_input,
            opt_f32_to_str(self.config.yarn_beta_slow),
            window,
            cx,
        );
        set_input_value(
            &self.tensor_split_input,
            self.config.tensor_split.clone().unwrap_or_default(),
            window,
            cx,
        );
        set_input_value(
            &self.main_gpu_input,
            opt_to_str(self.config.main_gpu),
            window,
            cx,
        );
        set_input_value(
            &self.devices_input,
            self.config.devices.join(","),
            window,
            cx,
        );
        set_input_value(
            &self.extra_args_input,
            self.config.extra_args.join(" "),
            window,
            cx,
        );
        set_textarea_value(
            &self.custom_cli_textarea,
            self.config.custom_cli_args.clone().unwrap_or_default(),
            window,
            cx,
        );

        let vllm_gpu_mem = self.get_flag_val("--gpu-memory-utilization");
        set_input_value(
            &self.vllm_gpu_mem_input,
            if vllm_gpu_mem.is_empty() {
                "0.90".to_string()
            } else {
                vllm_gpu_mem
            },
            window,
            cx,
        );
        set_input_value(
            &self.vllm_tp_input,
            self.get_flag_val("--tensor-parallel-size"),
            window,
            cx,
        );
        set_input_value(
            &self.vllm_cpu_offload_input,
            self.get_flag_val("--cpu-offload-gb"),
            window,
            cx,
        );
        set_input_value(
            &self.vllm_kv_offload_size_input,
            self.get_flag_val("--kv-offloading-size"),
            window,
            cx,
        );
        set_input_value(
            &self.vllm_spec_config_input,
            self.get_flag_val("--speculative-config"),
            window,
            cx,
        );
        set_input_value(
            &self.basalt_spec_input,
            self.get_flag_val("--spec"),
            window,
            cx,
        );

        let moe_n = match self.config.moe_offload {
            MoeOffloadMode::FirstNLayersExpertsCpu(n) => n.min(max_moe),
            _ => 0,
        };
        set_input_value(&self.moe_expert_count_input, moe_n.to_string(), window, cx);
        set_slider_value(&self.moe_expert_slider, moe_n as f32, window, cx);

        set_input_value(
            &self.draft_max_input,
            opt_to_str(self.config.draft_max),
            window,
            cx,
        );
        set_input_value(
            &self.draft_min_input,
            opt_to_str(self.config.draft_min),
            window,
            cx,
        );
        set_input_value(
            &self.draft_p_min_input,
            opt_f32_to_str(self.config.draft_p_min),
            window,
            cx,
        );
        set_input_value(
            &self.draft_gpu_layers_input,
            opt_to_str(self.config.draft_gpu_layers),
            window,
            cx,
        );
        set_input_value(
            &self.template_override_input,
            self.config
                .chat_template_override
                .clone()
                .unwrap_or_default(),
            window,
            cx,
        );
        set_input_value(
            &self.budget_input,
            opt_to_str(self.config.reasoning.budget),
            window,
            cx,
        );
        set_input_value(
            &self.budget_message_input,
            self.config
                .reasoning
                .budget_message
                .clone()
                .unwrap_or_default(),
            window,
            cx,
        );

        let (is_vllm, is_basalt, is_strata, _, _, _) = self.engine_flags();
        let extra_placeholder = if is_vllm {
            "e.g. --max-num-batched-tokens 16384 --async-scheduling"
        } else if is_basalt {
            "e.g. --kv int8 --resident-experts --max-running 2"
        } else if is_strata {
            "e.g. --vram-reserve-mib 1024 --spec 3"
        } else {
            "e.g. --swa-full --no-warmup --prio 2"
        };
        self.extra_args_input
            .update(cx, |s, cx| s.set_placeholder(extra_placeholder, window, cx));
        self.sync_moe_override_inputs(window, cx);
        self.suppress_widget_events = false;
    }

    fn sync_moe_override_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rules = match &self.config.moe_offload {
            MoeOffloadMode::CustomOverrides(r) => r.clone(),
            _ => Vec::new(),
        };
        if self.moe_override_pattern_inputs.len() != rules.len()
            || self.moe_override_buffer_inputs.len() != rules.len()
        {
            self.moe_override_pattern_inputs.clear();
            self.moe_override_buffer_inputs.clear();
            self.moe_override_subs.clear();

            for (idx, rule) in rules.iter().enumerate() {
                let pat = new_input(window, cx, r"blk\.\d+\.ffn_.*_exps\.weight");
                set_input_value(&pat, rule.pattern.clone(), window, cx);
                let buf = new_input(window, cx, "CPU");
                set_input_value(&buf, rule.buffer.clone(), window, cx);

                let pat_sub = cx.subscribe_in(&pat, window, move |this, entity, event, _w, cx| {
                    if matches!(event, InputEvent::Change) && !this.suppress_widget_events {
                        let val = input_value(entity, cx);
                        if let MoeOffloadMode::CustomOverrides(list) = &mut this.config.moe_offload
                            && let Some(item) = list.get_mut(idx)
                        {
                            item.pattern = val;
                            this.on_config_mutated(true, cx);
                        }
                    }
                });
                let buf_sub = cx.subscribe_in(&buf, window, move |this, entity, event, _w, cx| {
                    if matches!(event, InputEvent::Change) && !this.suppress_widget_events {
                        let val = input_value(entity, cx);
                        if let MoeOffloadMode::CustomOverrides(list) = &mut this.config.moe_offload
                            && let Some(item) = list.get_mut(idx)
                        {
                            item.buffer = val;
                            this.on_config_mutated(true, cx);
                        }
                    }
                });
                self.moe_override_pattern_inputs.push(pat);
                self.moe_override_buffer_inputs.push(buf);
                self.moe_override_subs.push(pat_sub);
                self.moe_override_subs.push(buf_sub);
            }
        } else {
            for (idx, rule) in rules.iter().enumerate() {
                set_input_value(
                    &self.moe_override_pattern_inputs[idx],
                    rule.pattern.clone(),
                    window,
                    cx,
                );
                set_input_value(
                    &self.moe_override_buffer_inputs[idx],
                    rule.buffer.clone(),
                    window,
                    cx,
                );
            }
        }
    }

    fn observe_widgets(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // Context length input <-> slider
        let ctx_in = self.ctx_input.clone();
        let ctx_sl = self.ctx_slider.clone();
        self._subscriptions.push(cx.subscribe_in(
            &ctx_in,
            window,
            move |this, entity, event, window, cx| {
                if matches!(event, InputEvent::Change) && !this.suppress_widget_events {
                    let parsed = input_value(entity, cx)
                        .parse::<u32>()
                        .unwrap_or(8192)
                        .max(512);
                    this.config.ctx_size = parsed;
                    this.suppress_widget_events = true;
                    let max_ctx = this.max_ctx();
                    set_slider_value(&ctx_sl, parsed.min(max_ctx) as f32, window, cx);
                    this.suppress_widget_events = false;
                    this.on_config_mutated(true, cx);
                }
            },
        ));
        let ctx_sl = self.ctx_slider.clone();
        let ctx_in = self.ctx_input.clone();
        self._subscriptions.push(cx.subscribe_in(
            &ctx_sl,
            window,
            move |this, _e, event, window, cx| {
                if let SliderEvent::Change(val) = event
                    && !this.suppress_widget_events
                {
                    let v = (val.end().round() as u32).max(512);
                    this.config.ctx_size = v;
                    this.suppress_widget_events = true;
                    set_input_value(&ctx_in, v.to_string(), window, cx);
                    this.suppress_widget_events = false;
                    this.on_config_mutated(true, cx);
                }
            },
        ));

        // GPU Offload layers input <-> slider
        let ngl_in = self.ngl_input.clone();
        let ngl_sl = self.ngl_slider.clone();
        self._subscriptions.push(cx.subscribe_in(
            &ngl_in,
            window,
            move |this, entity, event, window, cx| {
                if matches!(event, InputEvent::Change) && !this.suppress_widget_events {
                    let parsed = input_value(entity, cx).parse::<u32>().unwrap_or(0);
                    this.config.gpu_layers = Some(parsed);
                    this.suppress_widget_events = true;
                    let max_l = this.max_layers();
                    set_slider_value(&ngl_sl, parsed.min(max_l) as f32, window, cx);
                    this.suppress_widget_events = false;
                    this.on_config_mutated(true, cx);
                }
            },
        ));
        let ngl_sl = self.ngl_slider.clone();
        let ngl_in = self.ngl_input.clone();
        self._subscriptions.push(cx.subscribe_in(
            &ngl_sl,
            window,
            move |this, _e, event, window, cx| {
                if let SliderEvent::Change(val) = event
                    && !this.suppress_widget_events
                {
                    let raw = val.end().round() as u32;
                    let max_l = this.max_layers();
                    let next = if raw >= max_l { 999 } else { raw };
                    this.config.gpu_layers = Some(next);
                    this.suppress_widget_events = true;
                    set_input_value(&ngl_in, next.to_string(), window, cx);
                    this.suppress_widget_events = false;
                    this.on_config_mutated(true, cx);
                }
            },
        ));

        // MoE Smart Hybrid count input <-> slider
        let moe_in = self.moe_expert_count_input.clone();
        let moe_sl = self.moe_expert_slider.clone();
        self._subscriptions.push(cx.subscribe_in(
            &moe_in,
            window,
            move |this, entity, event, window, cx| {
                if matches!(event, InputEvent::Change) && !this.suppress_widget_events {
                    let max_m = this.max_moe_layers();
                    let v = input_value(entity, cx)
                        .parse::<u32>()
                        .unwrap_or(0)
                        .min(max_m);
                    this.config.moe_offload = MoeOffloadMode::FirstNLayersExpertsCpu(v);
                    this.suppress_widget_events = true;
                    set_slider_value(&moe_sl, v as f32, window, cx);
                    this.suppress_widget_events = false;
                    this.on_config_mutated(true, cx);
                }
            },
        ));
        let moe_sl = self.moe_expert_slider.clone();
        let moe_in = self.moe_expert_count_input.clone();
        self._subscriptions.push(cx.subscribe_in(
            &moe_sl,
            window,
            move |this, _e, event, window, cx| {
                if let SliderEvent::Change(val) = event
                    && !this.suppress_widget_events
                {
                    let max_m = this.max_moe_layers();
                    let v = (val.end().round() as u32).min(max_m);
                    this.config.moe_offload = MoeOffloadMode::FirstNLayersExpertsCpu(v);
                    this.suppress_widget_events = true;
                    set_input_value(&moe_in, v.to_string(), window, cx);
                    this.suppress_widget_events = false;
                    this.on_config_mutated(true, cx);
                }
            },
        ));

        // Numeric/text single-value subscriptions
        subscribe_input(
            &mut self._subscriptions,
            &self.threads_input,
            window,
            cx,
            |m, v| {
                m.config.threads = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.threads_batch_input,
            window,
            cx,
            |m, v| {
                m.config.threads_batch = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.batch_size_input,
            window,
            cx,
            |m, v| {
                m.config.batch_size = parse_opt_u32(&v).unwrap_or(2048);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.ubatch_size_input,
            window,
            cx,
            |m, v| {
                m.config.ubatch_size = parse_opt_u32(&v).unwrap_or(512);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.parallel_slots_input,
            window,
            cx,
            |m, v| {
                m.config.parallel_slots = parse_opt_u32(&v).unwrap_or(1).max(1);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.cache_ram_input,
            window,
            cx,
            |m, v| {
                m.config.cache_ram_mib = parse_opt_i32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.fit_ctx_input,
            window,
            cx,
            |m, v| {
                m.config.fit_ctx = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.fit_target_input,
            window,
            cx,
            |m, v| {
                m.config.fit_target_mib = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.model_alias_input,
            window,
            cx,
            |m, v| {
                m.config.model_alias = non_empty(v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.seed_input,
            window,
            cx,
            |m, v| {
                m.config.seed = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.rope_freq_base_input,
            window,
            cx,
            |m, v| {
                m.config.rope_freq_base = parse_opt_f32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.rope_freq_scale_input,
            window,
            cx,
            |m, v| {
                m.config.rope_freq_scale = parse_opt_f32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.yarn_ext_input,
            window,
            cx,
            |m, v| {
                m.config.yarn_ext_factor = parse_opt_f32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.yarn_attn_input,
            window,
            cx,
            |m, v| {
                m.config.yarn_attn_factor = parse_opt_f32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.yarn_beta_fast_input,
            window,
            cx,
            |m, v| {
                m.config.yarn_beta_fast = parse_opt_f32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.yarn_beta_slow_input,
            window,
            cx,
            |m, v| {
                m.config.yarn_beta_slow = parse_opt_f32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.tensor_split_input,
            window,
            cx,
            |m, v| {
                m.config.tensor_split = non_empty(v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.main_gpu_input,
            window,
            cx,
            |m, v| {
                m.config.main_gpu = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.devices_input,
            window,
            cx,
            |m, v| {
                m.config.devices = v
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.extra_args_input,
            window,
            cx,
            |m, v| {
                let trimmed = v.trim();
                m.config.extra_args = if trimmed.is_empty() {
                    Vec::new()
                } else {
                    vec![trimmed.to_string()]
                };
            },
        );

        // Custom manual CLI textarea
        let custom_ta = self.custom_cli_textarea.clone();
        self._subscriptions.push(cx.subscribe_in(
            &custom_ta,
            window,
            |this, entity, event, _window, cx| {
                if matches!(event, InputEvent::Change) && !this.suppress_widget_events {
                    let val = textarea_value(entity, cx);
                    this.config.custom_cli_args = Some(val);
                    this.on_config_mutated(true, cx);
                }
            },
        ));

        // vLLM-specific inputs
        subscribe_input(
            &mut self._subscriptions,
            &self.vllm_gpu_mem_input,
            window,
            cx,
            |m, v| {
                let t = v.trim().to_string();
                if t.is_empty() {
                    m.config.cli_flags.remove("--gpu-memory-utilization");
                } else {
                    m.config.cli_flags.insert(
                        "--gpu-memory-utilization".to_string(),
                        CliFlagValue::Value(t),
                    );
                }
                if m.engine_flags().0 {
                    m.config.engine = Some("vllm".to_string());
                }
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.vllm_tp_input,
            window,
            cx,
            |m, v| {
                let n = v.trim().parse::<u32>().ok().filter(|&n| n > 1);
                match n {
                    Some(n) => {
                        m.config.cli_flags.insert(
                            "--tensor-parallel-size".to_string(),
                            CliFlagValue::Value(n.to_string()),
                        );
                    }
                    None => {
                        m.config.cli_flags.remove("--tensor-parallel-size");
                    }
                }
                if m.engine_flags().0 {
                    m.config.engine = Some("vllm".to_string());
                }
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.vllm_cpu_offload_input,
            window,
            cx,
            |m, v| {
                let n = v.trim().parse::<f64>().ok().filter(|&n| n > 0.0);
                match n {
                    Some(_) => {
                        m.config.cli_flags.insert(
                            "--cpu-offload-gb".to_string(),
                            CliFlagValue::Value(v.trim().to_string()),
                        );
                    }
                    None => {
                        m.config.cli_flags.remove("--cpu-offload-gb");
                    }
                }
                if m.engine_flags().0 {
                    m.config.engine = Some("vllm".to_string());
                }
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.vllm_kv_offload_size_input,
            window,
            cx,
            |m, v| {
                let n = v.trim().parse::<f64>().ok().filter(|&n| n > 0.0);
                match n {
                    Some(_) => {
                        m.config.cli_flags.insert(
                            "--kv-offloading-size".to_string(),
                            CliFlagValue::Value(v.trim().to_string()),
                        );
                    }
                    None => {
                        m.config.cli_flags.remove("--kv-offloading-size");
                    }
                }
                if m.engine_flags().0 {
                    m.config.engine = Some("vllm".to_string());
                }
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.vllm_spec_config_input,
            window,
            cx,
            |m, v| {
                let t = v.trim().to_string();
                if t.is_empty() {
                    m.config.cli_flags.remove("--speculative-config");
                } else {
                    m.config
                        .cli_flags
                        .insert("--speculative-config".to_string(), CliFlagValue::Value(t));
                }
                if m.engine_flags().0 {
                    m.config.engine = Some("vllm".to_string());
                }
            },
        );

        // Basalt-specific input
        subscribe_input(
            &mut self._subscriptions,
            &self.basalt_spec_input,
            window,
            cx,
            |m, v| {
                let t = v.trim().to_string();
                if t.is_empty() {
                    m.config.cli_flags.remove("--spec");
                } else {
                    m.config
                        .cli_flags
                        .insert("--spec".to_string(), CliFlagValue::Value(t));
                }
            },
        );

        // Speculative inputs
        subscribe_input(
            &mut self._subscriptions,
            &self.draft_max_input,
            window,
            cx,
            |m, v| {
                m.config.draft_max = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.draft_min_input,
            window,
            cx,
            |m, v| {
                m.config.draft_min = parse_opt_u32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.draft_p_min_input,
            window,
            cx,
            |m, v| {
                m.config.draft_p_min = parse_opt_f32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.draft_gpu_layers_input,
            window,
            cx,
            |m, v| {
                m.config.draft_gpu_layers = parse_opt_u32(&v);
            },
        );

        // Reasoning inputs
        subscribe_input(
            &mut self._subscriptions,
            &self.template_override_input,
            window,
            cx,
            |m, v| {
                m.config.chat_template_override = non_empty(v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.budget_input,
            window,
            cx,
            |m, v| {
                m.config.reasoning.budget = parse_opt_i32(&v);
            },
        );
        subscribe_input(
            &mut self._subscriptions,
            &self.budget_message_input,
            window,
            cx,
            |m, v| {
                m.config.reasoning.budget_message = non_empty(v);
            },
        );
    }

    // -- Dropdown helpers -------------------------------------------------------

    fn toggle_select_action(&self, id: &'static str, cx: &Context<Self>) -> WindowAction {
        let this = cx.entity();
        Arc::new(move |_window, cx| {
            this.update(cx, |modal, cx| {
                if modal.open_select.as_deref() == Some(id) {
                    modal.open_select = None;
                } else {
                    modal.open_select = Some(id.to_string());
                }
                cx.notify();
            });
        })
    }

    fn set_open_select_action(&self, cx: &Context<Self>) -> SelectCallback {
        let this = cx.entity();
        Arc::new(move |next, _window, cx| {
            this.update(cx, |modal, cx| {
                modal.open_select = next;
                cx.notify();
            });
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn render_select_row(
        &self,
        theme: &BibuTheme,
        id: &'static str,
        label: impl Into<SharedString>,
        options: Vec<String>,
        selected_idx: Option<usize>,
        width_px: f32,
        on_pick: impl Fn(&mut Self, usize, &mut Window, &mut Context<Self>) + 'static,
        cx: &Context<Self>,
    ) -> Div {
        let trigger_label = options
            .get(selected_idx.unwrap_or(0))
            .cloned()
            .unwrap_or_default();
        let open = self.open_select.as_deref() == Some(id);
        let toggle = self.toggle_select_action(id, cx);
        let this = cx.entity();
        let pick: OptionPickAction = Arc::new(move |idx, window, cx| {
            this.update(cx, |modal, cx| {
                modal.open_select = None;
                on_pick(modal, idx, window, cx);
            });
        });
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .child(
                div()
                    .min_w_0()
                    .truncate()
                    .text_color(theme.label_secondary)
                    .child(label.into()),
            )
            .child(div().w(px(width_px)).flex_shrink_0().child(apple_select(
                theme,
                id.to_string(),
                trigger_label,
                &options,
                selected_idx,
                open,
                toggle,
                pick,
            )))
    }

    // -- Shared section renderers -----------------------------------------------

    fn render_context_block(
        &self,
        theme: &BibuTheme,
        title: &'static str,
        max_ctx: u32,
        cx: &Context<Self>,
    ) -> Div {
        let mut presets_row = div().flex().flex_wrap().gap(px(6.));
        for c in CTX_PRESETS.into_iter().filter(|&c| c <= max_ctx) {
            let active = self.config.ctx_size == c;
            let label = if c >= 1024 {
                format!("{}K", c / 1024)
            } else {
                c.to_string()
            };
            let this = cx.entity();
            let chip = div()
                .id(format!("ctx-preset-{c}"))
                .px(px(8.))
                .py(px(2.))
                .rounded(px(6.))
                .font_family(mono_font())
                .text_size(px(11.))
                .cursor_pointer()
                .bg(if active {
                    theme.accent
                } else {
                    theme.bg_control
                })
                .text_color(if active {
                    c_hex(0xffffff)
                } else {
                    theme.label_secondary
                })
                .when(active, |d| d.font_weight(FontWeight::MEDIUM))
                .when(!active, |d| d.hover(|s| s.text_color(theme.label_primary)))
                .child(label)
                .on_click(move |_, window, cx| {
                    this.update(cx, |modal, cx| {
                        modal.config.ctx_size = c;
                        modal.suppress_widget_events = true;
                        set_input_value(&modal.ctx_input, c.to_string(), window, cx);
                        set_slider_value(&modal.ctx_slider, c as f32, window, cx);
                        modal.suppress_widget_events = false;
                        modal.on_config_mutated(true, cx);
                    });
                });
            presets_row = presets_row.child(chip);
        }

        div()
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(title),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_tertiary)
                                    .child(format!("Model supports up to {max_ctx}")),
                            ),
                    )
                    .child(numeric_input_fixed(
                        theme,
                        "ctx-size-input",
                        px(112.),
                        &self.ctx_input,
                    )),
            )
            .child(div().w_full().child(styled_slider(&self.ctx_slider)))
            .child(presets_row)
    }

    fn render_engine_switcher(
        &self,
        theme: &BibuTheme,
        is_strata: bool,
        strata_recommended: bool,
        cx: &mut Context<Self>,
    ) -> Div {
        let hover_fg = theme.label_primary;
        let llama_btn = div()
            .id("engine-llama-cpp")
            .py(px(4.))
            .px(px(10.))
            .rounded(px(7.))
            .text_size(px(12.))
            .font_weight(FontWeight::MEDIUM)
            .flex()
            .items_center()
            .gap(px(5.))
            .flex_shrink_0()
            .cursor_pointer()
            .bg(if !is_strata {
                theme.accent
            } else {
                transparent_black()
            })
            .text_color(if !is_strata {
                c_hex(0xffffff)
            } else {
                theme.label_secondary
            })
            .when(is_strata, |d| d.hover(move |s| s.text_color(hover_fg)))
            .when(!is_strata, |d| {
                d.child(icon_svg("check", px(13.), c_hex(0xffffff)))
            })
            .child("llama.cpp")
            .on_click(cx.listener(|modal, _, window, cx| modal.switch_to_llama_cpp(window, cx)));

        let mut strata_btn = div()
            .id("engine-strata")
            .py(px(4.))
            .px(px(10.))
            .rounded(px(7.))
            .text_size(px(12.))
            .font_weight(FontWeight::MEDIUM)
            .flex()
            .items_center()
            .gap(px(5.))
            .flex_shrink_0()
            .cursor_pointer()
            .bg(if is_strata {
                theme.accent
            } else {
                transparent_black()
            })
            .text_color(if is_strata {
                c_hex(0xffffff)
            } else {
                theme.label_secondary
            })
            .when(!is_strata, |d| d.hover(move |s| s.text_color(hover_fg)))
            .when(is_strata, |d| {
                d.child(icon_svg("check", px(13.), c_hex(0xffffff)))
            })
            .child("Strata")
            .on_click(cx.listener(|modal, _, window, cx| modal.switch_to_strata(window, cx)));

        if strata_recommended {
            let rec_badge = if is_strata {
                div()
                    .ml(px(4.))
                    .px(px(6.))
                    .py(px(0.))
                    .rounded(px(6.))
                    .bg(c_rgba(255, 255, 255, 0.2))
                    .border_1()
                    .border_color(c_rgba(255, 255, 255, 0.25))
                    .text_size(px(10.))
                    .text_color(c_hex(0xffffff))
                    .child("Recommandé")
            } else {
                badge_green(theme, "Recommandé")
                    .ml(px(4.))
                    .text_size(px(10.))
                    .py(px(0.))
            };
            strata_btn = strata_btn.child(rec_badge);
        }

        card_inset(theme)
            .p(px(12.))
            .flex_shrink_0()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .child(
                div()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("Inference Engine"),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child(if strata_recommended {
                                "Strata is recommended for this MoE architecture (faster VRAM + RAM tiering)."
                            } else {
                                "Choose llama.cpp (universal GGUF) or Strata (specialized MoE tiering)."
                            }),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .p(px(2.))
                    .rounded(px(9.))
                    .bg(theme.bg_control)
                    .border_1()
                    .border_color(theme.border_hairline)
                    .gap(px(2.))
                    .child(llama_btn)
                    .child(strata_btn),
            )
    }

    // -- Backend body: vLLM -----------------------------------------------------

    fn render_vllm_body(
        &mut self,
        theme: &BibuTheme,
        runtimes: &[RuntimeChoice],
        max_ctx: u32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let gpu_caps = self.effective_gpu_caps();
        let qwen4_optimal_kv = if supports_vllm_nvfp4_kv(gpu_caps) {
            "nvfp4"
        } else if supports_vllm_fp8_kv(gpu_caps) {
            "fp8"
        } else {
            "auto"
        };
        let vllm_rts: Vec<RuntimeChoice> =
            runtimes.iter().filter(|r| is_vllm_rt(r)).cloned().collect();
        let mut rt_options = vec!["Default installed vLLM".to_string()];
        for r in &vllm_rts {
            rt_options.push(format!("{} ({})", r.tag, r.backend));
        }
        let rt_selected = match self.config.runtime_id.as_deref() {
            None => Some(0),
            Some(id) => vllm_rts.iter().position(|r| r.id == id).map(|i| i + 1),
        };
        let rt_ids: Vec<String> = vllm_rts.iter().map(|r| r.id.clone()).collect();

        // Recipes
        let this_q4 = cx.entity();
        let this_lc = cx.entity();
        let this_tv = cx.entity();
        let recipes = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(6.))
            .child(
                btn_secondary_sm(
                    theme,
                    "vllm-recipe-qwen4",
                    match qwen4_optimal_kv {
                        "nvfp4" => "Qwen4 Optimal (NVFP4 + MTP)",
                        "fp8" => "Qwen4 Optimal (FP8 KV + MTP)",
                        _ => "Qwen4 Optimal (Auto KV + MTP)",
                    },
                    false,
                )
                .on_click(move |_, window, cx| {
                    this_q4.update(cx, |modal, cx| {
                        let kv = qwen4_optimal_kv;
                        if kv == "auto" {
                            modal.config.cli_flags.remove("--kv-cache-dtype");
                        } else {
                            modal.config.cli_flags.insert(
                                "--kv-cache-dtype".to_string(),
                                CliFlagValue::Value(kv.to_string()),
                            );
                        }
                        modal.config.cli_flags.insert(
                            "--attention-config.indexer_kv_dtype".to_string(),
                            CliFlagValue::Value("fp8".to_string()),
                        );
                        modal.config.cli_flags.insert(
                            "--disable-flashinfer-autotune".to_string(),
                            CliFlagValue::Flag(true),
                        );
                        modal.config.cli_flags.insert(
                            "--gpu-memory-utilization".to_string(),
                            CliFlagValue::Value("0.90".to_string()),
                        );
                        modal.config.cli_flags.insert(
                            "--enable-prefix-caching".to_string(),
                            CliFlagValue::Flag(true),
                        );
                        modal
                            .config
                            .cli_flags
                            .insert("--trust-remote-code".to_string(), CliFlagValue::Flag(true));
                        modal.config.cli_flags.insert(
                            "--reasoning-parser".to_string(),
                            CliFlagValue::Value("qwen4".to_string()),
                        );
                        modal.config.cli_flags.insert(
                            "--enable-auto-tool-choice".to_string(),
                            CliFlagValue::Flag(true),
                        );
                        modal.config.cli_flags.insert(
                            "--tool-call-parser".to_string(),
                            CliFlagValue::Value("qwen4".to_string()),
                        );
                        if modal.model.has_mtp {
                            modal.config.cli_flags.insert(
                                "--speculative-config".to_string(),
                                CliFlagValue::Value(
                                    serde_json::json!({
                                        "method": "mtp",
                                        "num_speculative_tokens": 3,
                                        "index_share_for_mtp_iteration": true,
                                    })
                                    .to_string(),
                                ),
                            );
                        }
                        modal.config.engine = Some("vllm".to_string());
                        modal.config.ctx_size = 65536.min(modal.max_ctx());
                        modal.config.parallel_slots = 8;
                        modal.sync_widgets_from_config(window, cx);
                        modal.on_config_mutated(true, cx);
                    });
                }),
            )
            .child(
                btn_secondary_sm(theme, "vllm-recipe-longctx", "Long Context (FP8 KV)", false)
                    .on_click(move |_, window, cx| {
                        this_lc.update(cx, |modal, cx| {
                            modal.config.cli_flags.insert(
                                "--kv-cache-dtype".to_string(),
                                CliFlagValue::Value("fp8".to_string()),
                            );
                            modal.config.cli_flags.insert(
                                "--enable-prefix-caching".to_string(),
                                CliFlagValue::Flag(true),
                            );
                            modal.config.cli_flags.insert(
                                "--enable-chunked-prefill".to_string(),
                                CliFlagValue::Flag(true),
                            );
                            modal.config.cli_flags.insert(
                                "--gpu-memory-utilization".to_string(),
                                CliFlagValue::Value("0.92".to_string()),
                            );
                            modal.config.engine = Some("vllm".to_string());
                            modal.config.ctx_size = 262144.min(modal.max_ctx());
                            modal.config.parallel_slots = 4;
                            modal.sync_widgets_from_config(window, cx);
                            modal.on_config_mutated(true, cx);
                        });
                    }),
            )
            .child(
                btn_secondary_sm(theme, "vllm-recipe-tight", "Tight VRAM (Eager)", false).on_click(
                    move |_, window, cx| {
                        this_tv.update(cx, |modal, cx| {
                            modal.config.cli_flags.insert(
                                "--kv-cache-dtype".to_string(),
                                CliFlagValue::Value("fp8".to_string()),
                            );
                            modal
                                .config
                                .cli_flags
                                .insert("--enforce-eager".to_string(), CliFlagValue::Flag(true));
                            modal.config.cli_flags.insert(
                                "--gpu-memory-utilization".to_string(),
                                CliFlagValue::Value("0.85".to_string()),
                            );
                            modal.config.cli_flags.remove("--speculative-config");
                            modal.config.engine = Some("vllm".to_string());
                            modal.config.ctx_size = 16384.min(modal.max_ctx());
                            modal.config.parallel_slots = 2;
                            modal.sync_widgets_from_config(window, cx);
                            modal.on_config_mutated(true, cx);
                        });
                    },
                ),
            );

        let dtype_vals = ["auto", "bfloat16", "float16", "half", "float32"];
        let dtype_labels = vec![
            "auto (model config)".to_string(),
            "bfloat16".to_string(),
            "float16".to_string(),
            "half".to_string(),
            "float32".to_string(),
        ];
        let cur_dtype = self.get_flag_val("--dtype");
        let dtype_idx = dtype_vals.iter().position(|&v| {
            v == if cur_dtype.is_empty() {
                "auto"
            } else {
                cur_dtype.as_str()
            }
        });

        let quant_vals = [
            "",
            "fp8",
            "modelopt_fp4",
            "modelopt",
            "compressed-tensors",
            "awq_marlin",
            "gptq_marlin",
            "mxfp4",
            "bitsandbytes",
            "experts_int8",
            "torchao",
        ];
        let quant_labels = vec![
            "auto (from config.json)".to_string(),
            "fp8".to_string(),
            "modelopt_fp4 (NVFP4)".to_string(),
            "modelopt".to_string(),
            "compressed-tensors".to_string(),
            "awq_marlin".to_string(),
            "gptq_marlin".to_string(),
            "mxfp4".to_string(),
            "bitsandbytes".to_string(),
            "experts_int8".to_string(),
            "torchao".to_string(),
        ];
        let cur_quant = self.get_flag_val("--quantization");
        let quant_idx = quant_vals.iter().position(|&v| v == cur_quant.as_str());

        let vllm_kv_meta = vllm_kv_options(self.model.architecture.as_deref(), gpu_caps);
        let cur_kv = self.get_flag_val("--kv-cache-dtype");
        let cur_kv_key = if cur_kv.is_empty() {
            "auto"
        } else {
            cur_kv.as_str()
        };
        let kv_idx = vllm_kv_meta
            .options
            .iter()
            .position(|(v, _)| *v == cur_kv_key);
        let kv_vals: Vec<&'static str> = vllm_kv_meta.options.iter().map(|(v, _)| *v).collect();
        let kv_labels: Vec<String> = vllm_kv_meta
            .options
            .iter()
            .map(|(_, l)| (*l).to_string())
            .collect();

        let qsa_vals = ["", "fp8", "bfloat16", "float16"];
        let qsa_labels = vec![
            "auto".to_string(),
            "fp8 (Qwen4 QSA rec.)".to_string(),
            "bfloat16".to_string(),
            "float16".to_string(),
        ];
        let cur_qsa = self.get_flag_val("--attention-config.indexer_kv_dtype");
        let qsa_idx = qsa_vals.iter().position(|&v| v == cur_qsa.as_str());

        let offload_bk_vals = ["", "native", "lmcache"];
        let offload_bk_labels = vec![
            "auto".to_string(),
            "native".to_string(),
            "lmcache".to_string(),
        ];
        let cur_bk = self.get_flag_val("--kv-offloading-backend");
        let bk_idx = offload_bk_vals.iter().position(|&v| v == cur_bk.as_str());

        let rp_vals = [
            "",
            "qwen4",
            "qwen3",
            "deepseek_r1",
            "gemma4",
            "glm45",
            "granite",
            "mistral",
            "openai_gptoss",
            "step3",
        ];
        let rp_labels: Vec<String> = rp_vals
            .iter()
            .map(|&v| {
                if v.is_empty() {
                    "None (raw text)".to_string()
                } else {
                    v.to_string()
                }
            })
            .collect();
        let cur_rp = self.get_flag_val("--reasoning-parser");
        let rp_idx = rp_vals.iter().position(|&v| v == cur_rp.as_str());

        let tcp_vals = [
            "",
            "qwen4",
            "qwen3_xml",
            "qwen3_coder",
            "hermes",
            "deepseek_v3",
            "deepseek_v31",
            "gemma4",
            "llama3_json",
            "llama4_json",
            "mistral",
            "openai",
            "pythonic",
        ];
        let tcp_labels: Vec<String> = tcp_vals
            .iter()
            .map(|&v| {
                if v.is_empty() {
                    "Disabled".to_string()
                } else {
                    v.to_string()
                }
            })
            .collect();
        let cur_tcp = self.get_flag_val("--tool-call-parser");
        let tcp_idx = tcp_vals.iter().position(|&v| v == cur_tcp.as_str());

        let this_eager = cx.entity();
        let this_trust = cx.entity();
        let this_apc = cx.entity();
        let this_chunk = cx.entity();
        let this_fill_mtp = cx.entity();

        let core_card = card_inset(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("vLLM (Docker) Configuration"),
                    )
                    .child(recipes),
            )
            .child(
                div()
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(self.render_select_row(
                        theme,
                        "vllm-runtime",
                        "vLLM Docker Image",
                        rt_options,
                        rt_selected,
                        184.0,
                        move |modal, idx, _, cx| {
                            modal.config.runtime_id =
                                idx.checked_sub(1).and_then(|i| rt_ids.get(i).cloned());
                            modal.config.engine = Some("vllm".to_string());
                            modal.discover_flags_if_needed(cx);
                            modal.on_config_mutated(true, cx);
                        },
                        cx,
                    ))
                    .child(labeled_text_input(
                        theme,
                        "Served Name (--served-model-name)",
                        176.0,
                        &self.model_alias_input,
                        true,
                    ))
                    .child(self.render_select_row(
                        theme,
                        "vllm-dtype",
                        "Weight Dtype (--dtype)",
                        dtype_labels,
                        dtype_idx,
                        176.0,
                        move |modal, idx, _, cx| {
                            let val = dtype_vals[idx];
                            modal.set_vllm_flag(
                                "--dtype",
                                (val != "auto").then(|| CliFlagValue::Value(val.to_string())),
                                None,
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.render_select_row(
                        theme,
                        "vllm-quant",
                        "Quantization (--quantization)",
                        quant_labels,
                        quant_idx,
                        176.0,
                        move |modal, idx, _, cx| {
                            let val = quant_vals[idx];
                            modal.set_vllm_flag(
                                "--quantization",
                                (!val.is_empty()).then(|| CliFlagValue::Value(val.to_string())),
                                None,
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(float_field(
                        theme,
                        "vllm-gpu-mem",
                        "GPU Memory Util (--gpu-memory-utilization)",
                        &self.vllm_gpu_mem_input,
                    ))
                    .child(number_field(
                        theme,
                        "vllm-max-seqs",
                        "Max Concurrent Seqs (--max-num-seqs)",
                        &self.parallel_slots_input,
                    ))
                    .child(number_field(
                        theme,
                        "vllm-tp",
                        "Tensor Parallel (-tp)",
                        &self.vllm_tp_input,
                    ))
                    .child(number_field(
                        theme,
                        "vllm-cpu-offload",
                        "CPU Offload GiB (--cpu-offload-gb)",
                        &self.vllm_cpu_offload_input,
                    ))
                    .child(toggle_row(
                        theme,
                        "vllm-enforce-eager",
                        "Enforce Eager (no CUDA Graphs)",
                        self.get_flag_bool("--enforce-eager"),
                        move |_, _, cx| {
                            this_eager.update(cx, |modal, cx| {
                                let next = !modal.get_flag_bool("--enforce-eager");
                                modal.set_vllm_flag(
                                    "--enforce-eager",
                                    next.then_some(CliFlagValue::Flag(true)),
                                    None,
                                    cx,
                                );
                            });
                        },
                    ))
                    .child(toggle_row(
                        theme,
                        "vllm-trust-remote",
                        "Trust HF Remote Code",
                        self.get_flag_bool("--trust-remote-code"),
                        move |_, _, cx| {
                            this_trust.update(cx, |modal, cx| {
                                let next = !modal.get_flag_bool("--trust-remote-code");
                                modal.set_vllm_flag(
                                    "--trust-remote-code",
                                    next.then_some(CliFlagValue::Flag(true)),
                                    None,
                                    cx,
                                );
                            });
                        },
                    )),
            );

        let ctx_kv_card = card_inset(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(self.render_context_block(
                theme,
                "Max Context Length (--max-model-len)",
                max_ctx,
                cx,
            ))
            .child(
                div()
                    .pt(px(8.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(self.render_select_row(
                        theme,
                        "vllm-kv-dtype",
                        "KV Cache Dtype (--kv-cache-dtype)",
                        kv_labels,
                        kv_idx,
                        176.0,
                        move |modal, idx, _, cx| {
                            let val = kv_vals[idx];
                            modal.set_vllm_flag(
                                "--kv-cache-dtype",
                                (val != "auto").then(|| CliFlagValue::Value(val.to_string())),
                                None,
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.render_select_row(
                        theme,
                        "vllm-qsa-kv",
                        "QSA Indexer KV (--attention-config)",
                        qsa_labels,
                        qsa_idx,
                        176.0,
                        move |modal, idx, _, cx| {
                            let val = qsa_vals[idx];
                            modal.set_vllm_flag(
                                "--attention-config.indexer_kv_dtype",
                                (!val.is_empty()).then(|| CliFlagValue::Value(val.to_string())),
                                None,
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(toggle_row(
                        theme,
                        "vllm-prefix-caching",
                        "Automatic Prefix Caching",
                        self.get_flag_bool("--enable-prefix-caching"),
                        move |_, _, cx| {
                            this_apc.update(cx, |modal, cx| {
                                let next = !modal.get_flag_bool("--enable-prefix-caching");
                                modal.set_vllm_flag(
                                    "--enable-prefix-caching",
                                    next.then_some(CliFlagValue::Flag(true)),
                                    Some("--no-enable-prefix-caching"),
                                    cx,
                                );
                            });
                        },
                    ))
                    .child(toggle_row(
                        theme,
                        "vllm-chunked-prefill",
                        "Chunked Prefill",
                        self.get_flag_bool("--enable-chunked-prefill"),
                        move |_, _, cx| {
                            this_chunk.update(cx, |modal, cx| {
                                let next = !modal.get_flag_bool("--enable-chunked-prefill");
                                modal.set_vllm_flag(
                                    "--enable-chunked-prefill",
                                    next.then_some(CliFlagValue::Flag(true)),
                                    Some("--no-enable-chunked-prefill"),
                                    cx,
                                );
                            });
                        },
                    ))
                    .child(number_field(
                        theme,
                        "vllm-kv-offload-size",
                        "KV CPU Offload (GiB)",
                        &self.vllm_kv_offload_size_input,
                    ))
                    .child(self.render_select_row(
                        theme,
                        "vllm-kv-offload-backend",
                        "KV Offload Backend",
                        offload_bk_labels,
                        bk_idx,
                        144.0,
                        move |modal, idx, _, cx| {
                            let val = offload_bk_vals[idx];
                            modal.set_vllm_flag(
                                "--kv-offloading-backend",
                                (!val.is_empty()).then(|| CliFlagValue::Value(val.to_string())),
                                None,
                                cx,
                            );
                        },
                        cx,
                    )),
            );

        let reasoning_mtp_card = card_inset(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("Reasoning, Tool Calling & Speculative / MTP"),
                    )
                    .when(self.model.has_mtp, |row| {
                        let layers = self.model.mtp_layer_count.max(1);
                        row.child(
                            badge_green(theme, format!("Native MTP ({layers}L)"))
                                .font_family(mono_font())
                                .text_size(px(10.)),
                        )
                    }),
            )
            .child(
                div()
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(self.render_select_row(
                        theme,
                        "vllm-reasoning-parser",
                        "Reasoning Parser",
                        rp_labels,
                        rp_idx,
                        176.0,
                        move |modal, idx, _, cx| {
                            let val = rp_vals[idx];
                            modal.set_vllm_flag(
                                "--reasoning-parser",
                                (!val.is_empty()).then(|| CliFlagValue::Value(val.to_string())),
                                None,
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.render_select_row(
                        theme,
                        "vllm-tool-parser",
                        "Tool Call Parser",
                        tcp_labels,
                        tcp_idx,
                        176.0,
                        move |modal, idx, _, cx| {
                            let val = tcp_vals[idx];
                            if val.is_empty() {
                                modal.config.cli_flags.remove("--tool-call-parser");
                                modal.config.cli_flags.remove("--enable-auto-tool-choice");
                            } else {
                                modal.config.cli_flags.insert(
                                    "--tool-call-parser".to_string(),
                                    CliFlagValue::Value(val.to_string()),
                                );
                                modal.config.cli_flags.insert(
                                    "--enable-auto-tool-choice".to_string(),
                                    CliFlagValue::Flag(true),
                                );
                            }
                            modal.config.engine = Some("vllm".to_string());
                            modal.on_config_mutated(true, cx);
                        },
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.label_secondary)
                                    .child("Speculative / MTP Config (--speculative-config)"),
                            )
                            .child(
                                div()
                                    .id("vllm-fill-qwen4-mtp")
                                    .text_size(px(10.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.accent_text)
                                    .cursor_pointer()
                                    .child("Fill Qwen4 MTP (3 tok)")
                                    .on_click(move |_, window, cx| {
                                        this_fill_mtp.update(cx, |modal, cx| {
                                            let json = serde_json::json!({
                                                "method": "mtp",
                                                "num_speculative_tokens": 3,
                                                "index_share_for_mtp_iteration": true,
                                            })
                                            .to_string();
                                            modal.config.cli_flags.insert(
                                                "--speculative-config".to_string(),
                                                CliFlagValue::Value(json.clone()),
                                            );
                                            modal.config.engine = Some("vllm".to_string());
                                            modal.suppress_widget_events = true;
                                            set_input_value(
                                                &modal.vllm_spec_config_input,
                                                json,
                                                window,
                                                cx,
                                            );
                                            modal.suppress_widget_events = false;
                                            modal.on_config_mutated(true, cx);
                                        });
                                    }),
                            ),
                    )
                    .child(
                        styled_input(&self.vllm_spec_config_input, theme).font_family(mono_font()),
                    ),
            );

        let mut body = div()
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(core_card)
            .child(ctx_kv_card)
            .child(reasoning_mtp_card);

        if self.show_advanced {
            self.ensure_flags_panel(RuntimeEngine::Vllm, window, cx);
            if let Some(panel) = &self.flags_panel {
                body = body.child(panel.clone());
            }
        }

        body.child(
            div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(
                    div()
                        .text_color(theme.label_secondary)
                        .child("Extra vLLM CLI Arguments (e.g. --max-num-batched-tokens 16384 --async-scheduling)"),
                )
                .child(styled_input(&self.extra_args_input, theme).font_family(mono_font())),
        )
    }

    // -- Backend body: Basalt ---------------------------------------------------

    fn render_basalt_body(
        &self,
        theme: &BibuTheme,
        runtimes: &[RuntimeChoice],
        max_ctx: u32,
        cx: &Context<Self>,
    ) -> Div {
        let basalt_rts: Vec<RuntimeChoice> = runtimes
            .iter()
            .filter(|r| is_basalt_rt(r))
            .cloned()
            .collect();
        let mut rt_options = vec!["Auto-match Basalt".to_string()];
        for r in &basalt_rts {
            rt_options.push(format!("{} ({})", r.tag, r.backend));
        }
        let rt_selected = match self.config.runtime_id.as_deref() {
            None => Some(0),
            Some(id) => basalt_rts.iter().position(|r| r.id == id).map(|i| i + 1),
        };
        let rt_ids: Vec<String> = basalt_rts.iter().map(|r| r.id.clone()).collect();

        let kv_meta = basalt_kv_options(self.model.architecture.as_deref());
        let cur_kv = self.get_flag_val("--kv");
        let mut kv_options = vec![format!("Model Default ({})", kv_meta.default_kv)];
        for (_, lbl) in &kv_meta.options {
            kv_options.push((*lbl).to_string());
        }
        let kv_vals: Vec<&'static str> = kv_meta.options.iter().map(|(v, _)| *v).collect();
        let kv_idx = if cur_kv.is_empty() {
            Some(0)
        } else {
            kv_vals
                .iter()
                .position(|&v| v == cur_kv.as_str())
                .map(|i| i + 1)
        };

        let gpu_mode_val = self.get_flag_val("--gpu-mode");
        let show_gpu_mode = self.config.devices.len() > 1
            || self
                .config
                .devices
                .iter()
                .any(|d| d.eq_ignore_ascii_case("all"))
            || !gpu_mode_val.is_empty();
        let gpu_mode_vals = ["", "peer", "split", "tensor"];
        let gpu_mode_labels = vec![
            "Select mode…".to_string(),
            "peer".to_string(),
            "split".to_string(),
            "tensor".to_string(),
        ];
        let gpu_mode_idx = gpu_mode_vals
            .iter()
            .position(|&v| v == gpu_mode_val.as_str());

        let this_vis = cx.entity();
        let mut grid = div()
            .grid()
            .grid_cols(2)
            .gap(px(12.))
            .child(self.render_select_row(
                theme,
                "basalt-runtime",
                "Runtime",
                rt_options,
                rt_selected,
                176.0,
                move |modal, idx, _, cx| {
                    modal.config.runtime_id =
                        idx.checked_sub(1).and_then(|i| rt_ids.get(i).cloned());
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ))
            .child(labeled_text_input(
                theme,
                "Model Alias (--alias)",
                176.0,
                &self.model_alias_input,
                true,
            ))
            .child(self.render_select_row(
                theme,
                "basalt-kv",
                "KV Quant (--kv)",
                kv_options,
                kv_idx,
                176.0,
                move |modal, idx, _, cx| {
                    if let Some(val) = idx.checked_sub(1).and_then(|i| kv_vals.get(i)) {
                        modal
                            .config
                            .cli_flags
                            .insert("--kv".to_string(), CliFlagValue::Value((*val).to_string()));
                    } else {
                        modal.config.cli_flags.remove("--kv");
                    }
                    modal.config.cache_type_k = None;
                    modal.config.cache_type_v = None;
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ))
            .child(number_field(
                theme,
                "basalt-slots",
                "Max Concurrent Slots (--max-running)",
                &self.parallel_slots_input,
            ))
            .child(labeled_text_input(
                theme,
                "GPU IDs (--gpu)",
                176.0,
                &self.devices_input,
                true,
            ))
            .child(number_field(
                theme,
                "basalt-spec",
                "Spec Window (--spec)",
                &self.basalt_spec_input,
            ));

        if show_gpu_mode {
            grid = grid.child(self.render_select_row(
                theme,
                "basalt-gpu-mode",
                "Multi-GPU Mode (--gpu-mode)",
                gpu_mode_labels,
                gpu_mode_idx,
                176.0,
                move |modal, idx, _, cx| {
                    let val = gpu_mode_vals[idx];
                    if val.is_empty() {
                        modal.config.cli_flags.remove("--gpu-mode");
                    } else {
                        modal.config.cli_flags.insert(
                            "--gpu-mode".to_string(),
                            CliFlagValue::Value(val.to_string()),
                        );
                    }
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ));
        }

        if self.model.supports_vision {
            grid = grid.child(toggle_row(
                theme,
                "basalt-vision",
                "Enable Vision (--vision dynamic)",
                self.config.enable_vision,
                move |_, _, cx| {
                    this_vis.update(cx, |modal, cx| {
                        modal.config.enable_vision = !modal.config.enable_vision;
                        modal.on_config_mutated(true, cx);
                    });
                },
            ));
        }

        div()
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(
                card_inset(theme)
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child("Basalt Engine Configuration"),
                            )
                            .child(
                                badge_accent(theme, "Blackwell sm120/121 · MoE Tiering")
                                    .font_family(mono_font())
                                    .text_size(px(10.)),
                            ),
                    )
                    .child(grid),
            )
            .child(self.render_context_block(theme, "Context Length (--max-context)", max_ctx, cx))
            .child(self.render_reasoning_block(theme, cx))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_color(theme.label_secondary)
                            .child("Extra Basalt CLI Arguments (e.g. --resident-budget-gib 32 --gpu-mode peer)"),
                    )
                    .child(styled_input(&self.extra_args_input, theme).font_family(mono_font())),
            )
    }

    // -- Backend body: Strata ---------------------------------------------------

    fn render_strata_body(
        &self,
        theme: &BibuTheme,
        runtimes: &[RuntimeChoice],
        max_ctx: u32,
        cx: &Context<Self>,
    ) -> Div {
        let strata_rts: Vec<RuntimeChoice> = runtimes
            .iter()
            .filter(|r| is_strata_rt(r))
            .cloned()
            .collect();
        let mut rt_options = vec!["Auto-match Strata".to_string()];
        for r in &strata_rts {
            rt_options.push(format!("{} ({})", r.display_name, r.tag));
        }
        let rt_selected = match self.config.runtime_id.as_deref() {
            None => Some(0),
            Some(id) => strata_rts.iter().position(|r| r.id == id).map(|i| i + 1),
        };
        let rt_ids: Vec<String> = strata_rts.iter().map(|r| r.id.clone()).collect();

        let kv_meta = strata_kv_options();
        let raw_kv = self.get_flag_val("--kv");
        let cur_kv = if kv_meta.options.iter().any(|(v, _)| *v == raw_kv.as_str()) {
            raw_kv.as_str()
        } else {
            "auto"
        };
        let kv_idx = kv_meta.options.iter().position(|(v, _)| *v == cur_kv);
        let kv_vals: Vec<&'static str> = kv_meta.options.iter().map(|(v, _)| *v).collect();
        let kv_labels: Vec<String> = kv_meta
            .options
            .iter()
            .map(|(_, l)| (*l).to_string())
            .collect();

        div()
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(
                card_inset(theme)
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child("Strata Engine Configuration"),
                            )
                            .child(
                                badge_green(theme, "Auto-Tuned 3-Tier MoE")
                                    .font_family(mono_font())
                                    .text_size(px(10.)),
                            ),
                    )
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap(px(12.))
                            .child(self.render_select_row(
                                theme,
                                "strata-runtime",
                                "Strata CLI Runtime",
                                rt_options,
                                rt_selected,
                                184.0,
                                move |modal, idx, _, cx| {
                                    modal.config.runtime_id =
                                        idx.checked_sub(1).and_then(|i| rt_ids.get(i).cloned());
                                    modal.config.engine = Some("strata".to_string());
                                    modal.on_config_mutated(true, cx);
                                },
                                cx,
                            ))
                            .child(self.render_select_row(
                                theme,
                                "strata-kv",
                                "KV Cache (--kv)",
                                kv_labels,
                                kv_idx,
                                176.0,
                                move |modal, idx, _, cx| {
                                    let val = kv_vals[idx];
                                    if val.is_empty() || val == "auto" {
                                        modal.config.cli_flags.remove("--kv");
                                    } else {
                                        modal.config.cli_flags.insert(
                                            "--kv".to_string(),
                                            CliFlagValue::Value(val.to_string()),
                                        );
                                    }
                                    modal.config.cache_type_k = None;
                                    modal.config.cache_type_v = None;
                                    modal.on_config_mutated(true, cx);
                                },
                                cx,
                            )),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child("Expert caching, VRAM reserve, and speculative decoding (MTP) are managed automatically by Strata's auto-tuner."),
                    ),
            )
            .child(self.render_context_block(theme, "Context Length (--context)", max_ctx, cx))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_color(theme.label_secondary)
                            .child("Extra Strata CLI Arguments (e.g. --vram-reserve-mib 1024 --parallel 2)"),
                    )
                    .child(styled_input(&self.extra_args_input, theme).font_family(mono_font())),
            )
    }

    // -- Backend body: llama.cpp ------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_llama_body(
        &mut self,
        theme: &BibuTheme,
        runtimes: &[RuntimeChoice],
        max_ctx: u32,
        max_layers: u32,
        max_moe_layers: u32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut body = div().flex().flex_col().gap(px(16.));
        let is_remote = self.remote_peer.is_some();

        // MoE offload card
        if self.model.is_moe {
            let this_patch = cx.entity();
            let this_fit = cx.entity();
            let this_rm = cx.entity();
            let this_add = cx.entity();
            let moe_props = MoeOffloadSectionProps {
                config: &self.config,
                max_layers,
                max_moe_layers,
                recommended_n_cpu_moe: self.estimate.as_ref().and_then(|e| e.recommended_n_cpu_moe),
                expert_count_input: &self.moe_expert_count_input,
                expert_slider: &self.moe_expert_slider,
                override_pattern_inputs: &self.moe_override_pattern_inputs,
                override_buffer_inputs: &self.moe_override_buffer_inputs,
                on_auto_fit_moe: Arc::new(move |_, cx| {
                    this_fit.update(cx, |modal, cx| modal.handle_auto_fit_moe(cx));
                }),
                on_remove_override: Arc::new(move |idx, window, cx| {
                    this_rm.update(cx, |modal, cx| {
                        if let MoeOffloadMode::CustomOverrides(list) = &mut modal.config.moe_offload
                            && idx < list.len()
                        {
                            list.remove(idx);
                            modal.sync_moe_override_inputs(window, cx);
                            modal.on_config_mutated(true, cx);
                        }
                    });
                }),
                on_add_override: Arc::new(move |window, cx| {
                    this_add.update(cx, |modal, cx| {
                        if let MoeOffloadMode::CustomOverrides(list) = &mut modal.config.moe_offload
                        {
                            list.push(TensorOverride {
                                pattern: String::new(),
                                buffer: "CPU".to_string(),
                            });
                            modal.sync_moe_override_inputs(window, cx);
                            modal.on_config_mutated(true, cx);
                        }
                    });
                }),
                on_patch: Arc::new(move |next, window, cx| {
                    this_patch.update(cx, |modal, cx| {
                        modal.apply_external_config(next, window, cx)
                    });
                }),
            };
            body = body.child(render_moe_offload_section(theme, &moe_props));
        }

        // Context + GPU Layers + Thread/Batch grid
        let this_all_layers = cx.entity();
        let core_section = div()
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(self.render_context_block(theme, "Context Length", max_ctx, cx))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child("GPU Offload Layers (-ngl)"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .child(
                                        btn_secondary(
                                            theme,
                                            "ngl-all-btn",
                                            format!("All ({max_layers})"),
                                            false,
                                        )
                                        .h(px(28.))
                                        .px(px(10.))
                                        .text_size(px(11.))
                                        .on_click(
                                            move |_, window, cx| {
                                                this_all_layers.update(cx, |modal, cx| {
                                                    modal.config.gpu_layers = Some(999);
                                                    modal.suppress_widget_events = true;
                                                    set_input_value(
                                                        &modal.ngl_input,
                                                        "999",
                                                        window,
                                                        cx,
                                                    );
                                                    set_slider_value(
                                                        &modal.ngl_slider,
                                                        max_layers as f32,
                                                        window,
                                                        cx,
                                                    );
                                                    modal.suppress_widget_events = false;
                                                    modal.on_config_mutated(true, cx);
                                                });
                                            },
                                        ),
                                    )
                                    .child(numeric_input_fixed(
                                        theme,
                                        "ngl-input",
                                        px(80.),
                                        &self.ngl_input,
                                    )),
                            ),
                    )
                    .child(div().w_full().child(styled_slider(&self.ngl_slider))),
            )
            .child(
                div()
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(number_field(
                        theme,
                        "llama-threads",
                        "CPU Thread Pool Size (-t)",
                        &self.threads_input,
                    ))
                    .child(number_field(
                        theme,
                        "llama-threads-batch",
                        "Batch Threads (-tb)",
                        &self.threads_batch_input,
                    ))
                    .child(number_field(
                        theme,
                        "llama-batch",
                        "Evaluation Batch Size (-b)",
                        &self.batch_size_input,
                    ))
                    .child(number_field(
                        theme,
                        "llama-ubatch",
                        "Physical Micro-Batch (-ub)",
                        &self.ubatch_size_input,
                    ))
                    .child(number_field(
                        theme,
                        "llama-slots",
                        "Max Concurrent Slots (-np)",
                        &self.parallel_slots_input,
                    ))
                    .child(number_field(
                        theme,
                        "llama-cache-ram",
                        "Prompt Cache RAM MiB (--cache-ram)",
                        &self.cache_ram_input,
                    )),
            );
        body = body.child(core_section);

        // KV Cache & Flash Attention card
        let this_kv_gpu = cx.entity();
        let this_kvu = cx.entity();
        let fa_labels = vec!["Auto".to_string(), "On".to_string(), "Off".to_string()];
        let fa_idx = match self.config.flash_attention {
            FlashAttentionMode::Auto => Some(0),
            FlashAttentionMode::On => Some(1),
            FlashAttentionMode::Off => Some(2),
        };
        let cs_labels = vec![
            "Default".to_string(),
            "On (--context-shift)".to_string(),
            "Off (--no-context-shift)".to_string(),
        ];
        let cs_idx = match self.config.context_shift {
            None => Some(0),
            Some(true) => Some(1),
            Some(false) => Some(2),
        };
        let fit_labels = vec![
            "Smart Default".to_string(),
            "Force On".to_string(),
            "Force Off".to_string(),
        ];
        let fit_idx = match self.config.auto_fit {
            None => Some(0),
            Some(true) => Some(1),
            Some(false) => Some(2),
        };
        let kv_q_labels: Vec<String> = KV_QUANT_OPTIONS
            .iter()
            .map(|(_, l)| (*l).to_string())
            .collect();
        let ctk_str = kv_quant_to_str(self.config.cache_type_k);
        let ctv_str = kv_quant_to_str(self.config.cache_type_v);
        let ctk_idx = KV_QUANT_OPTIONS.iter().position(|(v, _)| *v == ctk_str);
        let ctv_idx = KV_QUANT_OPTIONS.iter().position(|(v, _)| *v == ctv_str);

        let mut kv_grid = div()
            .grid()
            .grid_cols(2)
            .gap(px(12.))
            .child(toggle_row(
                theme,
                "llama-offload-kv",
                "Offload KV Cache to GPU",
                self.config.offload_kv_cache,
                move |_, _, cx| {
                    this_kv_gpu.update(cx, |modal, cx| {
                        modal.config.offload_kv_cache = !modal.config.offload_kv_cache;
                        modal.on_config_mutated(true, cx);
                    });
                },
            ))
            .child(toggle_row(
                theme,
                "llama-kvu",
                "Unified KV Cache (-kvu)",
                self.config.unified_kv_cache,
                move |_, _, cx| {
                    this_kvu.update(cx, |modal, cx| {
                        modal.config.unified_kv_cache = !modal.config.unified_kv_cache;
                        modal.on_config_mutated(true, cx);
                    });
                },
            ))
            .child(self.render_select_row(
                theme,
                "llama-fa",
                "Flash Attention (-fa)",
                fa_labels,
                fa_idx,
                148.0,
                |modal, idx, _, cx| {
                    modal.config.flash_attention = match idx {
                        0 => FlashAttentionMode::Auto,
                        1 => FlashAttentionMode::On,
                        _ => FlashAttentionMode::Off,
                    };
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ))
            .child(self.render_select_row(
                theme,
                "llama-ctx-shift",
                "Context Shift (--context-shift)",
                cs_labels,
                cs_idx,
                168.0,
                |modal, idx, _, cx| {
                    modal.config.context_shift = match idx {
                        0 => None,
                        1 => Some(true),
                        _ => Some(false),
                    };
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ))
            .child(self.render_select_row(
                theme,
                "llama-autofit",
                "Auto-Fit (--fit)",
                fit_labels,
                fit_idx,
                148.0,
                |modal, idx, _, cx| {
                    modal.config.auto_fit = match idx {
                        0 => None,
                        1 => Some(true),
                        _ => Some(false),
                    };
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ));

        if self.config.auto_fit == Some(true) {
            kv_grid = kv_grid
                .child(number_field(
                    theme,
                    "llama-fit-ctx",
                    "Fit Min Context (--fit-ctx)",
                    &self.fit_ctx_input,
                ))
                .child(number_field(
                    theme,
                    "llama-fit-target",
                    "Fit Target Margin MiB (--fit-target)",
                    &self.fit_target_input,
                ));
        }

        kv_grid = kv_grid
            .child(self.render_select_row(
                theme,
                "llama-ctk",
                "K Cache Quant (-ctk)",
                kv_q_labels.clone(),
                ctk_idx,
                168.0,
                |modal, idx, _, cx| {
                    let (val, _) = KV_QUANT_OPTIONS[idx];
                    modal.config.cache_type_k = kv_quant_from_str(val);
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ))
            .child(self.render_select_row(
                theme,
                "llama-ctv",
                "V Cache Quant (-ctv)",
                kv_q_labels,
                ctv_idx,
                168.0,
                |modal, idx, _, cx| {
                    let (val, _) = KV_QUANT_OPTIONS[idx];
                    modal.config.cache_type_v = kv_quant_from_str(val);
                    modal.on_config_mutated(true, cx);
                },
                cx,
            ));

        body = body.child(
            card_inset(theme)
                .p(px(16.))
                .flex()
                .flex_col()
                .gap(px(12.))
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child("KV Cache & Flash Attention"),
                )
                .child(kv_grid),
        );

        // Vision Projector (mmproj) card
        body = body.child(self.render_mmproj_card(theme, is_remote, cx));

        // N-gram / PLE Table (--ple) card
        let embedded_ple = self
            .model
            .gguf
            .as_ref()
            .map(|g| g.tensor_summary.per_layer_embd_bytes)
            .unwrap_or(0);
        let has_ple_flag = self
            .model
            .gguf
            .as_ref()
            .is_some_and(|g| g.has_per_layer_embd);
        let show_ple = has_ple_flag
            || self.config.ple_path.is_some()
            || self.model.ple_path.is_some()
            || self.show_advanced;
        if show_ple {
            body =
                body.child(self.render_ple_card(theme, is_remote, has_ple_flag, embedded_ple, cx));
        }

        // Speculative / MTP section
        let draft_models = self.effective_draft_models();
        let this_sp_patch = cx.entity();
        let sp_props = SpeculativeSectionProps {
            model: &self.model,
            config: &self.config,
            draft_models: &draft_models,
            is_remote,
            compat_report: self.compat_report.as_ref(),
            draft_max_input: &self.draft_max_input,
            draft_min_input: &self.draft_min_input,
            draft_p_min_input: &self.draft_p_min_input,
            draft_gpu_layers_input: &self.draft_gpu_layers_input,
            open_select: self.open_select.as_deref(),
            on_patch: Arc::new(move |next, window, cx| {
                this_sp_patch.update(cx, |modal, cx| {
                    modal.apply_external_config(next, window, cx)
                });
            }),
            on_set_open_select: self.set_open_select_action(cx),
        };
        body = body.child(render_speculative_section(theme, &sp_props));

        // Reasoning & Chat Template section
        body = body.child(self.render_reasoning_block(theme, cx));

        // Advanced Settings section
        if self.show_advanced {
            body = body.child(self.render_llama_advanced(theme, runtimes, max_layers, window, cx));
        }

        body
    }

    fn render_mmproj_card(&self, theme: &BibuTheme, is_remote: bool, cx: &Context<Self>) -> Div {
        let has_mmproj = self.config.mmproj_path.is_some() || self.model.mmproj_path.is_some();
        let active_vision = self.config.enable_vision && has_mmproj;
        let vision_avail = self
            .estimate
            .as_ref()
            .map(|e| e.vision_available_mib)
            .unwrap_or(0.0);

        let shell = if active_vision {
            div()
                .rounded(px(12.))
                .border_1()
                .border_color(theme.signal_amber_border)
                .bg(theme.signal_amber_soft)
                .p(px(16.))
                .flex()
                .flex_col()
                .gap(px(12.))
        } else {
            card_inset(theme).p(px(16.)).flex().flex_col().gap(px(12.))
        };

        let mut title_row = div().flex().flex_wrap().items_center().gap(px(8.)).child(
            div()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child("Vision Projector (mmproj)"),
        );
        if !self.config.enable_vision && vision_avail > 0.5 {
            title_row = title_row.child(
                badge_green(
                    theme,
                    format!("Disabled · saves {}", format_mib(vision_avail)),
                )
                .font_family(mono_font())
                .text_size(px(10.)),
            );
        }
        if active_vision && let Some(bytes) = self.model.mmproj_size_bytes {
            title_row = title_row.child(
                badge_amber(theme, format_bytes(bytes))
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        }

        let subtitle = match self.config.mmproj_path.as_deref() {
            Some(p) => file_name_only(Some(p)),
            None => "No paired mmproj file detected — disable to save VRAM or browse to attach one"
                .to_string(),
        };

        let this_browse = cx.entity();
        let this_toggle = cx.entity();
        let this_offload = cx.entity();

        let mut card = shell.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .min_w_0()
                        .child(icon_svg(
                            if active_vision { "eye" } else { "eye-off" },
                            px(16.),
                            if active_vision {
                                theme.signal_amber
                            } else {
                                theme.label_tertiary
                            },
                        ))
                        .child(
                            div().min_w_0().child(title_row).child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .truncate()
                                    .child(subtitle),
                            ),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .flex_shrink_0()
                        .when(!is_remote, |r| {
                            r.child(
                                btn_secondary(theme, "mmproj-browse", "Browse", false)
                                    .h(px(28.))
                                    .px(px(10.))
                                    .text_size(px(11.))
                                    .child(icon_svg("folder-open", px(12.), theme.label_primary))
                                    .on_click(move |_, _, cx| {
                                        this_browse
                                            .update(cx, |modal, cx| modal.handle_browse_mmproj(cx));
                                    }),
                            )
                        })
                        .child(
                            toggle_switch(
                                theme,
                                "mmproj-enable-toggle",
                                self.config.enable_vision && self.config.mmproj_path.is_some(),
                                ToggleColor::Accent,
                                ToggleSize::Md,
                                false,
                            )
                            .on_click(move |_, _, cx| {
                                this_toggle.update(cx, |modal, cx| {
                                    let on = modal.config.enable_vision
                                        && modal.config.mmproj_path.is_some();
                                    if !on {
                                        modal.config.enable_vision = true;
                                        if modal.config.mmproj_path.is_none() {
                                            modal.config.mmproj_path =
                                                modal.model.mmproj_path.clone();
                                        }
                                    } else {
                                        modal.config.enable_vision = false;
                                    }
                                    modal.on_config_mutated(true, cx);
                                });
                            }),
                        ),
                ),
        );

        if self.config.enable_vision && self.config.mmproj_path.is_some() {
            card = card.child(
                div()
                    .pt(px(8.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .child(toggle_row(
                        theme,
                        "mmproj-offload-toggle",
                        "Offload Vision Projector to GPU (off adds --no-mmproj-offload)",
                        self.config.offload_mmproj,
                        move |_, _, cx| {
                            this_offload.update(cx, |modal, cx| {
                                modal.config.offload_mmproj = !modal.config.offload_mmproj;
                                modal.on_config_mutated(true, cx);
                            });
                        },
                    )),
            );
        }

        card
    }

    fn render_ple_card(
        &self,
        theme: &BibuTheme,
        is_remote: bool,
        has_ple_flag: bool,
        embedded_ple_bytes: u64,
        cx: &Context<Self>,
    ) -> Div {
        let missing_ple = has_ple_flag && embedded_ple_bytes == 0 && self.config.ple_path.is_none();
        let ple_size_label = self
            .estimate
            .as_ref()
            .filter(|e| e.ple_available_mib > 0.5)
            .map(|e| format_mib(e.ple_available_mib))
            .or_else(|| {
                if self.config.ple_path.is_some() && self.config.ple_path == self.model.ple_path {
                    self.model.ple_size_bytes.map(format_bytes)
                } else {
                    None
                }
            });

        let shell = if missing_ple {
            div()
                .rounded(px(12.))
                .border_1()
                .border_color(theme.signal_amber_border)
                .bg(theme.signal_amber_soft)
                .p(px(16.))
        } else if self.config.ple_path.is_some() {
            div()
                .rounded(px(12.))
                .border_1()
                .border_color(theme.accent_border)
                .bg(theme.accent_soft)
                .p(px(16.))
        } else {
            card_inset(theme).p(px(16.))
        };

        let mut title_row = div().flex().flex_wrap().items_center().gap(px(8.)).child(
            div()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child("N-gram / PLE Table (--ple)"),
        );
        if let Some(sz) = ple_size_label {
            title_row = title_row.child(
                badge_teal(theme, sz)
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        }
        if missing_ple {
            title_row = title_row.child(badge_amber(theme, "Missing").text_size(px(10.)));
        }

        let subtitle = if let Some(p) = self.config.ple_path.as_deref() {
            file_name_only(Some(p))
        } else if embedded_ple_bytes > 0 {
            format!(
                "Embedded in model shards ({}) — browse to override with an external --ple file",
                format_bytes(embedded_ple_bytes)
            )
        } else if missing_ple {
            "External N-gram / PLE file required — browse to select the model's ngram/PLE .gguf file"
                .to_string()
        } else {
            "No external --ple shard attached — browse to attach a separate N-gram / PLE GGUF file"
                .to_string()
        };

        let this_browse = cx.entity();
        let this_clear = cx.entity();

        shell.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .min_w_0()
                        .child(icon_svg(
                            "database",
                            px(16.),
                            if missing_ple {
                                theme.signal_amber
                            } else if self.config.ple_path.is_some() {
                                theme.accent_text
                            } else {
                                theme.label_tertiary
                            },
                        ))
                        .child(
                            div().min_w_0().child(title_row).child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .truncate()
                                    .child(subtitle),
                            ),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .flex_shrink_0()
                        .when(!is_remote, |r| {
                            r.child(
                                btn_secondary(theme, "ple-browse", "Browse", false)
                                    .h(px(28.))
                                    .px(px(10.))
                                    .text_size(px(11.))
                                    .child(icon_svg("folder-open", px(12.), theme.label_primary))
                                    .on_click(move |_, _, cx| {
                                        this_browse
                                            .update(cx, |modal, cx| modal.handle_browse_ple(cx));
                                    }),
                            )
                        })
                        .when(self.config.ple_path.is_some(), |r| {
                            r.child(
                                btn_secondary(theme, "ple-clear", "", false)
                                    .size(px(28.))
                                    .px(px(0.))
                                    .child(icon_svg("x", px(14.), theme.label_secondary))
                                    .on_click(move |_, _, cx| {
                                        this_clear.update(cx, |modal, cx| {
                                            modal.config.ple_path = None;
                                            modal.on_config_mutated(true, cx);
                                        });
                                    }),
                            )
                        }),
                ),
        )
    }

    fn render_reasoning_block(&self, theme: &BibuTheme, cx: &Context<Self>) -> impl IntoElement {
        let this_patch = cx.entity();
        let this_browse = cx.entity();
        let this_preview = cx.entity();
        let this_clear = cx.entity();
        let props = ReasoningSectionProps {
            model: &self.model,
            config: &self.config,
            is_remote: self.remote_peer.is_some(),
            template_preview_open: self.template_preview_open,
            template_file_preview: self.template_file_preview.as_deref(),
            template_preview_error: self.template_preview_error.as_deref(),
            template_override_input: &self.template_override_input,
            budget_input: &self.budget_input,
            budget_message_input: &self.budget_message_input,
            open_select: self.open_select.as_deref(),
            on_patch: Arc::new(move |next, window, cx| {
                this_patch.update(cx, |modal, cx| {
                    modal.apply_external_config(next, window, cx)
                });
            }),
            on_browse_template: Arc::new(move |_, cx| {
                this_browse.update(cx, |modal, cx| modal.handle_browse_template(cx));
            }),
            on_toggle_preview: Arc::new(move |_, cx| {
                this_preview.update(cx, |modal, cx| {
                    modal.template_preview_open = !modal.template_preview_open;
                    modal.last_preview_template_path = None;
                    modal.refresh_template_preview(cx);
                    cx.notify();
                });
            }),
            on_clear_template: Arc::new(move |_, cx| {
                this_clear.update(cx, |modal, cx| {
                    modal.config.chat_template_file = None;
                    modal.template_preview_open = false;
                    modal.template_file_preview = None;
                    modal.template_preview_error = None;
                    modal.last_preview_template_path = None;
                    modal.on_config_mutated(true, cx);
                });
            }),
            on_set_open_select: self.set_open_select_action(cx),
        };
        render_reasoning_section(theme, &props)
    }

    fn render_llama_advanced(
        &mut self,
        theme: &BibuTheme,
        runtimes: &[RuntimeChoice],
        max_layers: u32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let llama_rts: Vec<RuntimeChoice> = runtimes
            .iter()
            .filter(|r| !is_strata_rt(r) && !is_basalt_rt(r) && !is_vllm_rt(r))
            .cloned()
            .collect();
        let mut rt_options = vec!["Active Default Runtime".to_string()];
        for r in &llama_rts {
            rt_options.push(format!("{} ({})", r.tag, r.backend));
        }
        let rt_selected = match self.config.runtime_id.as_deref() {
            None => Some(0),
            Some(id) => llama_rts.iter().position(|r| r.id == id).map(|i| i + 1),
        };
        let rt_ids: Vec<String> = llama_rts.iter().map(|r| r.id.clone()).collect();

        let rope_labels = vec![
            "Auto".to_string(),
            "None".to_string(),
            "Linear".to_string(),
            "YaRN".to_string(),
        ];
        let rope_idx = match self.config.rope_scaling {
            None => Some(0),
            Some(RopeScalingType::None) => Some(1),
            Some(RopeScalingType::Linear) => Some(2),
            Some(RopeScalingType::Yarn) => Some(3),
        };

        let split_labels = vec![
            "Default (layer)".to_string(),
            "None (Single GPU)".to_string(),
            "Layer".to_string(),
            "Row".to_string(),
            "Tensor (Experimental)".to_string(),
        ];
        let split_idx = match self.config.split_mode {
            None => Some(0),
            Some(SplitMode::None) => Some(1),
            Some(SplitMode::Layer) => Some(2),
            Some(SplitMode::Row) => Some(3),
            Some(SplitMode::Tensor) => Some(4),
        };

        let this_mmap = cx.entity();
        let this_mlock = cx.entity();
        let this_dio = cx.entity();
        let this_emb = cx.entity();

        let mut card = card_inset(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(icon_svg("cpu", px(16.), theme.accent_text))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("Advanced Engine, Memory, RoPE & Raw CLI Controls"),
                    ),
            )
            .child(
                div()
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(self.render_select_row(
                        theme,
                        "llama-runtime-override",
                        "Runtime Override",
                        rt_options,
                        rt_selected,
                        176.0,
                        move |modal, idx, _, cx| {
                            modal.config.runtime_id =
                                idx.checked_sub(1).and_then(|i| rt_ids.get(i).cloned());
                            modal.discover_flags_if_needed(cx);
                            modal.on_config_mutated(true, cx);
                        },
                        cx,
                    ))
                    .child(labeled_text_input(
                        theme,
                        "Model Alias (--alias)",
                        176.0,
                        &self.model_alias_input,
                        true,
                    ))
                    .child(toggle_row(
                        theme,
                        "llama-mmap",
                        "Try mmap()",
                        self.config.use_mmap,
                        move |_, _, cx| {
                            this_mmap.update(cx, |modal, cx| {
                                modal.config.use_mmap = !modal.config.use_mmap;
                                modal.on_config_mutated(true, cx);
                            });
                        },
                    ))
                    .child(toggle_row(
                        theme,
                        "llama-mlock",
                        "Keep Model in RAM (--mlock)",
                        self.config.use_mlock,
                        move |_, _, cx| {
                            this_mlock.update(cx, |modal, cx| {
                                modal.config.use_mlock = !modal.config.use_mlock;
                                modal.on_config_mutated(true, cx);
                            });
                        },
                    ))
                    .child(toggle_row(
                        theme,
                        "llama-direct-io",
                        "Direct I/O (--direct-io)",
                        self.config.direct_io,
                        move |_, _, cx| {
                            this_dio.update(cx, |modal, cx| {
                                modal.config.direct_io = !modal.config.direct_io;
                                modal.on_config_mutated(true, cx);
                            });
                        },
                    ))
                    .child(toggle_row(
                        theme,
                        "llama-embeddings",
                        "Embeddings Mode (--embeddings)",
                        self.config.embeddings,
                        move |_, _, cx| {
                            this_emb.update(cx, |modal, cx| {
                                modal.config.embeddings = !modal.config.embeddings;
                                modal.on_config_mutated(true, cx);
                            });
                        },
                    )),
            )
            .child(
                div()
                    .pt(px(8.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(self.render_select_row(
                        theme,
                        "llama-rope-scaling",
                        "RoPE Scaling",
                        rope_labels,
                        rope_idx,
                        144.0,
                        |modal, idx, _, cx| {
                            modal.config.rope_scaling = match idx {
                                0 => None,
                                1 => Some(RopeScalingType::None),
                                2 => Some(RopeScalingType::Linear),
                                _ => Some(RopeScalingType::Yarn),
                            };
                            modal.on_config_mutated(true, cx);
                        },
                        cx,
                    ))
                    .child(number_field(
                        theme,
                        "llama-seed",
                        "Seed (-s)",
                        &self.seed_input,
                    ))
                    .child(float_field(
                        theme,
                        "llama-rope-base",
                        "RoPE Freq Base (--rope-freq-base)",
                        &self.rope_freq_base_input,
                    ))
                    .child(float_field(
                        theme,
                        "llama-rope-scale",
                        "RoPE Freq Scale (--rope-freq-scale)",
                        &self.rope_freq_scale_input,
                    ))
                    .child(float_field(
                        theme,
                        "llama-yarn-ext",
                        "YaRN Ext Factor (--yarn-ext-factor)",
                        &self.yarn_ext_input,
                    ))
                    .child(float_field(
                        theme,
                        "llama-yarn-attn",
                        "YaRN Attn Factor (--yarn-attn-factor)",
                        &self.yarn_attn_input,
                    ))
                    .child(float_field(
                        theme,
                        "llama-yarn-beta-fast",
                        "YaRN Beta Fast (--yarn-beta-fast)",
                        &self.yarn_beta_fast_input,
                    ))
                    .child(float_field(
                        theme,
                        "llama-yarn-beta-slow",
                        "YaRN Beta Slow (--yarn-beta-slow)",
                        &self.yarn_beta_slow_input,
                    )),
            )
            .child(
                div()
                    .pt(px(8.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(self.render_select_row(
                        theme,
                        "llama-split-mode",
                        "Multi-GPU Split Mode (-sm)",
                        split_labels,
                        split_idx,
                        168.0,
                        |modal, idx, _, cx| {
                            modal.config.split_mode = match idx {
                                0 => None,
                                1 => Some(SplitMode::None),
                                2 => Some(SplitMode::Layer),
                                3 => Some(SplitMode::Row),
                                _ => Some(SplitMode::Tensor),
                            };
                            modal.on_config_mutated(true, cx);
                        },
                        cx,
                    ))
                    .child(labeled_text_input(
                        theme,
                        "Tensor Split (-ts)",
                        112.0,
                        &self.tensor_split_input,
                        true,
                    ))
                    .child(number_field(
                        theme,
                        "llama-main-gpu",
                        "Main GPU Index (-mg)",
                        &self.main_gpu_input,
                    ))
                    .child(labeled_text_input(
                        theme,
                        "Offload Devices (-dev)",
                        160.0,
                        &self.devices_input,
                        true,
                    )),
            );

        // Custom Tensor Overrides (-ot) for non-MoE models
        if !self.model.is_moe {
            let is_custom = matches!(self.config.moe_offload, MoeOffloadMode::CustomOverrides(_));
            let this_toggle_ot = cx.entity();
            let mut ot_block = div()
                .pt(px(8.))
                .border_t_1()
                .border_color(theme.border_hairline)
                .flex()
                .flex_col()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.label_primary)
                                .child("Custom Tensor Overrides (-ot)"),
                        )
                        .child(
                            div()
                                .id("non-moe-ot-toggle")
                                .text_size(px(11.))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(if is_custom {
                                    theme.label_secondary
                                } else {
                                    theme.accent_text
                                })
                                .cursor_pointer()
                                .child(if is_custom {
                                    "Clear Overrides"
                                } else {
                                    "+ Add Override Rule"
                                })
                                .on_click(move |_, window, cx| {
                                    this_toggle_ot.update(cx, |modal, cx| {
                                        if matches!(
                                            modal.config.moe_offload,
                                            MoeOffloadMode::CustomOverrides(_)
                                        ) {
                                            modal.config.moe_offload = MoeOffloadMode::FullGpu;
                                        } else {
                                            modal.config.moe_offload =
                                                MoeOffloadMode::CustomOverrides(vec![
                                                    TensorOverride {
                                                        pattern: r"blk\.\d+\.ffn_.*_exps\.weight"
                                                            .to_string(),
                                                        buffer: "CPU".to_string(),
                                                    },
                                                ]);
                                            modal.config.gpu_layers = Some(max_layers);
                                        }
                                        modal.sync_widgets_from_config(window, cx);
                                        modal.on_config_mutated(true, cx);
                                    });
                                }),
                        ),
                );
            if let MoeOffloadMode::CustomOverrides(rules) = &self.config.moe_offload {
                let this_fit = cx.entity();
                let this_rm = cx.entity();
                let this_add = cx.entity();
                let this_patch = cx.entity();
                let moe_props = MoeOffloadSectionProps {
                    config: &self.config,
                    max_layers,
                    max_moe_layers: self.max_moe_layers(),
                    recommended_n_cpu_moe: None,
                    expert_count_input: &self.moe_expert_count_input,
                    expert_slider: &self.moe_expert_slider,
                    override_pattern_inputs: &self.moe_override_pattern_inputs,
                    override_buffer_inputs: &self.moe_override_buffer_inputs,
                    on_auto_fit_moe: Arc::new(move |_, cx| {
                        this_fit.update(cx, |modal, cx| modal.handle_auto_fit_moe(cx));
                    }),
                    on_remove_override: Arc::new(move |idx, window, cx| {
                        this_rm.update(cx, |modal, cx| {
                            if let MoeOffloadMode::CustomOverrides(list) =
                                &mut modal.config.moe_offload
                                && idx < list.len()
                            {
                                list.remove(idx);
                                modal.sync_moe_override_inputs(window, cx);
                                modal.on_config_mutated(true, cx);
                            }
                        });
                    }),
                    on_add_override: Arc::new(move |window, cx| {
                        this_add.update(cx, |modal, cx| {
                            if let MoeOffloadMode::CustomOverrides(list) =
                                &mut modal.config.moe_offload
                            {
                                list.push(TensorOverride {
                                    pattern: String::new(),
                                    buffer: "CPU".to_string(),
                                });
                                modal.sync_moe_override_inputs(window, cx);
                                modal.on_config_mutated(true, cx);
                            }
                        });
                    }),
                    on_patch: Arc::new(move |next, window, cx| {
                        this_patch.update(cx, |modal, cx| {
                            modal.apply_external_config(next, window, cx)
                        });
                    }),
                };
                ot_block = ot_block.child(tensor_overrides_editor(theme, &moe_props, rules));
            }
            card = card.child(ot_block);
        }

        // Full llama.cpp flags catalog
        self.ensure_flags_panel(RuntimeEngine::LlamaCpp, window, cx);
        if let Some(panel) = &self.flags_panel {
            card = card.child(panel.clone());
        }

        card.child(
            div()
                .pt(px(8.))
                .border_t_1()
                .border_color(theme.border_hairline)
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(
                    div()
                        .text_color(theme.label_secondary)
                        .child("Extra Raw CLI Arguments (Day-1 Escape Hatch)"),
                )
                .child(styled_input(&self.extra_args_input, theme).font_family(mono_font())),
        )
    }

    // -- CLI Command Preview / Manual Override ----------------------------------

    fn render_cli_preview(
        &self,
        theme: &BibuTheme,
        is_vllm: bool,
        is_basalt: bool,
        is_strata: bool,
        cx: &Context<Self>,
    ) -> Div {
        let is_manual = self.config.custom_cli_args.is_some();
        let is_remote = self.remote_peer.is_some();
        let title = if is_manual {
            format!(
                "Manual {} Launch Arguments",
                if is_vllm {
                    "vllm serve (Docker)"
                } else if is_basalt {
                    "basalt serve"
                } else if is_strata {
                    "strata launch"
                } else {
                    "llama-server"
                }
            )
        } else {
            format!(
                "Generated {} Command Preview",
                if is_vllm {
                    "docker run vLLM"
                } else if is_basalt {
                    "basalt serve"
                } else if is_strata {
                    "strata launch"
                } else {
                    "llama-server"
                }
            )
        };

        let this_reset = cx.entity();
        let this_edit = cx.entity();
        let this_copy = cx.entity();

        let actions = div()
            .flex()
            .items_center()
            .gap(px(12.))
            .when(!is_remote, |row| {
                if is_manual {
                    row.child(
                        div()
                            .id("cli-reset-auto")
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .text_size(px(11.))
                            .text_color(c_hex(0xff9f0a))
                            .cursor_pointer()
                            .hover(|s| s.text_color(c_hex(0xffffff)))
                            .child(icon_svg("rotate-ccw", px(12.), c_hex(0xff9f0a)))
                            .child("Reset to auto")
                            .on_click(move |_, _, cx| {
                                this_reset.update(cx, |modal, cx| {
                                    modal.config.custom_cli_args = None;
                                    modal.on_config_mutated(false, cx);
                                });
                            }),
                    )
                } else {
                    row.child(
                        div()
                            .id("cli-edit-manual")
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .text_size(px(11.))
                            .text_color(c_hex(0x409cff))
                            .cursor_pointer()
                            .hover(|s| s.text_color(c_hex(0xffffff)))
                            .child(icon_svg("pencil", px(12.), c_hex(0x409cff)))
                            .child("Edit manually")
                            .on_click(move |_, _, cx| {
                                this_edit.update(cx, |modal, cx| {
                                    modal.handle_edit_cli_manually(cx);
                                });
                            }),
                    )
                }
            })
            .child(
                div()
                    .id("cli-copy")
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(11.))
                    .text_color(if self.copied_cli {
                        c_hex(0x30d158)
                    } else {
                        c_hex(0xa1a1a6)
                    })
                    .cursor_pointer()
                    .hover(|s| s.text_color(c_hex(0xffffff)))
                    .child(icon_svg(
                        if self.copied_cli { "check" } else { "copy" },
                        px(12.),
                        if self.copied_cli {
                            c_hex(0x30d158)
                        } else {
                            c_hex(0xa1a1a6)
                        },
                    ))
                    .child(if self.copied_cli {
                        "Copied"
                    } else {
                        "Copy CLI"
                    })
                    .on_click(move |_, _, cx| {
                        this_copy.update(cx, |modal, cx| modal.handle_copy_cli(cx));
                    }),
            );

        let content: AnyElement = if is_manual {
            div()
                .flex()
                .flex_col()
                .gap(px(6.))
                .child(
                    div()
                        .w_full()
                        .p(px(8.))
                        .rounded(px(8.))
                        .bg(c_rgba(0, 0, 0, 0.3))
                        .border_1()
                        .border_color(c_rgba(255, 255, 255, 0.15))
                        .text_size(px(11.))
                        .font_family(mono_font())
                        .text_color(c_hex(0xe5e5ea))
                        .child(Textarea::new(&self.custom_cli_textarea).appearance(false).w_full()),
                )
                .child(
                    div()
                        .text_size(px(10.))
                        .text_color(c_hex(0x8e8e93))
                        .child("Manual arguments override the generated flags above (--host and --port remain managed by BibuLM)."),
                )
                .into_any_element()
        } else {
            div()
                .id("cli-preview-text")
                .w_full()
                .min_w(px(0.))
                .font_family(mono_font())
                .text_size(px(11.))
                .line_height(px(16.))
                .text_color(c_hex(0xe5e5ea))
                .child(self.cli_preview.clone())
                .into_any_element()
        };

        div()
            .flex_shrink_0()
            .rounded(px(12.))
            .bg(theme.bg_terminal)
            .border_1()
            .border_color(theme.border_hairline)
            .p(px(12.))
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .text_size(px(11.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(c_hex(0xa1a1a6))
                            .child(icon_svg("terminal", px(14.), c_hex(0x409cff)))
                            .child(title)
                            .when(is_manual, |row| {
                                row.child(
                                    badge_amber(theme, "Manual Override")
                                        .text_size(px(10.))
                                        .py(px(0.))
                                        .px(px(6.)),
                                )
                            }),
                    )
                    .child(actions),
            )
            .child(content)
    }
}

impl Render for LoadConfigModal {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.pending_sync {
            self.pending_sync = false;
            self.sync_widgets_from_config(window, cx);
        }

        let theme = BibuTheme::for_appearance(window.appearance());
        let runtimes = self.effective_runtimes();
        let (is_vllm, is_basalt, is_strata, vllm_missing, basalt_missing, strata_missing) =
            self.engine_flags();
        let is_vllm_m = is_vllm_model(&self.model);
        let is_basalt_m = is_basalt_model(&self.model);
        let strata_recommended = is_strata_recommended(&self.model);
        let has_strata_rt = runtimes.iter().any(is_strata_rt);
        let blocked_by_guardrail = self.is_blocked_by_guardrail();
        let load_disabled =
            blocked_by_guardrail || strata_missing || basalt_missing || vllm_missing;
        let max_ctx = self.max_ctx();
        let max_layers = self.max_layers();
        let max_moe_layers = self.max_moe_layers();
        let is_remote = self.remote_peer.is_some();

        // -- Header -------------------------------------------------------------
        let mut subtitle_parts = vec![
            self.model.architecture.clone().unwrap_or_else(|| {
                if is_vllm_m {
                    "Safetensors".to_string()
                } else if is_basalt_m {
                    "BASALT".to_string()
                } else {
                    "GGUF".to_string()
                }
            }),
            self.model
                .quantization
                .clone()
                .unwrap_or_else(|| "BF16 / Native".to_string()),
        ];
        if self.model.is_moe {
            let e = self
                .model
                .expert_count
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".to_string());
            let a = self
                .model
                .expert_used_count
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".to_string());
            subtitle_parts.push(format!("MoE ({e}E / {a}A)"));
        }
        if self.model.has_mtp {
            subtitle_parts.push(format!("MTP ({}L)", self.model.mtp_layer_count.max(1)));
        }
        if self.model.supports_vision {
            subtitle_parts.push("Vision".to_string());
        }
        if self
            .model
            .gguf
            .as_ref()
            .is_some_and(|g| g.has_per_layer_embd)
            || self.config.ple_path.is_some()
        {
            subtitle_parts.push("PLE".to_string());
        }
        if let Some(peer) = &self.remote_peer
            && !peer.gpu_summary.is_empty()
        {
            subtitle_parts.push(peer.gpu_summary.clone());
        }

        let this_close_left = cx.entity();
        let header = div()
            .px(px(20.))
            .py(px(14.))
            .bg(theme.bg_surface)
            .border_b_1()
            .border_color(theme.border_hairline)
            .flex()
            .items_center()
            .justify_between()
            .flex_shrink_0()
            .child(
                btn_ghost(&theme, "load-modal-back")
                    .size(px(32.))
                    .child(icon_svg("chevron-left", px(18.), theme.label_secondary))
                    .on_click(move |_, _, cx| {
                        this_close_left.update(cx, |_, cx| cx.emit(LoadConfigModalEvent::Cancel));
                    }),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .px(px(12.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_center()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_size(px(14.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .truncate()
                                    .child(self.model.display_name.clone()),
                            )
                            .when_some(self.remote_peer.as_ref(), |row, peer| {
                                row.child(
                                    badge_accent(&theme, format!("Remote · {}", peer.device_name))
                                        .text_size(px(10.))
                                        .child(icon_svg("link-2", px(12.), theme.accent_text)),
                                )
                            }),
                    )
                    .child(
                        div()
                            .mt(px(2.))
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .truncate()
                            .child(subtitle_parts.join(" • ")),
                    ),
            )
            .child(div().w(px(32.)).flex_shrink_0());

        // -- Sticky Memory Preview Card -----------------------------------------
        let this_force = cx.entity();
        let this_reset = cx.entity();
        let mem_props = MemoryPreviewCardProps {
            estimate: self.estimate.as_ref(),
            config: &self.config,
            is_basalt,
            is_vllm,
            is_strata,
            guardrail_level: self.effective_guardrail(),
            limit_dedicated_vram: self.effective_limit_dedicated_vram(),
            force_override: self.force_override,
            resetting_vram_avg: self.resetting_vram_avg,
            is_remote,
            on_force_override_change: Arc::new(move |val, _, cx| {
                this_force.update(cx, |modal, cx| {
                    modal.force_override = val;
                    cx.notify();
                });
            }),
            on_reset_vram_avg: Arc::new(move |_, cx| {
                this_reset.update(cx, |modal, cx| modal.handle_reset_vram_avg(cx));
            }),
        };
        let memory_card = div()
            .flex_shrink_0()
            .child(render_memory_preview_card(&theme, &mem_props));

        // -- Scrollable Body ----------------------------------------------------
        let mut body_inner = div()
            .w_full()
            .flex()
            .flex_col()
            .gap(px(16.))
            .flex_shrink_0();

        if !is_basalt_m && !is_vllm_m {
            body_inner = body_inner.child(self.render_engine_switcher(
                &theme,
                is_strata,
                strata_recommended,
                cx,
            ));
        }

        if strata_recommended && !has_strata_rt && !is_strata {
            body_inner = body_inner.child(notice_green(
                &theme,
                "Ce modèle MoE est supporté par Strata. Installe ou détecte Strata dans l'onglet Runtime pour obtenir de meilleures performances VRAM + RAM.",
            ));
        }
        if vllm_missing {
            body_inner = body_inner.child(notice_amber(
                &theme,
                "No vLLM Docker runtime is registered yet. Open the Runtime tab and select or register a vLLM (Docker) image (e.g. vllm/vllm-openai:qwen4 or latest).",
            ));
        }
        if basalt_missing {
            body_inner = body_inner.child(notice_amber(
                &theme,
                "No Basalt runtime is installed yet. Open the Runtime tab and install Basalt (.basalt · sm120/121) before loading this model.",
            ));
        }
        if strata_missing {
            body_inner = body_inner.child(notice_amber(
                &theme,
                "No Strata runtime is registered yet. Open the Runtime → Strata tab to install or detect the Strata CLI before loading with Strata.",
            ));
        }
        if is_strata && !strata_recommended {
            body_inner = body_inner.child(notice_amber(
                &theme,
                "Strata is specialized for supported MoE architectures (Qwen MoE, DeepSeek MoE, Inkling, Ornith, Hy4 Flash) and may reject dense or unsupported GGUF models.",
            ));
        }

        let engine_body = if is_vllm {
            self.render_vllm_body(&theme, &runtimes, max_ctx, window, cx)
        } else if is_basalt {
            self.render_basalt_body(&theme, &runtimes, max_ctx, cx)
        } else if is_strata {
            self.render_strata_body(&theme, &runtimes, max_ctx, cx)
        } else {
            self.render_llama_body(
                &theme,
                &runtimes,
                max_ctx,
                max_layers,
                max_moe_layers,
                window,
                cx,
            )
        };
        body_inner = body_inner
            .child(engine_body)
            .child(self.render_cli_preview(&theme, is_vllm, is_basalt, is_strata, cx));

        let scroll_body = div()
            .id("load-config-scroll-body")
            .flex_1()
            .min_h(px(0.))
            .overflow_y_scroll()
            .px(px(20.))
            .py(px(16.))
            .bg(theme.bg_surface)
            .text_size(px(12.))
            .child(body_inner);

        // -- Footer -------------------------------------------------------------
        let this_rem = cx.entity();
        let this_adv = cx.entity();
        let this_cancel = cx.entity();
        let this_confirm = cx.entity();
        let flags_count = self.config.cli_flags.len();
        let remember_label = match &self.remote_peer {
            Some(peer) => format!("Remember settings on {} for ", peer.device_name),
            None => "Remember settings for ".to_string(),
        };
        let load_label = if let Some(peer) = &self.remote_peer {
            let verb = if self
                .remote_inspect
                .as_ref()
                .is_some_and(|i| i.active_load_config.is_some())
            {
                "Reload"
            } else {
                "Load"
            };
            format!("{verb} on {}", peer.device_name)
        } else if is_strata {
            "Load with Strata".to_string()
        } else if is_vllm {
            "Load with vLLM".to_string()
        } else if is_basalt {
            "Load with Basalt".to_string()
        } else {
            "Load with llama.cpp".to_string()
        };

        let footer = div()
            .px(px(20.))
            .py(px(14.))
            .bg(theme.bg_surface_inset)
            .border_t_1()
            .border_color(theme.border_hairline)
            .flex()
            .items_center()
            .justify_between()
            .gap(px(16.))
            .flex_shrink_0()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .id("remember-preset-row")
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(8.))
                            .text_size(px(12.))
                            .text_color(theme.label_primary)
                            .cursor_pointer()
                            .child(checkbox_accent(
                                &theme,
                                "remember-preset-box",
                                self.remember_preset,
                            ))
                            .child(remember_label)
                            .child(
                                badge(&theme, self.model.id.clone())
                                    .font_family(mono_font())
                                    .text_size(px(11.))
                                    .py(px(0.))
                                    .px(px(6.)),
                            )
                            .on_click(move |_, _, cx| {
                                this_rem.update(cx, |modal, cx| {
                                    modal.remember_preset = !modal.remember_preset;
                                    cx.notify();
                                });
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .text_size(px(12.))
                            .text_color(theme.label_secondary)
                            .child(
                                toggle_switch(
                                    &theme,
                                    "show-advanced-toggle",
                                    self.show_advanced,
                                    ToggleColor::Accent,
                                    ToggleSize::Sm,
                                    false,
                                )
                                .on_click(move |_, _, cx| {
                                    this_adv.update(cx, |modal, cx| {
                                        modal.show_advanced = !modal.show_advanced;
                                        if modal.show_advanced {
                                            modal.discover_flags_if_needed(cx);
                                        }
                                        cx.notify();
                                    });
                                }),
                            )
                            .child(format!(
                                "Show advanced settings & all {} flags",
                                if is_vllm {
                                    "vLLM"
                                } else if is_strata {
                                    "Strata"
                                } else {
                                    "llama.cpp"
                                }
                            ))
                            .when(flags_count > 0, |row| {
                                row.child(
                                    badge_accent(&theme, format!("{flags_count} flag overrides"))
                                        .font_family(mono_font())
                                        .text_size(px(10.)),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .flex_shrink_0()
                    .child(
                        btn_secondary(&theme, "load-modal-cancel", "Cancel", false)
                            .h(px(36.))
                            .px(px(16.))
                            .on_click(move |_, _, cx| {
                                this_cancel
                                    .update(cx, |_, cx| cx.emit(LoadConfigModalEvent::Cancel));
                            }),
                    )
                    .child(
                        btn_primary(&theme, "load-modal-confirm", load_label, load_disabled)
                            .h(px(36.))
                            .px(px(16.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .opacity(0.85)
                                    .font_family(mono_font())
                                    .child("⌃↵"),
                            )
                            .when(!load_disabled, |btn| {
                                btn.on_click(move |_, _, cx| {
                                    this_confirm.update(cx, |modal, cx| {
                                        cx.emit(LoadConfigModalEvent::ConfirmLoad {
                                            config: modal.config.clone(),
                                            remember: modal.remember_preset,
                                            force_override: modal.force_override,
                                        });
                                    });
                                })
                            }),
                    ),
            );

        // -- Modal shell with keyboard shortcuts (Esc / Ctrl+Enter) -------------
        let max_modal_h = (window.viewport_size().height * 0.92).max(px(560.));
        let this_keys = cx.entity();
        modal_backdrop()
            .track_focus(&self.focus_handle)
            .on_key_down(move |event: &KeyDownEvent, _window, cx| {
                let key = event.keystroke.key.as_str();
                if key == "escape" {
                    this_keys.update(cx, |_, cx| cx.emit(LoadConfigModalEvent::Cancel));
                } else if key == "enter" && event.keystroke.modifiers.control && !load_disabled {
                    this_keys.update(cx, |modal, cx| {
                        cx.emit(LoadConfigModalEvent::ConfirmLoad {
                            config: modal.config.clone(),
                            remember: modal.remember_preset,
                            force_override: modal.force_override,
                        });
                    });
                }
            })
            .child(
                sheet_container(&theme)
                    .w(px(840.))
                    .max_w_full()
                    .max_h(max_modal_h)
                    .when(
                        !is_strata || self.show_advanced || is_vllm || is_basalt,
                        |s| s.h(max_modal_h),
                    )
                    .flex()
                    .flex_col()
                    .child(header)
                    .child(memory_card)
                    .child(scroll_body)
                    .child(footer),
            )
    }
}

// -- Local UI helpers -----------------------------------------------------------

fn subscribe_input(
    subs: &mut Vec<Subscription>,
    input: &Entity<InputState>,
    window: &mut Window,
    cx: &mut Context<LoadConfigModal>,
    apply: impl Fn(&mut LoadConfigModal, String) + 'static,
) {
    let target = input.clone();
    subs.push(
        cx.subscribe_in(&target, window, move |this, entity, event, _w, cx| {
            if matches!(event, InputEvent::Change) && !this.suppress_widget_events {
                let val = input_value(entity, cx);
                apply(this, val);
                this.on_config_mutated(true, cx);
            }
        }),
    );
}

fn toggle_row(
    theme: &BibuTheme,
    id: &'static str,
    label: &'static str,
    checked: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .child(
            div()
                .min_w_0()
                .truncate()
                .text_color(theme.label_secondary)
                .child(label),
        )
        .child(
            toggle_switch(
                theme,
                id,
                checked,
                ToggleColor::Accent,
                ToggleSize::Md,
                false,
            )
            .on_click(on_click),
        )
}

fn labeled_text_input(
    theme: &BibuTheme,
    label: &'static str,
    width_px: f32,
    input: &Entity<InputState>,
    mono: bool,
) -> Div {
    let mut box_div = div()
        .w(px(width_px))
        .h(px(28.))
        .px(px(6.))
        .flex()
        .items_center()
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(12.))
        .text_color(theme.label_primary)
        .flex_shrink_0();
    if mono {
        box_div = box_div.font_family(mono_font());
    }
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .child(
            div()
                .min_w_0()
                .truncate()
                .text_color(theme.label_secondary)
                .child(label),
        )
        .child(box_div.child(Input::new(input).appearance(false).w_full()))
}

fn notice_amber(theme: &BibuTheme, msg: &'static str) -> Div {
    div()
        .rounded(px(12.))
        .bg(theme.signal_amber_soft)
        .border_1()
        .border_color(theme.signal_amber_border)
        .px(px(14.))
        .py(px(10.))
        .text_size(px(12.))
        .text_color(theme.signal_amber)
        .child(msg)
}

fn notice_green(theme: &BibuTheme, msg: &'static str) -> Div {
    div()
        .rounded(px(12.))
        .bg(theme.signal_green_soft)
        .border_1()
        .border_color(theme.signal_green_border)
        .px(px(14.))
        .py(px(8.))
        .text_size(px(11.))
        .text_color(theme.signal_green)
        .child(msg)
}

fn opt_to_str<T: ToString>(v: Option<T>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

fn opt_f32_to_str(v: Option<f32>) -> String {
    v.map(|x| {
        if x.fract() == 0.0 {
            format!("{x:.0}")
        } else {
            x.to_string()
        }
    })
    .unwrap_or_default()
}

fn parse_opt_u32(s: &str) -> Option<u32> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        t.parse::<u32>().ok()
    }
}

fn parse_opt_i32(s: &str) -> Option<i32> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        t.parse::<i32>().ok()
    }
}

fn parse_opt_f32(s: &str) -> Option<f32> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        t.parse::<f32>().ok()
    }
}

fn non_empty(s: String) -> Option<String> {
    if s.trim().is_empty() { None } else { Some(s) }
}

fn resolve_engine_flags(
    model: &LocalModelEntry,
    config: &LoadConfig,
    selected: Option<&RuntimeChoice>,
    runtimes: &[RuntimeChoice],
) -> (bool, bool, bool, bool, bool, bool) {
    let is_vllm_m = is_vllm_model(model);
    let is_basalt_m = is_basalt_model(model);
    let explicit_llama = config.engine.as_deref() == Some("llama.cpp");

    let is_vllm = is_vllm_m
        || config.engine.as_deref() == Some("vllm")
        || (!explicit_llama && selected.is_some_and(is_vllm_rt));
    let is_basalt =
        !is_vllm && (is_basalt_m || (!explicit_llama && selected.is_some_and(is_basalt_rt)));
    let is_strata = !is_vllm
        && !is_basalt
        && !explicit_llama
        && (config.engine.as_deref() == Some("strata") || selected.is_some_and(is_strata_rt));

    let vllm_missing = is_vllm_m && !runtimes.iter().any(is_vllm_rt);
    let basalt_missing = is_basalt_m && !runtimes.iter().any(is_basalt_rt);
    let strata_missing = is_strata && !runtimes.iter().any(is_strata_rt);
    (
        is_vllm,
        is_basalt,
        is_strata,
        vllm_missing,
        basalt_missing,
        strata_missing,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_runtimes() -> Vec<RuntimeChoice> {
        vec![
            RuntimeChoice {
                id: "b13171-cuda-13.5".into(),
                tag: "b13171".into(),
                backend: "cuda-13.5".into(),
                display_name: "CUDA 13.5 llama.cpp".into(),
                server_exe: "llama-server.exe".into(),
            },
            RuntimeChoice {
                id: "strata-v0.2.34-cli".into(),
                tag: "v0.2.34".into(),
                backend: "strata-cli".into(),
                display_name: "Strata CLI".into(),
                server_exe: "strata.cmd".into(),
            },
        ]
    }

    fn sample_qwen4_model() -> LocalModelEntry {
        LocalModelEntry {
            id: "ista-daslab/qwen4-35b-a3b-gsq-rco-gguf/qwen4-35b-a3b-gsq-rco-iq3_xxs".into(),
            display_name: "Qwen4 35B A3B GSQ-RCO".into(),
            format: "gguf".into(),
            path: std::path::PathBuf::from("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
            source: None,
            shard_count: 2,
            mmproj_path: None,
            mmproj_size_bytes: None,
            ple_path: Some(std::path::PathBuf::from("Qwen4-35B-A3B-ngram-BF16.gguf")),
            ple_size_bytes: Some(40_000_000_000),
            size_bytes: 15_000_000_000,
            architecture: Some("qwen4exp".into()),
            quantization: Some("IQ3_XXS".into()),
            parameter_count: None,
            is_moe: true,
            expert_count: Some(256),
            expert_used_count: Some(8),
            routed_expert_layers: 40,
            has_mtp: true,
            mtp_layer_count: 1,
            mtp_bytes: 0,
            layer_count: Some(40),
            head_count: None,
            head_count_kv: None,
            max_context_length: Some(1_048_576),
            supports_reasoning: true,
            supports_reasoning_effort: false,
            reasoning_effort_levels: Vec::new(),
            supports_enable_thinking: true,
            supports_tools: true,
            supports_vision: false,
            is_embedding: false,
            strata_recommended: true,
            has_chat_template: true,
            chat_template_preview: None,
            gguf: None,
        }
    }

    #[test]
    fn explicit_llama_cpp_overrides_strata_runtime() {
        let model = sample_qwen4_model();
        let runtimes = sample_runtimes();
        let mut cfg = default_load_config_for_model(&model, true, None, &runtimes);
        assert_eq!(cfg.engine.as_deref(), Some("strata"));
        let (_, _, is_strata, _, _, _) =
            resolve_engine_flags(&model, &cfg, Some(&runtimes[1]), &runtimes);
        assert!(is_strata);

        // Switching to llama.cpp must resolve is_strata = false even if selected runtime were stale
        cfg.engine = Some("llama.cpp".into());
        let (is_vllm, is_basalt, is_strata, _, _, _) =
            resolve_engine_flags(&model, &cfg, Some(&runtimes[1]), &runtimes);
        assert!(!is_vllm && !is_basalt && !is_strata);

        // And with llama runtime selected
        cfg.runtime_id = Some(runtimes[0].id.clone());
        let (is_vllm, is_basalt, is_strata, _, _, _) =
            resolve_engine_flags(&model, &cfg, Some(&runtimes[0]), &runtimes);
        assert!(!is_vllm && !is_basalt && !is_strata);
    }

    #[test]
    fn local_qwen4_ple_stays_on_disk_when_present() {
        let model_path = std::path::PathBuf::from(
            r"C:\Users\dimit\AppData\Local\bibulm\Bibulm\data\models\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        );
        let ple_path = std::path::PathBuf::from(
            r"C:\Users\dimit\AppData\Local\bibulm\Bibulm\data\models\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-ngram-BF16.gguf",
        );
        if !model_path.exists() || !ple_path.exists() {
            return;
        }
        let gguf = bibulm_core::parse_gguf_file(&model_path).expect("parse qwen4 gguf");
        let mut cfg = LoadConfig::new(&model_path);
        cfg.ple_path = Some(ple_path);
        cfg.ctx_size = 131072;
        cfg.use_mmap = true;
        cfg.engine = Some("llama.cpp".into());
        let est = bibulm_core::estimate_memory_usage(
            &gguf,
            &cfg,
            14_000.0,
            20_000.0,
            GuardrailLevel::Off,
        );
        eprintln!(
            "llama.cpp PLE: vram={} ram={} disk={} avail={}",
            est.breakdown.ple_vram_mib,
            est.breakdown.ple_ram_mib,
            est.breakdown.ple_disk_mib,
            est.ple_available_mib
        );
        assert_eq!(est.breakdown.ple_vram_mib, 0.0);
        assert_eq!(est.breakdown.ple_ram_mib, 0.0);
        assert!(est.breakdown.ple_disk_mib > 30_000.0);

        cfg.engine = Some("strata".into());
        let est_s = bibulm_core::estimate_memory_usage(
            &gguf,
            &cfg,
            14_000.0,
            20_000.0,
            GuardrailLevel::Off,
        );
        eprintln!(
            "strata PLE: vram={} ram={} disk={} avail={}",
            est_s.breakdown.ple_vram_mib,
            est_s.breakdown.ple_ram_mib,
            est_s.breakdown.ple_disk_mib,
            est_s.ple_available_mib
        );
        assert_eq!(est_s.breakdown.ple_vram_mib, 0.0);
        assert_eq!(est_s.breakdown.ple_ram_mib, 0.0);
    }
}
