//! Core domain types, native GGUF header parser, VRAM/RAM/MoE estimator,
//! load configurations, placement reports, and SQLite persistence shared across all BibuLM crates.

pub mod basalt;
pub mod config;
pub mod db;
pub mod estimator;
pub mod gguf;
pub mod load_params;
pub mod placement;
pub mod safetensors;
pub mod secrets;
pub mod strata;
pub mod vllm;

pub use basalt::{
    BasaltError, BasaltMetadata, basalt_default_kv_format, basalt_supported_kv_formats,
    parse_basalt_file,
};
pub use config::{
    AppSettings, DirectServerEntry, ExternalModelSource, ExternalSourceKind, GuardrailLevel,
    LinkAccessPolicy, LinkConfig, canonical_file_within, canonical_path_within,
    data_dir_settings_default, default_data_dir, discover_external_model_sources,
};
pub use db::{
    ApiTokenRecord, BenchmarkRunRecord, Database, DbError, DownloadRecord, InstalledRuntimeRecord,
    NamedPresetRecord,
};
pub use estimator::{
    FitVerdict, LiveMemoryContext, MemoryEstimate, auto_fit_moe, auto_fit_moe_with_sizes,
    estimate_compute_buffer_mib, estimate_hf_file_fit, estimate_kv_cache_bytes,
    estimate_memory_usage, estimate_memory_usage_with_context, estimate_memory_usage_with_sizes,
    estimate_vision_mib, estimate_vision_mib_from_bytes, is_vllm_load_config,
};
pub use gguf::{
    DraftCompatibilityLevel, DraftCompatibilityReport, GgmlType, GgufError, GgufMetadata,
    TensorMemorySummary, check_draft_compatibility, discover_split_shards,
    infer_quant_from_filename, is_mtp_tensor_name, is_per_layer_embd_tensor_name,
    is_ple_companion_path, is_routed_moe_expert_tensor, is_secondary_split_shard, parse_gguf_file,
    parse_gguf_tensor_summary, parse_split_shard_pattern,
};
pub use load_params::{
    CliFlagValue, FlashAttentionMode, KvQuantType, LoadConfig, ModelAliasRule, MoeOffloadMode,
    ReasoningConfig, ReasoningEffort, ReasoningFormat, RopeScalingType, SamplingParams,
    ServerConfig, SplitMode, TensorOverride, apply_sampling_to_openai_body,
    sanitize_openai_body_for_basalt, sanitize_openai_body_for_strata,
    sanitize_openai_body_for_vllm, spec_type_is_native_mtp, spec_type_uses_external_draft,
};
pub use placement::{
    BufferAllocation, MemoryComponentBreakdown, MemoryPlacementReport, PlacementStatus,
};
pub use safetensors::{
    HfSafetensorsMetadata, SafetensorsError, is_hf_safetensors_dir, parse_hf_config_json,
    parse_hf_model_dir,
};
pub use strata::{
    is_strata_load_config, is_strata_supported_model, strata_default_kv_format,
    strata_supported_kv_formats,
};
pub use vllm::{
    is_valid_hf_repo_id, normalize_hf_repo_id, vllm_default_kv_dtype,
    vllm_default_kv_dtype_for_gpu, vllm_recommended_parsers, vllm_supported_kv_dtypes,
};

/// Current UTC timestamp formatted as RFC 3339.
pub fn utc_now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_default()
}

/// Current UTC Unix timestamp in whole seconds.
pub fn utc_now_unix_secs() -> i64 {
    time::OffsetDateTime::now_utc().unix_timestamp()
}
