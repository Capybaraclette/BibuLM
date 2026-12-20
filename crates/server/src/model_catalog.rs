use crate::jit::GatewayContext;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use bibulm_core::{LoadConfig, ReasoningEffort, ReasoningFormat, SamplingParams};
use bibulm_link::RemoteModelSummary;
use bibulm_models::LocalModelEntry;
use bibulm_runtime::LoadedModelInfo;
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

const DEFAULT_OUTPUT_LIMIT_CAP: u32 = 32_768;

/// Resolved capabilities and runtime limits shared across `/bibulm/models` and Link summaries.
#[derive(Debug, Clone)]
pub(crate) struct ModelCapabilitySummary {
    pub context_length: u32,
    pub native_context_length: Option<u32>,
    pub max_output_tokens: u32,
    pub is_embedding: bool,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub supports_reasoning: bool,
    pub supports_reasoning_effort: bool,
    pub reasoning_effort_levels: Vec<String>,
    pub supports_enable_thinking: bool,
    pub reasoning_field: Option<String>,
}

/// Resolves effective runtime limits and capabilities from an optional active/preset `LoadConfig`
/// and optional GGUF `LocalModelEntry`.
pub(crate) fn summarize_local_capabilities(
    load_cfg: Option<&LoadConfig>,
    local: Option<&LocalModelEntry>,
    global_default_max_tokens: Option<u32>,
) -> ModelCapabilitySummary {
    let native_context_length = local.and_then(|l| l.max_context_length);
    let default_ctx = LoadConfig::default().ctx_size;
    let context_length = match load_cfg {
        Some(cfg) => cfg.ctx_size,
        None => native_context_length.map_or(default_ctx, |max_ctx| default_ctx.min(max_ctx)),
    }
    .max(1);

    // An explicit per-model preset max_tokens wins even when it equals SamplingParams::default();
    // only the global default is treated as "unset" when it matches the library default.
    let default_sampling_max = SamplingParams::default().max_tokens;
    let custom_max_output = load_cfg
        .and_then(|c| c.sampling_defaults.as_ref())
        .and_then(|s| s.max_tokens)
        .or_else(|| global_default_max_tokens.filter(|&v| Some(v) != default_sampling_max));

    let max_output_tokens = custom_max_output
        .unwrap_or_else(|| context_length.min(DEFAULT_OUTPUT_LIMIT_CAP))
        .clamp(1, context_length);

    let is_embedding =
        load_cfg.is_some_and(|c| c.embeddings) || local.is_some_and(|l| l.is_embedding);

    let supports_tools = !is_embedding
        && local.is_some_and(|l| l.supports_tools)
        && load_cfg.is_none_or(|c| c.jinja);

    let supports_vision = !is_embedding
        && match load_cfg {
            Some(c) => {
                c.enable_vision
                    && (c.mmproj_path.is_some()
                        || local.is_some_and(|l| l.format == "basalt" && l.supports_vision))
            }
            None => local.is_some_and(|l| l.supports_vision),
        };

    let reasoning_disabled = load_cfg.is_some_and(|c| {
        c.reasoning.enable_thinking == Some(false)
            || c.reasoning.budget == Some(0)
            || c.reasoning.effort == ReasoningEffort::Off
    });
    let reasoning_enabled_by_cfg = load_cfg.is_some_and(|c| {
        c.reasoning.enable_thinking == Some(true)
            || c.reasoning.budget.is_some_and(|b| b != 0)
            || !matches!(
                c.reasoning.effort,
                ReasoningEffort::Default | ReasoningEffort::Off
            )
    });

    let supports_reasoning = !is_embedding
        && !reasoning_disabled
        && (local.is_some_and(|l| l.supports_reasoning) || reasoning_enabled_by_cfg);

    let supports_reasoning_effort =
        supports_reasoning && local.is_some_and(|l| l.supports_reasoning_effort);
    let reasoning_effort_levels = if supports_reasoning_effort {
        let levels = local
            .map(|l| l.reasoning_effort_levels.clone())
            .unwrap_or_default();
        if levels.is_empty() {
            vec!["low".to_string(), "medium".to_string(), "high".to_string()]
        } else {
            levels
        }
    } else {
        Vec::new()
    };
    let supports_enable_thinking =
        supports_reasoning && local.is_some_and(|l| l.supports_enable_thinking);

    let reasoning_field = if supports_reasoning
        && load_cfg.is_none_or(|c| c.reasoning.format != ReasoningFormat::None)
    {
        Some("reasoning_content".to_string())
    } else {
        None
    };

    ModelCapabilitySummary {
        context_length,
        native_context_length,
        max_output_tokens,
        is_embedding,
        supports_tools,
        supports_vision,
        supports_reasoning,
        supports_reasoning_effort,
        reasoning_effort_levels,
        supports_enable_thinking,
        reasoning_field,
    }
}

/// Finds the matching `LocalModelEntry` for a loaded instance.
pub(crate) fn find_matching_local<'a>(
    loaded: &LoadedModelInfo,
    locals: &'a [LocalModelEntry],
) -> Option<&'a LocalModelEntry> {
    locals.iter().find(|l| {
        l.id == loaded.model_id
            || loaded.alias.as_deref() == Some(l.id.as_str())
            || l.path == loaded.load_config.model_path
    })
}

/// Records all identifiers and file paths for a loaded model so its matching
/// unloaded catalog entry is not emitted a second time.
/// Returns `true` if the loaded entry's primary ID was newly inserted.
pub(crate) fn record_loaded_model_keys(
    loaded: &LoadedModelInfo,
    matched_local: Option<&LocalModelEntry>,
    seen_ids: &mut BTreeSet<String>,
    loaded_paths: &mut BTreeSet<PathBuf>,
) -> bool {
    let primary_id = loaded.alias.as_deref().unwrap_or(loaded.model_id.as_str());
    let inserted = seen_ids.insert(primary_id.to_string());
    seen_ids.insert(loaded.model_id.clone());
    if let Some(local) = matched_local {
        seen_ids.insert(local.id.clone());
        loaded_paths.insert(local.path.clone());
    }
    loaded_paths.insert(loaded.load_config.model_path.clone());
    inserted
}

struct BibulmModelSpec {
    id: String,
    name: String,
    owned_by: String,
    loaded: bool,
    remote: bool,
    placement: Option<Value>,
    peer_slug: Option<String>,
    peer_name: Option<String>,
    quantization: Option<String>,
    architecture: Option<String>,
    parameter_count: Option<u64>,
    size_bytes: Option<u64>,
    caps: ModelCapabilitySummary,
}

impl BibulmModelSpec {
    fn from_loaded(
        loaded: &LoadedModelInfo,
        local: Option<&LocalModelEntry>,
        global_default_max_tokens: Option<u32>,
    ) -> Self {
        let id = loaded
            .alias
            .clone()
            .unwrap_or_else(|| loaded.model_id.clone());
        let caps = summarize_local_capabilities(
            Some(&loaded.load_config),
            local,
            global_default_max_tokens,
        );
        let architecture = local.and_then(|l| l.architecture.clone());
        Self {
            id,
            name: loaded.display_name.clone(),
            owned_by: "bibulm".to_string(),
            loaded: true,
            remote: false,
            placement: serde_json::to_value(loaded.placement_status).ok(),
            peer_slug: None,
            peer_name: None,
            quantization: local.and_then(|l| l.quantization.clone()),
            architecture,
            parameter_count: local.and_then(|l| l.parameter_count),
            size_bytes: local.map(|l| l.size_bytes).filter(|&b| b > 0),
            caps,
        }
    }

    fn from_local(
        local: &LocalModelEntry,
        preset: Option<&LoadConfig>,
        global_default_max_tokens: Option<u32>,
    ) -> Self {
        let caps = summarize_local_capabilities(preset, Some(local), global_default_max_tokens);
        Self {
            id: local.id.clone(),
            name: local.display_name.clone(),
            owned_by: "bibulm".to_string(),
            loaded: false,
            remote: false,
            placement: None,
            peer_slug: None,
            peer_name: None,
            quantization: local.quantization.clone(),
            architecture: local.architecture.clone(),
            parameter_count: local.parameter_count,
            size_bytes: (local.size_bytes > 0).then_some(local.size_bytes),
            caps,
        }
    }

    fn from_remote(
        rm: &RemoteModelSummary,
        peer_slug: &str,
        peer_name: &str,
        loaded: bool,
    ) -> Self {
        let qualified = format!("{peer_slug}/{}", rm.id);
        let default_ctx = LoadConfig::default().ctx_size;
        let context_length = rm
            .configured_context_length
            .or_else(|| {
                if loaded {
                    rm.max_context_length
                } else {
                    rm.max_context_length.map(|m| default_ctx.min(m))
                }
            })
            .unwrap_or(default_ctx)
            .max(1);
        let max_output_tokens = rm
            .configured_max_output_tokens
            .unwrap_or_else(|| context_length.min(DEFAULT_OUTPUT_LIMIT_CAP))
            .clamp(1, context_length);
        let reasoning_field = rm.reasoning_field.clone().or_else(|| {
            if rm.supports_reasoning && !rm.is_embedding {
                Some("reasoning_content".to_string())
            } else {
                None
            }
        });
        let supports_reasoning_effort =
            rm.supports_reasoning_effort && rm.supports_reasoning && !rm.is_embedding;
        let reasoning_effort_levels = if supports_reasoning_effort {
            if rm.reasoning_effort_levels.is_empty() {
                vec!["low".to_string(), "medium".to_string(), "high".to_string()]
            } else {
                rm.reasoning_effort_levels.clone()
            }
        } else {
            Vec::new()
        };
        Self {
            id: qualified,
            name: format!("{} ({peer_name})", rm.display_name),
            owned_by: format!("bibulm-link:{peer_name}"),
            loaded,
            remote: true,
            placement: rm.placement_status.as_ref().map(|p| json!(p)),
            peer_slug: Some(peer_slug.to_string()),
            peer_name: Some(peer_name.to_string()),
            quantization: rm.quantization.clone(),
            architecture: rm.architecture.clone(),
            parameter_count: None,
            size_bytes: (rm.size_bytes > 0).then_some(rm.size_bytes),
            caps: ModelCapabilitySummary {
                context_length,
                native_context_length: rm.max_context_length,
                max_output_tokens,
                is_embedding: rm.is_embedding,
                supports_tools: rm.supports_tools && !rm.is_embedding,
                supports_vision: rm.supports_vision && !rm.is_embedding,
                supports_reasoning: rm.supports_reasoning && !rm.is_embedding,
                supports_reasoning_effort,
                reasoning_effort_levels,
                supports_enable_thinking: rm.supports_enable_thinking
                    && rm.supports_reasoning
                    && !rm.is_embedding,
                reasoning_field,
            },
        }
    }

    fn to_json(&self, created: i64) -> Value {
        let model_type = if self.caps.is_embedding {
            "embedding"
        } else {
            "chat"
        };
        let mut input_modalities = vec!["text"];
        if self.caps.supports_vision {
            input_modalities.push("image");
        }
        let output_modalities = vec!["text"];

        let supported_parameters: Vec<&'static str> = if self.caps.is_embedding {
            Vec::new()
        } else {
            let mut params = vec![
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "max_tokens",
                "max_completion_tokens",
                "stop",
                "response_format",
                "structured_outputs",
            ];
            if self.caps.supports_tools {
                params.push("tools");
                params.push("tool_choice");
            }
            if self.caps.supports_reasoning {
                params.push("reasoning");
            }
            if self.caps.supports_reasoning_effort {
                params.push("reasoning_effort");
            }
            params
        };

        let mut item = Map::new();
        item.insert("id".into(), json!(self.id));
        item.insert("object".into(), json!("model"));
        item.insert("created".into(), json!(created));
        item.insert("owned_by".into(), json!(self.owned_by));
        item.insert("name".into(), json!(self.name));
        item.insert("type".into(), json!(model_type));
        item.insert("loaded".into(), json!(self.loaded));
        item.insert("remote".into(), json!(self.remote));
        if let Some(ref p) = self.placement {
            item.insert("placement".into(), p.clone());
        }
        if let Some(ref slug) = self.peer_slug {
            item.insert("peer_slug".into(), json!(slug));
        }
        if let Some(ref pname) = self.peer_name {
            item.insert("peer_name".into(), json!(pname));
        }
        if let Some(ref q) = self.quantization {
            item.insert("quantization".into(), json!(q));
        }
        if let Some(ref arch) = self.architecture {
            item.insert("architecture".into(), json!(arch));
        }
        if let Some(params) = self.parameter_count {
            item.insert("parameter_count".into(), json!(params));
        }
        if let Some(bytes) = self.size_bytes {
            item.insert("size_bytes".into(), json!(bytes));
        }
        item.insert("context_length".into(), json!(self.caps.context_length));
        if let Some(native_ctx) = self.caps.native_context_length {
            item.insert("native_context_length".into(), json!(native_ctx));
        }
        item.insert(
            "max_output_tokens".into(),
            json!(self.caps.max_output_tokens),
        );
        if let Some(ref rf) = self.caps.reasoning_field {
            item.insert("reasoning_field".into(), json!(rf));
        }
        if !self.caps.reasoning_effort_levels.is_empty() {
            item.insert(
                "reasoning_effort_levels".into(),
                json!(self.caps.reasoning_effort_levels),
            );
        }
        item.insert(
            "modalities".into(),
            json!({
                "input": input_modalities,
                "output": output_modalities
            }),
        );
        item.insert(
            "capabilities".into(),
            json!({
                "tools": self.caps.supports_tools,
                "vision": self.caps.supports_vision,
                "reasoning": self.caps.supports_reasoning,
                "reasoning_effort": self.caps.supports_reasoning_effort,
                "enable_thinking": self.caps.supports_enable_thinking,
                "embeddings": self.caps.is_embedding,
                "structured_output": !self.caps.is_embedding,
                "temperature": !self.caps.is_embedding
            }),
        );
        item.insert("supported_parameters".into(), json!(supported_parameters));

        Value::Object(item)
    }
}

/// Builds the `/bibulm/models` response payload using the canonical BibuLM model schema.
/// Consumers that need provider-specific shapes derive them client-side.
pub(crate) async fn list_bibulm_models_handler(
    ctx: Arc<GatewayContext>,
    headers: HeaderMap,
) -> Response {
    let is_link_inbound = crate::router::is_inbound_peer_request(&ctx, &headers);
    let loaded = ctx.supervisor.list_loaded().await;
    let locals = ctx.cached_local_models().await;
    let presets: HashMap<String, LoadConfig> = ctx.db.list_model_presets().unwrap_or_default();
    let settings = ctx.settings.read().await.clone();
    let global_max_tokens = settings.default_sampling.max_tokens;
    let now = bibulm_core::utc_now_unix_secs();

    let mut seen = BTreeSet::new();
    let mut loaded_paths = BTreeSet::new();
    let mut data = Vec::new();

    for m in &loaded {
        let matched_local = find_matching_local(m, &locals);
        let spec = BibulmModelSpec::from_loaded(m, matched_local, global_max_tokens);
        if record_loaded_model_keys(m, matched_local, &mut seen, &mut loaded_paths) {
            data.push(spec.to_json(now));
        }
    }

    if settings.server.jit_loading {
        for local in &locals {
            if loaded_paths.contains(&local.path) {
                continue;
            }
            if seen.insert(local.id.clone()) {
                let preset = presets.get(&local.id);
                let spec = BibulmModelSpec::from_local(local, preset, global_max_tokens);
                data.push(spec.to_json(now));
            }
        }
    }

    if !is_link_inbound
        && settings.link.expose_remote_in_openai_api
        && let Some(link) = ctx.link.as_ref()
    {
        for peer in link.peers().await {
            if !peer.online || !peer.expose_local_models {
                continue;
            }
            for rm in &peer.loaded_models {
                let spec = BibulmModelSpec::from_remote(rm, &peer.slug, &peer.device_name, true);
                if seen.insert(spec.id.clone()) {
                    data.push(spec.to_json(now));
                }
            }
            if peer.allow_remote_load {
                for rm in &peer.available_models {
                    let spec =
                        BibulmModelSpec::from_remote(rm, &peer.slug, &peer.device_name, false);
                    if seen.insert(spec.id.clone()) {
                        data.push(spec.to_json(now));
                    }
                }
            }
        }
    }

    axum::Json(json!({
        "object": "list",
        "provider": "bibulm",
        "data": data
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::build_router;
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode, header};
    use bibulm_core::{AppSettings, Database};
    use bibulm_runtime::ModelSupervisor;
    use std::path::PathBuf;
    use std::time::Instant;
    use tokio::sync::RwLock;
    use tower::Service;

    fn sample_local_model(id: &str) -> LocalModelEntry {
        LocalModelEntry {
            id: id.to_string(),
            display_name: "Qwen3 Coder 30B".to_string(),
            path: PathBuf::from(format!("C:/models/{id}.gguf")),
            source: None,
            shard_count: 1,
            mmproj_path: Some(PathBuf::from("C:/models/mmproj-qwen3.gguf")),
            mmproj_size_bytes: Some(500_000_000),
            ple_path: None,
            ple_size_bytes: None,
            size_bytes: 18_500_000_000,
            architecture: Some("qwen3moe".to_string()),
            quantization: Some("Q4_K_M".to_string()),
            parameter_count: Some(30_532_122_624),
            is_moe: true,
            expert_count: Some(128),
            expert_used_count: Some(8),
            routed_expert_layers: 48,
            has_mtp: false,
            mtp_layer_count: 0,
            mtp_bytes: 0,
            layer_count: Some(48),
            head_count: Some(32),
            head_count_kv: Some(4),
            max_context_length: Some(262_144),
            supports_reasoning: true,
            supports_reasoning_effort: true,
            reasoning_effort_levels: vec![
                "minimal".to_string(),
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
                "xhigh".to_string(),
                "max".to_string(),
            ],
            supports_enable_thinking: true,
            supports_tools: true,
            supports_vision: true,
            is_embedding: false,
            strata_recommended: true,
            format: "gguf".to_string(),
            has_chat_template: true,
            chat_template_preview: None,
            gguf: None,
        }
    }

    #[test]
    fn unloaded_model_uses_jit_default_ctx_and_caps_output_limit() {
        let local = sample_local_model("qwen3-coder-30b");
        let caps = summarize_local_capabilities(None, Some(&local), Some(1024));
        assert_eq!(caps.context_length, 8192);
        assert_eq!(caps.native_context_length, Some(262_144));
        assert_eq!(caps.max_output_tokens, 8192);
        assert!(caps.supports_tools);
        assert!(caps.supports_vision);
        assert!(caps.supports_reasoning);
        assert!(caps.supports_reasoning_effort);
        assert!(caps.supports_enable_thinking);
        assert_eq!(caps.reasoning_field.as_deref(), Some("reasoning_content"));
        assert!(!caps.is_embedding);
    }

    #[test]
    fn preset_overrides_ctx_output_vision_and_reasoning() {
        let local = sample_local_model("qwen3-coder-30b");
        let mut preset = LoadConfig::new(&local.path);
        preset.ctx_size = 65_536;
        preset.enable_vision = false;
        preset.mmproj_path = local.mmproj_path.clone();
        preset.reasoning.enable_thinking = Some(false);
        let sampling = SamplingParams {
            max_tokens: Some(16_384),
            ..Default::default()
        };
        preset.sampling_defaults = Some(sampling);

        let caps = summarize_local_capabilities(Some(&preset), Some(&local), Some(1024));
        assert_eq!(caps.context_length, 65_536);
        assert_eq!(caps.max_output_tokens, 16_384);
        assert!(!caps.supports_vision);
        assert!(!caps.supports_reasoning);
        assert_eq!(caps.reasoning_field, None);

        // When reasoning is on with ReasoningFormat::None, reasoning_field is omitted.
        preset.reasoning.enable_thinking = Some(true);
        preset.reasoning.format = ReasoningFormat::None;
        preset.sampling_defaults = None;
        let caps_inline = summarize_local_capabilities(Some(&preset), Some(&local), Some(1024));
        assert_eq!(caps_inline.max_output_tokens, 32_768);
        assert!(caps_inline.supports_reasoning);
        assert_eq!(caps_inline.reasoning_field, None);
    }

    #[test]
    fn embedding_model_disables_chat_capabilities_and_sets_embedding_type() {
        let mut local = sample_local_model("nomic-embed-text");
        local.is_embedding = true;
        local.supports_tools = false;
        local.supports_reasoning = false;
        local.supports_reasoning_effort = false;
        local.reasoning_effort_levels.clear();
        local.supports_enable_thinking = false;
        local.supports_vision = false;
        local.mmproj_path = None;
        local.max_context_length = Some(8192);

        let spec = BibulmModelSpec::from_local(&local, None, None);
        let v = spec.to_json(1_700_000_000);
        assert_eq!(v["type"], "embedding");
        assert_eq!(v["capabilities"]["embeddings"], true);
        assert_eq!(v["capabilities"]["tools"], false);
        assert_eq!(v["capabilities"]["reasoning"], false);
        assert_eq!(v["capabilities"]["temperature"], false);
        assert_eq!(v["capabilities"]["structured_output"], false);
        assert_eq!(v["supported_parameters"], json!([]));
        assert!(v.get("reasoning_effort_levels").is_none());
        assert_eq!(v["modalities"]["input"], json!(["text"]));
    }

    #[test]
    fn remote_model_serialization_emits_canonical_schema() {
        let rm = RemoteModelSummary {
            id: "gemma-4-26b".to_string(),
            display_name: "Gemma 4 26B".to_string(),
            loaded: true,
            quantization: Some("Q4_K_M".to_string()),
            architecture: Some("gemma4".to_string()),
            size_bytes: 15_000_000_000,
            max_context_length: Some(131_072),
            supports_vision: true,
            supports_reasoning: true,
            supports_tools: true,
            supports_reasoning_effort: true,
            reasoning_effort_levels: vec![
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
            ],
            supports_enable_thinking: true,
            is_embedding: false,
            configured_context_length: Some(65_536),
            configured_max_output_tokens: Some(32_768),
            reasoning_field: Some("reasoning_content".to_string()),
            placement_status: Some("gpu_only".to_string()),
        };

        let spec = BibulmModelSpec::from_remote(&rm, "workstation", "Workstation", true);
        let v = spec.to_json(1_700_000_000);
        assert_eq!(v["id"], "workstation/gemma-4-26b");
        assert_eq!(v["object"], "model");
        assert_eq!(v["type"], "chat");
        assert_eq!(v["remote"], true);
        assert_eq!(v["loaded"], true);
        assert_eq!(v["peer_slug"], "workstation");
        assert_eq!(v["peer_name"], "Workstation");
        assert_eq!(v["placement"], json!("gpu_only"));
        assert_eq!(v["context_length"], 65_536);
        assert_eq!(v["native_context_length"], 131_072);
        assert_eq!(v["max_output_tokens"], 32_768);
        assert_eq!(v["reasoning_field"], "reasoning_content");
        assert_eq!(
            v["reasoning_effort_levels"],
            json!(["low", "medium", "high"])
        );
        assert_eq!(v["modalities"]["input"], json!(["text", "image"]));
        assert_eq!(v["capabilities"]["tools"], true);
        assert_eq!(v["capabilities"]["vision"], true);
        assert_eq!(v["capabilities"]["reasoning"], true);
        assert_eq!(v["capabilities"]["reasoning_effort"], true);
        assert_eq!(v["capabilities"]["enable_thinking"], true);
    }

    #[test]
    fn explicit_preset_max_tokens_wins_over_global_default() {
        let local = sample_local_model("qwen3-coder-30b");
        let mut preset = LoadConfig::new(&local.path);
        // Explicit per-model preset of 1024 (equal to SamplingParams::default()) must be respected.
        let sampling = SamplingParams {
            max_tokens: Some(1024),
            ..Default::default()
        };
        preset.sampling_defaults = Some(sampling);

        let caps = summarize_local_capabilities(Some(&preset), Some(&local), Some(4096));
        assert_eq!(caps.max_output_tokens, 1024);
    }

    #[tokio::test]
    async fn bibulm_models_route_enforces_auth_and_returns_enriched_models() {
        let db = Database::open_in_memory().unwrap();
        let token = db.create_api_token("bibulm-key").unwrap();

        let local = sample_local_model("qwen3-coder-30b");
        let mut preset = LoadConfig::new(&local.path);
        preset.ctx_size = 131_072;
        preset.mmproj_path = local.mmproj_path.clone();
        db.save_model_preset(&local.id, &preset).unwrap();

        let mut settings = AppSettings {
            models_dirs: vec![],
            auto_discover_external_models: false,
            ..Default::default()
        };
        settings.server.require_auth = true;
        settings.server.jit_loading = true;

        let supervisor = Arc::new(ModelSupervisor::new());
        let ctx = GatewayContext::new(db, supervisor, Arc::new(RwLock::new(settings)));
        *ctx.models_cache.write().await = Some((Instant::now(), vec![], false, vec![local]));
        let mut app = build_router(ctx);

        // 1. Unauthenticated request -> 401
        let unauth_req = Request::builder()
            .uri("/bibulm/models")
            .body(Body::empty())
            .unwrap();
        std::future::poll_fn(|cx| {
            <axum::Router as Service<Request<Body>>>::poll_ready(&mut app, cx)
        })
        .await
        .unwrap();
        let unauth_resp = <axum::Router as Service<Request<Body>>>::call(&mut app, unauth_req)
            .await
            .unwrap();
        assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

        // 2. Authenticated request -> 200 with enriched model data
        let auth_req = Request::builder()
            .uri("/bibulm/models")
            .header(header::AUTHORIZATION, format!("Bearer {}", token.token))
            .body(Body::empty())
            .unwrap();
        std::future::poll_fn(|cx| {
            <axum::Router as Service<Request<Body>>>::poll_ready(&mut app, cx)
        })
        .await
        .unwrap();
        let ok_resp = <axum::Router as Service<Request<Body>>>::call(&mut app, auth_req)
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);

        let body = to_bytes(ok_resp.into_body(), 1024 * 1024).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["provider"], "bibulm");
        let models = json["data"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m["id"], "qwen3-coder-30b");
        assert_eq!(m["context_length"], 131_072);
        assert_eq!(m["native_context_length"], 262_144);
        assert_eq!(m["max_output_tokens"], 32_768);
        assert_eq!(m["capabilities"]["tools"], true);
        assert_eq!(
            m["reasoning_effort_levels"],
            json!(["minimal", "low", "medium", "high", "xhigh", "max"])
        );
        assert_eq!(m["modalities"]["input"], json!(["text", "image"]));
    }

    #[test]
    fn record_loaded_model_keys_deduplicates_alias_and_local_path() {
        let mut local = sample_local_model("unsloth/qwen4-35b-a3b-gguf/qwen4-35b-a3b-ud-q4_k_xl");
        local.path = PathBuf::from("C:/models/qwen4-35b-a3b-ud-q4_k_xl.gguf");

        let loaded = LoadedModelInfo {
            model_id: "qwen4-35b-a3b-ud-q4_k_xl".to_string(),
            display_name: "Qwen4-35B-A3B".to_string(),
            alias: Some("qwen4-alias".to_string()),
            engine: "strata".to_string(),
            runtime_id: "rt-1".to_string(),
            runtime_tag: "latest".to_string(),
            upstream_host: "127.0.0.1".to_string(),
            port: 8081,
            pid: Some(1234),
            is_jit: false,
            loaded_at: "2026-12-20T00:00:00Z".to_string(),
            last_used_at: "2026-12-20T00:00:00Z".to_string(),
            idle_seconds: 0,
            active_requests: 0,
            placement: bibulm_core::MemoryPlacementReport::default(),
            placement_status: bibulm_core::PlacementStatus::HybridGpuCpu,
            breakdown: bibulm_core::MemoryComponentBreakdown::default(),
            load_config: LoadConfig::new(&local.path),
            cli_args: Vec::new(),
        };

        let matched = find_matching_local(&loaded, std::slice::from_ref(&local));
        assert_eq!(matched.map(|m| m.id.as_str()), Some(local.id.as_str()));

        let mut seen = BTreeSet::new();
        let mut loaded_paths = BTreeSet::new();
        assert!(record_loaded_model_keys(
            &loaded,
            matched,
            &mut seen,
            &mut loaded_paths
        ));
        assert!(seen.contains("qwen4-alias"));
        assert!(seen.contains("qwen4-35b-a3b-ud-q4_k_xl"));
        assert!(seen.contains("unsloth/qwen4-35b-a3b-gguf/qwen4-35b-a3b-ud-q4_k_xl"));
        assert!(loaded_paths.contains(&local.path));
    }
}
