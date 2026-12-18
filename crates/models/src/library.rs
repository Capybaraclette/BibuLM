use bibulm_core::{
    ExternalSourceKind, GgufMetadata, discover_external_model_sources, discover_split_shards,
    infer_quant_from_filename, is_hf_safetensors_dir, is_ple_companion_path,
    is_secondary_split_shard, parse_basalt_file, parse_gguf_file, parse_hf_model_dir,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

fn default_gguf_format() -> String {
    "gguf".to_string()
}

/// Represents a locally installed GGUF or `.basalt` model inspected natively in Rust.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModelEntry {
    pub id: String,
    pub display_name: String,
    #[serde(default = "default_gguf_format")]
    pub format: String,
    pub path: PathBuf,
    #[serde(default)]
    pub source: Option<String>,
    pub shard_count: usize,
    pub mmproj_path: Option<PathBuf>,
    pub mmproj_size_bytes: Option<u64>,
    #[serde(default)]
    pub ple_path: Option<PathBuf>,
    #[serde(default)]
    pub ple_size_bytes: Option<u64>,
    pub size_bytes: u64,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub parameter_count: Option<u64>,
    pub is_moe: bool,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub routed_expert_layers: u32,
    pub has_mtp: bool,
    pub mtp_layer_count: u32,
    pub mtp_bytes: u64,
    pub layer_count: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub max_context_length: Option<u32>,
    pub supports_reasoning: bool,
    pub supports_reasoning_effort: bool,
    #[serde(default)]
    pub reasoning_effort_levels: Vec<String>,
    pub supports_enable_thinking: bool,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub is_embedding: bool,
    #[serde(default)]
    pub strata_recommended: bool,
    pub has_chat_template: bool,
    pub chat_template_preview: Option<String>,
    pub gguf: Option<GgufMetadata>,
}

/// Recursively scans all configured model directories and parses GGUF headers natively.
pub fn scan_local_models(dirs: &[PathBuf]) -> Vec<LocalModelEntry> {
    scan_local_models_with_external(dirs, false)
}

/// Recursively scans configured model directories and, when `auto_discover` is `true`,
/// also scans model folders managed by external apps (Ollama, LM Studio, Jan, GPT4All,
/// llama.cpp cache, HuggingFace Hub cache, AnythingLLM, Msty, Backyard AI, etc.).
pub fn scan_local_models_with_external(
    dirs: &[PathBuf],
    auto_discover: bool,
) -> Vec<LocalModelEntry> {
    let mut entries = Vec::new();
    let mut seen_paths = HashSet::new();
    let mut seen_roots = HashSet::new();
    let mut seen_safetensors_dirs: HashSet<PathBuf> = HashSet::new();

    for root in dirs {
        if !root.is_dir() {
            continue;
        }
        let canonical_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        seen_roots.insert(canonical_root);

        if root.join("manifests").is_dir() && root.join("blobs").is_dir() {
            scan_ollama_dir(root, None, &mut seen_paths, &mut entries);
        }
        scan_gguf_dir(
            root,
            None,
            &mut seen_paths,
            &mut seen_safetensors_dirs,
            &mut entries,
        );
    }

    if auto_discover {
        for src in discover_external_model_sources() {
            if !src.path.is_dir() {
                continue;
            }
            let canonical_root = fs::canonicalize(&src.path).unwrap_or_else(|_| src.path.clone());
            if !seen_roots.insert(canonical_root) {
                continue;
            }
            match src.kind {
                ExternalSourceKind::Ollama => {
                    scan_ollama_dir(&src.path, Some(src.app_name), &mut seen_paths, &mut entries);
                }
                ExternalSourceKind::GgufDir => {
                    scan_gguf_dir(
                        &src.path,
                        Some(src.app_name),
                        &mut seen_paths,
                        &mut seen_safetensors_dirs,
                        &mut entries,
                    );
                }
            }
        }
    }

    entries.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
    });
    entries
}

fn scan_gguf_dir(
    root: &Path,
    source: Option<String>,
    seen_paths: &mut HashSet<PathBuf>,
    seen_safetensors_dirs: &mut HashSet<PathBuf>,
    entries: &mut Vec<LocalModelEntry>,
) {
    let mut it = WalkDir::new(root)
        .follow_links(true)
        .max_depth(8)
        .into_iter();
    while let Some(Ok(entry)) = it.next() {
        let path = entry.path();
        if entry.file_type().is_dir() {
            if entry.depth() > 0
                && let Some(name) = entry.file_name().to_str()
                && (name == ".git"
                    || name == "node_modules"
                    || name == "blobs"
                    || name.eq_ignore_ascii_case("conversation-spill")
                    || path.join(".strata-prepared.json").is_file()
                    || path.join(".strata-drafter-source.json").is_file())
            {
                it.skip_current_dir();
                continue;
            }
            if entry.depth() > 0 && is_hf_safetensors_dir(path) {
                let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
                if seen_safetensors_dirs.insert(canonical.clone()) && seen_paths.insert(canonical) {
                    let id = build_safetensors_model_id(root, path);
                    let fallback_name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model")
                        .to_string();
                    entries.push(build_entry_from_safetensors(
                        id,
                        path.to_path_buf(),
                        source.clone(),
                        fallback_name,
                    ));
                }
                it.skip_current_dir();
            }
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = file_name.to_ascii_lowercase();
        let is_basalt = lower.ends_with(".basalt");
        let is_gguf = lower.ends_with(".gguf");
        if !is_gguf && !is_basalt {
            continue;
        }
        // Skip vision projectors, companion PLE/ngram tables, secondary split shards, and Strata prepared trunks.
        if is_gguf
            && (lower.contains("mmproj")
                || is_secondary_split_shard(file_name)
                || is_ple_companion_path(&path.to_string_lossy())
                || is_strata_prepared_artifact(path, &lower))
        {
            continue;
        }

        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !seen_paths.insert(canonical) {
            continue;
        }

        let id = build_model_id(root, path);
        let fallback_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();

        if is_basalt {
            entries.push(build_entry_from_basalt(
                id,
                path.to_path_buf(),
                source.clone(),
                fallback_name,
            ));
            continue;
        }

        let mmproj_path = find_sibling_mmproj(path);
        let mmproj_size_bytes = mmproj_path
            .as_deref()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len());

        if let Some(model_entry) = build_entry_from_gguf(
            root,
            id,
            None,
            path.to_path_buf(),
            source.clone(),
            mmproj_path,
            mmproj_size_bytes,
            fallback_name,
        ) {
            entries.push(model_entry);
        }
    }
}

fn is_strata_prepared_artifact(path: &Path, lower_file_name: &str) -> bool {
    let mut prepared_sidecar = path.as_os_str().to_os_string();
    prepared_sidecar.push(".prepared.json");
    if Path::new(&prepared_sidecar).is_file() {
        return true;
    }
    if (lower_file_name.starts_with("trunk") || lower_file_name.starts_with("mtp"))
        && path
            .ancestors()
            .skip(1)
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()))
            .any(|name| name.eq_ignore_ascii_case("prepared"))
    {
        return true;
    }
    false
}

fn build_entry_from_safetensors(
    id: String,
    dir: PathBuf,
    source: Option<String>,
    fallback_name: String,
) -> LocalModelEntry {
    match parse_hf_model_dir(&dir) {
        Ok(meta) => {
            let display_name = meta
                .name
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(fallback_name);
            let chat_template_preview = meta
                .chat_template
                .as_deref()
                .map(|t| t.chars().take(4000).collect());
            let gguf_meta = meta.to_gguf_metadata();
            let routed_expert_layers = gguf_meta.tensor_summary.routed_expert_layer_count();
            let mtp_bytes = gguf_meta.tensor_summary.total_mtp_bytes();
            let mtp_layer_count =
                meta.nextn_predict_layers
                    .unwrap_or(if meta.has_mtp { 1 } else { 0 });
            let mmproj_size_bytes = (meta.vision_bytes > 0).then_some(meta.vision_bytes);
            LocalModelEntry {
                id,
                display_name,
                format: "safetensors".to_string(),
                path: dir,
                source,
                shard_count: meta.shard_count.max(1),
                mmproj_path: None,
                mmproj_size_bytes,
                ple_path: None,
                ple_size_bytes: None,
                size_bytes: meta.total_size_bytes,
                architecture: meta.architecture,
                quantization: meta.quantization,
                parameter_count: meta.parameter_count,
                is_moe: meta.is_moe,
                expert_count: meta.expert_count,
                expert_used_count: meta.expert_used_count,
                routed_expert_layers,
                has_mtp: meta.has_mtp,
                mtp_layer_count,
                mtp_bytes,
                layer_count: meta.layer_count,
                head_count: meta.head_count,
                head_count_kv: meta.head_count_kv,
                max_context_length: meta.context_length,
                supports_reasoning: meta.supports_reasoning,
                supports_reasoning_effort: meta.supports_reasoning_effort,
                reasoning_effort_levels: meta.reasoning_effort_levels,
                supports_enable_thinking: meta.supports_enable_thinking,
                supports_tools: meta.supports_tools,
                supports_vision: meta.has_vision,
                is_embedding: meta.is_embedding,
                strata_recommended: false,
                has_chat_template: meta.chat_template.is_some(),
                chat_template_preview,
                gguf: Some(gguf_meta),
            }
        }
        Err(_) => {
            let size_bytes = fs::read_dir(&dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum();
            LocalModelEntry {
                id,
                display_name: fallback_name,
                format: "safetensors".to_string(),
                path: dir,
                source,
                shard_count: 1,
                mmproj_path: None,
                mmproj_size_bytes: None,
                ple_path: None,
                ple_size_bytes: None,
                size_bytes,
                architecture: None,
                quantization: None,
                parameter_count: None,
                is_moe: false,
                expert_count: None,
                expert_used_count: None,
                routed_expert_layers: 0,
                has_mtp: false,
                mtp_layer_count: 0,
                mtp_bytes: 0,
                layer_count: None,
                head_count: None,
                head_count_kv: None,
                max_context_length: None,
                supports_reasoning: false,
                supports_reasoning_effort: false,
                reasoning_effort_levels: Vec::new(),
                supports_enable_thinking: false,
                supports_tools: false,
                supports_vision: false,
                is_embedding: false,
                strata_recommended: false,
                has_chat_template: false,
                chat_template_preview: None,
                gguf: None,
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct OllamaManifest {
    #[serde(default)]
    layers: Vec<OllamaLayer>,
}

#[derive(Debug, Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType", default)]
    media_type: String,
    #[serde(default)]
    digest: String,
}

fn resolve_ollama_blob(blobs_dir: &Path, digest: &str) -> Option<PathBuf> {
    let trimmed = digest.trim();
    if trimmed.is_empty() {
        return None;
    }
    let dash_name = trimmed.replace(':', "-");
    let p1 = blobs_dir.join(&dash_name);
    if p1.is_file() {
        return Some(p1);
    }
    let p2 = blobs_dir.join(trimmed);
    if p2.is_file() {
        return Some(p2);
    }
    None
}

fn format_ollama_manifest_name(manifests_dir: &Path, manifest_path: &Path) -> (String, String) {
    let rel = manifest_path
        .strip_prefix(manifests_dir)
        .unwrap_or(manifest_path);
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let tag_name = match parts.as_slice() {
        [registry, ns, model, tag]
            if registry.eq_ignore_ascii_case("registry.ollama.ai")
                && ns.eq_ignore_ascii_case("library") =>
        {
            format!("{model}:{tag}")
        }
        [registry, ns, model, tag] if registry.eq_ignore_ascii_case("registry.ollama.ai") => {
            format!("{ns}/{model}:{tag}")
        }
        [registry, ns, model, tag] => format!("{registry}/{ns}/{model}:{tag}"),
        [.., model, tag] => format!("{model}:{tag}"),
        [single] => single.clone(),
        [] => "ollama-model".to_string(),
    };
    let id = format!("ollama/{}", tag_name.to_ascii_lowercase());
    (id, tag_name)
}

fn scan_ollama_dir(
    root: &Path,
    source: Option<String>,
    seen_paths: &mut HashSet<PathBuf>,
    entries: &mut Vec<LocalModelEntry>,
) {
    let manifests_dir = root.join("manifests");
    let blobs_dir = root.join("blobs");
    if !manifests_dir.is_dir() || !blobs_dir.is_dir() {
        return;
    }

    let effective_source = source.or_else(|| Some("Ollama".to_string()));

    for entry in WalkDir::new(&manifests_dir)
        .follow_links(true)
        .max_depth(6)
        .into_iter()
        .flatten()
    {
        let manifest_path = entry.path();
        if !manifest_path.is_file() {
            continue;
        }
        let Ok(meta) = fs::metadata(manifest_path) else {
            continue;
        };
        if meta.len() > 1024 * 1024 {
            continue;
        }
        let Ok(raw) = fs::read_to_string(manifest_path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<OllamaManifest>(&raw) else {
            continue;
        };

        let Some(model_layer) = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.model")
        else {
            continue;
        };
        let Some(blob_path) = resolve_ollama_blob(&blobs_dir, &model_layer.digest) else {
            continue;
        };

        // Ensure the Ollama blob is actually a GGUF file before registering it.
        let Ok(gguf_meta) = parse_gguf_file(&blob_path) else {
            continue;
        };

        let canonical = fs::canonicalize(&blob_path).unwrap_or_else(|_| blob_path.clone());
        if !seen_paths.insert(canonical) {
            continue;
        }

        let mmproj_path = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.projector")
            .and_then(|l| resolve_ollama_blob(&blobs_dir, &l.digest));
        let mmproj_size_bytes = mmproj_path
            .as_deref()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len());

        let (id, ollama_name) = format_ollama_manifest_name(&manifests_dir, manifest_path);
        entries.push(build_entry_from_parsed_gguf(
            id,
            ollama_name.clone(),
            blob_path,
            effective_source.clone(),
            mmproj_path,
            mmproj_size_bytes,
            None,
            None,
            gguf_meta,
        ));
    }
}

fn build_entry_from_basalt(
    id: String,
    path: PathBuf,
    source: Option<String>,
    fallback_name: String,
) -> LocalModelEntry {
    match parse_basalt_file(&path) {
        Ok(meta) => {
            let display_name = meta
                .name
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(fallback_name);
            let chat_template_preview = meta
                .chat_template
                .as_deref()
                .map(|t| t.chars().take(4000).collect());
            let gguf_meta = meta.to_gguf_metadata();
            let routed_expert_layers = gguf_meta.tensor_summary.routed_expert_layer_count();
            let mtp_bytes = gguf_meta.tensor_summary.total_mtp_bytes();
            let mmproj_size_bytes = (meta.vision_bytes > 0).then_some(meta.vision_bytes);
            LocalModelEntry {
                id,
                display_name,
                format: "basalt".to_string(),
                path,
                source,
                shard_count: 1,
                mmproj_path: None,
                mmproj_size_bytes,
                ple_path: None,
                ple_size_bytes: None,
                size_bytes: meta.total_size_bytes,
                architecture: meta.architecture,
                quantization: meta.quantization,
                parameter_count: meta.parameter_count,
                is_moe: meta.is_moe,
                expert_count: meta.expert_count,
                expert_used_count: meta.expert_used_count,
                routed_expert_layers,
                has_mtp: meta.has_mtp,
                mtp_layer_count: if meta.has_mtp { 1 } else { 0 },
                mtp_bytes,
                layer_count: meta.layer_count,
                head_count: meta.head_count,
                head_count_kv: meta.head_count_kv,
                max_context_length: meta.context_length,
                supports_reasoning: meta.supports_reasoning,
                supports_reasoning_effort: meta.supports_reasoning_effort,
                reasoning_effort_levels: meta.reasoning_effort_levels.clone(),
                supports_enable_thinking: meta.supports_enable_thinking,
                supports_tools: meta.supports_tools,
                supports_vision: meta.has_vision,
                is_embedding: false,
                strata_recommended: false,
                has_chat_template: meta.chat_template.is_some(),
                chat_template_preview,
                gguf: Some(gguf_meta),
            }
        }
        Err(_) => {
            let size_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let quantization =
                infer_quant_from_filename(&path).or_else(|| Some("BASALT".to_string()));
            LocalModelEntry {
                id,
                display_name: fallback_name,
                format: "basalt".to_string(),
                path,
                source,
                shard_count: 1,
                mmproj_path: None,
                mmproj_size_bytes: None,
                ple_path: None,
                ple_size_bytes: None,
                size_bytes,
                architecture: None,
                quantization,
                parameter_count: None,
                is_moe: false,
                expert_count: None,
                expert_used_count: None,
                routed_expert_layers: 0,
                has_mtp: false,
                mtp_layer_count: 0,
                mtp_bytes: 0,
                layer_count: None,
                head_count: None,
                head_count_kv: None,
                max_context_length: None,
                supports_reasoning: false,
                supports_reasoning_effort: false,
                reasoning_effort_levels: Vec::new(),
                supports_enable_thinking: false,
                supports_tools: false,
                supports_vision: false,
                is_embedding: false,
                strata_recommended: false,
                has_chat_template: false,
                chat_template_preview: None,
                gguf: None,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_entry_from_gguf(
    scan_root: &Path,
    id: String,
    preferred_name: Option<String>,
    path: PathBuf,
    source: Option<String>,
    mmproj_path: Option<PathBuf>,
    mmproj_size_bytes: Option<u64>,
    fallback_name: String,
) -> Option<LocalModelEntry> {
    match parse_gguf_file(&path) {
        Ok(meta) => {
            if meta.is_ple_only() {
                return None;
            }
            let (ple_path, ple_size_bytes) =
                if meta.has_per_layer_embd && meta.tensor_summary.per_layer_embd_bytes == 0 {
                    let ple = find_sibling_ple(&path, scan_root);
                    let ple_size = ple
                        .as_deref()
                        .and_then(|p| fs::metadata(p).ok())
                        .map(|m| m.len());
                    (ple, ple_size)
                } else {
                    (None, None)
                };
            let display_name = preferred_name.unwrap_or_else(|| {
                meta.name
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| fallback_name.clone())
            });
            Some(build_entry_from_parsed_gguf(
                id,
                display_name,
                path,
                source,
                mmproj_path,
                mmproj_size_bytes,
                ple_path,
                ple_size_bytes,
                meta,
            ))
        }
        Err(_) => {
            let size_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let quantization = infer_quant_from_filename(&path);
            Some(LocalModelEntry {
                id,
                display_name: preferred_name.unwrap_or(fallback_name),
                format: "gguf".to_string(),
                path,
                source,
                shard_count: 1,
                mmproj_path: mmproj_path.clone(),
                mmproj_size_bytes,
                ple_path: None,
                ple_size_bytes: None,
                size_bytes,
                architecture: None,
                quantization,
                parameter_count: None,
                is_moe: false,
                expert_count: None,
                expert_used_count: None,
                routed_expert_layers: 0,
                has_mtp: false,
                mtp_layer_count: 0,
                mtp_bytes: 0,
                layer_count: None,
                head_count: None,
                head_count_kv: None,
                max_context_length: None,
                supports_reasoning: false,
                supports_reasoning_effort: false,
                reasoning_effort_levels: Vec::new(),
                supports_enable_thinking: false,
                supports_tools: false,
                supports_vision: mmproj_path.is_some(),
                is_embedding: false,
                strata_recommended: false,
                has_chat_template: false,
                chat_template_preview: None,
                gguf: None,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_entry_from_parsed_gguf(
    id: String,
    display_name: String,
    path: PathBuf,
    source: Option<String>,
    mmproj_path: Option<PathBuf>,
    mmproj_size_bytes: Option<u64>,
    ple_path: Option<PathBuf>,
    ple_size_bytes: Option<u64>,
    meta: GgufMetadata,
) -> LocalModelEntry {
    let shard_count = meta.shard_paths.len().max(1);
    let supports_vision = mmproj_path.is_some();
    let chat_template_preview = meta
        .chat_template
        .as_deref()
        .map(|t| t.chars().take(4000).collect());
    let mtp_layer_count = meta
        .nextn_predict_layers
        .unwrap_or_else(|| meta.tensor_summary.mtp_layer_count());
    let mtp_bytes = meta.tensor_summary.total_mtp_bytes();

    let strata_recommended = bibulm_core::is_strata_supported_model(
        meta.architecture.as_deref(),
        &display_name,
        meta.is_moe,
        meta.expert_count,
        "gguf",
    );

    LocalModelEntry {
        id,
        display_name,
        format: "gguf".to_string(),
        path,
        source,
        shard_count,
        mmproj_path,
        mmproj_size_bytes,
        ple_path,
        ple_size_bytes,
        size_bytes: meta.total_size_bytes,
        architecture: meta.architecture.clone(),
        quantization: meta.quantization.clone(),
        parameter_count: meta.parameter_count,
        is_moe: meta.is_moe,
        expert_count: meta.expert_count,
        expert_used_count: meta.expert_used_count,
        routed_expert_layers: meta.tensor_summary.routed_expert_layer_count(),
        has_mtp: meta.has_mtp,
        mtp_layer_count,
        mtp_bytes,
        layer_count: meta.effective_layer_count(),
        head_count: meta.head_count,
        head_count_kv: meta.head_count_kv,
        max_context_length: meta.context_length,
        supports_reasoning: meta.supports_reasoning,
        supports_reasoning_effort: meta.supports_reasoning_effort,
        reasoning_effort_levels: meta.reasoning_effort_levels.clone(),
        supports_enable_thinking: meta.supports_enable_thinking,
        supports_tools: meta.supports_tools,
        supports_vision,
        is_embedding: meta.is_embedding,
        strata_recommended,
        has_chat_template: meta.chat_template.is_some(),
        chat_template_preview,
        gguf: Some(meta),
    }
}

/// Deletes a model GGUF/basalt (and split shards) or a local safetensors directory from disk.
pub fn delete_local_model(primary_path: &Path) -> std::io::Result<usize> {
    if primary_path.is_dir() {
        let count = WalkDir::new(primary_path)
            .into_iter()
            .flatten()
            .filter(|e| e.file_type().is_file())
            .count()
            .max(1);
        fs::remove_dir_all(primary_path)?;
        return Ok(count);
    }
    let shards = discover_split_shards(primary_path);
    let mut deleted = 0usize;
    for shard in shards {
        if shard.is_file() {
            fs::remove_file(&shard)?;
            deleted += 1;
        }
    }
    Ok(deleted)
}

fn find_sibling_mmproj(model_path: &Path) -> Option<PathBuf> {
    let parent = model_path.parent()?;
    let mut candidates = Vec::new();
    if let Ok(read) = fs::read_dir(parent) {
        for entry in read.flatten() {
            let p = entry.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
            {
                let low = name.to_ascii_lowercase();
                if low.ends_with(".gguf") && low.contains("mmproj") {
                    candidates.push(p);
                }
            }
        }
    }
    // Prefer BF16/F16 mmproj if multiple exist
    candidates.sort();
    candidates
        .iter()
        .find(|p| {
            let n = p.to_string_lossy().to_ascii_lowercase();
            n.contains("bf16") || n.contains("f16")
        })
        .cloned()
        .or_else(|| candidates.into_iter().next())
}

fn find_sibling_ple(model_path: &Path, scan_root: &Path) -> Option<PathBuf> {
    let parent = model_path.parent()?;
    let mut search_dirs = vec![
        parent.to_path_buf(),
        parent.join("ngram"),
        parent.join("engram"),
        parent.join("ple"),
    ];
    if parent != scan_root
        && let Some(grandparent) = parent.parent()
    {
        search_dirs.push(grandparent.join("ngram"));
        search_dirs.push(grandparent.join("engram"));
        search_dirs.push(grandparent.join("ple"));
    }

    let mut candidates = Vec::new();
    for dir in search_dirs {
        if !dir.is_dir() {
            continue;
        }
        if let Ok(read) = fs::read_dir(&dir) {
            for entry in read.flatten() {
                let p = entry.path();
                if p.is_file() && p != model_path && is_ple_companion_path(&p.to_string_lossy()) {
                    candidates.push(p);
                }
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }
    candidates.sort();
    candidates.dedup();

    let model_lead = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.split(['-', '_']).find(|tok| !tok.is_empty()))
        .map(|s| s.to_ascii_lowercase());

    if let Some(ref lead) = model_lead {
        let matching: Vec<PathBuf> = candidates
            .iter()
            .filter(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| stem.to_ascii_lowercase().contains(lead))
            })
            .cloned()
            .collect();
        if !matching.is_empty() {
            candidates = matching;
        }
    }

    candidates
        .iter()
        .find(|p| p.to_string_lossy().to_ascii_lowercase().contains("bf16"))
        .or_else(|| {
            candidates
                .iter()
                .find(|p| p.to_string_lossy().to_ascii_lowercase().contains("q8_0"))
        })
        .cloned()
        .or_else(|| candidates.into_iter().next())
}

fn build_model_id(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let mut parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if let Some(last) = parts.last_mut() {
        if let Some(stripped) = last
            .strip_suffix(".gguf")
            .or_else(|| last.strip_suffix(".GGUF"))
            .or_else(|| last.strip_suffix(".basalt"))
            .or_else(|| last.strip_suffix(".BASALT"))
        {
            *last = stripped.to_string();
        }
        if let Some((prefix, _)) = bibulm_core::parse_split_shard_pattern(&format!("{last}.gguf")) {
            *last = prefix;
        }
    }

    // Normalize HuggingFace Hub cache paths:
    // models--<org>--<repo>/snapshots/<hash>/<rest> -> hf/<org>/<repo>/<rest>
    if parts.len() >= 4
        && let Some(repo_slug) = parts[0].strip_prefix("models--")
        && parts[1] == "snapshots"
    {
        let mut norm = vec!["hf".to_string()];
        for seg in repo_slug.split("--") {
            if !seg.is_empty() {
                norm.push(seg.to_string());
            }
        }
        norm.extend(parts.into_iter().skip(3));
        return norm.join("/").to_ascii_lowercase();
    }

    parts.join("/").to_ascii_lowercase()
}

fn build_safetensors_model_id(root: &Path, dir: &Path) -> String {
    let rel = dir.strip_prefix(root).unwrap_or(dir);
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if parts.len() >= 3
        && let Some(repo_slug) = parts[0].strip_prefix("models--")
        && parts[1] == "snapshots"
    {
        let mut norm = vec!["hf".to_string()];
        for seg in repo_slug.split("--") {
            if !seg.is_empty() {
                norm.push(seg.to_string());
            }
        }
        return norm.join("/").to_ascii_lowercase();
    }
    if parts.is_empty() {
        return dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_ascii_lowercase();
    }
    parts.join("/").to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_gguf_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        buf.extend_from_slice(&0u64.to_le_bytes()); // kv_count = 0
        buf
    }

    #[test]
    fn scans_ollama_manifests_blobs_and_projector() {
        let tmp = std::env::temp_dir().join(format!("bibulm_ollama_test_{}", uuid::Uuid::new_v4()));
        let manifests = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("qwen2.5");
        let blobs = tmp.join("blobs");
        fs::create_dir_all(&manifests).unwrap();
        fs::create_dir_all(&blobs).unwrap();

        let model_digest = "sha256:1111111111111111";
        let mmproj_digest = "sha256:2222222222222222";
        fs::write(blobs.join("sha256-1111111111111111"), minimal_gguf_bytes()).unwrap();
        fs::write(blobs.join("sha256-2222222222222222"), minimal_gguf_bytes()).unwrap();

        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "mediaType": "application/vnd.ollama.image.model", "digest": model_digest },
                { "mediaType": "application/vnd.ollama.image.projector", "digest": mmproj_digest }
            ]
        });
        fs::write(manifests.join("7b"), manifest_json.to_string()).unwrap();

        let results = scan_local_models(std::slice::from_ref(&tmp));
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "ollama/qwen2.5:7b");
        assert_eq!(results[0].display_name, "qwen2.5:7b");
        assert_eq!(results[0].source.as_deref(), Some("Ollama"));
        assert!(results[0].supports_vision);
        assert!(results[0].mmproj_path.is_some());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn normalizes_hf_cache_ids_and_skips_blobs_dir() {
        let tmp = std::env::temp_dir().join(format!("bibulm_hf_test_{}", uuid::Uuid::new_v4()));
        let snap = tmp
            .join("models--bartowski--Llama-3.2-1B-GGUF")
            .join("snapshots")
            .join("abcdef1234");
        let blobs = tmp
            .join("models--bartowski--Llama-3.2-1B-GGUF")
            .join("blobs");
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(&blobs).unwrap();

        fs::write(snap.join("Llama-3.2-1B-Q4_K_M.gguf"), minimal_gguf_bytes()).unwrap();
        // Should be ignored because it lives under blobs/
        fs::write(blobs.join("ignored.gguf"), minimal_gguf_bytes()).unwrap();

        let results = scan_local_models(std::slice::from_ref(&tmp));
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].id,
            "hf/bartowski/llama-3.2-1b-gguf/llama-3.2-1b-q4_k_m"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn deduplicates_identical_files_across_duplicate_roots() {
        let tmp = std::env::temp_dir().join(format!("bibulm_dedup_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("test-model.gguf"), minimal_gguf_bytes()).unwrap();

        let results = scan_local_models(&[tmp.clone(), tmp.clone()]);
        assert_eq!(results.len(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_gguf_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        write_gguf_str(buf, v);
    }

    fn write_gguf_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_gguf_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32) {
        write_gguf_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
    }

    fn qwen4_backbone_gguf_bytes(with_embedded_ple: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        let tensor_count = if with_embedded_ple { 2u64 } else { 1u64 };
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        write_gguf_kv_str(&mut buf, "general.architecture", "qwen4");
        write_gguf_kv_str(&mut buf, "general.name", "Qwen4-35B-A3B");
        write_gguf_kv_u32(&mut buf, "qwen4.ple.ngram_size", 3);
        write_gguf_tensor(&mut buf, "token_embd.weight", &[256, 64], 12);
        if with_embedded_ple {
            write_gguf_tensor(&mut buf, "per_layer_token_embd.weight", &[256, 64], 20);
        }
        buf
    }

    fn ple_only_gguf_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        write_gguf_tensor(&mut buf, "per_layer_token_embd.weight", &[256, 64], 20);
        buf
    }

    #[test]
    fn skips_ngram_ple_files_and_auto_pairs_qwen4_models() {
        let tmp = std::env::temp_dir().join(format!("bibulm_ple_scan_{}", uuid::Uuid::new_v4()));

        // Case 1: ngram/ subfolder layout (huggingface-cli style) + unrelated non-PLE model
        let repo_dir = tmp.join("ISTA-DASLab_Qwen4");
        let ngram_dir = repo_dir.join("ngram");
        fs::create_dir_all(&ngram_dir).unwrap();
        let ple_sub = ngram_dir.join("Qwen4-35B-A3B-ngram-BF16.gguf");
        fs::write(&ple_sub, ple_only_gguf_bytes()).unwrap();
        let qwen_sub = repo_dir.join("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf");
        fs::write(&qwen_sub, qwen4_backbone_gguf_bytes(false)).unwrap();
        // Non-PLE model in same folder should NOT pair with the ngram file
        let plain_model = repo_dir.join("Llama-3-8B-Q4_K_M.gguf");
        fs::write(&plain_model, minimal_gguf_bytes()).unwrap();

        let results = scan_local_models(std::slice::from_ref(&tmp));
        assert_eq!(
            results.len(),
            2,
            "ngram file must not appear as standalone model"
        );

        let qwen_entry = results
            .iter()
            .find(|m| m.path == qwen_sub)
            .expect("qwen4 entry missing");
        assert_eq!(qwen_entry.ple_path.as_deref(), Some(ple_sub.as_path()));
        assert_eq!(
            qwen_entry.ple_size_bytes,
            Some(ple_only_gguf_bytes().len() as u64)
        );

        let plain_entry = results
            .iter()
            .find(|m| m.path == plain_model)
            .expect("plain entry missing");
        assert!(plain_entry.ple_path.is_none());

        // Case 2: flat sibling layout (Bibulm SearchView download style)
        let flat_dir = tmp.join("flat_qwen4");
        fs::create_dir_all(&flat_dir).unwrap();
        let ple_flat = flat_dir.join("Qwen4-35B-A3B-ngram-BF16.gguf");
        fs::write(&ple_flat, ple_only_gguf_bytes()).unwrap();
        let qwen_flat = flat_dir.join("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf");
        fs::write(&qwen_flat, qwen4_backbone_gguf_bytes(false)).unwrap();

        let results2 = scan_local_models(std::slice::from_ref(&flat_dir));
        assert_eq!(results2.len(), 1);
        assert_eq!(results2[0].ple_path.as_deref(), Some(ple_flat.as_path()));

        // Case 3: model that already has embedded PLE tensors keeps ple_path == None
        let embedded_dir = tmp.join("embedded_qwen4");
        fs::create_dir_all(&embedded_dir).unwrap();
        fs::write(
            embedded_dir.join("Qwen4-35B-A3B-ngram-BF16.gguf"),
            ple_only_gguf_bytes(),
        )
        .unwrap();
        fs::write(
            embedded_dir.join("Qwen4-35B-A3B-Q4_K_M.gguf"),
            qwen4_backbone_gguf_bytes(true),
        )
        .unwrap();
        let results3 = scan_local_models(std::slice::from_ref(&embedded_dir));
        assert_eq!(results3.len(), 1);
        assert!(results3[0].ple_path.is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn scans_basalt_files_alongside_gguf() {
        let tmp = std::env::temp_dir().join(format!("bibulm_basalt_scan_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("plain.gguf"), minimal_gguf_bytes()).unwrap();

        // Build minimal v2 .basalt pack with meta + experts section
        let meta = r#"{"name":"Qwen4-35B-A3B","gguf_kv":{"general.architecture":"qwen4moe","qwen4moe.context_length":262144,"qwen4moe.block_count":48}}"#;
        let meta_bytes = meta.as_bytes();
        let meta_off = 65536u64;
        let total = meta_off as usize + meta_bytes.len();
        let mut basalt = vec![0u8; total];
        basalt[0..8].copy_from_slice(b"BASALTMF");
        basalt[8..12].copy_from_slice(&2u32.to_le_bytes());
        basalt[12..16].copy_from_slice(&2u32.to_le_bytes());
        basalt[16..24].copy_from_slice(&(total as u64).to_le_bytes());
        basalt[64..68].copy_from_slice(b"meta");
        basalt[64 + 64..64 + 72].copy_from_slice(&meta_off.to_le_bytes());
        basalt[64 + 72..64 + 80].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        basalt[192..199].copy_from_slice(b"experts");
        basalt[meta_off as usize..].copy_from_slice(meta_bytes);
        fs::write(tmp.join("Qwen4-35B-A3B-NVFP4.basalt"), &basalt).unwrap();

        let results = scan_local_models(std::slice::from_ref(&tmp));
        assert_eq!(results.len(), 2);
        let b = results.iter().find(|m| m.format == "basalt").unwrap();
        assert_eq!(b.id, "qwen4-35b-a3b-nvfp4");
        assert_eq!(b.display_name, "Qwen4-35B-A3B");
        assert_eq!(b.architecture.as_deref(), Some("qwen4moe"));
        assert_eq!(b.quantization.as_deref(), Some("NVFP4"));
        assert_eq!(b.max_context_length, Some(262144));
        assert!(b.is_moe);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn scans_safetensors_directories_and_deletes_dir_cleanly() {
        let tmp = std::env::temp_dir().join(format!("bibulm_st_scan_{}", uuid::Uuid::new_v4()));
        let model_dir = tmp.join("Qwen").join("Qwen4-35B-A3B-FP8");
        fs::create_dir_all(&model_dir).unwrap();
        let cfg = serde_json::json!({
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "quantization_config": { "quant_method": "fp8" }
        });
        fs::write(model_dir.join("config.json"), cfg.to_string()).unwrap();
        let hdr = serde_json::json!({
            "model.embed_tokens.weight": { "dtype": "BF16", "shape": [100, 2048], "data_offsets": [0, 409600] }
        });
        let hb = hdr.to_string();
        let mut sf = Vec::new();
        sf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        sf.extend_from_slice(hb.as_bytes());
        fs::write(model_dir.join("model.safetensors"), sf).unwrap();

        let results = scan_local_models(std::slice::from_ref(&tmp));
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].format, "safetensors");
        assert_eq!(results[0].id, "qwen/qwen4-35b-a3b-fp8");
        assert_eq!(results[0].quantization.as_deref(), Some("FP8"));
        assert!(results[0].gguf.is_some());

        let deleted = delete_local_model(&model_dir).unwrap();
        assert_eq!(deleted, 2);
        assert!(!model_dir.exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn root_dir_with_safetensors_is_never_registered_as_deletable_model() {
        let tmp = std::env::temp_dir().join(format!("bibulm_st_root_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
        fs::write(tmp.join("model.safetensors"), b"dummy").unwrap();

        let results = scan_local_models(std::slice::from_ref(&tmp));
        assert!(results.iter().all(|e| e.path != tmp));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn skips_strata_prepared_trunks_and_packs_while_keeping_source_gguf() {
        let tmp = std::env::temp_dir().join(format!("bibulm_strata_skip_{}", uuid::Uuid::new_v4()));
        let orig_dir = tmp.join("ISTA-DASLab").join("Qwen4-35B-A3B-GSQ-RCO-GGUF");
        let prep_dir = tmp
            .join("ISTA-DASLab")
            .join("models")
            .join("qwen4-35b-a3b")
            .join("prepared")
            .join("GSQ-RCO-IQ3_XXS");
        let pack_dir = tmp
            .join("ISTA-DASLab")
            .join("packs")
            .join("qwen4-35b-a3b-gsq-rco-iq3_xxs");
        fs::create_dir_all(&orig_dir).unwrap();
        fs::create_dir_all(&prep_dir).unwrap();
        fs::create_dir_all(&pack_dir).unwrap();

        let real_gguf = orig_dir.join("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
        fs::write(&real_gguf, minimal_gguf_bytes()).unwrap();
        fs::write(
            orig_dir.join("Qwen4-35B-A3B-ngram-BF16.gguf"),
            minimal_gguf_bytes(),
        )
        .unwrap();

        let trunk_gguf = prep_dir.join("trunk40-GSQ-RCO-IQ3_XXS.gguf");
        fs::write(&trunk_gguf, minimal_gguf_bytes()).unwrap();
        fs::write(
            prep_dir.join("trunk40-GSQ-RCO-IQ3_XXS.gguf.prepared.json"),
            b"{}",
        )
        .unwrap();

        fs::write(pack_dir.join(".strata-prepared.json"), b"{}").unwrap();
        fs::write(pack_dir.join("extra.gguf"), minimal_gguf_bytes()).unwrap();

        let results = scan_local_models(std::slice::from_ref(&tmp));
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].path, real_gguf);

        let _ = fs::remove_dir_all(&tmp);
    }
}
