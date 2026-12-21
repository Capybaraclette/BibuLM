//! Tauri-free port of the model library and runtime commands from
//! `src-tauri/src/commands/{models,runtime}.rs`, plus the shared live-memory-context helper
//! from `hardware.rs`. Every function operates on [`AppState`] directly and publishes UI
//! events through [`AppState::emit`], so both desktop shells can share one command layer.

use crate::backend::events::AppEvent;
use crate::backend::state::AppState;
use bibulm_core::{
    AppSettings, DraftCompatibilityReport, ExternalModelSource, GgufMetadata, GuardrailLevel,
    InstalledRuntimeRecord, LiveMemoryContext, LoadConfig, MemoryEstimate, MoeOffloadMode,
    auto_fit_moe, auto_fit_moe_with_sizes, check_draft_compatibility, default_data_dir,
    discover_external_model_sources, estimate_memory_usage_with_context,
    estimate_memory_usage_with_sizes, parse_basalt_file, parse_gguf_file, parse_hf_model_dir,
};
use bibulm_models::{
    DownloadJobState, HfDownloadFile, HfModelDetail, HfModelFormat, HfModelSummary, HfSortOrder,
    LocalModelEntry, delete_local_model, get_hf_model_detail, inspect_hf_repo_for_vllm,
    scan_local_models_with_external, search_hf_models_by_format,
};
use bibulm_runtime::{
    BasaltPrerequisites, DiscoveredCliFlag, LlamaRelease, LlamaServerMetrics, LoadedModelInfo,
    RuntimeBackendVariant, ServerLogEntry, StrataPrerequisites, VllmPrerequisites,
    build_basalt_serve_args, build_editable_basalt_args, build_editable_llama_args,
    build_editable_strata_args, build_editable_vllm_args, build_llama_server_args,
    build_strata_launch_args, build_vllm_docker_run_plan, check_basalt_prerequisites,
    check_strata_prerequisites, check_vllm_prerequisites, detect_docker_execution_context,
    discover_runtime_cli_flags, fetch_basalt_releases, fetch_llama_cpp_releases,
    fetch_runtime_server_metrics, fetch_strata_releases, fetch_vllm_releases, format_cli_args,
    format_cli_preview, install_runtime_variant, is_basalt_backend, is_basalt_runtime,
    is_hf_repo_path, is_strata_backend, is_strata_runtime, is_vllm_backend, is_vllm_runtime,
    prune_old_runtimes, register_custom_runtime, register_custom_vllm_image,
    register_detected_strata_runtime, select_runtime_for_model_with_engine, uninstall_runtime,
    vllm_image_from_server_exe,
};
use std::path::PathBuf;
use std::sync::Arc;

// Shared live-memory helper (src-tauri/src/commands/hardware.rs).

/// Computes the live [`LiveMemoryContext`] used for memory estimation. When `replacing_model_id`
/// names an already-loaded model, its own VRAM/RAM is reclaimed because reloading it unloads the
/// current instance first.
pub async fn compute_live_memory_context(
    state: &Arc<AppState>,
    disabled_gpu_ids: &[u32],
    replacing_model_id: Option<&str>,
) -> Result<LiveMemoryContext, String> {
    let budget = {
        let mut hw = state
            .hardware
            .lock()
            .map_err(|_| "Hardware mutex poisoned")?;
        hw.memory_budget(disabled_gpu_ids)
    };

    let (reclaim_vram, reclaim_ram) = if let Some(mid) = replacing_model_id {
        if let Some(loaded) = state.supervisor.resolve_loaded(mid).await {
            let v = loaded
                .placement
                .process_vram_mib
                .filter(|&x| x > 1.0)
                .unwrap_or_else(|| loaded.placement.total_gpu_mib())
                .max(0.0);
            let r = loaded
                .placement
                .process_ram_mib
                .filter(|&x| x > 1.0)
                .unwrap_or_else(|| loaded.placement.total_cpu_mib())
                .max(0.0);
            (v, r)
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    let effective_vram_used = (budget.vram_used_avg_mib - reclaim_vram).max(0.0);
    let effective_vram_avail =
        (budget.vram_total_mib - effective_vram_used).clamp(0.0, budget.vram_total_mib);
    let effective_ram_used = (budget.ram_used_avg_mib - reclaim_ram).max(0.0);
    let effective_ram_avail =
        (budget.ram_total_mib - effective_ram_used).clamp(0.0, budget.ram_total_mib);

    Ok(LiveMemoryContext {
        hardware_vram_total_mib: budget.vram_total_mib,
        current_vram_used_mib: effective_vram_used,
        available_vram_mib: effective_vram_avail,
        hardware_ram_total_mib: budget.ram_total_mib,
        current_ram_used_mib: effective_ram_used,
        available_ram_mib: effective_ram_avail,
        vram_sample_count: budget.sample_count,
    })
}

// Model library commands (src-tauri/src/commands/models.rs).

/// Invalidates the models cache and rescans every configured model directory.
pub async fn scan_local_library(state: &Arc<AppState>) -> Result<Vec<LocalModelEntry>, String> {
    state.gateway.invalidate_models_cache().await;
    let (dirs, auto_discover) = {
        let s = state.settings.read().await;
        (s.models_dirs.clone(), s.auto_discover_external_models)
    };
    tokio::task::spawn_blocking(move || scan_local_models_with_external(&dirs, auto_discover))
        .await
        .map_err(|e| e.to_string())
}

/// Lists external model sources discovered on disk (without scanning the models).
pub async fn list_discovered_model_sources() -> Result<Vec<ExternalModelSource>, String> {
    tokio::task::spawn_blocking(discover_external_model_sources)
        .await
        .map_err(|e| e.to_string())
}

/// Checks whether a draft GGUF model is compatible with the main GGUF model.
pub async fn check_draft_model_compatibility(
    main_path: String,
    draft_path: String,
) -> Result<DraftCompatibilityReport, String> {
    let main_p = PathBuf::from(main_path);
    let draft_p = PathBuf::from(draft_path);
    tokio::task::spawn_blocking(move || {
        let main_meta = parse_gguf_file(&main_p).map_err(|e| e.to_string())?;
        let draft_meta = parse_gguf_file(&draft_p).map_err(|e| e.to_string())?;
        Ok(check_draft_compatibility(&main_meta, &draft_meta))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Estimates memory usage for a model against live hardware telemetry, honoring guardrails.
pub async fn estimate_model_memory(
    state: &Arc<AppState>,
    gguf: GgufMetadata,
    config: LoadConfig,
    replacing_model_id: Option<String>,
) -> Result<MemoryEstimate, String> {
    let settings = state.settings.read().await.clone();
    let live_ctx = compute_live_memory_context(
        state,
        &settings.disabled_gpu_ids,
        replacing_model_id.as_deref(),
    )
    .await?;
    Ok(estimate_memory_usage_with_context(
        &gguf,
        &config,
        live_ctx,
        settings.guardrail_level,
    ))
}

/// Estimates memory usage against a caller-provided [`LiveMemoryContext`] and explicit sizes.
pub async fn estimate_model_memory_with_context(
    gguf: GgufMetadata,
    config: LoadConfig,
    live_ctx: LiveMemoryContext,
    guardrail: GuardrailLevel,
    mmproj_size_bytes: Option<u64>,
    draft_size_bytes: Option<u64>,
) -> Result<MemoryEstimate, String> {
    Ok(estimate_memory_usage_with_sizes(
        &gguf,
        &config,
        live_ctx,
        guardrail,
        mmproj_size_bytes,
        draft_size_bytes,
    ))
}

/// Picks a MoE offload mode that fits the live VRAM budget with safety headroom.
pub async fn compute_auto_fit_moe(
    state: &Arc<AppState>,
    gguf: GgufMetadata,
    config: LoadConfig,
    replacing_model_id: Option<String>,
) -> Result<MoeOffloadMode, String> {
    let disabled = state.settings.read().await.disabled_gpu_ids.clone();
    let live_ctx =
        compute_live_memory_context(state, &disabled, replacing_model_id.as_deref()).await?;
    let headroom = if live_ctx.current_vram_used_mib > 0.0 {
        512.0
    } else {
        768.0
    };
    Ok(auto_fit_moe(
        &gguf,
        &config,
        live_ctx.available_vram_mib,
        headroom,
    ))
}

/// Picks a MoE offload mode against a caller-provided [`LiveMemoryContext`].
pub async fn compute_auto_fit_moe_with_context(
    gguf: GgufMetadata,
    config: LoadConfig,
    live_ctx: LiveMemoryContext,
    mmproj_size_bytes: Option<u64>,
) -> Result<MoeOffloadMode, String> {
    let headroom = if live_ctx.current_vram_used_mib > 0.0 {
        512.0
    } else {
        768.0
    };
    Ok(auto_fit_moe_with_sizes(
        &gguf,
        &config,
        live_ctx.available_vram_mib,
        headroom,
        mmproj_size_bytes,
    ))
}

/// Builds a human-readable preview of the CLI command that would launch the model.
pub async fn preview_llama_cli(
    state: &Arc<AppState>,
    config: LoadConfig,
) -> Result<String, String> {
    let active_rt_id = state
        .settings
        .try_read()
        .ok()
        .and_then(|s| s.active_runtime_id.clone());
    let runtimes = state.db.list_runtimes().unwrap_or_default();
    let matched_rt = select_runtime_for_model_with_engine(
        &runtimes,
        config.runtime_id.as_deref(),
        active_rt_id.as_deref(),
        &config.model_path,
        config.engine.as_deref(),
    )
    .ok();
    let is_vllm = config.engine.as_deref() == Some("vllm")
        || is_hf_repo_path(&config.model_path)
        || config.model_path.is_dir()
        || matched_rt
            .is_some_and(|r| is_vllm_runtime(&r.backend, std::path::Path::new(&r.server_exe)));

    if is_vllm {
        let image = matched_rt
            .and_then(|r| vllm_image_from_server_exe(std::path::Path::new(&r.server_exe)))
            .unwrap_or_else(|| "vllm/vllm-openai:latest".to_string());
        let backend = matched_rt
            .map(|r| r.backend.as_str())
            .unwrap_or("vllm-cuda");
        let docker_ctx = detect_docker_execution_context().await;
        let hf_token = state
            .settings
            .try_read()
            .ok()
            .and_then(|s| s.hf_token.clone());
        let plan = build_vllm_docker_run_plan(
            &image,
            backend,
            &config,
            "preview",
            51000,
            hf_token.as_deref(),
            &docker_ctx,
        )
        .map_err(|e| e.to_string())?;
        return Ok(format_cli_preview(
            Some(std::path::Path::new("docker")),
            &plan.redacted_docker_args,
        ));
    }

    let is_basalt = config
        .model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
        || matched_rt
            .is_some_and(|r| is_basalt_runtime(&r.backend, std::path::Path::new(&r.server_exe)));
    let is_strata = !is_basalt
        && (config
            .engine
            .as_deref()
            .is_some_and(|e| e.eq_ignore_ascii_case("strata"))
            || matched_rt.is_some_and(|r| {
                is_strata_runtime(&r.backend, std::path::Path::new(&r.server_exe))
            }));

    let server_exe = matched_rt
        .map(|r| PathBuf::from(&r.server_exe))
        .unwrap_or_else(|| {
            PathBuf::from(match (is_basalt, is_strata, cfg!(windows)) {
                (true, _, true) => "basalt.exe",
                (true, _, false) => "basalt",
                (false, true, true) => "strata.exe",
                (false, true, false) => "strata",
                (false, false, true) => "llama-server.exe",
                (false, false, false) => "llama-server",
            })
        });

    let args = if is_basalt {
        build_basalt_serve_args(&config, "127.0.0.1", 51000)
    } else if is_strata {
        build_strata_launch_args(&config, "127.0.0.1", 51000)
    } else {
        build_llama_server_args(&config, "127.0.0.1", 51000)
    };
    Ok(format_cli_preview(Some(&server_exe), &args))
}

/// Builds the editable CLI argument string for the model (custom args win when set).
pub async fn format_llama_cli_args(
    state: &Arc<AppState>,
    config: LoadConfig,
) -> Result<String, String> {
    if let Some(raw) = config.custom_cli_args {
        return Ok(raw);
    }
    let active_rt_id = state
        .settings
        .try_read()
        .ok()
        .and_then(|s| s.active_runtime_id.clone());
    let runtimes = state.db.list_runtimes().unwrap_or_default();
    let matched_rt = select_runtime_for_model_with_engine(
        &runtimes,
        config.runtime_id.as_deref(),
        active_rt_id.as_deref(),
        &config.model_path,
        config.engine.as_deref(),
    )
    .ok();
    let is_vllm = config.engine.as_deref() == Some("vllm")
        || is_hf_repo_path(&config.model_path)
        || config.model_path.is_dir()
        || matched_rt
            .is_some_and(|r| is_vllm_runtime(&r.backend, std::path::Path::new(&r.server_exe)));
    if is_vllm {
        return Ok(format_cli_args(&build_editable_vllm_args(&config)));
    }
    let is_basalt = config
        .model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
        || matched_rt
            .is_some_and(|r| is_basalt_runtime(&r.backend, std::path::Path::new(&r.server_exe)));
    let is_strata = !is_basalt
        && (config
            .engine
            .as_deref()
            .is_some_and(|e| e.eq_ignore_ascii_case("strata"))
            || matched_rt.is_some_and(|r| {
                is_strata_runtime(&r.backend, std::path::Path::new(&r.server_exe))
            }));

    let args = if is_basalt {
        build_editable_basalt_args(&config)
    } else if is_strata {
        build_editable_strata_args(&config)
    } else {
        build_editable_llama_args(&config)
    };
    Ok(format_cli_args(&args))
}

/// Deletes the files belonging to a local model and invalidates the models cache.
pub async fn delete_local_model_files(
    state: &Arc<AppState>,
    path: String,
) -> Result<usize, String> {
    let p = PathBuf::from(path);
    let deleted = tokio::task::spawn_blocking(move || delete_local_model(&p))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    state.gateway.invalidate_models_cache().await;
    Ok(deleted)
}

/// Opens the platform file manager with the given path (or its parent directory) selected.
pub fn reveal_in_explorer(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    #[cfg(target_os = "windows")]
    {
        if p.is_file() {
            std::process::Command::new("explorer.exe")
                .arg(format!("/select,{}", p.to_string_lossy()))
                .spawn()
                .map_err(|e| e.to_string())?;
        } else {
            let dir = if p.is_dir() {
                p
            } else {
                p.parent().map(PathBuf::from).unwrap_or(p)
            };
            std::process::Command::new("explorer.exe")
                .arg(dir)
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        if p.is_file() {
            std::process::Command::new("open")
                .arg("-R")
                .arg(&p)
                .spawn()
                .map_err(|e| e.to_string())?;
        } else {
            let dir = if p.is_dir() {
                p
            } else {
                p.parent().map(PathBuf::from).unwrap_or(p)
            };
            std::process::Command::new("open")
                .arg(dir)
                .spawn()
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        let dir = if p.is_dir() {
            p
        } else {
            p.parent().map(PathBuf::from).unwrap_or(p)
        };
        std::process::Command::new("xdg-open")
            .arg(dir)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let _ = p;
        Ok(())
    }
}

/// Reads a template/text file (chat templates, GBNF grammars) for preview, restricted to files
/// inside the configured model/template directories.
pub async fn read_text_file_preview(state: &Arc<AppState>, path: String) -> Result<String, String> {
    use std::io::Read;
    let settings = state.settings.read().await.clone();
    let p = PathBuf::from(path);

    tokio::task::spawn_blocking(move || {
        let canon = std::fs::canonicalize(&p).map_err(|e| e.to_string())?;
        if !canon.is_file() {
            return Err("Target path is not a file.".to_string());
        }
        let ext_ok = canon
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "jinja" | "j2" | "txt" | "tmpl" | "json" | "gbnf"
                )
            });
        if !ext_ok {
            return Err("Only template/text files (.jinja, .j2, .txt, .tmpl, .json, .gbnf) can be previewed.".to_string());
        }

        let templates_dir = default_data_dir().join("templates");
        let mut allowed_roots = settings.models_dirs.clone();
        allowed_roots.push(templates_dir);
        if settings.auto_discover_external_models {
            for ext in discover_external_model_sources() {
                allowed_roots.push(ext.path);
            }
        }
        let in_allowed_root =
            bibulm_core::canonical_file_within(&canon, &allowed_roots, &[]).is_some();
        if !in_allowed_root {
            return Err("Access denied: file is outside configured model/template directories.".to_string());
        }

        let mut f = std::fs::File::open(&canon).map_err(|e| e.to_string())?;
        let mut buf = Vec::with_capacity(8192);
        f.by_ref()
            .take(64 * 1024)
            .read_to_end(&mut buf)
            .map_err(|e| e.to_string())?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    })
    .await
    .map_err(|e| e.to_string())?
}

// HuggingFace model search & downloads (src-tauri/src/commands/models.rs).

/// Searches HuggingFace models by format, sort order, and optional extra filter.
pub async fn search_hf_models(
    state: &Arc<AppState>,
    query: String,
    sort: HfSortOrder,
    extra_filter: Option<String>,
    model_format: Option<String>,
) -> Result<Vec<HfModelSummary>, String> {
    let token = state.settings.read().await.hf_token.clone();
    let fmt = match model_format.as_deref() {
        Some("basalt") => HfModelFormat::Basalt,
        Some("safetensors") | Some("vllm") => HfModelFormat::Safetensors,
        Some("all") => HfModelFormat::All,
        _ => HfModelFormat::Gguf,
    };
    search_hf_models_by_format(
        &query,
        sort,
        fmt,
        extra_filter.as_deref(),
        30,
        token.as_deref(),
    )
    .await
    .map_err(|e| e.to_string())
}

/// Inspects a HuggingFace repo and registers it as a local vLLM model entry.
pub async fn inspect_hf_repo_for_vllm_cmd(
    state: &Arc<AppState>,
    repo_id: String,
) -> Result<LocalModelEntry, String> {
    let token = state.settings.read().await.hf_token.clone();
    inspect_hf_repo_for_vllm(&repo_id, token.as_deref())
        .await
        .map_err(|e| e.to_string())
}

/// Fetches HuggingFace model details sized against the given (or live hardware) VRAM/RAM budget.
pub async fn get_hf_model_detail_cmd(
    state: &Arc<AppState>,
    repo_id: String,
    target_vram_bytes: Option<u64>,
    target_ram_bytes: Option<u64>,
) -> Result<HfModelDetail, String> {
    let settings = state.settings.read().await.clone();
    let (avail_vram, avail_ram) = if let (Some(v), Some(r)) = (target_vram_bytes, target_ram_bytes)
    {
        (v, r)
    } else {
        let hw = state
            .hardware
            .lock()
            .map_err(|_| "Hardware mutex poisoned")?;
        let prof = hw.profile();
        let vram: u64 = prof
            .gpus
            .iter()
            .filter(|g| !settings.disabled_gpu_ids.contains(&g.device_id))
            .map(|g| g.vram_total_bytes)
            .sum();
        (vram, prof.ram_total_bytes)
    };
    get_hf_model_detail(
        &repo_id,
        settings.hf_token.as_deref(),
        avail_vram,
        avail_ram,
    )
    .await
    .map_err(|e| e.to_string())
}

/// Enqueues a HuggingFace model download into the selected model directory.
pub async fn enqueue_model_download(
    state: &Arc<AppState>,
    title: String,
    repo_id: String,
    files: Vec<HfDownloadFile>,
) -> Result<DownloadJobState, String> {
    let settings = state.settings.read().await.clone();
    let safe_sub: PathBuf = repo_id
        .split('/')
        .map(|seg| {
            seg.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect::<String>()
        })
        .collect();
    let dest_dir = settings.primary_models_dir().join(safe_sub);

    Ok(state
        .downloads
        .enqueue_model_download(title, repo_id, dest_dir, files, settings.hf_token)
        .await)
}

/// Lists every download job (models & runtimes).
pub async fn list_downloads(state: &Arc<AppState>) -> Result<Vec<DownloadJobState>, String> {
    Ok(state.downloads.list_jobs().await)
}

/// Pauses a running download job.
pub async fn pause_download(state: &Arc<AppState>, id: String) -> Result<bool, String> {
    Ok(state.downloads.pause(&id).await)
}

/// Resumes or retries a paused/failed download job.
pub async fn resume_download(state: &Arc<AppState>, id: String) -> Result<bool, String> {
    let tok = state.settings.read().await.hf_token.clone();
    Ok(state.downloads.resume_or_retry(&id, tok).await)
}

/// Cancels a download job.
pub async fn cancel_download(state: &Arc<AppState>, id: String) -> Result<bool, String> {
    Ok(state.downloads.cancel(&id).await)
}

/// Clears completed/cancelled jobs from the download queue.
pub async fn clear_completed_downloads(state: &Arc<AppState>) -> Result<(), String> {
    state.downloads.clear_completed().await;
    Ok(())
}

// Runtime management commands (src-tauri/src/commands/runtime.rs).

/// Fetches GitHub releases for the requested engine (basalt, vllm, strata, or llama.cpp).
pub async fn fetch_github_releases(
    state: &Arc<AppState>,
    engine: Option<String>,
) -> Result<Vec<LlamaRelease>, String> {
    let token = state.settings.read().await.github_token.clone();
    let hw_ctx = state
        .link_hw_snapshot
        .read()
        .await
        .to_runtime_match_context();
    if engine.as_deref() == Some("basalt") {
        fetch_basalt_releases(token.as_deref(), &hw_ctx)
            .await
            .map_err(|e| e.to_string())
    } else if engine.as_deref() == Some("vllm") {
        fetch_vllm_releases(token.as_deref(), &hw_ctx)
            .await
            .map_err(|e| e.to_string())
    } else if engine.as_deref() == Some("strata") {
        fetch_strata_releases(token.as_deref(), &hw_ctx)
            .await
            .map_err(|e| e.to_string())
    } else {
        fetch_llama_cpp_releases(token.as_deref(), &hw_ctx)
            .await
            .map_err(|e| e.to_string())
    }
}

/// Checks whether the host meets Strata's prerequisites.
pub async fn check_strata_prerequisites_cmd(
    state: &Arc<AppState>,
) -> Result<StrataPrerequisites, String> {
    let hw_ctx = state
        .link_hw_snapshot
        .read()
        .await
        .to_runtime_match_context();
    tokio::task::spawn_blocking(move || check_strata_prerequisites(&hw_ctx))
        .await
        .map_err(|e| e.to_string())
}

/// Registers a detected Strata runtime and makes it active when none is set.
pub async fn detect_strata_runtime_cmd(
    state: &Arc<AppState>,
) -> Result<InstalledRuntimeRecord, String> {
    let db = state.db.clone();
    let rec = tokio::task::spawn_blocking(move || register_detected_strata_runtime(&db))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let mut s = state.settings.write().await;
    if s.active_runtime_id.is_none() {
        s.active_runtime_id = Some(rec.id.clone());
        let _ = state.db.save_settings(&s);
    }
    Ok(rec)
}

/// Checks whether the host meets vLLM (Docker) prerequisites.
pub async fn check_vllm_prerequisites_cmd(
    state: &Arc<AppState>,
) -> Result<VllmPrerequisites, String> {
    let hw_ctx = state
        .link_hw_snapshot
        .read()
        .await
        .to_runtime_match_context();
    tokio::task::spawn_blocking(move || check_vllm_prerequisites(&hw_ctx))
        .await
        .map_err(|e| e.to_string())
}

/// Checks whether the host meets Basalt's prerequisites.
pub async fn check_basalt_prerequisites_cmd(
    state: &Arc<AppState>,
) -> Result<BasaltPrerequisites, String> {
    let runtimes_dir = state.settings.read().await.runtimes_dir.clone();
    let hw_ctx = state
        .link_hw_snapshot
        .read()
        .await
        .to_runtime_match_context();
    tokio::task::spawn_blocking(move || check_basalt_prerequisites(&runtimes_dir, &hw_ctx))
        .await
        .map_err(|e| e.to_string())
}

/// Lists every installed runtime record.
pub fn list_installed_runtimes(
    state: &Arc<AppState>,
) -> Result<Vec<InstalledRuntimeRecord>, String> {
    state.db.list_runtimes().map_err(|e| e.to_string())
}

/// Downloads, extracts, and registers a runtime variant, forwarding install progress into the
/// download queue, then prunes old runtimes past the configured keep count.
pub async fn install_runtime(
    state: &Arc<AppState>,
    variant: RuntimeBackendVariant,
    release_notes: Option<String>,
) -> Result<InstalledRuntimeRecord, String> {
    let settings = state.settings.read().await.clone();
    let engine_label = if is_basalt_backend(&variant.backend) {
        "Basalt"
    } else if is_vllm_backend(&variant.backend) {
        "vLLM (Docker)"
    } else if is_strata_backend(&variant.backend) {
        "Strata"
    } else {
        "llama.cpp"
    };
    let target_dest_dir = settings
        .runtimes_dir
        .join(&variant.id)
        .to_string_lossy()
        .into_owned();
    let mut base_job = DownloadJobState::runtime_install(
        format!("{engine_label} {} ({})", variant.tag, variant.backend),
        target_dest_dir,
        variant.total_size_bytes,
    );
    base_job.repo_id = Some(if is_vllm_backend(&variant.backend) {
        "vllm/vllm-openai".to_string()
    } else if is_basalt_backend(&variant.backend) {
        "jesdga95/basalt".to_string()
    } else if is_strata_backend(&variant.backend) {
        "Niko1221/Strata".to_string()
    } else {
        "ggml-org/llama.cpp".to_string()
    });

    if !state
        .downloads
        .try_start_external_job(base_job.clone())
        .await
    {
        return Err("This runtime variant is already being installed.".to_string());
    }

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<bibulm_runtime::InstallProgress>();
    let fwd_downloads = state.downloads.clone();
    let fwd_base = base_job.clone();
    let forwarder = tokio::spawn(async move {
        let mut last: Option<std::time::Instant> = None;
        let mut last_stage = String::new();
        while let Some(prog) = rx.recv().await {
            if prog.stage != last_stage
                || last.is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(250))
            {
                last = Some(std::time::Instant::now());
                last_stage = prog.stage.clone();
                let snap =
                    fwd_base.with_progress(prog.stage, prog.downloaded_bytes, prog.total_bytes);
                fwd_downloads.update_external_progress(snap).await;
            }
        }
    });

    let res = install_runtime_variant(
        &state.db,
        &settings.runtimes_dir,
        &variant,
        release_notes,
        settings.github_token.as_deref(),
        move |prog| {
            let _ = tx.send(prog);
        },
    )
    .await;
    let _ = forwarder.await;

    let outcome = res
        .as_ref()
        .map(|rec| rec.install_dir.clone())
        .map_err(|e| e.to_string());
    state
        .downloads
        .record_external_job(base_job.finished(outcome))
        .await;
    let rec = res.map_err(|e| e.to_string())?;

    let in_use: Vec<String> = state
        .supervisor
        .list_loaded()
        .await
        .into_iter()
        .map(|m| m.runtime_id)
        .collect();
    let keep_old = {
        let mut s = state.settings.write().await;
        if s.active_runtime_id.is_none()
            || (!is_basalt_backend(&rec.backend)
                && !is_vllm_backend(&rec.backend)
                && !is_strata_backend(&rec.backend))
        {
            s.active_runtime_id = Some(rec.id.clone());
            let _ = state.db.save_settings(&s);
        }
        s.old_runtimes_to_keep
    };
    let db_for_prune = state.db.clone();
    let rec_for_prune = rec.clone();
    let _ = tokio::task::spawn_blocking(move || {
        prune_old_runtimes(&db_for_prune, &rec_for_prune, keep_old, &in_use)
    })
    .await;
    Ok(rec)
}

/// Registers a custom runtime executable and makes it active when none is set.
pub async fn register_custom_runtime_cmd(
    state: &Arc<AppState>,
    display_name: String,
    path: String,
) -> Result<InstalledRuntimeRecord, String> {
    let rec = register_custom_runtime(&state.db, display_name, &PathBuf::from(path))
        .map_err(|e| e.to_string())?;
    let mut s = state.settings.write().await;
    if s.active_runtime_id.is_none()
        || (!is_basalt_backend(&rec.backend)
            && !is_vllm_backend(&rec.backend)
            && !is_strata_backend(&rec.backend))
    {
        s.active_runtime_id = Some(rec.id.clone());
        let _ = state.db.save_settings(&s);
    }
    Ok(rec)
}

/// Registers a custom vLLM Docker image as a runtime.
pub async fn register_custom_vllm_image_cmd(
    state: &Arc<AppState>,
    display_name: String,
    image: String,
    backend: Option<String>,
) -> Result<InstalledRuntimeRecord, String> {
    let backend_str = backend.unwrap_or_else(|| "vllm-cuda".to_string());
    let rec = register_custom_vllm_image(&state.db, display_name, &image, &backend_str)
        .await
        .map_err(|e| e.to_string())?;
    let mut s = state.settings.write().await;
    if s.active_runtime_id.is_none() {
        s.active_runtime_id = Some(rec.id.clone());
        let _ = state.db.save_settings(&s);
    }
    Ok(rec)
}

/// Uninstalls a runtime and re-points the active runtime when the removed one was active.
pub async fn uninstall_runtime_cmd(state: &Arc<AppState>, id: String) -> Result<(), String> {
    let db = state.db.clone();
    let id_for_uninstall = id.clone();
    tokio::task::spawn_blocking(move || uninstall_runtime(&db, &id_for_uninstall))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let mut s = state.settings.write().await;
    if s.active_runtime_id.as_deref() == Some(id.as_str()) {
        s.active_runtime_id = state
            .db
            .list_runtimes()
            .ok()
            .and_then(|list| list.into_iter().next().map(|r| r.id));
        let _ = state.db.save_settings(&s);
    }
    Ok(())
}

/// Sets the active runtime id and persists the change.
pub async fn set_active_runtime(
    state: &Arc<AppState>,
    runtime_id: String,
) -> Result<AppSettings, String> {
    let mut s = state.settings.write().await;
    s.active_runtime_id = Some(runtime_id);
    state.db.save_settings(&s).map_err(|e| e.to_string())?;
    Ok(s.clone())
}

/// Discovers CLI flags exposed by a runtime's `llama-server --help` output.
pub async fn discover_runtime_flags(
    state: &Arc<AppState>,
    runtime_id: Option<String>,
) -> Result<Vec<DiscoveredCliFlag>, String> {
    let active_id = state.settings.read().await.active_runtime_id.clone();
    let runtimes = state.db.list_runtimes().map_err(|e| e.to_string())?;
    let preferred = runtime_id.as_deref().or(active_id.as_deref());
    let runtime = preferred
        .and_then(|id| runtimes.iter().find(|r| r.id == id))
        .or_else(|| runtimes.first())
        .ok_or_else(|| "No llama.cpp runtime installed.".to_string())?;
    discover_runtime_cli_flags(&PathBuf::from(&runtime.server_exe)).await
}

/// Fetches live llama-server metrics from a loaded model (2s timeout, best effort).
pub async fn get_loaded_model_metrics(
    state: &Arc<AppState>,
    model_id: String,
) -> Result<LlamaServerMetrics, String> {
    let loaded = state
        .supervisor
        .resolve_loaded(&model_id)
        .await
        .ok_or_else(|| format!("Model '{model_id}' is not currently loaded."))?;
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .map_err(|e| e.to_string())?;
    fetch_runtime_server_metrics(&client, &loaded.upstream_host, loaded.port).await
}

/// Loads a model with memory guardrail checks, resets the rolling VRAM average afterwards, and
/// publishes [`AppEvent::LoadedModelsChanged`] plus a peer-state notification.
#[allow(clippy::too_many_arguments)]
pub async fn load_model_cmd(
    state: &Arc<AppState>,
    model_id: String,
    display_name: String,
    config: LoadConfig,
    remember_preset: bool,
    force_override: Option<bool>,
) -> Result<LoadedModelInfo, String> {
    if remember_preset {
        let _ = state.db.save_model_preset(&model_id, &config);
    }

    let settings = state.settings.read().await.clone();
    let runtimes = state.db.list_runtimes().map_err(|e| e.to_string())?;
    let runtime = select_runtime_for_model_with_engine(
        &runtimes,
        config.runtime_id.as_deref(),
        settings.active_runtime_id.as_deref(),
        &config.model_path,
        config.engine.as_deref(),
    )?
    .clone();

    let live_ctx =
        compute_live_memory_context(state, &settings.disabled_gpu_ids, Some(&model_id)).await?;
    let model_path_clone = config.model_path.clone();
    let config_for_est = config.clone();
    let guardrail = settings.guardrail_level;
    let hf_meta = if is_hf_repo_path(&config.model_path) {
        inspect_hf_repo_for_vllm(
            &config.model_path.to_string_lossy(),
            settings.hf_token.as_deref(),
        )
        .await
        .ok()
        .and_then(|entry| {
            let mmproj_sz = entry.mmproj_size_bytes.filter(|&b| b > 0);
            entry.gguf.map(|gguf| (gguf, mmproj_sz))
        })
    } else {
        None
    };

    let estimate = if let Some((meta, mmproj_sz)) = hf_meta {
        Some(estimate_memory_usage_with_sizes(
            &meta,
            &config_for_est,
            live_ctx,
            guardrail,
            mmproj_sz,
            None,
        ))
    } else {
        tokio::task::spawn_blocking(move || {
            let meta_with_mmproj = if model_path_clone.is_dir() {
                parse_hf_model_dir(&model_path_clone).ok().map(|m| {
                    let vision = (m.vision_bytes > 0).then_some(m.vision_bytes);
                    (m.to_gguf_metadata(), vision)
                })
            } else if model_path_clone
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
            {
                parse_basalt_file(&model_path_clone)
                    .ok()
                    .map(|m| (m.to_gguf_metadata(), None))
            } else {
                parse_gguf_file(&model_path_clone).ok().map(|m| (m, None))
            };
            meta_with_mmproj.map(|(m, mmproj_sz)| {
                estimate_memory_usage_with_sizes(
                    &m,
                    &config_for_est,
                    live_ctx,
                    guardrail,
                    mmproj_sz,
                    None,
                )
            })
        })
        .await
        .ok()
        .flatten()
    };

    if !force_override.unwrap_or(false)
        && let Some(ref est) = estimate
    {
        if settings.guardrail_level == GuardrailLevel::Strict
            && let Some(ref warn_msg) = est.guardrail_warning
        {
            return Err(format!("Strict memory guardrail blocked load: {warn_msg}"));
        }
        if settings.limit_offload_to_dedicated_vram
            && matches!(
                settings.guardrail_level,
                GuardrailLevel::Balanced | GuardrailLevel::Strict
            )
            && est.available_vram_mib > 0.0
            && est.total_vram_mib > est.available_vram_mib * 1.02
        {
            return Err(format!(
                "Dedicated VRAM guardrail blocked load ({:.0} MiB estimated > {:.0} MiB available). Adjust offload/context or override guardrail.",
                est.total_vram_mib, est.available_vram_mib
            ));
        }
    }

    let estimated_breakdown = estimate.map(|e| e.breakdown);

    let mut info = state
        .supervisor
        .load_model_with_token(
            model_id,
            display_name,
            runtime.id,
            runtime.backend,
            runtime.tag,
            &PathBuf::from(&runtime.server_exe),
            config,
            estimated_breakdown,
            false,
            false,
            settings.hf_token.clone(),
        )
        .await
        .map_err(|e| e.to_string())?;

    // Reset rolling VRAM average to the new post-load baseline & immediately sample OS per-PID telemetry
    let disabled = settings.disabled_gpu_ids.clone();
    if let Some(pid) = info.pid {
        let (snap_opt, spillover, shared_mib, pid_mem) = {
            if let Ok(mut hw) = state.hardware.lock() {
                let snap = hw.reset_memory_average(&disabled);
                let pm = hw.sample_process_memory(&[pid], &disabled);
                (
                    Some(snap.clone()),
                    snap.wddm_spillover_warning,
                    snap.shared_gpu_mem_used_bytes as f64 / (1024.0 * 1024.0),
                    pm,
                )
            } else {
                (None, false, 0.0, std::collections::HashMap::new())
            }
        };
        if let Some(snap) = snap_opt {
            state.emit(AppEvent::TelemetryUpdate(snap));
        }
        let _ = state
            .supervisor
            .sync_live_telemetry(spillover, shared_mib, &pid_mem)
            .await;
        if let Some(refreshed) = state.supervisor.resolve_loaded(&info.model_id).await {
            info = refreshed;
        }
    }

    let loaded = state.supervisor.list_loaded().await;
    state.emit(AppEvent::LoadedModelsChanged(loaded));
    state.link.notify_peers_state_changed();
    Ok(info)
}

/// Unloads a model, resets the rolling VRAM average, and publishes
/// [`AppEvent::LoadedModelsChanged`] plus a peer-state notification.
pub async fn unload_model_cmd(state: &Arc<AppState>, model_id: String) -> Result<bool, String> {
    let ok = state.supervisor.unload_model(&model_id).await;
    if ok {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        let disabled = state.settings.read().await.disabled_gpu_ids.clone();
        let snap_opt = state
            .hardware
            .lock()
            .ok()
            .map(|mut hw| hw.reset_memory_average(&disabled));
        if let Some(snap) = snap_opt {
            state.emit(AppEvent::TelemetryUpdate(snap));
        }
    }
    let loaded = state.supervisor.list_loaded().await;
    state.emit(AppEvent::LoadedModelsChanged(loaded));
    if ok {
        state.link.notify_peers_state_changed();
    }
    Ok(ok)
}

/// Lists every currently loaded model.
pub async fn list_loaded_models(state: &Arc<AppState>) -> Result<Vec<LoadedModelInfo>, String> {
    Ok(state.supervisor.list_loaded().await)
}

/// Returns the buffered server & llama-server log lines.
pub async fn get_server_logs(state: &Arc<AppState>) -> Result<Vec<ServerLogEntry>, String> {
    Ok(state.supervisor.recent_logs().await)
}

/// Clears the buffered server & llama-server log lines.
pub async fn clear_server_logs(state: &Arc<AppState>) -> Result<(), String> {
    state.supervisor.clear_logs().await;
    Ok(())
}
