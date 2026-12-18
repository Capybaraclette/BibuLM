use super::hardware::compute_live_memory_context;
use crate::state::AppState;
use bibulm_core::{
    AppSettings, GuardrailLevel, InstalledRuntimeRecord, LoadConfig,
    estimate_memory_usage_with_sizes, parse_basalt_file, parse_gguf_file, parse_hf_model_dir,
};
use bibulm_models::{DownloadJobState, inspect_hf_repo_for_vllm};
use bibulm_runtime::{
    BasaltPrerequisites, DiscoveredCliFlag, LlamaRelease, LlamaServerMetrics, LoadedModelInfo,
    RuntimeBackendVariant, ServerLogEntry, StrataPrerequisites, VllmPrerequisites,
    check_basalt_prerequisites, check_strata_prerequisites, check_vllm_prerequisites,
    discover_runtime_cli_flags, fetch_basalt_releases, fetch_llama_cpp_releases,
    fetch_runtime_server_metrics, fetch_strata_releases, fetch_vllm_releases,
    install_runtime_variant, is_basalt_backend, is_hf_repo_path, is_strata_backend,
    is_vllm_backend, prune_old_runtimes, register_custom_runtime, register_custom_vllm_image,
    register_detected_strata_runtime, select_runtime_for_model_with_engine, uninstall_runtime,
};
use std::path::PathBuf;
use tauri::{AppHandle, Emitter, State};

#[tauri::command]
pub async fn fetch_github_releases(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn check_strata_prerequisites_cmd(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn detect_strata_runtime_cmd(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn check_vllm_prerequisites_cmd(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn check_basalt_prerequisites_cmd(
    state: State<'_, AppState>,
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

#[tauri::command]
pub fn list_installed_runtimes(
    state: State<'_, AppState>,
) -> Result<Vec<InstalledRuntimeRecord>, String> {
    state.db.list_runtimes().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn install_runtime(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn register_custom_runtime_cmd(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn register_custom_vllm_image_cmd(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn uninstall_runtime_cmd(state: State<'_, AppState>, id: String) -> Result<(), String> {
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

#[tauri::command]
pub async fn set_active_runtime(
    state: State<'_, AppState>,
    runtime_id: String,
) -> Result<AppSettings, String> {
    let mut s = state.settings.write().await;
    s.active_runtime_id = Some(runtime_id);
    state.db.save_settings(&s).map_err(|e| e.to_string())?;
    Ok(s.clone())
}

#[tauri::command]
pub async fn discover_runtime_flags(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn get_loaded_model_metrics(
    state: State<'_, AppState>,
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

#[tauri::command]
pub async fn load_model_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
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
        compute_live_memory_context(&state, &settings.disabled_gpu_ids, Some(&model_id)).await?;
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
            let _ = app.emit("telemetry-update", &snap);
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
    let _ = app.emit("loaded-models-changed", &loaded);
    state.link.notify_peers_state_changed();
    Ok(info)
}

#[tauri::command]
pub async fn unload_model_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    model_id: String,
) -> Result<bool, String> {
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
            let _ = app.emit("telemetry-update", &snap);
        }
    }
    let loaded = state.supervisor.list_loaded().await;
    let _ = app.emit("loaded-models-changed", &loaded);
    if ok {
        state.link.notify_peers_state_changed();
    }
    Ok(ok)
}

#[tauri::command]
pub async fn list_loaded_models(
    state: State<'_, AppState>,
) -> Result<Vec<LoadedModelInfo>, String> {
    Ok(state.supervisor.list_loaded().await)
}

#[tauri::command]
pub async fn get_server_logs(state: State<'_, AppState>) -> Result<Vec<ServerLogEntry>, String> {
    Ok(state.supervisor.recent_logs().await)
}

#[tauri::command]
pub async fn clear_server_logs(state: State<'_, AppState>) -> Result<(), String> {
    state.supervisor.clear_logs().await;
    Ok(())
}
