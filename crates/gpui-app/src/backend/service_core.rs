//! Tauri-free port of the hardware, settings, server, and bench commands from
//! `src-tauri/src/commands/{hardware,settings,server,bench}.rs`. Every function operates on
//! [`AppState`] directly and publishes UI events through [`AppState::emit`], so both desktop
//! shells can share one command layer.

use crate::backend::events::AppEvent;
use crate::backend::state::AppState;
use crate::backend::updater::{
    AppUpdateInfo, check_for_app_update, current_app_version, download_and_install_update,
};
use bibulm_bench::{
    LlamaBenchRequest, LlamaBenchRow, PlaygroundTurnRequest, PlaygroundTurnResult,
    QuickTestRequest, QuickTestResult, StrataBenchContext, VllmBenchContext, run_basalt_bench,
    run_llama_bench, run_playground_turn, run_quick_speed_test_against_url, run_strata_bench,
    run_vllm_bench,
};
use bibulm_core::{
    ApiTokenRecord, AppSettings, BenchmarkRunRecord, CliFlagValue, LoadConfig,
    MemoryPlacementReport, NamedPresetRecord, utc_now_rfc3339,
};
use bibulm_hardware::{LiveMemoryBudget, SystemHardwareProfile, TelemetrySnapshot};
use bibulm_runtime::{
    hf_repo_from_path, is_basalt_runtime, is_hf_repo_path, is_strata_runtime, is_vllm_runtime,
    resolve_bench_exe, select_runtime_for_model_with_engine, vllm_image_from_server_exe,
};
use bibulm_server::GatewayStatus;
use std::path::PathBuf;
use std::sync::Arc;
use uuid::Uuid;

// Hardware commands (src-tauri/src/commands/hardware.rs).

/// Returns a clone of the cached [`SystemHardwareProfile`].
pub fn get_hardware_profile(state: &Arc<AppState>) -> Result<SystemHardwareProfile, String> {
    let hw = state
        .hardware
        .lock()
        .map_err(|_| "Hardware mutex poisoned")?;
    Ok(hw.profile().clone())
}

/// Re-probes the hardware and returns the fresh [`SystemHardwareProfile`].
pub fn refresh_hardware_profile(state: &Arc<AppState>) -> Result<SystemHardwareProfile, String> {
    let mut hw = state
        .hardware
        .lock()
        .map_err(|_| "Hardware mutex poisoned")?;
    Ok(hw.refresh_profile())
}

/// Takes one live telemetry sample, honoring the disabled GPU IDs from settings.
pub async fn get_telemetry_snapshot(state: &Arc<AppState>) -> Result<TelemetrySnapshot, String> {
    let disabled = state.settings.read().await.disabled_gpu_ids.clone();
    let mut hw = state
        .hardware
        .lock()
        .map_err(|_| "Hardware mutex poisoned")?;
    Ok(hw.sample(&disabled))
}

/// Formats the cached hardware profile as a human-readable summary.
pub fn format_hardware_summary(state: &Arc<AppState>) -> Result<String, String> {
    let hw = state
        .hardware
        .lock()
        .map_err(|_| "Hardware mutex poisoned")?;
    Ok(hw.profile().format_summary())
}

/// Resets the VRAM/RAM running averages, republishes a fresh telemetry sample on the event
/// bus, and returns the recomputed [`LiveMemoryBudget`].
pub async fn reset_vram_usage_average(state: &Arc<AppState>) -> Result<LiveMemoryBudget, String> {
    let disabled = state.settings.read().await.disabled_gpu_ids.clone();
    let (snap, budget) = {
        let mut hw = state
            .hardware
            .lock()
            .map_err(|_| "Hardware mutex poisoned")?;
        let snap = hw.reset_memory_average(&disabled);
        let budget = hw.memory_budget(&disabled);
        (snap, budget)
    };
    state.emit(AppEvent::TelemetryUpdate(snap));
    Ok(budget)
}

// Settings & app-update commands (src-tauri/src/commands/settings.rs).

/// Returns the running application version.
pub fn get_app_version() -> String {
    current_app_version().to_string()
}

/// Checks GitHub Releases for a newer app release, using the configured GitHub token if any.
pub async fn check_app_update(state: &Arc<AppState>) -> Result<AppUpdateInfo, String> {
    let token = state.settings.read().await.github_token.clone();
    check_for_app_update(token.as_deref()).await
}

/// Downloads, verifies, and installs the given update, then relaunches the app.
pub async fn install_app_update(
    state: &Arc<AppState>,
    update_info: AppUpdateInfo,
) -> Result<(), String> {
    let token = state.settings.read().await.github_token.clone();
    download_and_install_update(state, update_info, token.as_deref()).await
}

/// Returns a clone of the in-memory [`AppSettings`].
pub async fn get_settings(state: &Arc<AppState>) -> Result<AppSettings, String> {
    Ok(state.settings.read().await.clone())
}

/// Persists new settings to SQLite (creating configured directories first), swaps them into
/// the in-memory state, restarts the gateway when its port or LAN bind changed while running,
/// and re-syncs BibuLM Link with the updated policy/host sharing/port.
pub async fn save_settings(
    state: &Arc<AppState>,
    settings: AppSettings,
) -> Result<AppSettings, String> {
    let db = state.db.clone();
    let settings_for_io = settings.clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let _ = std::fs::create_dir_all(settings_for_io.primary_models_dir());
        let _ = std::fs::create_dir_all(&settings_for_io.runtimes_dir);
        let _ = std::fs::create_dir_all(&settings_for_io.logs_dir);
        db.save_settings(&settings_for_io)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())??;

    let (prev_server, prev_direct) = {
        let guard = state.settings.read().await;
        (guard.server.clone(), guard.link.direct_servers.clone())
    };
    *state.settings.write().await = settings.clone();
    state.gateway.invalidate_models_cache().await;

    // Restart server automatically if port or LAN bind changed while server is running
    let status = state.gateway.status().await;
    if status.running
        && (prev_server.port != settings.server.port
            || prev_server.serve_on_lan != settings.server.serve_on_lan)
        && let Ok(new_status) = state.gateway.start().await
    {
        state.emit(AppEvent::ServerStatusChanged(new_status));
    }

    if prev_direct != settings.link.direct_servers {
        state
            .link
            .set_direct_servers(settings.link.direct_servers.clone())
            .await;
    }

    // Keep running BibuLM Link sidecar synced with updated policy/host sharing/port
    let active_port = state.gateway.active_port().await;
    state.link.sync_config(&settings.link, active_port).await;

    Ok(settings)
}

/// Returns the saved [`LoadConfig`] preset for a model, if one exists.
pub fn get_model_preset(
    state: &Arc<AppState>,
    model_id: String,
) -> Result<Option<LoadConfig>, String> {
    state
        .db
        .get_model_preset(&model_id)
        .map_err(|e| e.to_string())
}

/// Lists saved named presets, optionally filtered by kind.
pub fn list_named_presets(
    state: &Arc<AppState>,
    kind: Option<String>,
) -> Result<Vec<NamedPresetRecord>, String> {
    state
        .db
        .list_named_presets(kind.as_deref())
        .map_err(|e| e.to_string())
}

/// Inserts or updates a named preset (pass `None` as `id` to create a new one).
pub fn save_named_preset(
    state: &Arc<AppState>,
    id: Option<String>,
    name: String,
    kind: String,
    payload_json: String,
) -> Result<NamedPresetRecord, String> {
    state
        .db
        .upsert_named_preset(id, name, kind, payload_json)
        .map_err(|e| e.to_string())
}

/// Deletes a named preset by id.
pub fn delete_named_preset(state: &Arc<AppState>, id: String) -> Result<(), String> {
    state.db.delete_named_preset(&id).map_err(|e| e.to_string())
}

// OpenAI API gateway & token commands (src-tauri/src/commands/server.rs).

/// Returns the current [`GatewayStatus`].
pub async fn get_server_status(state: &Arc<AppState>) -> Result<GatewayStatus, String> {
    Ok(state.gateway.status().await)
}

/// Starts the OpenAI API gateway and emits [`AppEvent::ServerStatusChanged`].
pub async fn start_server(state: &Arc<AppState>) -> Result<GatewayStatus, String> {
    let status = state.gateway.start().await?;
    state.emit(AppEvent::ServerStatusChanged(status.clone()));
    Ok(status)
}

/// Stops the OpenAI API gateway and emits [`AppEvent::ServerStatusChanged`].
pub async fn stop_server(state: &Arc<AppState>) -> Result<GatewayStatus, String> {
    let status = state.gateway.stop().await;
    state.emit(AppEvent::ServerStatusChanged(status.clone()));
    Ok(status)
}

/// Lists all stored API tokens.
pub fn list_api_tokens(state: &Arc<AppState>) -> Result<Vec<ApiTokenRecord>, String> {
    state.db.list_api_tokens().map_err(|e| e.to_string())
}

/// Creates a new API token with the given name.
pub fn create_api_token(state: &Arc<AppState>, name: String) -> Result<ApiTokenRecord, String> {
    state.db.create_api_token(&name).map_err(|e| e.to_string())
}

/// Deletes an API token by id.
pub fn delete_api_token(state: &Arc<AppState>, id: String) -> Result<(), String> {
    state.db.delete_api_token(&id).map_err(|e| e.to_string())
}

/// Enables or disables an API token by id.
pub fn set_api_token_enabled(
    state: &Arc<AppState>,
    id: String,
    enabled: bool,
) -> Result<(), String> {
    state
        .db
        .set_api_token_enabled(&id, enabled)
        .map_err(|e| e.to_string())
}

// Benchmark commands (src-tauri/src/commands/bench.rs).

/// Runs a live streaming quick benchmark against the loaded model (or a remote BibuLM Link
/// peer), emitting [`AppEvent::BenchStreamChunk`] progress events, and persists the run.
pub async fn run_quick_benchmark(
    state: &Arc<AppState>,
    model_id: String,
    mut request: QuickTestRequest,
) -> Result<QuickTestResult, String> {
    if let Some(loaded) = state.supervisor.resolve_loaded(&model_id).await {
        let disabled = state.settings.read().await.disabled_gpu_ids.clone();
        let (vram_mib, ram_mib) = {
            let mut hw = state
                .hardware
                .lock()
                .map_err(|_| "Hardware mutex poisoned")?;
            let snap = hw.sample(&disabled);
            (
                snap.vram_used_bytes as f64 / (1024.0 * 1024.0),
                snap.ram_used_bytes as f64 / (1024.0 * 1024.0),
            )
        };

        request.is_basalt = loaded.engine == "basalt";
        request.is_strata = loaded.engine == "strata";
        let request_model = loaded
            .alias
            .clone()
            .unwrap_or_else(|| loaded.model_id.clone());
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", loaded.port);

        state.supervisor.begin_request(&loaded.model_id).await;
        let state_stream = state.clone();
        let result = run_quick_speed_test_against_url(
            &url,
            &[],
            request_model,
            loaded.model_id.clone(),
            loaded.runtime_tag.clone(),
            loaded.load_config.clone(),
            loaded.placement.clone(),
            vram_mib,
            ram_mib,
            request,
            move |chunk| {
                state_stream.emit(AppEvent::BenchStreamChunk(chunk));
            },
        )
        .await;
        state.supervisor.end_request(&loaded.model_id).await;

        let res = result.map_err(|e| e.to_string())?;
        let _ = state.db.insert_benchmark_run(&res.record);
        return Ok(res);
    }

    // Fallback: benchmark a remote BibuLM Link peer model
    let (peer, remote_model_id) = state
        .link
        .resolve_remote_model(&model_id)
        .await
        .ok_or_else(|| format!("Model '{model_id}' is not loaded locally or on any Link peer."))?;

    let (endpoint_url, auth_headers) = state
        .link
        .peer_endpoint(&peer, "/v1/chat/completions")
        .await?;

    let state_stream = state.clone();
    let header_refs: Vec<(&str, &str)> = auth_headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let record_model_id = format!("{}/{}", peer.slug, remote_model_id);
    let result = run_quick_speed_test_against_url(
        &endpoint_url,
        &header_refs,
        remote_model_id,
        record_model_id,
        format!("link:{}", peer.device_name),
        LoadConfig::new(PathBuf::from(format!("link://{}", peer.slug))),
        MemoryPlacementReport::default(),
        peer.vram_used_mib,
        peer.ram_used_mib,
        request,
        move |chunk| {
            state_stream.emit(AppEvent::BenchStreamChunk(chunk));
        },
    )
    .await;

    let res = result.map_err(|e| e.to_string())?;
    let _ = state.db.insert_benchmark_run(&res.record);
    Ok(res)
}

/// Runs one interactive playground turn against the loaded model (or a remote BibuLM Link
/// peer), emitting [`AppEvent::PlaygroundStreamChunk`] progress events.
pub async fn run_playground_turn_cmd(
    state: &Arc<AppState>,
    model_id: String,
    mut request: PlaygroundTurnRequest,
) -> Result<PlaygroundTurnResult, String> {
    if let Some(loaded) = state.supervisor.resolve_loaded(&model_id).await {
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", loaded.port);
        request.is_basalt = loaded.engine == "basalt";
        request.is_strata = loaded.engine == "strata";
        let request_model = loaded
            .alias
            .clone()
            .unwrap_or_else(|| loaded.model_id.clone());
        state.supervisor.begin_request(&loaded.model_id).await;
        let state_stream = state.clone();
        let res = run_playground_turn(&url, &[], request_model, request, move |chunk| {
            state_stream.emit(AppEvent::PlaygroundStreamChunk(chunk));
        })
        .await;
        state.supervisor.end_request(&loaded.model_id).await;
        return res.map_err(|e| e.to_string());
    }

    let (peer, remote_model_id) = state
        .link
        .resolve_remote_model(&model_id)
        .await
        .ok_or_else(|| format!("Model '{model_id}' is not loaded locally or on any Link peer."))?;
    let (endpoint_url, auth_headers) = state
        .link
        .peer_endpoint(&peer, "/v1/chat/completions")
        .await?;
    let state_stream = state.clone();
    let header_refs: Vec<(&str, &str)> = auth_headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    run_playground_turn(
        &endpoint_url,
        &header_refs,
        remote_model_id,
        request,
        move |chunk| {
            state_stream.emit(AppEvent::PlaygroundStreamChunk(chunk));
        },
    )
    .await
    .map_err(|e| e.to_string())
}

/// Runs a full llama-bench / basalt-bench / strata / vLLM benchmark matrix for a model and
/// persists a representative summary into SQLite benchmark history.
pub async fn run_llama_bench_matrix(
    state: &Arc<AppState>,
    runtime_id: Option<String>,
    mut request: LlamaBenchRequest,
) -> Result<Vec<LlamaBenchRow>, String> {
    if request
        .ple_path
        .as_deref()
        .is_none_or(|p| p.as_os_str().is_empty())
    {
        request.ple_path = state
            .db
            .get_model_preset(&request.model_id)
            .ok()
            .flatten()
            .and_then(|p| p.ple_path);
    }

    let loaded_engine = state
        .supervisor
        .resolve_loaded(&request.model_id)
        .await
        .map(|m| m.engine);
    let preset_engine = state
        .db
        .get_model_preset(&request.model_id)
        .ok()
        .flatten()
        .and_then(|p| p.engine);
    let preferred_engine = loaded_engine.or(preset_engine);

    let active_rt_id = state.settings.read().await.active_runtime_id.clone();
    let runtimes = state.db.list_runtimes().map_err(|e| e.to_string())?;
    let runtime = select_runtime_for_model_with_engine(
        &runtimes,
        runtime_id.as_deref(),
        active_rt_id.as_deref(),
        &request.model_path,
        preferred_engine.as_deref(),
    )
    .map_err(|e| e.to_string())?;

    let bench_exe = resolve_bench_exe(runtime).ok_or_else(|| {
        format!(
            "Benchmark executable (llama-bench / basalt-bench / strata) was not found in runtime '{}' ({}).",
            runtime.tag, runtime.install_dir
        )
    })?;

    let is_vllm = is_vllm_runtime(&runtime.backend, &bench_exe)
        || is_hf_repo_path(&request.model_path)
        || request.model_path.is_dir();

    let is_basalt = !is_vllm
        && (is_basalt_runtime(&runtime.backend, &bench_exe)
            || request
                .model_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("basalt")));

    let is_strata = !is_vllm && !is_basalt && is_strata_runtime(&runtime.backend, &bench_exe);

    let rows = if is_vllm {
        let loaded = state
            .supervisor
            .resolve_loaded(&request.model_id)
            .await
            .ok_or_else(|| {
                "Load this vLLM model in BibuLM before running a vLLM serve benchmark matrix."
                    .to_string()
            })?;
        let image = vllm_image_from_server_exe(&bench_exe)
            .or_else(|| vllm_image_from_server_exe(std::path::Path::new(&runtime.server_exe)))
            .ok_or_else(|| "Selected runtime is not a vLLM Docker image.".to_string())?;
        let served_model_name = query_vllm_served_model_id(&loaded.upstream_host, loaded.port)
            .await
            .or_else(|| {
                loaded
                    .load_config
                    .cli_flags
                    .get("--served-model-name")
                    .and_then(|v| match v {
                        CliFlagValue::Value(s) => Some(s.clone()),
                        CliFlagValue::MultiArg(xs) => xs.first().cloned(),
                        _ => None,
                    })
            })
            .or_else(|| loaded.load_config.model_alias.clone())
            .or_else(|| hf_repo_from_path(&loaded.load_config.model_path))
            .unwrap_or_else(|| loaded.display_name.clone());
        let hf_token = state.settings.read().await.hf_token.clone();
        let trust_remote_code = matches!(
            loaded.load_config.cli_flags.get("--trust-remote-code"),
            Some(CliFlagValue::Flag(true))
        ) || loaded
            .load_config
            .extra_args
            .iter()
            .any(|a| a.contains("--trust-remote-code"))
            || loaded.display_name.to_ascii_lowercase().contains("qwen4");
        let local_model_dir = loaded
            .load_config
            .model_path
            .is_dir()
            .then_some(loaded.load_config.model_path.as_path());
        let hf_repo = hf_repo_from_path(&loaded.load_config.model_path);
        let bench_ctx = VllmBenchContext {
            image: &image,
            upstream_host: &loaded.upstream_host,
            port: loaded.port,
            served_model_name: &served_model_name,
            tokenizer_path_or_id: hf_repo.as_deref(),
            local_model_dir,
            trust_remote_code,
            hf_token: hf_token.as_deref(),
        };
        run_vllm_bench(&bench_ctx, &request)
            .await
            .map_err(|e| e.to_string())?
    } else if is_basalt {
        run_basalt_bench(&bench_exe, &request)
            .await
            .map_err(|e| e.to_string())?
    } else if is_strata {
        let loaded = state
            .supervisor
            .resolve_loaded(&request.model_id)
            .await
            .filter(|m| m.engine == "strata")
            .ok_or_else(|| {
                "Load this model with the Strata engine in BibuLM before running `strata bench`."
                    .to_string()
            })?;
        let served_model_name = loaded
            .alias
            .clone()
            .unwrap_or_else(|| loaded.display_name.clone());
        let bench_ctx = StrataBenchContext {
            strata_exe: &bench_exe,
            upstream_host: &loaded.upstream_host,
            port: loaded.port,
            model_path: &request.model_path,
            served_model_name: &served_model_name,
        };
        run_strata_bench(&bench_ctx, &request)
            .await
            .map_err(|e| e.to_string())?
    } else {
        run_llama_bench(&bench_exe, &request)
            .await
            .map_err(|e| e.to_string())?
    };

    // Persist representative summary into SQLite benchmark history
    let best_pp = rows
        .iter()
        .filter(|r| r.test_label.starts_with("pp") || (r.n_prompt > 0 && r.n_gen == 0))
        .max_by(|a, b| a.avg_ts.total_cmp(&b.avg_ts));
    let best_tg = rows
        .iter()
        .filter(|r| !r.test_label.starts_with("pp") || r.n_gen > 0)
        .max_by(|a, b| a.avg_ts.total_cmp(&b.avg_ts));

    if best_pp.is_some() || best_tg.is_some() {
        let mut cfg = LoadConfig::new(&request.model_path);
        cfg.gpu_layers = request.n_gpu_layers.first().copied();
        cfg.ple_path = request.ple_path.clone();
        let summary_preset = format!(
            "{} ({} configs)",
            if is_vllm {
                "vllm bench serve"
            } else if is_basalt {
                "basalt-bench"
            } else if is_strata {
                "strata bench"
            } else {
                "llama-bench matrix"
            },
            rows.len()
        );
        let rec = BenchmarkRunRecord {
            id: Uuid::new_v4().to_string(),
            created_at: utc_now_rfc3339(),
            model_id: request.model_id.clone(),
            runtime_tag: runtime.tag.clone(),
            kind: if is_vllm {
                "vllm_bench".to_string()
            } else if is_basalt {
                "basalt_bench".to_string()
            } else if is_strata {
                "strata_bench".to_string()
            } else {
                "llama_bench".to_string()
            },
            prompt_preset: summary_preset,
            prompt_tokens: best_pp.map(|r| r.n_prompt).unwrap_or(0),
            reasoning_tokens: 0,
            output_tokens: best_tg.map(|r| r.n_gen).unwrap_or(0),
            ttft_ms: 0.0,
            prompt_eval_tok_s: best_pp.map(|r| r.avg_ts).unwrap_or(0.0),
            generation_tok_s: best_tg.map(|r| r.avg_ts).unwrap_or(0.0),
            peak_vram_mib: 0.0,
            peak_ram_mib: 0.0,
            placement: MemoryPlacementReport::default(),
            load_config: cfg,
            notes: Some(format!(
                "pp={:.1} tok/s, tg={:.1} tok/s",
                best_pp.map(|r| r.avg_ts).unwrap_or(0.0),
                best_tg.map(|r| r.avg_ts).unwrap_or(0.0)
            )),
        };
        let _ = state.db.insert_benchmark_run(&rec);
    }

    Ok(rows)
}

/// Queries a running vLLM serve instance for its first served model id (best effort, 2s timeout).
async fn query_vllm_served_model_id(upstream_host: &str, port: u16) -> Option<String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .ok()?;
    let url = format!("http://{upstream_host}:{port}/v1/models");
    let resp = client.get(&url).send().await.ok()?;
    let json: serde_json::Value = resp.json().await.ok()?;
    json.get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()
        .map(str::to_string)
}

/// Lists recent benchmark history runs, newest first.
pub fn list_benchmark_history(
    state: &Arc<AppState>,
    limit: Option<usize>,
) -> Result<Vec<BenchmarkRunRecord>, String> {
    state
        .db
        .list_benchmark_runs(limit.unwrap_or(50))
        .map_err(|e| e.to_string())
}

/// Deletes a benchmark history run by id.
pub fn delete_benchmark_run(state: &Arc<AppState>, id: String) -> Result<(), String> {
    state
        .db
        .delete_benchmark_run(&id)
        .map_err(|e| e.to_string())
}

/// Exports the 200 most recent benchmark runs as CSV text.
pub fn export_benchmarks_csv(state: &Arc<AppState>) -> Result<String, String> {
    let runs = state
        .db
        .list_benchmark_runs(200)
        .map_err(|e| e.to_string())?;
    let mut csv = String::from(
        "created_at,model_id,runtime_tag,prompt_preset,placement,vram_mib,ram_mib,kv_vram_mib,prompt_tokens,reasoning_tokens,output_tokens,ttft_ms,prompt_eval_tok_s,generation_tok_s,peak_vram_mib,peak_ram_mib\n",
    );
    for r in runs {
        let b = r.placement.resolved_breakdown();
        csv.push_str(&format!(
            "{},{},{},{},{:?},{:.1},{:.1},{:.1},{},{},{},{:.1},{:.2},{:.2},{:.1},{:.1}\n",
            r.created_at,
            r.model_id.replace(',', "_"),
            r.runtime_tag,
            r.prompt_preset.replace(',', "_"),
            r.placement.status(),
            b.total_vram_mib(),
            b.total_ram_mib(),
            b.kv_cache_vram_mib,
            r.prompt_tokens,
            r.reasoning_tokens,
            r.output_tokens,
            r.ttft_ms,
            r.prompt_eval_tok_s,
            r.generation_tok_s,
            r.peak_vram_mib,
            r.peak_ram_mib
        ));
    }
    Ok(csv)
}
