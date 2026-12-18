use crate::state::AppState;
use bibulm_core::{DirectServerEntry, LoadConfig};
use bibulm_link::{
    LinkStatus, RemoteActionResponse, RemoteInstallRuntimeResponse, RemoteLoadResponse,
    RemoteModelInspectResponse, RemotePeer, RemoteRuntimesResponse, normalize_direct_url,
};
use bibulm_models::{DownloadJobState, HfDownloadFile, LocalModelEntry};
use bibulm_runtime::{
    DiscoveredCliFlag, LlamaRelease, RuntimeBackendVariant, ServerLogEntry, VllmPrerequisites,
};
use tauri::{AppHandle, Emitter, State};
use uuid::Uuid;

#[tauri::command]
pub async fn get_link_status(state: State<'_, AppState>) -> Result<LinkStatus, String> {
    Ok(state.link.status().await)
}

#[tauri::command]
pub async fn link_connect(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<LinkStatus, String> {
    let gw_status = state.gateway.status().await;
    if !gw_status.running
        && let Ok(started) = state.gateway.start().await
    {
        let _ = app.emit("server-status-changed", &started);
    }
    let active_port = state.gateway.active_port().await;

    let link_cfg = {
        let mut s = state.settings.write().await;
        s.link.enabled = true;
        let _ = state.db.save_settings(&s);
        s.link.clone()
    };

    let status = state.link.connect(&link_cfg, active_port).await?;
    let _ = app.emit("link-status-changed", &status);
    Ok(status)
}

#[tauri::command]
pub async fn link_disconnect(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<LinkStatus, String> {
    let link_cfg = {
        let mut s = state.settings.write().await;
        s.link.enabled = false;
        let _ = state.db.save_settings(&s);
        s.link.clone()
    };
    let status = state.link.disconnect(&link_cfg).await;
    let peers = state.link.peers().await;
    let _ = app.emit("link-status-changed", &status);
    let _ = app.emit("link-peers-changed", &peers);
    Ok(status)
}

#[tauri::command]
pub async fn link_logout(app: AppHandle, state: State<'_, AppState>) -> Result<LinkStatus, String> {
    let link_cfg = {
        let mut s = state.settings.write().await;
        s.link.enabled = false;
        let _ = state.db.save_settings(&s);
        s.link.clone()
    };
    let status = state.link.logout(&link_cfg).await?;
    let peers = state.link.peers().await;
    let _ = app.emit("link-status-changed", &status);
    let _ = app.emit("link-peers-changed", &peers);
    Ok(status)
}

#[tauri::command]
pub async fn add_direct_server(
    app: AppHandle,
    state: State<'_, AppState>,
    url: String,
    name: Option<String>,
    api_key: Option<String>,
) -> Result<RemotePeer, String> {
    let norm_url = normalize_direct_url(&url)?;
    let clean_name = name.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let clean_key = api_key
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    {
        let s = state.settings.read().await;
        if s.link
            .direct_servers
            .iter()
            .any(|e| e.url.eq_ignore_ascii_case(&norm_url))
        {
            return Err(format!("Server '{norm_url}' is already configured."));
        }
    }

    let _probed = state
        .link
        .test_direct_server(&norm_url, clean_name.clone(), clean_key.clone())
        .await?;

    let gw_status = state.gateway.status().await;
    if !gw_status.running
        && let Ok(started) = state.gateway.start().await
    {
        let _ = app.emit("server-status-changed", &started);
    }

    let entry = DirectServerEntry {
        id: Uuid::new_v4().to_string(),
        url: norm_url.clone(),
        name: clean_name,
        api_key: clean_key,
    };
    let entry_node_id = format!("direct:{}", entry.id);

    let entries = {
        let mut s = state.settings.write().await;
        s.link.direct_servers.push(entry);
        state.db.save_settings(&s).map_err(|e| e.to_string())?;
        s.link.direct_servers.clone()
    };

    state.link.set_direct_servers(entries).await;
    let peers = state.link.peers().await;
    let _ = app.emit("link-peers-changed", &peers);

    peers
        .into_iter()
        .find(|p| p.node_id == entry_node_id || p.direct_url.as_deref() == Some(norm_url.as_str()))
        .ok_or_else(|| "Direct server added but could not be found in peer list.".to_string())
}

#[tauri::command]
pub async fn remove_direct_server(
    app: AppHandle,
    state: State<'_, AppState>,
    id: String,
) -> Result<Vec<RemotePeer>, String> {
    let target_id = id.strip_prefix("direct:").unwrap_or(&id).to_string();
    let entries = {
        let mut s = state.settings.write().await;
        let before = s.link.direct_servers.len();
        s.link.direct_servers.retain(|e| e.id != target_id);
        if s.link.direct_servers.len() != before {
            state.db.save_settings(&s).map_err(|e| e.to_string())?;
        }
        s.link.direct_servers.clone()
    };

    state.link.set_direct_servers(entries).await;
    let peers = state.link.peers().await;
    let _ = app.emit("link-peers-changed", &peers);
    Ok(peers)
}

#[tauri::command]
pub async fn list_link_peers(state: State<'_, AppState>) -> Result<Vec<RemotePeer>, String> {
    Ok(state.link.peers().await)
}

#[tauri::command]
pub async fn refresh_link_peers(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Vec<RemotePeer>, String> {
    let peers = state.link.refresh_peers().await?;
    let _ = app.emit("link-peers-changed", &peers);
    Ok(peers)
}

#[tauri::command]
pub async fn remote_inspect_model(
    state: State<'_, AppState>,
    peer_id: String,
    model_id: String,
) -> Result<RemoteModelInspectResponse, String> {
    state.link.remote_inspect_model(&peer_id, &model_id).await
}

#[tauri::command]
pub async fn remote_load_model(
    app: AppHandle,
    state: State<'_, AppState>,
    peer_id: String,
    model_id: String,
    config: Option<LoadConfig>,
    remember_preset: Option<bool>,
) -> Result<RemoteLoadResponse, String> {
    let res = state
        .link
        .remote_load_model(
            &peer_id,
            &model_id,
            config,
            remember_preset.unwrap_or(false),
        )
        .await?;
    let peers = state.link.peers().await;
    let _ = app.emit("link-peers-changed", &peers);
    Ok(res)
}

#[tauri::command]
pub async fn remote_unload_model(
    app: AppHandle,
    state: State<'_, AppState>,
    peer_id: String,
    model_id: String,
) -> Result<RemoteLoadResponse, String> {
    let res = state.link.remote_unload_model(&peer_id, &model_id).await?;
    let peers = state.link.peers().await;
    let _ = app.emit("link-peers-changed", &peers);
    Ok(res)
}

// ---------------------------------------------------------------
// Remote runtime / model management on managed Link peers
// ---------------------------------------------------------------

#[tauri::command]
pub async fn remote_list_runtimes(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<RemoteRuntimesResponse, String> {
    state.link.remote_list_runtimes(&peer_id).await
}

#[tauri::command]
pub async fn remote_fetch_runtime_releases(
    state: State<'_, AppState>,
    peer_id: String,
    engine: Option<String>,
) -> Result<Vec<LlamaRelease>, String> {
    state
        .link
        .remote_fetch_runtime_releases(&peer_id, engine.as_deref())
        .await
}

#[tauri::command]
pub async fn remote_check_basalt_prerequisites(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<bibulm_runtime::BasaltPrerequisites, String> {
    state.link.remote_check_basalt_prerequisites(&peer_id).await
}

#[tauri::command]
pub async fn remote_check_vllm_prerequisites(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<VllmPrerequisites, String> {
    state.link.remote_check_vllm_prerequisites(&peer_id).await
}

#[tauri::command]
pub async fn remote_check_strata_prerequisites(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<bibulm_runtime::StrataPrerequisites, String> {
    state.link.remote_check_strata_prerequisites(&peer_id).await
}

#[tauri::command]
pub async fn remote_detect_strata_runtime(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<bibulm_core::InstalledRuntimeRecord, String> {
    state.link.remote_detect_strata_runtime(&peer_id).await
}

#[tauri::command]
pub async fn remote_discover_runtime_flags(
    state: State<'_, AppState>,
    peer_id: String,
    runtime_id: Option<String>,
) -> Result<Vec<DiscoveredCliFlag>, String> {
    state
        .link
        .remote_discover_runtime_flags(&peer_id, runtime_id.as_deref())
        .await
}

#[tauri::command]
pub async fn remote_inspect_hf_repo_for_vllm(
    state: State<'_, AppState>,
    peer_id: String,
    repo_id: String,
) -> Result<LocalModelEntry, String> {
    state
        .link
        .remote_inspect_hf_repo_for_vllm(&peer_id, &repo_id)
        .await
}

#[tauri::command]
pub async fn remote_install_runtime(
    state: State<'_, AppState>,
    peer_id: String,
    variant: RuntimeBackendVariant,
    release_notes: Option<String>,
) -> Result<RemoteInstallRuntimeResponse, String> {
    state
        .link
        .remote_install_runtime(&peer_id, variant, release_notes)
        .await
}

#[tauri::command]
pub async fn remote_set_active_runtime(
    app: AppHandle,
    state: State<'_, AppState>,
    peer_id: String,
    runtime_id: String,
) -> Result<RemoteActionResponse, String> {
    let res = state
        .link
        .remote_set_active_runtime(&peer_id, &runtime_id)
        .await?;
    let _ = app.emit("link-peers-changed", &state.link.peers().await);
    Ok(res)
}

#[tauri::command]
pub async fn remote_uninstall_runtime(
    app: AppHandle,
    state: State<'_, AppState>,
    peer_id: String,
    runtime_id: String,
) -> Result<RemoteActionResponse, String> {
    let res = state
        .link
        .remote_uninstall_runtime(&peer_id, &runtime_id)
        .await?;
    let _ = app.emit("link-peers-changed", &state.link.peers().await);
    Ok(res)
}

#[tauri::command]
pub async fn remote_enqueue_model_download(
    state: State<'_, AppState>,
    peer_id: String,
    title: String,
    repo_id: String,
    files: Vec<HfDownloadFile>,
) -> Result<DownloadJobState, String> {
    state
        .link
        .remote_enqueue_model_download(&peer_id, title, repo_id, files)
        .await
}

#[tauri::command]
pub async fn remote_list_downloads(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<Vec<DownloadJobState>, String> {
    state.link.remote_list_downloads(&peer_id).await
}

#[tauri::command]
pub async fn remote_pause_download(
    state: State<'_, AppState>,
    peer_id: String,
    id: String,
) -> Result<bool, String> {
    state.link.remote_pause_download(&peer_id, &id).await
}

#[tauri::command]
pub async fn remote_resume_download(
    state: State<'_, AppState>,
    peer_id: String,
    id: String,
) -> Result<bool, String> {
    state.link.remote_resume_download(&peer_id, &id).await
}

#[tauri::command]
pub async fn remote_cancel_download(
    state: State<'_, AppState>,
    peer_id: String,
    id: String,
) -> Result<bool, String> {
    state.link.remote_cancel_download(&peer_id, &id).await
}

#[tauri::command]
pub async fn remote_clear_completed_downloads(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<(), String> {
    state.link.remote_clear_completed_downloads(&peer_id).await
}

#[tauri::command]
pub async fn remote_delete_model(
    app: AppHandle,
    state: State<'_, AppState>,
    peer_id: String,
    model_id: String,
) -> Result<RemoteActionResponse, String> {
    let res = state.link.remote_delete_model(&peer_id, &model_id).await?;
    let _ = app.emit("link-peers-changed", &state.link.peers().await);
    Ok(res)
}

#[tauri::command]
pub async fn remote_get_logs(
    state: State<'_, AppState>,
    peer_id: String,
) -> Result<Vec<ServerLogEntry>, String> {
    state.link.remote_get_logs(&peer_id).await
}
