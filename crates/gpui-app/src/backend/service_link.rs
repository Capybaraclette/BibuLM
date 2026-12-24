//! Tauri-free port of the BibuLM Link commands from `src-tauri/src/commands/link.rs`. Every
//! function operates on [`AppState`] directly and publishes UI events through [`AppState::emit`],
//! so both desktop shells can share one command layer.

use crate::backend::events::AppEvent;
use crate::backend::state::AppState;
use bibulm_core::{DirectServerEntry, LoadConfig};
use bibulm_link::{
    LinkStatus, RemoteActionResponse, RemoteInstallRuntimeResponse, RemoteLoadResponse,
    RemoteModelInspectResponse, RemotePeer, RemoteRuntimesResponse, normalize_direct_url,
};
use bibulm_models::{DownloadJobState, HfDownloadFile, LocalModelEntry};
use bibulm_runtime::{
    DiscoveredCliFlag, LlamaRelease, RuntimeBackendVariant, ServerLogEntry, VllmPrerequisites,
};
use std::sync::Arc;
use uuid::Uuid;

// Link connection commands (src-tauri/src/commands/link.rs).

/// Returns the current BibuLM Link connection status.
pub async fn get_link_status(state: &Arc<AppState>) -> Result<LinkStatus, String> {
    Ok(state.link.status().await)
}

/// Enables Link in settings, starts the gateway when it is not running (publishing
/// [`AppEvent::ServerStatusChanged`]), connects to the active peer port, and publishes
/// [`AppEvent::LinkStatusChanged`].
pub async fn link_connect(state: &Arc<AppState>) -> Result<LinkStatus, String> {
    let gw_status = state.gateway.status().await;
    if !gw_status.running
        && let Ok(started) = state.gateway.start().await
    {
        state.emit(AppEvent::ServerStatusChanged(started));
    }
    let active_port = state.gateway.active_port().await;

    let link_cfg = {
        let mut s = state.settings.write().await;
        s.link.enabled = true;
        let _ = state.db.save_settings(&s);
        s.link.clone()
    };

    let status = state.link.connect(&link_cfg, active_port).await?;
    // Clone for the event bus: the caller still receives the original snapshot.
    state.emit(AppEvent::LinkStatusChanged(status.clone()));
    Ok(status)
}

/// Disables Link in settings, disconnects from the remote peer, and publishes
/// [`AppEvent::LinkStatusChanged`] plus [`AppEvent::LinkPeersChanged`].
pub async fn link_disconnect(state: &Arc<AppState>) -> Result<LinkStatus, String> {
    let link_cfg = {
        let mut s = state.settings.write().await;
        s.link.enabled = false;
        let _ = state.db.save_settings(&s);
        s.link.clone()
    };
    let status = state.link.disconnect(&link_cfg).await;
    let peers = state.link.peers().await;
    state.emit(AppEvent::LinkStatusChanged(status.clone()));
    state.emit(AppEvent::LinkPeersChanged(peers));
    Ok(status)
}

/// Disables Link in settings, logs out of the remote peer, and publishes
/// [`AppEvent::LinkStatusChanged`] plus [`AppEvent::LinkPeersChanged`].
pub async fn link_logout(state: &Arc<AppState>) -> Result<LinkStatus, String> {
    let link_cfg = {
        let mut s = state.settings.write().await;
        s.link.enabled = false;
        let _ = state.db.save_settings(&s);
        s.link.clone()
    };
    let status = state.link.logout(&link_cfg).await?;
    let peers = state.link.peers().await;
    state.emit(AppEvent::LinkStatusChanged(status.clone()));
    state.emit(AppEvent::LinkPeersChanged(peers));
    Ok(status)
}

// Direct server commands (src-tauri/src/commands/link.rs).

/// Normalizes, probes, and persists a direct BibuLM-server URL, starts the gateway when it is
/// not running (publishing [`AppEvent::ServerStatusChanged`]), re-syncs the peer list with
/// [`AppEvent::LinkPeersChanged`], and returns the peer entry for the new server.
pub async fn add_direct_server(
    state: &Arc<AppState>,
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
        state.emit(AppEvent::ServerStatusChanged(started));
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
    state.emit(AppEvent::LinkPeersChanged(peers.clone()));

    peers
        .into_iter()
        .find(|p| p.node_id == entry_node_id || p.direct_url.as_deref() == Some(norm_url.as_str()))
        .ok_or_else(|| "Direct server added but could not be found in peer list.".to_string())
}

/// Removes the direct server with the given id (with or without the `direct:` prefix), persists
/// the change, publishes [`AppEvent::LinkPeersChanged`], and returns the remaining peers.
pub async fn remove_direct_server(
    state: &Arc<AppState>,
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
    state.emit(AppEvent::LinkPeersChanged(peers.clone()));
    Ok(peers)
}

/// Returns the current peer list without forcing a refresh.
pub async fn list_link_peers(state: &Arc<AppState>) -> Result<Vec<RemotePeer>, String> {
    Ok(state.link.peers().await)
}

/// Forces a peer refresh and publishes [`AppEvent::LinkPeersChanged`].
pub async fn refresh_link_peers(state: &Arc<AppState>) -> Result<Vec<RemotePeer>, String> {
    let peers = state.link.refresh_peers().await?;
    state.emit(AppEvent::LinkPeersChanged(peers.clone()));
    Ok(peers)
}

/// Inspects a model on a remote peer.
pub async fn remote_inspect_model(
    state: &Arc<AppState>,
    peer_id: String,
    model_id: String,
) -> Result<RemoteModelInspectResponse, String> {
    state.link.remote_inspect_model(&peer_id, &model_id).await
}

/// Loads a model on a remote peer, publishes [`AppEvent::LinkPeersChanged`], and returns the
/// load response.
pub async fn remote_load_model(
    state: &Arc<AppState>,
    peer_id: String,
    model_id: String,
    config: Option<LoadConfig>,
    remember_preset: Option<bool>,
    force_override: Option<bool>,
) -> Result<RemoteLoadResponse, String> {
    let res = state
        .link
        .remote_load_model(
            &peer_id,
            &model_id,
            config,
            remember_preset.unwrap_or(false),
            force_override.unwrap_or(false),
        )
        .await?;
    let peers = state.link.peers().await;
    state.emit(AppEvent::LinkPeersChanged(peers));
    Ok(res)
}

/// Unloads a model on a remote peer, publishes [`AppEvent::LinkPeersChanged`], and returns the
/// response.
pub async fn remote_unload_model(
    state: &Arc<AppState>,
    peer_id: String,
    model_id: String,
) -> Result<RemoteLoadResponse, String> {
    let res = state.link.remote_unload_model(&peer_id, &model_id).await?;
    let peers = state.link.peers().await;
    state.emit(AppEvent::LinkPeersChanged(peers));
    Ok(res)
}

// ---------------------------------------------------------------
// Remote runtime / model management on managed Link peers
// ---------------------------------------------------------------

/// Lists runtimes available on a remote peer.
pub async fn remote_list_runtimes(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<RemoteRuntimesResponse, String> {
    state.link.remote_list_runtimes(&peer_id).await
}

/// Fetches runtime releases for the given engine from a remote peer.
pub async fn remote_fetch_runtime_releases(
    state: &Arc<AppState>,
    peer_id: String,
    engine: Option<String>,
) -> Result<Vec<LlamaRelease>, String> {
    state
        .link
        .remote_fetch_runtime_releases(&peer_id, engine.as_deref())
        .await
}

/// Checks Basalt prerequisites on a remote peer.
pub async fn remote_check_basalt_prerequisites(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<bibulm_runtime::BasaltPrerequisites, String> {
    state.link.remote_check_basalt_prerequisites(&peer_id).await
}

/// Checks vLLM prerequisites on a remote peer.
pub async fn remote_check_vllm_prerequisites(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<VllmPrerequisites, String> {
    state.link.remote_check_vllm_prerequisites(&peer_id).await
}

/// Checks Strata prerequisites on a remote peer.
pub async fn remote_check_strata_prerequisites(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<bibulm_runtime::StrataPrerequisites, String> {
    state.link.remote_check_strata_prerequisites(&peer_id).await
}

/// Detects the installed Strata runtime on a remote peer.
pub async fn remote_detect_strata_runtime(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<bibulm_core::InstalledRuntimeRecord, String> {
    state.link.remote_detect_strata_runtime(&peer_id).await
}

/// Discovers CLI flags exposed by a runtime on a remote peer.
pub async fn remote_discover_runtime_flags(
    state: &Arc<AppState>,
    peer_id: String,
    runtime_id: Option<String>,
) -> Result<Vec<DiscoveredCliFlag>, String> {
    state
        .link
        .remote_discover_runtime_flags(&peer_id, runtime_id.as_deref())
        .await
}

/// Inspects a HuggingFace repo for vLLM on a remote peer.
#[allow(dead_code)]
pub async fn remote_inspect_hf_repo_for_vllm(
    state: &Arc<AppState>,
    peer_id: String,
    repo_id: String,
) -> Result<LocalModelEntry, String> {
    state
        .link
        .remote_inspect_hf_repo_for_vllm(&peer_id, &repo_id)
        .await
}

/// Installs a runtime variant on a remote peer.
pub async fn remote_install_runtime(
    state: &Arc<AppState>,
    peer_id: String,
    variant: RuntimeBackendVariant,
    release_notes: Option<String>,
) -> Result<RemoteInstallRuntimeResponse, String> {
    state
        .link
        .remote_install_runtime(&peer_id, variant, release_notes)
        .await
}

/// Sets the active runtime on a remote peer and publishes [`AppEvent::LinkPeersChanged`].
pub async fn remote_set_active_runtime(
    state: &Arc<AppState>,
    peer_id: String,
    runtime_id: String,
) -> Result<RemoteActionResponse, String> {
    let res = state
        .link
        .remote_set_active_runtime(&peer_id, &runtime_id)
        .await?;
    state.emit(AppEvent::LinkPeersChanged(state.link.peers().await));
    Ok(res)
}

/// Uninstalls a runtime on a remote peer and publishes [`AppEvent::LinkPeersChanged`].
pub async fn remote_uninstall_runtime(
    state: &Arc<AppState>,
    peer_id: String,
    runtime_id: String,
) -> Result<RemoteActionResponse, String> {
    let res = state
        .link
        .remote_uninstall_runtime(&peer_id, &runtime_id)
        .await?;
    state.emit(AppEvent::LinkPeersChanged(state.link.peers().await));
    Ok(res)
}

/// Enqueues a model download on a remote peer.
pub async fn remote_enqueue_model_download(
    state: &Arc<AppState>,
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

/// Lists download jobs on a remote peer.
pub async fn remote_list_downloads(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<Vec<DownloadJobState>, String> {
    state.link.remote_list_downloads(&peer_id).await
}

/// Pauses a download job on a remote peer.
pub async fn remote_pause_download(
    state: &Arc<AppState>,
    peer_id: String,
    id: String,
) -> Result<bool, String> {
    state.link.remote_pause_download(&peer_id, &id).await
}

/// Resumes a download job on a remote peer.
pub async fn remote_resume_download(
    state: &Arc<AppState>,
    peer_id: String,
    id: String,
) -> Result<bool, String> {
    state.link.remote_resume_download(&peer_id, &id).await
}

/// Cancels a download job on a remote peer.
pub async fn remote_cancel_download(
    state: &Arc<AppState>,
    peer_id: String,
    id: String,
) -> Result<bool, String> {
    state.link.remote_cancel_download(&peer_id, &id).await
}

/// Clears completed download jobs on a remote peer.
pub async fn remote_clear_completed_downloads(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<(), String> {
    state.link.remote_clear_completed_downloads(&peer_id).await
}

/// Deletes a model on a remote peer and publishes [`AppEvent::LinkPeersChanged`].
pub async fn remote_delete_model(
    state: &Arc<AppState>,
    peer_id: String,
    model_id: String,
) -> Result<RemoteActionResponse, String> {
    let res = state.link.remote_delete_model(&peer_id, &model_id).await?;
    state.emit(AppEvent::LinkPeersChanged(state.link.peers().await));
    Ok(res)
}

/// Returns buffered server logs from a remote peer.
pub async fn remote_get_logs(
    state: &Arc<AppState>,
    peer_id: String,
) -> Result<Vec<ServerLogEntry>, String> {
    state.link.remote_get_logs(&peer_id).await
}
