//! Backend-to-UI event bus payloads, mirroring every event emitted by the Tauri backend.

use crate::backend::updater::{AppUpdateInfo, AppUpdateProgress};
use bibulm_bench::{PlaygroundStreamChunk, QuickTestStreamChunk};
use bibulm_hardware::TelemetrySnapshot;
use bibulm_link::{LinkStatus, RemotePeer};
use bibulm_models::DownloadJobState;
use bibulm_runtime::{InstallProgress, LoadedModelInfo, ServerLogEntry};
use bibulm_server::GatewayStatus;

/// Every event the native backend emits toward the UI layer.
///
/// The typed variants carry the exact crate types the Tauri backend serialized into its
/// emit payloads.
#[derive(Debug, Clone)]
pub enum AppEvent {
    /// Live hardware telemetry sample (RAM/VRAM/WDDM spillover).
    TelemetryUpdate(TelemetrySnapshot),
    /// Set of currently loaded local models changed.
    LoadedModelsChanged(Vec<LoadedModelInfo>),
    /// A single server or llama-server log line.
    ServerLog(ServerLogEntry),
    /// Download queue job state (models & runtimes).
    DownloadProgress(DownloadJobState),
    /// BibuLM Link connection status changed.
    LinkStatusChanged(LinkStatus),
    /// BibuLM Link peer list changed.
    LinkPeersChanged(Vec<RemotePeer>),
    /// OpenAI API gateway status changed.
    ServerStatusChanged(GatewayStatus),
    /// A newer app release was found on GitHub Releases.
    AppUpdateAvailable(AppUpdateInfo),
    /// App update download/verify/install progress.
    AppUpdateProgress(AppUpdateProgress),
    /// App update failed.
    AppUpdateError(String),
    /// Runtime installer download/extraction progress.
    #[allow(dead_code)]
    RuntimeInstallProgress(InstallProgress),
    /// Streaming chunk from a quick benchmark run.
    BenchStreamChunk(QuickTestStreamChunk),
    /// Streaming chunk from a playground turn.
    PlaygroundStreamChunk(PlaygroundStreamChunk),
    /// A second instance tried to launch: restore & focus the main window.
    WakeMainWindow,
    /// Unload every loaded model (tray menu / UI action).
    #[allow(dead_code)]
    UnloadAllRequested,
}
