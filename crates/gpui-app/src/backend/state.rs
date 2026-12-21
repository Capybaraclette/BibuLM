use crate::backend::events::AppEvent;
use crate::backend::updater;
use bibulm_core::{AppSettings, Database, default_data_dir};
use bibulm_hardware::HardwareMonitor;
use bibulm_link::LinkManager;
use bibulm_models::DownloadManager;
use bibulm_runtime::ModelSupervisor;
use bibulm_server::{ApiGateway, GatewayContext, LinkHardwareSnapshot};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{RwLock, broadcast};

/// Shared application state for the native backend: owns every manager plus the event bus
/// that forwards backend activity to the GPUI UI layer.
pub struct AppState {
    pub db: Database,
    pub settings: Arc<RwLock<AppSettings>>,
    pub hardware: Arc<Mutex<HardwareMonitor>>,
    pub supervisor: Arc<ModelSupervisor>,
    pub downloads: Arc<DownloadManager>,
    pub link: Arc<LinkManager>,
    pub link_hw_snapshot: Arc<RwLock<LinkHardwareSnapshot>>,
    pub gateway: Arc<ApiGateway>,
    pub allow_exit: Arc<AtomicBool>,
    pub window_focused: Arc<AtomicBool>,
    /// Tokio runtime handle used to spawn all background tasks.
    pub rt_handle: tokio::runtime::Handle,
    /// Broadcast channel carrying every backend event toward the UI.
    pub events_tx: broadcast::Sender<AppEvent>,
    /// Whether the main window is currently open (drives telemetry cadence & emission).
    pub window_open: Arc<AtomicBool>,
}

/// Event bus capacity: enough headroom for bursts of log/download events without blocking
/// producers; lagged receivers simply skip stale payloads.
const EVENT_BUS_CAPACITY: usize = 1024;

impl AppState {
    pub fn initialize() -> anyhow::Result<Self> {
        let data_dir = default_data_dir();
        std::fs::create_dir_all(&data_dir)?;
        let db_path = data_dir.join("bibulm.db");

        let db = Database::open(&db_path)?;

        let settings_val = db.load_settings().unwrap_or_default();
        // Ensure configured directories exist
        let _ = std::fs::create_dir_all(settings_val.primary_models_dir());
        let _ = std::fs::create_dir_all(&settings_val.runtimes_dir);
        let _ = std::fs::create_dir_all(&settings_val.logs_dir);

        let initial_link_cfg = settings_val.link.clone();
        let settings = Arc::new(RwLock::new(settings_val));
        let mut hw_monitor = HardwareMonitor::new();
        let link_hw_snapshot = Arc::new(RwLock::new(LinkHardwareSnapshot::from_monitor(
            &mut hw_monitor,
            &[],
        )));

        let hardware = Arc::new(Mutex::new(hw_monitor));
        let supervisor = Arc::new(ModelSupervisor::new());
        let downloads = Arc::new(DownloadManager::new(db.clone(), 2));
        let link = Arc::new(LinkManager::new(&initial_link_cfg));
        let gw_ctx = GatewayContext::new(db.clone(), supervisor.clone(), settings.clone())
            .with_link(link.clone())
            .with_hw_snapshot(link_hw_snapshot.clone())
            .with_downloads(downloads.clone());
        let gateway = Arc::new(ApiGateway::new(gw_ctx));

        let (events_tx, _) = broadcast::channel(EVENT_BUS_CAPACITY);

        Ok(Self {
            db,
            settings,
            hardware,
            supervisor,
            downloads,
            link,
            link_hw_snapshot,
            gateway,
            allow_exit: Arc::new(AtomicBool::new(false)),
            window_focused: Arc::new(AtomicBool::new(true)),
            rt_handle: runtime_handle(),
            events_tx,
            window_open: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Publishes an event to every subscribed UI receiver; errors (no receivers) are ignored.
    pub fn emit(&self, event: AppEvent) {
        let _ = self.events_tx.send(event);
    }

    /// Subscribes a fresh receiver to the backend event bus.
    pub fn subscribe_events(&self) -> broadcast::Receiver<AppEvent> {
        self.events_tx.subscribe()
    }

    /// Spawns all background loops that mirror `src-tauri/src/lib.rs` setup: telemetry,
    /// server log forwarding + rotating log file writer, download progress, Link status &
    /// peers, auto-start of the OpenAI API gateway / direct servers / Link connection, and
    /// the delayed automatic app update check.
    pub fn spawn_background_tasks(self: &Arc<Self>) {
        // Start background telemetry loop (every 1.5s focused, 4.5s unfocused) + per-PID VRAM/RAM & WDDM spillover sync
        let state = self.clone();
        self.rt_handle.spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(1500));
            let mut last_memory_epoch = state.supervisor.memory_epoch();
            let mut unfocused_ticks: u8 = 0;
            loop {
                interval.tick().await;
                let has_window = state.window_open.load(Ordering::Acquire);
                let cur_epoch = state.supervisor.memory_epoch();
                let epoch_changed = cur_epoch != last_memory_epoch;
                if epoch_changed {
                    last_memory_epoch = cur_epoch;
                }
                let (disabled, link_enabled) = {
                    let s = state.settings.read().await;
                    (s.disabled_gpu_ids.clone(), s.link.enabled)
                };
                let pids = state.supervisor.loaded_pids().await;
                if !has_window && pids.is_empty() && !link_enabled && !epoch_changed {
                    continue;
                }
                let focused = state.window_focused.load(Ordering::Acquire);
                if has_window && !focused && pids.is_empty() && !epoch_changed {
                    unfocused_ticks = unfocused_ticks.wrapping_add(1);
                    if !unfocused_ticks.is_multiple_of(3) {
                        continue;
                    }
                } else {
                    unfocused_ticks = 0;
                }
                let sample_res = {
                    match state.hardware.lock() {
                        Ok(mut hw) => {
                            let snap = if epoch_changed {
                                hw.reset_memory_average(&disabled)
                            } else {
                                hw.sample(&disabled)
                            };
                            let pid_mem = hw.sample_process_memory(&pids, &disabled);
                            let budget = hw.memory_budget(&disabled);
                            Some((snap, pid_mem, budget))
                        }
                        Err(_) => None,
                    }
                };
                if let Some((s, pid_mem, budget)) = sample_res {
                    let shared_mib = s.shared_gpu_mem_used_bytes as f64 / (1024.0 * 1024.0);
                    let changed = state
                        .supervisor
                        .sync_live_telemetry(s.wddm_spillover_warning, shared_mib, &pid_mem)
                        .await;
                    state
                        .link_hw_snapshot
                        .write()
                        .await
                        .apply_sample(&s, &budget);
                    if has_window {
                        state.emit(AppEvent::TelemetryUpdate(s));
                        if changed || epoch_changed {
                            let loaded = state.supervisor.list_loaded().await;
                            state.emit(AppEvent::LoadedModelsChanged(loaded));
                        }
                    }
                    if epoch_changed {
                        state.link.notify_peers_state_changed();
                    }
                }
            }
        });

        // Forward real-time server & llama-server logs to UI + buffered async rotating daily log file
        let state = self.clone();
        self.rt_handle.spawn(async move {
            let mut rx = state.supervisor.subscribe_logs();
            let (logs_dir, retention_days) = {
                let s = state.settings.read().await;
                (s.logs_dir.clone(), s.log_retention_days)
            };
            let (file_tx, file_rx) =
                tokio::sync::mpsc::channel::<bibulm_runtime::ServerLogEntry>(512);
            let logs_dir_worker = logs_dir.clone();
            tokio::task::spawn_blocking(move || {
                run_rotating_log_writer(logs_dir_worker, retention_days, file_rx);
            });
            loop {
                match rx.recv().await {
                    Ok(entry) => {
                        state.emit(AppEvent::ServerLog(entry.clone()));
                        let _ = file_tx.try_send(entry);
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        // Forward real-time download progress events to UI
        let state = self.clone();
        self.rt_handle.spawn(async move {
            let mut rx = state.downloads.subscribe();
            loop {
                match rx.recv().await {
                    Ok(job) => {
                        if job.status == bibulm_models::JobStatus::Completed
                            && job.kind == bibulm_models::JobKind::Model
                        {
                            state.gateway.invalidate_models_cache().await;
                            state.link.notify_peers_state_changed();
                        }
                        state.emit(AppEvent::DownloadProgress(job));
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        // Forward real-time BibuLM Link status & peer events to UI
        let state = self.clone();
        self.rt_handle.spawn(async move {
            let mut rx = state.link.subscribe_status();
            loop {
                match rx.recv().await {
                    Ok(st) => {
                        state.emit(AppEvent::LinkStatusChanged(st));
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        let state = self.clone();
        self.rt_handle.spawn(async move {
            let mut rx = state.link.subscribe_peers();
            loop {
                match rx.recv().await {
                    Ok(peers) => {
                        state.emit(AppEvent::LinkPeersChanged(peers));
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        // Auto-start OpenAI API server if enabled, then auto-connect Link & Direct servers
        let state = self.clone();
        self.rt_handle.spawn(async move {
            bibulm_runtime::cleanup_orphaned_vllm_containers().await;
            let (auto_start, link_cfg) = {
                let s = state.settings.read().await;
                (s.auto_start_server, s.link.clone())
            };
            if (auto_start
                || !link_cfg.direct_servers.is_empty()
                || (link_cfg.enabled && link_cfg.auto_connect))
                && let Ok(status) = state.gateway.start().await
            {
                state.emit(AppEvent::ServerStatusChanged(status));
            }
            if !link_cfg.direct_servers.is_empty() {
                state
                    .link
                    .set_direct_servers(link_cfg.direct_servers.clone())
                    .await;
                let peers = state.link.peers().await;
                state.emit(AppEvent::LinkPeersChanged(peers));
            }
            if link_cfg.enabled && link_cfg.auto_connect {
                let port = state.gateway.active_port().await;
                if let Ok(st) = state.link.connect(&link_cfg, port).await {
                    state.emit(AppEvent::LinkStatusChanged(st));
                }
            }
        });

        // Automatic background app update check on launch (non-blocking), mirroring
        // src-tauri/src/lib.rs: sleep ~4s, read `auto_check_app_updates` + `github_token`,
        // run the updater's check, and emit `AppEvent::AppUpdateAvailable` when an update exists.
        let state = self.clone();
        self.rt_handle.spawn(async move {
            tokio::time::sleep(Duration::from_secs(4)).await;
            let (auto_check, gh_token) = {
                let s = state.settings.read().await;
                (s.auto_check_app_updates, s.github_token.clone())
            };
            if auto_check
                && let Ok(info) = updater::check_for_app_update(gh_token.as_deref()).await
                && info.update_available
            {
                state.emit(AppEvent::AppUpdateAvailable(info));
            }
        });
    }
}

/// Returns the ambient Tokio runtime handle, or builds a process-lifetime runtime for apps
/// started outside a Tokio context (GPUI main thread). The fallback runtime is intentionally
/// leaked so its worker threads stay alive until process exit.
fn runtime_handle() -> tokio::runtime::Handle {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        return handle;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(12)
        .thread_stack_size(1024 * 1024)
        .enable_all()
        .build()
        .expect("Failed to create Tokio runtime");
    let handle = runtime.handle().clone();
    std::mem::forget(runtime);
    handle
}

/// Consumes forwarded server log entries and writes them to daily rotating log files,
/// pruning files older than `retention_days` (0 disables pruning). Runs on a blocking pool.
fn run_rotating_log_writer(
    logs_dir: std::path::PathBuf,
    retention_days: u32,
    mut rx: tokio::sync::mpsc::Receiver<bibulm_runtime::ServerLogEntry>,
) {
    use std::io::{BufWriter, Write};

    prune_old_log_files(&logs_dir, retention_days);
    let mut current_date = String::new();
    let mut writer: Option<BufWriter<std::fs::File>> = None;

    while let Some(entry) = rx.blocking_recv() {
        let date = time::OffsetDateTime::now_utc().date().to_string();
        if date != current_date || writer.is_none() {
            if let Some(ref mut w) = writer {
                let _ = w.flush();
            }
            if !current_date.is_empty() {
                prune_old_log_files(&logs_dir, retention_days);
            }
            current_date = date.clone();
            let path = logs_dir.join(format!("bibulm-{date}.log"));
            writer = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()
                .map(|f| BufWriter::with_capacity(4096, f));
        }

        if let Some(ref mut w) = writer {
            let _ = writeln!(
                w,
                "{} [{}] [{}] {}",
                entry.timestamp, entry.level, entry.source, entry.message
            );
            if rx.is_empty() {
                let _ = w.flush();
            }
        }
    }
    if let Some(ref mut w) = writer {
        let _ = w.flush();
    }
}

fn prune_old_log_files(logs_dir: &std::path::Path, retention_days: u32) {
    if retention_days == 0 || !logs_dir.is_dir() {
        return;
    }
    const LOG_DATE_FMT: &[time::format_description::FormatItem<'_>] =
        time::macros::format_description!("[year]-[month]-[day]");
    let cutoff =
        time::OffsetDateTime::now_utc().date() - time::Duration::days(i64::from(retention_days));
    let Ok(entries) = std::fs::read_dir(logs_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(date_str) = name
            .strip_prefix("bibulm-")
            .and_then(|s| s.strip_suffix(".log"))
            && let Ok(file_date) = time::Date::parse(date_str, LOG_DATE_FMT)
            && file_date < cutoff
        {
            let _ = std::fs::remove_file(&path);
        }
    }
}
