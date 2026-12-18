use crate::cli_builder::{
    build_basalt_serve_args, build_llama_server_args, build_strata_launch_args,
};
use crate::github::{is_basalt_executable, is_basalt_runtime};
use crate::placement_parser::parse_placement_line;
use crate::strata::{
    build_strata_command, is_strata_runtime, stop_strata_server, stop_strata_server_sync,
};
use crate::vllm_docker::{
    build_vllm_docker_run_plan, detect_docker_execution_context, force_remove_docker_container,
    force_remove_docker_container_sync, is_hf_repo_path, is_vllm_runtime,
    vllm_image_from_server_exe,
};
use bibulm_core::{LoadConfig, MemoryComponentBreakdown, MemoryPlacementReport, PlacementStatus};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use time::{OffsetDateTime, format_description::well_known::Rfc3339, macros::format_description};

const LOG_TS_FORMAT: &[time::format_description::FormatItem<'_>] =
    format_description!("[year]-[month]-[day] [hour]:[minute]:[second]");
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, RwLock, broadcast};
use tracing::info;

const LOG_RING_CAPACITY: usize = 1000;

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("Failed to spawn {binary} at {path}: {source}")]
    SpawnFailed {
        binary: String,
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("Runtime binary not found: {0}")]
    RuntimeNotFound(String),
    #[error("No ephemeral TCP port available")]
    NoFreePort,
    #[error("{0}")]
    InvalidConfig(String),
    #[error("{binary} exited early (code {code:?}) before becoming healthy:\n{tail}")]
    ExitedEarly {
        binary: String,
        code: Option<i32>,
        tail: String,
    },
    #[error("Timed out waiting for {binary} to become ready:\n{tail}")]
    StartupTimeout { binary: String, tail: String },
    #[error("Model not loaded: {0}")]
    NotLoaded(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerLogEntry {
    pub timestamp: String,
    /// `"INFO"`, `"WARN"`, `"ERROR"`, `"LLAMA"`
    pub level: String,
    pub source: String,
    pub message: String,
}

fn default_llama_engine() -> String {
    "llama.cpp".to_string()
}

fn default_loopback_host() -> String {
    "127.0.0.1".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedModelInfo {
    pub model_id: String,
    pub display_name: String,
    pub alias: Option<String>,
    #[serde(default = "default_llama_engine")]
    pub engine: String,
    pub runtime_id: String,
    pub runtime_tag: String,
    #[serde(default = "default_loopback_host")]
    pub upstream_host: String,
    pub port: u16,
    pub pid: Option<u32>,
    pub is_jit: bool,
    pub loaded_at: String,
    pub last_used_at: String,
    pub idle_seconds: u64,
    pub active_requests: u32,
    pub placement: MemoryPlacementReport,
    pub placement_status: PlacementStatus,
    pub breakdown: MemoryComponentBreakdown,
    pub load_config: LoadConfig,
    pub cli_args: Vec<String>,
}

struct ManagedInstance {
    model_id: String,
    display_name: String,
    alias: Option<String>,
    engine: String,
    runtime_id: String,
    runtime_tag: String,
    upstream_host: String,
    container_name: Option<String>,
    port: u16,
    pid: Option<u32>,
    is_jit: bool,
    loaded_at: OffsetDateTime,
    last_used_at: OffsetDateTime,
    active_requests: u32,
    placement: Arc<RwLock<MemoryPlacementReport>>,
    load_config: LoadConfig,
    cli_args: Vec<String>,
    child: Child,
    strata_cli_exe: Option<PathBuf>,
    detached_strata: bool,
}

/// Manages `llama-server` child processes behind a Windows Job Object guard,
/// streams stdout/stderr logs, parses memory placement in real time, and handles health/lifecycle.
pub struct ModelSupervisor {
    instances: RwLock<HashMap<String, ManagedInstance>>,
    load_lock: Mutex<()>,
    placement_dirty: Arc<AtomicBool>,
    /// Monotonically incremented whenever a model is loaded, unloaded, or reaped so the
    /// hardware monitor automatically resets its rolling VRAM/RAM baseline average.
    memory_epoch: AtomicU64,
    log_tx: broadcast::Sender<ServerLogEntry>,
    log_ring: Arc<Mutex<VecDeque<ServerLogEntry>>>,
    #[cfg(target_os = "windows")]
    job_object: Option<WindowsJobGuard>,
}

impl ModelSupervisor {
    pub fn new() -> Self {
        let (log_tx, _) = broadcast::channel(256);
        Self {
            instances: RwLock::new(HashMap::new()),
            load_lock: Mutex::new(()),
            placement_dirty: Arc::new(AtomicBool::new(false)),
            memory_epoch: AtomicU64::new(0),
            log_tx,
            log_ring: Arc::new(Mutex::new(VecDeque::new())),
            #[cfg(target_os = "windows")]
            job_object: WindowsJobGuard::create().ok(),
        }
    }

    pub fn memory_epoch(&self) -> u64 {
        self.memory_epoch.load(Ordering::Acquire)
    }

    fn bump_memory_epoch(&self) {
        self.memory_epoch.fetch_add(1, Ordering::Release);
    }

    pub fn subscribe_logs(&self) -> broadcast::Receiver<ServerLogEntry> {
        self.log_tx.subscribe()
    }

    pub async fn recent_logs(&self) -> Vec<ServerLogEntry> {
        self.log_ring.lock().await.iter().cloned().collect()
    }

    pub async fn clear_logs(&self) {
        self.log_ring.lock().await.clear();
    }

    pub async fn push_log(&self, level: &str, source: &str, message: impl Into<String>) {
        let entry = ServerLogEntry {
            timestamp: OffsetDateTime::now_utc()
                .format(LOG_TS_FORMAT)
                .unwrap_or_default(),
            level: level.to_string(),
            source: source.to_string(),
            message: message.into(),
        };
        {
            let mut ring = self.log_ring.lock().await;
            if ring.len() >= LOG_RING_CAPACITY {
                ring.pop_front();
            }
            ring.push_back(entry.clone());
        }
        let _ = self.log_tx.send(entry);
    }

    /// Spawns a new `llama-server`, `basalt`, or Docker `vllm` instance and waits until `/health` returns 200 OK.
    #[allow(clippy::too_many_arguments)]
    pub async fn load_model(
        &self,
        model_id: String,
        display_name: String,
        runtime_id: String,
        runtime_tag: String,
        server_exe: &Path,
        config: LoadConfig,
        estimated_breakdown: Option<MemoryComponentBreakdown>,
        is_jit: bool,
        evict_existing_before_load: bool,
    ) -> Result<LoadedModelInfo, SupervisorError> {
        let runtime_backend = runtime_id.clone();
        self.load_model_with_token(
            model_id,
            display_name,
            runtime_id,
            runtime_backend,
            runtime_tag,
            server_exe,
            config,
            estimated_breakdown,
            is_jit,
            evict_existing_before_load,
            None,
        )
        .await
    }

    /// Variant of [`ModelSupervisor::load_model`] accepting explicit `runtime_backend` and optional `HF_TOKEN` for gated vLLM models.
    #[allow(clippy::too_many_arguments)]
    pub async fn load_model_with_token(
        &self,
        model_id: String,
        display_name: String,
        runtime_id: String,
        runtime_backend: String,
        runtime_tag: String,
        server_exe: &Path,
        config: LoadConfig,
        estimated_breakdown: Option<MemoryComponentBreakdown>,
        is_jit: bool,
        evict_existing_before_load: bool,
        hf_token: Option<String>,
    ) -> Result<LoadedModelInfo, SupervisorError> {
        let _guard = self.load_lock.lock().await;

        if is_jit {
            let detached_probe = {
                let map = self.instances.read().await;
                map.get(&model_id)
                    .filter(|e| e.detached_strata)
                    .map(|e| (e.upstream_host.clone(), e.port))
            };
            let detached_alive = if let Some((host, port)) = detached_probe {
                !matches!(
                    tokio::time::timeout(
                        Duration::from_millis(150),
                        tokio::net::TcpStream::connect((host.as_str(), port)),
                    )
                    .await,
                    Ok(Err(ref e)) if e.kind() == std::io::ErrorKind::ConnectionRefused
                )
            } else {
                false
            };

            let mut map = self.instances.write().await;
            if let Some(existing) = map.get_mut(&model_id) {
                let alive = if existing.detached_strata {
                    detached_alive
                } else {
                    matches!(existing.child.try_wait(), Ok(None))
                };
                if alive {
                    existing.last_used_at = OffsetDateTime::now_utc();
                    return Ok(snapshot_instance(existing).await);
                }
                map.remove(&model_id);
            }
        }

        let is_vllm = is_vllm_runtime(&runtime_backend, server_exe);
        let is_basalt = !is_vllm && is_basalt_runtime(&runtime_backend, server_exe);
        let is_strata = !is_vllm && !is_basalt && is_strata_runtime(&runtime_backend, server_exe);

        if !is_vllm && !server_exe.is_file() {
            return Err(SupervisorError::RuntimeNotFound(
                server_exe.to_string_lossy().into_owned(),
            ));
        }

        // Unload existing instance with same model_id (or all instances if single-slot policy requested).
        if evict_existing_before_load {
            self.unload_all_inner().await;
        } else {
            self.unload_inner(&model_id).await;
        }

        let port = allocate_ephemeral_port().ok_or(SupervisorError::NoFreePort)?;
        let engine_bin = if is_vllm {
            "docker"
        } else if is_basalt {
            "basalt"
        } else if is_strata {
            "strata"
        } else {
            "llama-server"
        };
        let engine = if is_vllm {
            "vllm".to_string()
        } else if is_basalt {
            "basalt".to_string()
        } else if is_strata {
            "strata".to_string()
        } else {
            "llama.cpp".to_string()
        };

        let (
            mut cmd,
            upstream_host,
            container_name,
            stored_cli_args,
            timeout_secs,
            mut resolved_alias,
        ) = if is_vllm {
            let image = vllm_image_from_server_exe(server_exe).ok_or_else(|| {
                SupervisorError::RuntimeNotFound(server_exe.to_string_lossy().into_owned())
            })?;
            let docker_ctx = detect_docker_execution_context().await;
            let plan = build_vllm_docker_run_plan(
                &image,
                &runtime_backend,
                &config,
                &model_id,
                port,
                hf_token.as_deref(),
                &docker_ctx,
            )
            .map_err(SupervisorError::InvalidConfig)?;

            let mut c = Command::new("docker");
            c.args(&plan.docker_args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            for (k, v) in &plan.env_vars {
                c.env(k, v);
            }
            #[cfg(target_os = "windows")]
            {
                const CREATE_NO_WINDOW: u32 = 0x08000000;
                c.creation_flags(CREATE_NO_WINDOW);
            }
            let wait_secs = if is_hf_repo_path(&config.model_path) {
                1800
            } else {
                600
            };
            (
                c,
                plan.upstream_host,
                Some(plan.container_name),
                plan.redacted_docker_args,
                wait_secs,
                Some(plan.served_model_name),
            )
        } else if is_strata {
            let args = build_strata_launch_args(&config, "127.0.0.1", port);
            let mut c = build_strata_command(server_exe);
            c.args(&args)
                .env("NO_COLOR", "1")
                .env("PYTHONUNBUFFERED", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            configure_runtime_command(&mut c, server_exe);
            (
                c,
                "127.0.0.1".to_string(),
                None,
                args,
                600,
                config.model_alias.clone(),
            )
        } else {
            let args = if is_basalt {
                validate_basalt_launch_args(&config)?;
                build_basalt_serve_args(&config, "127.0.0.1", port)
            } else {
                build_llama_server_args(&config, "127.0.0.1", port)
            };
            let mut c = Command::new(server_exe);
            c.args(&args)
                .env("LLAMA_LOG_VERBOSITY", "4")
                .env("LLAMA_LOG_COLORS", "0")
                .env("NO_COLOR", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            configure_runtime_command(&mut c, server_exe);
            (
                c,
                "127.0.0.1".to_string(),
                None,
                args,
                180,
                config.model_alias.clone(),
            )
        };

        self.push_log(
            "INFO",
            "SUPERVISOR",
            format!(
                "Loading '{}' via {} [{}] ({}) on {}:{}",
                display_name,
                runtime_tag,
                engine,
                server_exe.display(),
                upstream_host,
                port
            ),
        )
        .await;

        let mut child = cmd.spawn().map_err(|source| SupervisorError::SpawnFailed {
            binary: engine_bin.to_string(),
            path: server_exe.to_string_lossy().into_owned(),
            source,
        })?;

        let pid = child.id();

        #[cfg(target_os = "windows")]
        if !is_vllm
            && let (Some(job), Some(p)) = (&self.job_object, pid)
            && let Err(e) = job.assign_pid(p)
        {
            tracing::warn!("Could not assign {engine_bin} PID {p} to Windows Job Object: {e}");
        }

        let mut initial_placement = MemoryPlacementReport {
            estimated_breakdown,
            ..Default::default()
        };
        // Set cpu_moe_layers hint from config if applicable
        if let bibulm_core::MoeOffloadMode::FirstNLayersExpertsCpu(n) = config.moe_offload {
            initial_placement.cpu_moe_layers = Some(n);
        }
        let placement = Arc::new(RwLock::new(initial_placement));

        let startup_tail = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(40)));

        let stream_log_tag = if is_vllm {
            "VLLM"
        } else if is_basalt {
            "BASALT"
        } else if is_strata {
            "STRATA"
        } else {
            "LLAMA"
        };
        // Spawn stdout/stderr pump tasks
        let mut stdout_pump = child.stdout.take().map(|stdout| {
            spawn_stream_pump(
                stdout,
                StreamPumpConfig {
                    source_label: model_id.clone(),
                    engine_level_tag: stream_log_tag,
                    placement: placement.clone(),
                    placement_dirty: self.placement_dirty.clone(),
                    tail: startup_tail.clone(),
                    log_tx: self.log_tx.clone(),
                    log_ring: self.log_ring.clone(),
                },
            )
        });
        let mut stderr_pump = child.stderr.take().map(|stderr| {
            spawn_stream_pump(
                stderr,
                StreamPumpConfig {
                    source_label: model_id.clone(),
                    engine_level_tag: stream_log_tag,
                    placement: placement.clone(),
                    placement_dirty: self.placement_dirty.clone(),
                    tail: startup_tail.clone(),
                    log_tx: self.log_tx.clone(),
                    log_ring: self.log_ring.clone(),
                },
            )
        });

        // Poll `/health` until ready or process exits or timeout.
        let health_url = format!("http://{upstream_host}:{port}/health");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .expect("reqwest client");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
        let mut strata_launch_exited_ok = false;
        loop {
            if !strata_launch_exited_ok && let Ok(Some(status)) = child.try_wait() {
                if is_strata && status.success() {
                    strata_launch_exited_ok = true;
                    self.push_log(
                        "INFO",
                        "SUPERVISOR",
                        "strata launch exited cleanly (0); waiting for Strata server /health...",
                    )
                    .await;
                } else {
                    if let Some(ref cname) = container_name {
                        force_remove_docker_container(cname).await;
                    }
                    let mut tail =
                        drain_pumps_and_tail(stdout_pump.take(), stderr_pump.take(), &startup_tail)
                            .await;
                    if is_basalt {
                        if status.code() == Some(-1073741515) {
                            tail.push_str("\nHint: CUDA 13 runtime DLLs (cudart/cublas) were not found on PATH. Install NVIDIA CUDA 13 Toolkit or a llama.cpp CUDA 13 runtime in the Runtime tab.");
                        } else if tail.contains("No module named") || tail.contains("python") {
                            tail.push_str("\nHint: Basalt requires Python 3.12+ and its dependencies in a .venv at the Basalt runtime root (`py -3.12 -m venv .venv` and `.venv\\Scripts\\pip install -r requirements.txt`).");
                        }
                    } else if is_strata {
                        let low_tail = tail.to_ascii_lowercase();
                        if low_tail.contains("not supported")
                            || low_tail.contains("model size")
                            || low_tail.contains("fingerprint")
                        {
                            tail.push_str("\nHint: Strata supports specific MoE architectures and GGUF layouts. Try switching this model's engine to `llama.cpp` in Load Config.");
                        }
                    } else if is_vllm && status.code() == Some(135) {
                        let image_hint = vllm_image_from_server_exe(server_exe)
                            .unwrap_or_else(|| "vllm/vllm-openai:latest".to_string());
                        tail.push_str(&format!(
                            "\nHint: Exit code 135 is SIGBUS (Bus error), typically caused by a corrupted/truncated local Docker image layer (e.g. truncated .so files in Docker Desktop) or exhausted /dev/shm. Try re-pulling the image cleanly: `docker rmi -f {image_hint} && docker pull {image_hint}`."
                        ));
                    }
                    self.push_log(
                        "ERROR",
                        "SUPERVISOR",
                        format!("{engine_bin} exited prematurely ({status}): {tail}"),
                    )
                    .await;
                    return Err(SupervisorError::ExitedEarly {
                        binary: engine_bin.to_string(),
                        code: status.code(),
                        tail,
                    });
                }
            }

            if let Ok(resp) = client.get(&health_url).send().await
                && resp.status().is_success()
            {
                let body = resp.text().await.unwrap_or_default();
                let still_loading = (is_basalt || is_strata)
                    && serde_json::from_str::<serde_json::Value>(&body)
                        .ok()
                        .is_some_and(|v| {
                            v.get("loaded").and_then(|b| b.as_bool()) == Some(false)
                                || v.get("status").and_then(|s| s.as_str()).is_some_and(|s| {
                                    s.eq_ignore_ascii_case("loading")
                                        || s.eq_ignore_ascii_case("starting")
                                })
                        });
                if !still_loading {
                    // Brief yield so buffered startup log lines drain through stream pumps before snapshot.
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    break;
                }
            }

            if tokio::time::Instant::now() >= deadline {
                let _ = child.kill().await;
                let _ = child.wait().await;
                if is_strata {
                    stop_strata_server(server_exe).await;
                }
                if let Some(ref cname) = container_name {
                    force_remove_docker_container(cname).await;
                }
                let tail =
                    drain_pumps_and_tail(stdout_pump.take(), stderr_pump.take(), &startup_tail)
                        .await;
                return Err(SupervisorError::StartupTimeout {
                    binary: engine_bin.to_string(),
                    tail,
                });
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        if (is_vllm || is_strata)
            && let Ok(resp) = client
                .get(format!("http://{upstream_host}:{port}/v1/models"))
                .send()
                .await
            && resp.status().is_success()
            && let Ok(json) = resp.json::<serde_json::Value>().await
            && let Some(served_id) = json
                .get("data")
                .and_then(|d| d.as_array())
                .and_then(|arr| arr.first())
                .and_then(|item| item.get("id"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            resolved_alias = Some(served_id.to_string());
        }

        let now = OffsetDateTime::now_utc();
        let inst = ManagedInstance {
            model_id: model_id.clone(),
            display_name: display_name.clone(),
            alias: resolved_alias,
            engine,
            runtime_id,
            runtime_tag,
            upstream_host: upstream_host.clone(),
            container_name,
            port,
            pid,
            is_jit,
            loaded_at: now,
            last_used_at: now,
            active_requests: 0,
            placement: placement.clone(),
            load_config: config,
            cli_args: stored_cli_args,
            child,
            strata_cli_exe: is_strata.then(|| server_exe.to_path_buf()),
            detached_strata: is_strata,
        };

        let info_snap = snapshot_instance(&inst).await;
        self.instances.write().await.insert(model_id.clone(), inst);
        self.bump_memory_epoch();
        self.push_log(
            "INFO",
            "SUPERVISOR",
            format!(
                "Model '{}' ready on {}:{} — placement: {:?} (VRAM {:.0} MiB / RAM {:.0} MiB)",
                display_name,
                upstream_host,
                port,
                info_snap.placement_status,
                info_snap.placement.total_gpu_mib(),
                info_snap.placement.total_cpu_mib()
            ),
        )
        .await;
        info!("Loaded model {model_id} on {upstream_host}:{port}");
        Ok(info_snap)
    }

    pub async fn unload_model(&self, model_id: &str) -> bool {
        let _guard = self.load_lock.lock().await;
        self.unload_inner(model_id).await
    }

    async fn unload_inner(&self, model_id: &str) -> bool {
        let removed = {
            let mut map = self.instances.write().await;
            if let Some(inst) = map.remove(model_id) {
                Some(inst)
            } else {
                let qlow = model_id.to_ascii_lowercase();
                let matched_key = map
                    .iter()
                    .find(|(_, inst)| {
                        inst.model_id.to_ascii_lowercase() == qlow
                            || inst.display_name.to_ascii_lowercase() == qlow
                            || inst
                                .alias
                                .as_deref()
                                .is_some_and(|a| a.to_ascii_lowercase() == qlow)
                    })
                    .map(|(k, _)| k.clone());
                matched_key.and_then(|k| map.remove(&k))
            }
        };
        if let Some(mut inst) = removed {
            terminate_instance_process(&mut inst).await;
            self.bump_memory_epoch();
            self.push_log(
                "INFO",
                "SUPERVISOR",
                format!(
                    "Unloaded model '{}' (port {})",
                    inst.display_name, inst.port
                ),
            )
            .await;
            true
        } else {
            false
        }
    }

    pub async fn unload_all(&self) {
        let _guard = self.load_lock.lock().await;
        self.unload_all_inner().await;
    }

    async fn unload_all_inner(&self) {
        let mut map = self.instances.write().await;
        let drained: Vec<ManagedInstance> = map.drain().map(|(_, v)| v).collect();
        drop(map);
        let had_any = !drained.is_empty();
        for mut inst in drained {
            terminate_instance_process(&mut inst).await;
            self.push_log(
                "INFO",
                "SUPERVISOR",
                format!(
                    "Unloaded model '{}' (port {})",
                    inst.display_name, inst.port
                ),
            )
            .await;
        }
        if had_any {
            self.bump_memory_epoch();
        }
    }

    pub async fn list_loaded(&self) -> Vec<LoadedModelInfo> {
        let detached_probes: Vec<(String, String, u16)> = {
            let map = self.instances.read().await;
            map.iter()
                .filter(|(_, inst)| inst.detached_strata)
                .map(|(id, inst)| (id.clone(), inst.upstream_host.clone(), inst.port))
                .collect()
        };
        let mut dead_detached = Vec::new();
        for (id, host, port) in detached_probes {
            if matches!(
                tokio::time::timeout(
                    Duration::from_millis(150),
                    tokio::net::TcpStream::connect((host.as_str(), port)),
                )
                .await,
                Ok(Err(ref e)) if e.kind() == std::io::ErrorKind::ConnectionRefused
            ) {
                dead_detached.push(id);
            }
        }

        let mut map = self.instances.write().await;
        // Reap any crashed child processes automatically
        let mut crashed = Vec::new();
        for (id, inst) in map.iter_mut() {
            if inst.detached_strata {
                if dead_detached.contains(id) {
                    crashed.push(id.clone());
                }
            } else if let Ok(Some(_)) = inst.child.try_wait() {
                crashed.push(id.clone());
            }
        }
        for id in &crashed {
            if let Some(inst) = map.remove(id)
                && let Some(cname) = inst.container_name
            {
                tokio::spawn(async move {
                    force_remove_docker_container(&cname).await;
                });
            }
        }
        if !crashed.is_empty() {
            self.bump_memory_epoch();
        }
        let mut out = Vec::with_capacity(map.len());
        for inst in map.values() {
            out.push(snapshot_instance(inst).await);
        }
        out.sort_by(|a, b| b.loaded_at.cmp(&a.loaded_at));
        out
    }

    /// Resolves a loaded instance by exact `model_id`, `alias`, or `display_name` (case-insensitive).
    pub async fn resolve_loaded(&self, query: &str) -> Option<LoadedModelInfo> {
        let map = self.instances.read().await;
        if let Some(inst) = map.get(query) {
            return Some(snapshot_instance(inst).await);
        }
        let qlow = query.to_ascii_lowercase();
        for inst in map.values() {
            if inst.model_id.to_ascii_lowercase() == qlow
                || inst.display_name.to_ascii_lowercase() == qlow
                || inst
                    .alias
                    .as_deref()
                    .is_some_and(|a| a.to_ascii_lowercase() == qlow)
            {
                return Some(snapshot_instance(inst).await);
            }
        }
        None
    }

    /// Returns the first loaded model if any (used when a client omits or sends a generic model ID).
    pub async fn first_loaded(&self) -> Option<LoadedModelInfo> {
        let map = self.instances.read().await;
        if let Some(inst) = map.values().next() {
            Some(snapshot_instance(inst).await)
        } else {
            None
        }
    }

    pub async fn begin_request(&self, model_id: &str) {
        let mut map = self.instances.write().await;
        if let Some(inst) = map.get_mut(model_id) {
            inst.active_requests = inst.active_requests.saturating_add(1);
            inst.last_used_at = OffsetDateTime::now_utc();
        }
    }

    pub async fn end_request(&self, model_id: &str) {
        let mut map = self.instances.write().await;
        if let Some(inst) = map.get_mut(model_id) {
            inst.active_requests = inst.active_requests.saturating_sub(1);
            inst.last_used_at = OffsetDateTime::now_utc();
        }
    }

    /// Returns OS PIDs of all currently managed `llama-server` instances.
    pub async fn loaded_pids(&self) -> Vec<u32> {
        let map = self.instances.read().await;
        map.values().filter_map(|i| i.pid).collect()
    }

    /// Updates WDDM shared-memory spillover status and live per-PID VRAM/RAM telemetry on all
    /// loaded models. Returns `true` if any loaded model's placement or memory figures changed
    /// (including asynchronous log-parsed updates from `spawn_stream_pump`).
    pub async fn sync_live_telemetry(
        &self,
        spillover: bool,
        shared_mib: f64,
        pid_memory: &HashMap<u32, (Option<f64>, Option<f64>)>,
    ) -> bool {
        let mut changed = self.placement_dirty.swap(false, Ordering::AcqRel);
        let map = self.instances.read().await;
        for inst in map.values() {
            let mut p = inst.placement.write().await;
            if p.wddm_shared_spillover_detected != spillover {
                p.wddm_shared_spillover_detected = spillover;
                changed = true;
            }
            p.shared_gpu_mem_mib = Some(shared_mib);

            if let Some(pid) = inst.pid
                && let Some(&(vram_opt, ram_opt)) = pid_memory.get(&pid)
            {
                if let Some(vram) = vram_opt
                    && p.process_vram_mib
                        .is_none_or(|prev| (prev - vram).abs() >= 4.0)
                {
                    p.process_vram_mib = Some(vram);
                    changed = true;
                }
                if let Some(ram) = ram_opt
                    && p.process_ram_mib
                        .is_none_or(|prev| (prev - ram).abs() >= 4.0)
                {
                    p.process_ram_mib = Some(ram);
                    changed = true;
                }
            }
        }
        changed
    }

    /// Evicts JIT-loaded (or idle) models that have exceeded `max_idle_ttl_minutes` with 0 active requests.
    pub async fn evict_idle_models(&self, max_idle_ttl_minutes: u32) -> Vec<String> {
        let ttl_secs = (max_idle_ttl_minutes as i64).max(1) * 60;
        let now = OffsetDateTime::now_utc();
        let to_evict: Vec<String> = {
            let map = self.instances.read().await;
            map.iter()
                .filter(|(_, inst)| {
                    inst.is_jit
                        && inst.active_requests == 0
                        && (now - inst.last_used_at).whole_seconds() >= ttl_secs
                })
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut evicted = Vec::new();
        for id in to_evict {
            if self.unload_model(&id).await {
                self.push_log(
                    "INFO",
                    "TTL",
                    format!("Auto-unloaded idle JIT model '{id}' after {max_idle_ttl_minutes}m"),
                )
                .await;
                evicted.push(id);
            }
        }
        evicted
    }
}

impl Default for ModelSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ModelSupervisor {
    fn drop(&mut self) {
        if let Ok(map) = self.instances.try_read() {
            for inst in map.values() {
                if let Some(ref cname) = inst.container_name {
                    force_remove_docker_container_sync(cname);
                }
                if let Some(ref exe) = inst.strata_cli_exe {
                    stop_strata_server_sync(exe);
                }
            }
        }
    }
}

async fn snapshot_instance(inst: &ManagedInstance) -> LoadedModelInfo {
    let placement = inst.placement.read().await.clone();
    let status = placement.status();
    let breakdown = placement.resolved_breakdown();
    let idle_seconds = (OffsetDateTime::now_utc() - inst.last_used_at)
        .whole_seconds()
        .max(0) as u64;
    LoadedModelInfo {
        model_id: inst.model_id.clone(),
        display_name: inst.display_name.clone(),
        alias: inst.alias.clone(),
        engine: inst.engine.clone(),
        runtime_id: inst.runtime_id.clone(),
        runtime_tag: inst.runtime_tag.clone(),
        upstream_host: inst.upstream_host.clone(),
        port: inst.port,
        pid: inst.pid,
        is_jit: inst.is_jit,
        loaded_at: inst.loaded_at.format(&Rfc3339).unwrap_or_default(),
        last_used_at: inst.last_used_at.format(&Rfc3339).unwrap_or_default(),
        idle_seconds,
        active_requests: inst.active_requests,
        placement,
        placement_status: status,
        breakdown,
        load_config: inst.load_config.clone(),
        cli_args: inst.cli_args.clone(),
    }
}

/// Configures working directory, shared-library search paths, and parent-death guards
/// for `llama-server` / `basalt` child processes across Windows, Linux, and macOS.
pub fn configure_runtime_command(cmd: &mut Command, exe_path: &Path) {
    let is_basalt = is_basalt_executable(exe_path);
    if let Some(dir) = exe_path.parent() {
        let cwd = if is_basalt
            && dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
            && let Some(parent) = dir.parent()
            && parent.join("serve").is_dir()
        {
            parent
        } else {
            dir
        };
        cmd.current_dir(cwd);

        #[cfg(target_os = "windows")]
        if is_basalt {
            prepend_windows_cuda13_path(cmd, cwd);
        }

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let var_name = if cfg!(target_os = "macos") {
                "DYLD_LIBRARY_PATH"
            } else {
                "LD_LIBRARY_PATH"
            };
            let mut search_dirs: Vec<std::path::PathBuf> = vec![dir.to_path_buf()];
            let sub_lib = dir.join("lib");
            if sub_lib.is_dir() {
                search_dirs.push(sub_lib);
            }
            if let Some(parent) = dir.parent() {
                let parent_lib = parent.join("lib");
                if parent_lib.is_dir() {
                    search_dirs.push(parent_lib);
                }
                if dir_contains_shared_libs(parent) {
                    search_dirs.push(parent.to_path_buf());
                }
            }
            if let Some(existing) = std::env::var_os(var_name) {
                for p in std::env::split_paths(&existing) {
                    if !p.as_os_str().is_empty() && !search_dirs.contains(&p) {
                        search_dirs.push(p);
                    }
                }
            }
            if let Ok(joined) = std::env::join_paths(search_dirs) {
                cmd.env(var_name, joined);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    // SAFETY: `libc::prctl(PR_SET_PDEATHSIG, SIGTERM)` is async-signal-safe and requires no allocations.
    #[cfg(target_os = "linux")]
    unsafe {
        cmd.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(target_os = "windows")]
fn prepend_windows_cuda13_path(cmd: &mut Command, archive_root: &Path) {
    let mut extra_dirs: Vec<std::path::PathBuf> = Vec::new();
    let arch_sub = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x64"
    };

    if let Some(cuda_path) = std::env::var_os("CUDA_PATH") {
        let base = std::path::PathBuf::from(cuda_path);
        for candidate in [base.join("bin").join(arch_sub), base.join("bin")] {
            if candidate.is_dir() && !extra_dirs.contains(&candidate) {
                extra_dirs.push(candidate);
            }
        }
    }
    let toolkit_root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if let Ok(entries) = std::fs::read_dir(toolkit_root) {
        let mut v13_dirs: Vec<std::path::PathBuf> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with("v13.") {
                    Some(e.path())
                } else {
                    None
                }
            })
            .collect();
        v13_dirs.sort();
        v13_dirs.reverse();
        for dir in v13_dirs {
            for candidate in [dir.join("bin").join(arch_sub), dir.join("bin")] {
                if candidate.is_dir() && !extra_dirs.contains(&candidate) {
                    extra_dirs.push(candidate);
                }
            }
        }
    }
    // Also check sibling installed CUDA 13 runtime directories under BibuLM's runtimes_dir.
    if let Some(runtimes_dir) = archive_root.parent()
        && let Ok(entries) = std::fs::read_dir(runtimes_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.contains("cuda-13"))
                && !extra_dirs.contains(&p)
            {
                extra_dirs.push(p);
            }
        }
    }
    if extra_dirs.is_empty() {
        return;
    }
    if let Some(existing) = std::env::var_os("PATH") {
        for p in std::env::split_paths(&existing) {
            if !p.as_os_str().is_empty() && !extra_dirs.contains(&p) {
                extra_dirs.push(p);
            }
        }
    }
    if let Ok(joined) = std::env::join_paths(extra_dirs) {
        cmd.env("PATH", joined);
    }
}

fn validate_basalt_launch_args(config: &LoadConfig) -> Result<(), SupervisorError> {
    let custom_tokens: Vec<String> = config
        .custom_cli_args
        .as_deref()
        .map(crate::cli_builder::split_extra_args)
        .unwrap_or_default();
    let extra_tokens: Vec<String> = config
        .extra_args
        .iter()
        .flat_map(|s| crate::cli_builder::split_extra_args(s))
        .collect();

    let find_flag_val = |flag: &str| -> Option<String> {
        for tokens in [&custom_tokens, &extra_tokens] {
            for i in 0..tokens.len() {
                if tokens[i] == flag
                    && let Some(val) = tokens.get(i + 1)
                {
                    return Some(val.clone());
                }
                if let Some(val) = tokens[i].strip_prefix(&format!("{flag}=")) {
                    return Some(val.to_string());
                }
            }
        }
        if let Some(bibulm_core::CliFlagValue::Value(v)) = config.cli_flags.get(flag) {
            return Some(v.clone());
        }
        None
    };

    if let Some(kv) = find_flag_val("--kv").map(|s| s.trim().to_ascii_lowercase())
        && !kv.is_empty()
    {
        let arch = bibulm_core::parse_basalt_file(&config.model_path)
            .ok()
            .and_then(|m| m.architecture);
        let allowed = bibulm_core::basalt_supported_kv_formats(arch.as_deref());
        if !allowed.contains(&kv.as_str()) {
            let arch_label = arch.as_deref().unwrap_or("this model");
            return Err(SupervisorError::InvalidConfig(format!(
                "Unsupported --kv '{kv}' for Basalt architecture '{arch_label}'. Allowed formats: {}.",
                allowed.join(", ")
            )));
        }
    }

    let gpu_val = find_flag_val("--gpu").unwrap_or_else(|| config.devices.join(","));
    if gpu_val.contains(',') && find_flag_val("--gpu-mode").is_none() {
        return Err(SupervisorError::InvalidConfig(
            "Multiple GPUs specified in --gpu without --gpu-mode (set --gpu-mode to peer, split, or tensor).".to_string(),
        ));
    }

    Ok(())
}

async fn terminate_instance_process(inst: &mut ManagedInstance) {
    if let Some(ref cname) = inst.container_name {
        force_remove_docker_container(cname).await;
    }
    if let Some(ref exe) = inst.strata_cli_exe {
        stop_strata_server(exe).await;
    }
    #[cfg(target_os = "windows")]
    if inst.engine == "basalt"
        && let Some(pid) = inst.pid
    {
        // Basalt spawns a Python serve child process; kill the whole tree so VRAM is freed.
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    let _ = inst.child.kill().await;
    let _ = inst.child.wait().await;
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn dir_contains_shared_libs(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        name.contains(".so") || name.ends_with(".dylib")
    })
}

async fn drain_pumps_and_tail(
    stdout_pump: Option<tokio::task::JoinHandle<()>>,
    stderr_pump: Option<tokio::task::JoinHandle<()>>,
    startup_tail: &Arc<Mutex<VecDeque<String>>>,
) -> String {
    for pump in [stdout_pump, stderr_pump].into_iter().flatten() {
        let _ = tokio::time::timeout(Duration::from_millis(500), pump).await;
    }
    startup_tail
        .lock()
        .await
        .iter()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

struct StreamPumpConfig {
    source_label: String,
    engine_level_tag: &'static str,
    placement: Arc<RwLock<MemoryPlacementReport>>,
    placement_dirty: Arc<AtomicBool>,
    tail: Arc<Mutex<VecDeque<String>>>,
    log_tx: broadcast::Sender<ServerLogEntry>,
    log_ring: Arc<Mutex<VecDeque<ServerLogEntry>>>,
}

fn spawn_stream_pump<R: tokio::io::AsyncRead + Unpin + Send + 'static>(
    stream: R,
    cfg: StreamPumpConfig,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let StreamPumpConfig {
            source_label,
            engine_level_tag,
            placement,
            placement_dirty,
            tail,
            log_tx,
            log_ring,
        } = cfg;
        let mut lines = BufReader::new(stream).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            {
                let mut report = placement.write().await;
                if parse_placement_line(&mut report, trimmed) {
                    placement_dirty.store(true, Ordering::Release);
                }
            }
            {
                let mut t = tail.lock().await;
                if t.len() >= 40 {
                    t.pop_front();
                }
                t.push_back(trimmed.to_string());
            }
            let level = if trimmed.contains("error")
                || trimmed.contains("ERROR")
                || trimmed.contains("CUDA error")
            {
                "ERROR"
            } else if trimmed.contains("warn") || trimmed.contains("WARN") {
                "WARN"
            } else {
                engine_level_tag
            };
            let entry = ServerLogEntry {
                timestamp: OffsetDateTime::now_utc()
                    .format(LOG_TS_FORMAT)
                    .unwrap_or_default(),
                level: level.to_string(),
                source: source_label.clone(),
                message: trimmed.to_string(),
            };
            {
                let mut ring = log_ring.lock().await;
                if ring.len() >= LOG_RING_CAPACITY {
                    ring.pop_front();
                }
                ring.push_back(entry.clone());
            }
            let _ = log_tx.send(entry);
        }
    })
}

fn allocate_ephemeral_port() -> Option<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").ok()?;
    Some(listener.local_addr().ok()?.port())
}

// --- Windows Job Object Guard ---

#[cfg(target_os = "windows")]
struct WindowsJobGuard {
    handle: isize,
}

// SAFETY: A Windows Job Object kernel handle is thread-safe and process-global.
#[cfg(target_os = "windows")]
unsafe impl Send for WindowsJobGuard {}
// SAFETY: Shared references only call `AssignProcessToJobObject`, which is thread-safe in the Windows kernel.
#[cfg(target_os = "windows")]
unsafe impl Sync for WindowsJobGuard {}

#[cfg(target_os = "windows")]
impl WindowsJobGuard {
    fn create() -> std::io::Result<Self> {
        use std::ffi::c_void;
        use std::mem::size_of;
        use windows::Win32::System::JobObjects::{
            CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        // SAFETY: `CreateJobObjectW` returns an owned handle, and `info` matches
        // `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` size for `SetInformationJobObject`.
        unsafe {
            let job =
                CreateJobObjectW(None, None).map_err(|e| std::io::Error::other(e.to_string()))?;
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const c_void,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
            .map_err(|e| std::io::Error::other(e.to_string()))?;
            Ok(Self {
                handle: job.0 as isize,
            })
        }
    }

    fn assign_pid(&self, pid: u32) -> std::io::Result<()> {
        use std::ffi::c_void;
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::System::JobObjects::AssignProcessToJobObject;
        use windows::Win32::System::Threading::{
            OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
        };

        // SAFETY: `self.handle` is a live Job handle owned by `Self` until `Drop`,
        // and `proc_handle` is closed before returning.
        unsafe {
            let proc_handle = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, false, pid)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let job_handle = HANDLE(self.handle as *mut c_void);
            let res = AssignProcessToJobObject(job_handle, proc_handle)
                .map_err(|e| std::io::Error::other(e.to_string()));
            let _ = CloseHandle(proc_handle);
            res
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for WindowsJobGuard {
    fn drop(&mut self) {
        use std::ffi::c_void;
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        // SAFETY: `self.handle` was created by `CreateJobObjectW` and is closed once on drop.
        unsafe {
            let _ = CloseHandle(HANDLE(self.handle as *mut c_void));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn spawn_dummy_child() -> Child {
        #[cfg(target_os = "windows")]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "ping", "-n", "10", "127.0.0.1"]);
            c
        };
        #[cfg(not(target_os = "windows"))]
        let mut cmd = {
            let mut c = Command::new("sleep");
            c.arg("10");
            c
        };
        cmd.stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn dummy child")
    }

    #[tokio::test]
    async fn concurrent_jit_load_reuses_existing_instance() {
        let sup = Arc::new(ModelSupervisor::new());
        let model_id = "qwen-concurrent-test".to_string();

        // Hold load_lock while two concurrent JIT load_model calls queue behind it,
        // simulating two parallel requests racing after a cold start / TTL eviction.
        let guard = sup.load_lock.lock().await;

        let sup1 = sup.clone();
        let id1 = model_id.clone();
        let t1 = tokio::spawn(async move {
            sup1.load_model(
                id1,
                "Qwen Test".into(),
                "rt-1".into(),
                "b5200".into(),
                &PathBuf::from("/nonexistent/llama-server"),
                LoadConfig::new(PathBuf::from("model.gguf")),
                None,
                true,
                true,
            )
            .await
        });

        let sup2 = sup.clone();
        let id2 = model_id.clone();
        let t2 = tokio::spawn(async move {
            sup2.load_model(
                id2,
                "Qwen Test".into(),
                "rt-1".into(),
                "b5200".into(),
                &PathBuf::from("/nonexistent/llama-server"),
                LoadConfig::new(PathBuf::from("model.gguf")),
                None,
                true,
                true,
            )
            .await
        });

        // Simulate the first loader finishing and registering the live child before releasing the lock.
        let child = spawn_dummy_child();
        let expected_pid = child.id();
        let now = OffsetDateTime::now_utc();
        sup.instances.write().await.insert(
            model_id.clone(),
            ManagedInstance {
                model_id: model_id.clone(),
                display_name: "Qwen Test".into(),
                alias: None,
                engine: "llama.cpp".into(),
                runtime_id: "rt-1".into(),
                runtime_tag: "b5200".into(),
                upstream_host: "127.0.0.1".into(),
                container_name: None,
                port: 43210,
                pid: expected_pid,
                is_jit: true,
                loaded_at: now,
                last_used_at: now,
                active_requests: 0,
                placement: Arc::new(RwLock::new(MemoryPlacementReport::default())),
                load_config: LoadConfig::new(PathBuf::from("model.gguf")),
                cli_args: vec![],
                child,
                strata_cli_exe: None,
                detached_strata: false,
            },
        );
        drop(guard);

        let (r1, r2) = tokio::join!(t1, t2);
        let info1 = r1
            .unwrap()
            .expect("first concurrent JIT call should reuse instance");
        let info2 = r2
            .unwrap()
            .expect("second concurrent JIT call should reuse instance");
        assert_eq!(info1.port, 43210);
        assert_eq!(info2.port, 43210);
        assert_eq!(info1.pid, expected_pid);
        assert_eq!(info2.pid, expected_pid);

        sup.unload_all().await;
    }

    #[tokio::test]
    async fn early_exit_drains_stderr_tail() {
        let mut cmd = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", "echo shared lib missing 1>&2 & exit /B 127"]);
            c
        } else {
            let mut c = Command::new("sh");
            c.args(["-c", "echo 'shared lib missing' >&2; exit 127"]);
            c
        };
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().unwrap();
        let placement = Arc::new(RwLock::new(MemoryPlacementReport::default()));
        let dirty = Arc::new(AtomicBool::new(false));
        let tail = Arc::new(Mutex::new(VecDeque::with_capacity(40)));
        let (tx, _) = broadcast::channel(16);
        let ring = Arc::new(Mutex::new(VecDeque::with_capacity(16)));

        let out_pump = child.stdout.take().map(|s| {
            spawn_stream_pump(
                s,
                StreamPumpConfig {
                    source_label: "t".into(),
                    engine_level_tag: "LLAMA",
                    placement: placement.clone(),
                    placement_dirty: dirty.clone(),
                    tail: tail.clone(),
                    log_tx: tx.clone(),
                    log_ring: ring.clone(),
                },
            )
        });
        let err_pump = child.stderr.take().map(|s| {
            spawn_stream_pump(
                s,
                StreamPumpConfig {
                    source_label: "t".into(),
                    engine_level_tag: "LLAMA",
                    placement,
                    placement_dirty: dirty,
                    tail: tail.clone(),
                    log_tx: tx,
                    log_ring: ring,
                },
            )
        });

        let status = child.wait().await.unwrap();
        assert_eq!(status.code(), Some(127));
        let drained = drain_pumps_and_tail(out_pump, err_pump, &tail).await;
        assert!(
            drained.contains("shared lib missing"),
            "got tail: {drained:?}"
        );
    }

    #[test]
    fn basalt_validator_rejects_unsupported_kv_and_multi_gpu_without_mode() {
        let dir = std::env::temp_dir().join(format!("bibulm_sup_val_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("Gemma-4-12B.basalt");
        let meta_json = serde_json::json!({
            "gguf_kv": { "general.architecture": "gemma4" }
        })
        .to_string();
        let header_bytes = 64 * 1024usize;
        let meta_offset = header_bytes as u64;
        let meta_bytes = meta_json.as_bytes();
        let mut buf = vec![0u8; header_bytes + meta_bytes.len()];
        buf[0..8].copy_from_slice(b"BASALTMF");
        buf[8..12].copy_from_slice(&2u32.to_le_bytes());
        buf[12..16].copy_from_slice(&1u32.to_le_bytes());
        let total_len = buf.len() as u64;
        buf[16..24].copy_from_slice(&total_len.to_le_bytes());
        buf[64..68].copy_from_slice(b"meta");
        buf[128..136].copy_from_slice(&meta_offset.to_le_bytes());
        buf[136..144].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        buf[header_bytes..].copy_from_slice(meta_bytes);
        std::fs::write(&path, &buf).unwrap();

        let mut cfg = LoadConfig::new(&path);
        cfg.cli_flags.insert(
            "--kv".into(),
            bibulm_core::CliFlagValue::Value("int8".into()),
        );
        let err = validate_basalt_launch_args(&cfg).unwrap_err().to_string();
        assert!(err.contains("int8") && err.contains("gemma4") && err.contains("fp16, fp8"));

        cfg.cli_flags.insert(
            "--kv".into(),
            bibulm_core::CliFlagValue::Value("fp8".into()),
        );
        assert!(validate_basalt_launch_args(&cfg).is_ok());

        cfg.devices = vec!["0".into(), "1".into()];
        let err_gpu = validate_basalt_launch_args(&cfg).unwrap_err().to_string();
        assert!(err_gpu.contains("--gpu-mode"));

        cfg.cli_flags.insert(
            "--gpu-mode".into(),
            bibulm_core::CliFlagValue::Value("split".into()),
        );
        assert!(validate_basalt_launch_args(&cfg).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
