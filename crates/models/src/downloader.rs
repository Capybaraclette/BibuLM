use crate::hf_client::HfDownloadFile;
use bibulm_core::{Database, DownloadRecord};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::{Mutex, Semaphore, broadcast};
use uuid::Uuid;

const PARALLEL_CONNECTIONS: usize = 8;
const PARALLEL_CHUNK_SIZE: u64 = 16 * 1024 * 1024; // 16 MiB
const MIN_PARALLEL_SIZE: u64 = 32 * 1024 * 1024; // 32 MiB
const WRITE_BUFFER_BYTES: usize = 1024 * 1024; // 1 MiB
const MAX_CHUNK_RETRIES: usize = 3;
const CHUNK_STATE_MAGIC: &[u8; 4] = b"BCH1";

#[derive(Debug, Error)]
pub enum DownloadError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP status {status} downloading {url}")]
    HttpStatus { status: u16, url: String },
    #[error("SHA-256 verification mismatch for {file}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    #[error("Download paused")]
    Paused,
    #[error("Download cancelled")]
    Cancelled,
}

/// Serialized in lowercase, the same strings the UI and the SQLite history use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Queued,
    Downloading,
    Verifying,
    Paused,
    Completed,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Downloading => "downloading",
            Self::Verifying => "verifying",
            Self::Paused => "paused",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Unknown strings from an older history row are treated as failed.
    pub fn parse(s: &str) -> Self {
        match s {
            "queued" => Self::Queued,
            "downloading" => Self::Downloading,
            "verifying" => Self::Verifying,
            "paused" => Self::Paused,
            "completed" => Self::Completed,
            "cancelled" => Self::Cancelled,
            _ => Self::Failed,
        }
    }

    /// Still running or waiting to run.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Downloading | Self::Verifying)
    }

    pub fn is_finished(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobKind {
    Model,
    Runtime,
}

impl JobKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Runtime => "runtime",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s == "runtime" {
            Self::Runtime
        } else {
            Self::Model
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJobState {
    pub id: String,
    pub kind: JobKind,
    pub title: String,
    pub repo_id: Option<String>,
    pub dest_dir: String,
    pub files: Vec<HfDownloadFile>,
    pub current_file: Option<String>,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub speed_bytes_per_sec: f64,
    pub eta_seconds: Option<u64>,
    pub status: JobStatus,
    pub error: Option<String>,
    pub created_at: String,
    pub completed_at: Option<String>,
}

impl DownloadJobState {
    /// A llama.cpp runtime install shown in the downloads list; the installer reports progress.
    pub fn runtime_install(title: String, dest_dir: String, total_bytes: u64) -> Self {
        Self {
            id: format!("rt-{}", Uuid::new_v4()),
            kind: JobKind::Runtime,
            title,
            repo_id: Some("ggml-org/llama.cpp".to_string()),
            dest_dir,
            files: Vec::new(),
            current_file: Some("Starting...".to_string()),
            total_bytes,
            downloaded_bytes: 0,
            speed_bytes_per_sec: 0.0,
            eta_seconds: None,
            status: JobStatus::Downloading,
            error: None,
            created_at: bibulm_core::utc_now_rfc3339(),
            completed_at: None,
        }
    }

    /// Progress snapshot with the installer's current stage and byte counts.
    pub fn with_progress(&self, stage: String, downloaded_bytes: u64, total_bytes: u64) -> Self {
        Self {
            current_file: Some(stage),
            downloaded_bytes,
            total_bytes,
            ..self.clone()
        }
    }

    /// Final state: completed into the install directory, or failed with the error.
    pub fn finished(&self, outcome: Result<String, String>) -> Self {
        let mut job = Self {
            current_file: None,
            ..self.clone()
        };
        match outcome {
            Ok(install_dir) => {
                job.dest_dir = install_dir;
                job.downloaded_bytes = job.total_bytes;
                job.status = JobStatus::Completed;
                job.completed_at = Some(bibulm_core::utc_now_rfc3339());
            }
            Err(e) => {
                job.status = JobStatus::Failed;
                job.error = Some(e);
            }
        }
        job
    }
}

struct ActiveControl {
    pause_flag: Arc<AtomicBool>,
    cancel_flag: Arc<AtomicBool>,
    hf_token: Option<String>,
}

/// Manages concurrent resumable HTTP Range downloads with pause/resume/cancel/retry,
/// SHA-256 verification, live progress events, and SQLite history persistence.
pub struct DownloadManager {
    db: Database,
    jobs: Arc<Mutex<HashMap<String, DownloadJobState>>>,
    controls: Arc<Mutex<HashMap<String, ActiveControl>>>,
    semaphore: Arc<Semaphore>,
    events_tx: broadcast::Sender<DownloadJobState>,
}

impl DownloadManager {
    pub fn new(db: Database, max_concurrent: usize) -> Self {
        let (events_tx, _) = broadcast::channel(64);
        let mut initial = HashMap::new();
        if let Ok(records) = db.list_downloads() {
            for r in records {
                // Any interrupted in-progress download from a prior run starts as paused/failed safely.
                let status = match JobStatus::parse(&r.status) {
                    s if s.is_active() => JobStatus::Paused,
                    s => s,
                };
                let files: Vec<HfDownloadFile> = r
                    .files_json
                    .as_deref()
                    .and_then(|s| serde_json::from_str(s).ok())
                    .unwrap_or_default();
                initial.insert(
                    r.id.clone(),
                    DownloadJobState {
                        id: r.id,
                        kind: JobKind::parse(&r.kind),
                        title: r.title,
                        repo_id: r.repo_id,
                        dest_dir: r.dest_dir,
                        files,
                        current_file: None,
                        total_bytes: r.total_bytes,
                        downloaded_bytes: r.downloaded_bytes,
                        speed_bytes_per_sec: 0.0,
                        eta_seconds: None,
                        status,
                        error: r.error,
                        created_at: r.created_at,
                        completed_at: r.completed_at,
                    },
                );
            }
        }
        Self {
            db,
            jobs: Arc::new(Mutex::new(initial)),
            controls: Arc::new(Mutex::new(HashMap::new())),
            semaphore: Arc::new(Semaphore::new(max_concurrent.max(1))),
            events_tx,
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<DownloadJobState> {
        self.events_tx.subscribe()
    }

    pub async fn list_jobs(&self) -> Vec<DownloadJobState> {
        let mut list: Vec<DownloadJobState> = self.jobs.lock().await.values().cloned().collect();
        list.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        list
    }

    /// Enqueues a model (single or multi-part GGUF + optional mmproj) for resumable download.
    pub async fn enqueue_model_download(
        &self,
        title: String,
        repo_id: String,
        dest_dir: PathBuf,
        files: Vec<HfDownloadFile>,
        hf_token: Option<String>,
    ) -> DownloadJobState {
        let id = Uuid::new_v4().to_string();
        let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        let job = DownloadJobState {
            id: id.clone(),
            kind: JobKind::Model,
            title,
            repo_id: Some(repo_id),
            dest_dir: dest_dir.to_string_lossy().into_owned(),
            files,
            current_file: None,
            total_bytes,
            downloaded_bytes: 0,
            speed_bytes_per_sec: 0.0,
            eta_seconds: None,
            status: JobStatus::Queued,
            error: None,
            created_at: bibulm_core::utc_now_rfc3339(),
            completed_at: None,
        };

        self.persist_and_emit(&job).await;
        self.jobs.lock().await.insert(id.clone(), job.clone());
        self.spawn_worker(id, hf_token).await;
        job
    }

    /// Records a runtime installation download in the unified Downloads list & emits progress.
    pub async fn record_external_job(&self, job: DownloadJobState) {
        self.jobs.lock().await.insert(job.id.clone(), job.clone());
        self.persist_and_emit(&job).await;
    }

    /// Atomically checks whether an active job of the same kind and `dest_dir` is already
    /// running; if not, registers `job`, persists it to SQLite, broadcasts it, and returns `true`.
    pub async fn try_start_external_job(&self, job: DownloadJobState) -> bool {
        {
            let mut map = self.jobs.lock().await;
            let conflict = map.values().any(|existing| {
                existing.kind == job.kind
                    && existing.status.is_active()
                    && existing.dest_dir == job.dest_dir
            });
            if conflict {
                return false;
            }
            map.insert(job.id.clone(), job.clone());
        }
        self.persist_and_emit(&job).await;
        true
    }

    /// Updates an in-memory external job's progress and broadcasts it without writing to SQLite.
    pub async fn update_external_progress(&self, job: DownloadJobState) {
        self.jobs.lock().await.insert(job.id.clone(), job.clone());
        let _ = self.events_tx.send(job);
    }

    pub async fn pause(&self, id: &str) -> bool {
        if let Some(ctrl) = self.controls.lock().await.get(id) {
            ctrl.pause_flag.store(true, Ordering::SeqCst);
            return true;
        }
        false
    }

    pub async fn cancel(&self, id: &str) -> bool {
        if let Some(ctrl) = self.controls.lock().await.get(id) {
            ctrl.cancel_flag.store(true, Ordering::SeqCst);
        }
        let mut jobs = self.jobs.lock().await;
        if let Some(job) = jobs.get_mut(id) {
            job.status = JobStatus::Cancelled;
            job.speed_bytes_per_sec = 0.0;
            job.eta_seconds = None;
            let snap = job.clone();
            drop(jobs);
            self.persist_and_emit(&snap).await;
            return true;
        }
        false
    }

    pub async fn resume_or_retry(&self, id: &str, hf_token_override: Option<String>) -> bool {
        let token = {
            let existing_tok = self
                .controls
                .lock()
                .await
                .get(id)
                .and_then(|c| c.hf_token.clone());
            hf_token_override.or(existing_tok)
        };
        let can_restart = {
            let mut jobs = self.jobs.lock().await;
            if let Some(job) = jobs.get_mut(id) {
                if job.files.is_empty() {
                    false
                } else {
                    job.status = JobStatus::Queued;
                    job.error = None;
                    let snap = job.clone();
                    drop(jobs);
                    self.persist_and_emit(&snap).await;
                    true
                }
            } else {
                false
            }
        };
        if can_restart {
            self.spawn_worker(id.to_string(), token).await;
        }
        can_restart
    }

    pub async fn clear_completed(&self) {
        let _ = self.db.clear_completed_downloads();
        let mut jobs = self.jobs.lock().await;
        jobs.retain(|_, j| !j.status.is_finished());
    }

    async fn spawn_worker(&self, id: String, hf_token: Option<String>) {
        let pause_flag = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.controls.lock().await.insert(
            id.clone(),
            ActiveControl {
                pause_flag: pause_flag.clone(),
                cancel_flag: cancel_flag.clone(),
                hf_token: hf_token.clone(),
            },
        );

        let jobs = self.jobs.clone();
        let db = self.db.clone();
        let sem = self.semaphore.clone();
        let tx = self.events_tx.clone();

        tokio::spawn(async move {
            let _permit = match sem.acquire_owned().await {
                Ok(p) => p,
                Err(_) => return,
            };

            let (files, dest_dir) = {
                let mut map = jobs.lock().await;
                let Some(job) = map.get_mut(&id) else {
                    return;
                };
                job.status = JobStatus::Downloading;
                let snap = job.clone();
                let _ = db.upsert_download(&to_record(&snap));
                let _ = tx.send(snap);
                (job.files.clone(), PathBuf::from(&job.dest_dir))
            };

            let result = run_resumable_job(
                &id,
                &files,
                &dest_dir,
                hf_token.as_deref(),
                &pause_flag,
                &cancel_flag,
                &jobs,
                &tx,
            )
            .await;

            let final_snap = {
                let mut map = jobs.lock().await;
                let Some(job) = map.get_mut(&id) else {
                    return;
                };
                job.speed_bytes_per_sec = 0.0;
                job.eta_seconds = None;
                match result {
                    Ok(()) => {
                        job.status = JobStatus::Completed;
                        job.downloaded_bytes = job.total_bytes;
                        job.completed_at = Some(bibulm_core::utc_now_rfc3339());
                        job.error = None;
                    }
                    Err(DownloadError::Paused) => {
                        job.status = JobStatus::Paused;
                    }
                    Err(DownloadError::Cancelled) => {
                        job.status = JobStatus::Cancelled;
                    }
                    Err(e) => {
                        job.status = JobStatus::Failed;
                        job.error = Some(e.to_string());
                    }
                }
                job.clone()
            };
            let _ = db.upsert_download(&to_record(&final_snap));
            let _ = tx.send(final_snap);
        });
    }

    async fn persist_and_emit(&self, job: &DownloadJobState) {
        let _ = self.db.upsert_download(&to_record(job));
        let _ = self.events_tx.send(job.clone());
    }
}

#[derive(Debug, Clone)]
struct ResolvedTarget {
    final_url: reqwest::Url,
    total_size: Option<u64>,
    supports_range: bool,
    same_origin: bool,
}

fn same_origin(orig_url: &str, final_url: &reqwest::Url) -> bool {
    let Ok(orig) = reqwest::Url::parse(orig_url) else {
        return false;
    };
    orig.scheme().eq_ignore_ascii_case(final_url.scheme())
        && orig.host_str().map(str::to_ascii_lowercase)
            == final_url.host_str().map(str::to_ascii_lowercase)
        && orig.port_or_known_default() == final_url.port_or_known_default()
}

fn parse_content_range_total(header_val: &str) -> Option<u64> {
    let (_, total_str) = header_val.trim().rsplit_once('/')?;
    if total_str == "*" {
        return None;
    }
    total_str.trim().parse::<u64>().ok()
}

async fn probe_download_target(
    client: &reqwest::Client,
    url: &str,
    hf_token: Option<&str>,
) -> Result<ResolvedTarget, DownloadError> {
    let mut req = client.get(url).header(reqwest::header::RANGE, "bytes=0-0");
    if let Some(tok) = hf_token.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await?;
    let status = resp.status();
    let final_url = resp.url().clone();
    let is_same_origin = same_origin(url, &final_url);

    if status == reqwest::StatusCode::PARTIAL_CONTENT {
        let total_size = resp
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_content_range_total);
        drop(resp);
        return Ok(ResolvedTarget {
            final_url,
            total_size,
            supports_range: total_size.is_some(),
            same_origin: is_same_origin,
        });
    }

    if status.is_success() {
        let total_size = resp.content_length();
        drop(resp);
        return Ok(ResolvedTarget {
            final_url,
            total_size,
            supports_range: false,
            same_origin: is_same_origin,
        });
    }

    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        drop(resp);
        return Ok(ResolvedTarget {
            final_url,
            total_size: Some(0),
            supports_range: false,
            same_origin: is_same_origin,
        });
    }

    Err(DownloadError::HttpStatus {
        status: status.as_u16(),
        url: url.to_string(),
    })
}

fn chunks_sidecar_path(part_path: &Path) -> PathBuf {
    let mut os = part_path.as_os_str().to_os_string();
    os.push(".chunks");
    PathBuf::from(os)
}

fn load_chunk_bitmap(path: &Path, total_size: u64, chunk_size: u64) -> Option<Vec<u8>> {
    let data = fs::read(path).ok()?;
    let expected_chunks = total_size.div_ceil(chunk_size) as usize;
    if data.len() != 20 + expected_chunks || &data[0..4] != CHUNK_STATE_MAGIC {
        return None;
    }
    let stored_total = u64::from_le_bytes(data[4..12].try_into().ok()?);
    let stored_chunk = u64::from_le_bytes(data[12..20].try_into().ok()?);
    if stored_total != total_size || stored_chunk != chunk_size {
        return None;
    }
    Some(data[20..].to_vec())
}

fn save_chunk_bitmap(
    path: &Path,
    total_size: u64,
    chunk_size: u64,
    bitmap: &[u8],
) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(20 + bitmap.len());
    buf.extend_from_slice(CHUNK_STATE_MAGIC);
    buf.extend_from_slice(&total_size.to_le_bytes());
    buf.extend_from_slice(&chunk_size.to_le_bytes());
    buf.extend_from_slice(bitmap);
    let tmp = path.with_extension("chunks.tmp");
    fs::write(&tmp, &buf)?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)
}

fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut written = 0usize;
        while written < buf.len() {
            let n = file.seek_write(&buf[written..], offset + written as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "seek_write returned 0 bytes",
                ));
            }
            written += n;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_file_parallel(
    client: &reqwest::Client,
    job_id: &str,
    file_name: &str,
    orig_url: &str,
    hf_token: Option<&str>,
    initial_target: ResolvedTarget,
    part_path: &Path,
    total_size: u64,
    chunk_size: u64,
    concurrency: usize,
    completed_prefix_bytes: u64,
    pause_flag: &Arc<AtomicBool>,
    cancel_flag: &Arc<AtomicBool>,
    jobs: &Arc<Mutex<HashMap<String, DownloadJobState>>>,
    tx: &broadcast::Sender<DownloadJobState>,
) -> Result<u64, DownloadError> {
    let chunks_path = chunks_sidecar_path(part_path);
    let num_chunks = total_size.div_ceil(chunk_size).max(1) as usize;

    let existed_part = part_path.is_file();
    let prev_part_len = if existed_part {
        fs::metadata(part_path).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(part_path)?;
    if prev_part_len != total_size {
        file.set_len(total_size)?;
    }
    let file = Arc::new(file);

    let mut initial_bitmap = load_chunk_bitmap(&chunks_path, total_size, chunk_size)
        .unwrap_or_else(|| {
            let mut bm = vec![0u8; num_chunks];
            // Migrate legacy single-stream `.part` prefix without losing already-downloaded data.
            if existed_part && prev_part_len > 0 && prev_part_len < total_size {
                let full_prefix = (prev_part_len / chunk_size) as usize;
                for slot in bm.iter_mut().take(full_prefix.min(num_chunks)) {
                    *slot = 1;
                }
            }
            bm
        });
    let _ = save_chunk_bitmap(&chunks_path, total_size, chunk_size, &initial_bitmap);

    let mut already_done_bytes = 0u64;
    let mut pending = Vec::new();
    for (idx, &done) in initial_bitmap.iter().enumerate() {
        let start = (idx as u64) * chunk_size;
        let len = (total_size - start).min(chunk_size);
        if done == 1 {
            already_done_bytes = already_done_bytes.saturating_add(len);
        } else {
            pending.push(idx);
        }
    }

    if pending.is_empty() {
        return Ok(total_size);
    }

    let resolved = Arc::new(Mutex::new(initial_target));
    let bitmap = Arc::new(Mutex::new(std::mem::take(&mut initial_bitmap)));
    let downloaded_bytes = Arc::new(AtomicU64::new(already_done_bytes));
    let next_idx = Arc::new(AtomicUsize::new(0));
    let abort_flag = Arc::new(AtomicBool::new(false));
    let first_error: Arc<Mutex<Option<DownloadError>>> = Arc::new(Mutex::new(None));
    let stop_progress = Arc::new(AtomicBool::new(false));

    // Background reporter emits progress every 250ms while parallel workers stream chunks.
    let prog_jobs = jobs.clone();
    let prog_tx = tx.clone();
    let prog_job_id = job_id.to_string();
    let prog_file_name = file_name.to_string();
    let prog_downloaded = downloaded_bytes.clone();
    let prog_stop = stop_progress.clone();
    let prog_handle = tokio::spawn(async move {
        let mut speed_window_start = Instant::now();
        let mut prev_bytes = prog_downloaded.load(Ordering::Relaxed);
        let mut window_bytes: u64 = 0;

        loop {
            tokio::time::sleep(Duration::from_millis(250)).await;
            if prog_stop.load(Ordering::Relaxed) {
                break;
            }
            let cur_bytes = prog_downloaded.load(Ordering::Relaxed);
            let delta = cur_bytes.saturating_sub(prev_bytes);
            prev_bytes = cur_bytes;
            window_bytes = window_bytes.saturating_add(delta);

            let dt = speed_window_start.elapsed().as_secs_f64().max(0.05);
            let speed = window_bytes as f64 / dt;
            if dt >= 1.5 {
                speed_window_start = Instant::now();
                window_bytes = 0;
            }

            let total_done = completed_prefix_bytes.saturating_add(cur_bytes);
            let mut map = prog_jobs.lock().await;
            if let Some(job) = map.get_mut(&prog_job_id) {
                job.current_file = Some(prog_file_name.clone());
                job.downloaded_bytes = total_done.min(job.total_bytes.max(total_done));
                job.speed_bytes_per_sec = speed;
                if speed > 1.0 && job.total_bytes > total_done {
                    job.eta_seconds = Some(((job.total_bytes - total_done) as f64 / speed) as u64);
                } else {
                    job.eta_seconds = None;
                }
                let _ = prog_tx.send(job.clone());
            }
        }
    });

    let worker_count = concurrency.max(1).min(pending.len());
    let pending = Arc::new(pending);
    let mut handles = Vec::with_capacity(worker_count);

    for _ in 0..worker_count {
        let client = client.clone();
        let orig_url = orig_url.to_string();
        let hf_token = hf_token.map(str::to_string);
        let file = file.clone();
        let resolved = resolved.clone();
        let bitmap = bitmap.clone();
        let chunks_path = chunks_path.clone();
        let downloaded_bytes = downloaded_bytes.clone();
        let pending = pending.clone();
        let next_idx = next_idx.clone();
        let pause_flag = pause_flag.clone();
        let cancel_flag = cancel_flag.clone();
        let abort_flag = abort_flag.clone();
        let first_error = first_error.clone();

        handles.push(tokio::spawn(async move {
            'chunk_loop: loop {
                if cancel_flag.load(Ordering::SeqCst)
                    || pause_flag.load(Ordering::SeqCst)
                    || abort_flag.load(Ordering::SeqCst)
                {
                    break;
                }
                let pos = next_idx.fetch_add(1, Ordering::Relaxed);
                if pos >= pending.len() {
                    break;
                }
                let chunk_idx = pending[pos];
                let start = (chunk_idx as u64) * chunk_size;
                let expected_len = (total_size - start).min(chunk_size);
                let end = start + expected_len - 1;
                let range_hdr = format!("bytes={start}-{end}");

                let mut refreshed_url = false;
                let mut attempt = 0usize;

                loop {
                    if cancel_flag.load(Ordering::SeqCst)
                        || pause_flag.load(Ordering::SeqCst)
                        || abort_flag.load(Ordering::SeqCst)
                    {
                        break 'chunk_loop;
                    }

                    let target_snap = resolved.lock().await.clone();
                    let mut req = client
                        .get(target_snap.final_url.clone())
                        .header(reqwest::header::RANGE, &range_hdr);
                    if target_snap.same_origin
                        && let Some(tok) =
                            hf_token.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    {
                        req = req.bearer_auth(tok);
                    }

                    let mut chunk_counted = 0u64;
                    let res: Result<(), DownloadError> = async {
                        let resp = req.send().await?;
                        let status = resp.status();
                        if matches!(status.as_u16(), 401 | 403 | 410) && !refreshed_url {
                            refreshed_url = true;
                            let fresh = probe_download_target(
                                &client,
                                &orig_url,
                                hf_token.as_deref(),
                            )
                            .await?;
                            *resolved.lock().await = fresh;
                            return Err(DownloadError::HttpStatus {
                                status: status.as_u16(),
                                url: orig_url.clone(),
                            });
                        }
                        if status != reqwest::StatusCode::PARTIAL_CONTENT
                            && !(status.is_success() && start == 0 && expected_len == total_size)
                        {
                            return Err(DownloadError::HttpStatus {
                                status: status.as_u16(),
                                url: target_snap.final_url.to_string(),
                            });
                        }

                        let mut write_buf = Vec::with_capacity(WRITE_BUFFER_BYTES);
                        let mut write_offset = start;
                        let mut written_in_chunk = 0u64;
                        let mut stream = resp.bytes_stream();

                        while let Some(item) = stream.next().await {
                            if cancel_flag.load(Ordering::SeqCst)
                                || pause_flag.load(Ordering::SeqCst)
                                || abort_flag.load(Ordering::SeqCst)
                            {
                                return Ok(());
                            }
                            let bytes = item?;
                            let remaining = expected_len.saturating_sub(written_in_chunk) as usize;
                            if remaining == 0 {
                                break;
                            }
                            let slice = if bytes.len() > remaining {
                                &bytes[..remaining]
                            } else {
                                &bytes[..]
                            };
                            let n = slice.len() as u64;
                            write_buf.extend_from_slice(slice);
                            written_in_chunk = written_in_chunk.saturating_add(n);
                            chunk_counted = chunk_counted.saturating_add(n);
                            downloaded_bytes.fetch_add(n, Ordering::Relaxed);

                            if write_buf.len() >= WRITE_BUFFER_BYTES {
                                let flush_data = std::mem::replace(
                                    &mut write_buf,
                                    Vec::with_capacity(WRITE_BUFFER_BYTES),
                                );
                                let flush_len = flush_data.len() as u64;
                                let off = write_offset;
                                let f = file.clone();
                                tokio::task::spawn_blocking(move || {
                                    write_all_at(&f, &flush_data, off)
                                })
                                .await
                                .map_err(|e| std::io::Error::other(e.to_string()))??;
                                write_offset = write_offset.saturating_add(flush_len);
                            }
                        }

                        if cancel_flag.load(Ordering::SeqCst)
                            || pause_flag.load(Ordering::SeqCst)
                            || abort_flag.load(Ordering::SeqCst)
                        {
                            return Ok(());
                        }

                        if !write_buf.is_empty() {
                            let off = write_offset;
                            let f = file.clone();
                            tokio::task::spawn_blocking(move || write_all_at(&f, &write_buf, off))
                                .await
                                .map_err(|e| std::io::Error::other(e.to_string()))??;
                        }

                        if written_in_chunk != expected_len {
                            return Err(DownloadError::Io(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                format!(
                                    "short chunk {chunk_idx}: got {written_in_chunk}/{expected_len} bytes"
                                ),
                            )));
                        }

                        Ok(())
                    }
                    .await;

                    if cancel_flag.load(Ordering::SeqCst)
                        || pause_flag.load(Ordering::SeqCst)
                        || abort_flag.load(Ordering::SeqCst)
                    {
                        if chunk_counted > 0 {
                            downloaded_bytes.fetch_sub(chunk_counted, Ordering::Relaxed);
                        }
                        break 'chunk_loop;
                    }

                    match res {
                        Ok(()) => {
                            let bm_snap = {
                                let mut bm = bitmap.lock().await;
                                bm[chunk_idx] = 1;
                                bm.clone()
                            };
                            let cp = chunks_path.clone();
                            let _ = tokio::task::spawn_blocking(move || {
                                save_chunk_bitmap(&cp, total_size, chunk_size, &bm_snap)
                            })
                            .await;
                            break;
                        }
                        Err(e) => {
                            if chunk_counted > 0 {
                                downloaded_bytes.fetch_sub(chunk_counted, Ordering::Relaxed);
                            }
                            let retryable = match &e {
                                DownloadError::Http(_) | DownloadError::Io(_) => true,
                                DownloadError::HttpStatus { status, .. } => {
                                    refreshed_url && matches!(*status, 401 | 403 | 410)
                                        || *status == 408
                                        || *status == 429
                                        || *status >= 500
                                }
                                _ => false,
                            };
                            if retryable && attempt < MAX_CHUNK_RETRIES {
                                let backoff_ms = match attempt {
                                    0 => 500,
                                    1 => 1500,
                                    _ => 3000,
                                };
                                attempt += 1;
                                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                                continue;
                            }
                            abort_flag.store(true, Ordering::SeqCst);
                            let mut guard = first_error.lock().await;
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            break 'chunk_loop;
                        }
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.await;
    }
    stop_progress.store(true, Ordering::SeqCst);
    let _ = prog_handle.await;
    let file_sync = file.clone();
    let _ = tokio::task::spawn_blocking(move || file_sync.sync_all()).await;

    if cancel_flag.load(Ordering::SeqCst) {
        drop(file);
        let part_to_rm = part_path.to_path_buf();
        let chunks_to_rm = chunks_path.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let _ = fs::remove_file(&part_to_rm);
            let _ = fs::remove_file(&chunks_to_rm);
        })
        .await;
        return Err(DownloadError::Cancelled);
    }
    if pause_flag.load(Ordering::SeqCst) {
        let bm_snap = bitmap.lock().await.clone();
        let cp = chunks_path.clone();
        let _ = tokio::task::spawn_blocking(move || {
            save_chunk_bitmap(&cp, total_size, chunk_size, &bm_snap)
        })
        .await;
        return Err(DownloadError::Paused);
    }
    if let Some(err) = first_error.lock().await.take() {
        let bm_snap = bitmap.lock().await.clone();
        let cp = chunks_path.clone();
        let _ = tokio::task::spawn_blocking(move || {
            save_chunk_bitmap(&cp, total_size, chunk_size, &bm_snap)
        })
        .await;
        return Err(err);
    }

    Ok(total_size)
}

#[allow(clippy::too_many_arguments)]
async fn run_resumable_job(
    id: &str,
    files: &[HfDownloadFile],
    dest_dir: &Path,
    hf_token: Option<&str>,
    pause_flag: &Arc<AtomicBool>,
    cancel_flag: &Arc<AtomicBool>,
    jobs: &Arc<Mutex<HashMap<String, DownloadJobState>>>,
    tx: &broadcast::Sender<DownloadJobState>,
) -> Result<(), DownloadError> {
    fs::create_dir_all(dest_dir)?;
    let client = reqwest::Client::builder()
        .user_agent("BibuLM/1.0 (Resumable GGUF Downloader)")
        .no_gzip()
        .tcp_nodelay(true)
        .pool_max_idle_per_host(PARALLEL_CONNECTIONS + 2)
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .build()?;

    let mut completed_prefix_bytes: u64 = 0;

    for f in files {
        if cancel_flag.load(Ordering::SeqCst) {
            return Err(DownloadError::Cancelled);
        }
        if pause_flag.load(Ordering::SeqCst) {
            return Err(DownloadError::Paused);
        }

        if f.file_name.is_empty()
            || f.file_name == "."
            || f.file_name == ".."
            || f.file_name.contains("..")
            || f.file_name.contains('/')
            || f.file_name.contains('\\')
            || f.file_name.contains('\0')
        {
            return Err(DownloadError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("Invalid download file name: '{}'", f.file_name),
            )));
        }

        let final_path = dest_dir.join(&f.file_name);
        let part_path = dest_dir.join(format!("{}.part", f.file_name));
        let chunks_path = chunks_sidecar_path(&part_path);

        // Skip file if already fully downloaded on disk
        if final_path.is_file() {
            let existing_len = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
            if f.size_bytes == 0 || existing_len == f.size_bytes {
                let _ = fs::remove_file(&chunks_path);
                completed_prefix_bytes = completed_prefix_bytes.saturating_add(existing_len);
                continue;
            }
        }

        let target = probe_download_target(&client, &f.url, hf_token).await?;
        if f.size_bytes == 0
            && let Some(sz) = target.total_size
        {
            let mut map = jobs.lock().await;
            if let Some(job) = map.get_mut(id) {
                job.total_bytes = job.total_bytes.saturating_add(sz);
            }
        }

        let effective_size = target.total_size.unwrap_or(f.size_bytes);
        let file_downloaded = if target.supports_range && effective_size >= MIN_PARALLEL_SIZE {
            download_file_parallel(
                &client,
                id,
                &f.file_name,
                &f.url,
                hf_token,
                target,
                &part_path,
                effective_size,
                PARALLEL_CHUNK_SIZE,
                PARALLEL_CONNECTIONS,
                completed_prefix_bytes,
                pause_flag,
                cancel_flag,
                jobs,
                tx,
            )
            .await?
        } else {
            let _ = fs::remove_file(&chunks_path);
            let mut existing_part = if part_path.is_file() {
                fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };

            let mut req = client.get(&f.url);
            if let Some(tok) = hf_token.map(str::trim).filter(|s| !s.is_empty()) {
                req = req.bearer_auth(tok);
            }
            if existing_part > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={existing_part}-"));
            }

            let resp = req.send().await?;
            let status = resp.status();
            let file = if status == reqwest::StatusCode::PARTIAL_CONTENT && existing_part > 0 {
                let mut file = OpenOptions::new().write(true).open(&part_path)?;
                file.seek(SeekFrom::End(0))?;
                file
            } else if status.is_success() {
                existing_part = 0;
                File::create(&part_path)?
            } else {
                return Err(DownloadError::HttpStatus {
                    status: status.as_u16(),
                    url: f.url.clone(),
                });
            };
            // Network chunks are small; batch them into fewer blocking writes on the async worker.
            let mut out_file = std::io::BufWriter::with_capacity(WRITE_BUFFER_BYTES, file);

            let mut file_downloaded = existing_part;
            let mut last_emit = Instant::now();
            let mut speed_window_start = Instant::now();
            let mut speed_window_bytes: u64 = 0;
            let mut stream = resp.bytes_stream();

            while let Some(chunk) = stream.next().await {
                if cancel_flag.load(Ordering::SeqCst) {
                    drop(out_file);
                    let _ = fs::remove_file(&part_path);
                    return Err(DownloadError::Cancelled);
                }
                if pause_flag.load(Ordering::SeqCst) {
                    let _ = out_file.flush();
                    return Err(DownloadError::Paused);
                }

                let bytes = chunk?;
                out_file.write_all(&bytes)?;
                let n = bytes.len() as u64;
                file_downloaded = file_downloaded.saturating_add(n);
                speed_window_bytes = speed_window_bytes.saturating_add(n);

                if last_emit.elapsed().as_millis() >= 250 {
                    let dt = speed_window_start.elapsed().as_secs_f64().max(0.05);
                    let speed = speed_window_bytes as f64 / dt;
                    if dt >= 1.5 {
                        speed_window_start = Instant::now();
                        speed_window_bytes = 0;
                    }
                    let total_done = completed_prefix_bytes.saturating_add(file_downloaded);
                    let mut map = jobs.lock().await;
                    if let Some(job) = map.get_mut(id) {
                        job.current_file = Some(f.file_name.clone());
                        job.downloaded_bytes = total_done;
                        job.speed_bytes_per_sec = speed;
                        if speed > 1.0 && job.total_bytes > total_done {
                            job.eta_seconds =
                                Some(((job.total_bytes - total_done) as f64 / speed) as u64);
                        } else {
                            job.eta_seconds = None;
                        }
                        let _ = tx.send(job.clone());
                    }
                    last_emit = Instant::now();
                }
            }
            out_file.flush()?;
            drop(out_file);
            file_downloaded
        };

        // Verify SHA-256 if HuggingFace LFS hash is available
        if let Some(expected_sha) = &f.sha256 {
            {
                let mut map = jobs.lock().await;
                if let Some(job) = map.get_mut(id) {
                    job.status = JobStatus::Verifying;
                    job.current_file = Some(format!("Verifying SHA-256: {}", f.file_name));
                    let _ = tx.send(job.clone());
                }
            }
            let part_clone = part_path.clone();
            let actual_sha = tokio::task::spawn_blocking(move || compute_sha256(&part_clone))
                .await
                .map_err(|e| std::io::Error::other(e.to_string()))??;
            if !actual_sha.eq_ignore_ascii_case(expected_sha) {
                let _ = fs::remove_file(&part_path);
                let _ = fs::remove_file(&chunks_path);
                return Err(DownloadError::ChecksumMismatch {
                    file: f.file_name.clone(),
                    expected: expected_sha.clone(),
                    actual: actual_sha,
                });
            }
        }

        if final_path.exists() {
            let _ = fs::remove_file(&final_path);
        }
        fs::rename(&part_path, &final_path)?;
        let _ = fs::remove_file(&chunks_path);
        completed_prefix_bytes = completed_prefix_bytes.saturating_add(file_downloaded);
    }

    Ok(())
}

fn compute_sha256(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn to_record(j: &DownloadJobState) -> DownloadRecord {
    let files_json = if j.files.is_empty() {
        None
    } else {
        serde_json::to_string(&j.files).ok()
    };
    DownloadRecord {
        id: j.id.clone(),
        kind: j.kind.as_str().to_string(),
        title: j.title.clone(),
        repo_id: j.repo_id.clone(),
        dest_dir: j.dest_dir.clone(),
        total_bytes: j.total_bytes,
        downloaded_bytes: j.downloaded_bytes,
        status: j.status.as_str().to_string(),
        error: j.error.clone(),
        files_json,
        created_at: j.created_at.clone(),
        completed_at: j.completed_at.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn persists_download_files_across_manager_restart() {
        let db = Database::open_in_memory().unwrap();
        let job_id = "dl-restart-test".to_string();
        let files = vec![HfDownloadFile {
            path: "model-q4_k_m.gguf".into(),
            file_name: "model-q4_k_m.gguf".into(),
            url: "https://huggingface.co/org/repo/resolve/main/model-q4_k_m.gguf".into(),
            size_bytes: 1_000_000,
            sha256: Some("abc".into()),
        }];
        let job = DownloadJobState {
            id: job_id.clone(),
            kind: JobKind::Model,
            title: "Test Model".into(),
            repo_id: Some("org/repo".into()),
            dest_dir: std::env::temp_dir().to_string_lossy().into_owned(),
            files: files.clone(),
            current_file: None,
            total_bytes: 1_000_000,
            downloaded_bytes: 250_000,
            speed_bytes_per_sec: 0.0,
            eta_seconds: None,
            status: JobStatus::Downloading,
            error: None,
            created_at: bibulm_core::utc_now_rfc3339(),
            completed_at: None,
        };
        db.upsert_download(&to_record(&job)).unwrap();

        let mgr = DownloadManager::new(db, 2);
        let jobs = mgr.list_jobs().await;
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].status, JobStatus::Paused);
        assert_eq!(jobs[0].files.len(), 1);
        assert_eq!(jobs[0].files[0].file_name, "model-q4_k_m.gguf");
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> String {
        use tokio::io::AsyncReadExt;
        let mut buf = vec![0u8; 8192];
        let mut total = 0usize;
        loop {
            let n = stream.read(&mut buf[total..]).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            total += n;
            if buf[..total].windows(4).any(|w| w == b"\r\n\r\n") || total == buf.len() {
                break;
            }
        }
        String::from_utf8_lossy(&buf[..total]).into_owned()
    }

    fn parse_range_header(req: &str) -> Option<(u64, u64)> {
        for line in req.lines() {
            let low = line.to_ascii_lowercase();
            if let Some(rest) = low.strip_prefix("range:")
                && let Some(bytes_part) = rest.trim().strip_prefix("bytes=")
                && let Some((s, e)) = bytes_part.split_once('-')
            {
                let start = s.trim().parse::<u64>().ok()?;
                let end = e.trim().parse::<u64>().ok()?;
                return Some((start, end));
            }
        }
        None
    }

    #[tokio::test]
    async fn parallel_range_download_handles_hf_redirect_token_and_sha256() {
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let payload: Vec<u8> = (0..(512 * 1024usize)).map(|i| (i % 251) as u8).collect();
        let expected_sha = format!("{:x}", Sha256::digest(&payload));

        // 1. Mock CDN server (distinct host/port from HF origin -> must NOT receive Authorization)
        let cdn_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let cdn_port = cdn_listener.local_addr().unwrap().port();
        let cdn_payload = Arc::new(payload.clone());
        let cdn_auth_leaked = Arc::new(AtomicBool::new(false));
        let cdn_auth_leaked_srv = cdn_auth_leaked.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = cdn_listener.accept().await else {
                    break;
                };
                let data = cdn_payload.clone();
                let leaked = cdn_auth_leaked_srv.clone();
                tokio::spawn(async move {
                    let req = read_http_request(&mut sock).await;
                    if req.to_ascii_lowercase().contains("authorization:") {
                        leaked.store(true, Ordering::SeqCst);
                    }
                    if let Some((start, end)) = parse_range_header(&req) {
                        let total = data.len() as u64;
                        let end_clamped = end.min(total - 1);
                        let slice = &data[start as usize..=end_clamped as usize];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end_clamped}/{total}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(&data).await;
                    }
                });
            }
        });

        // 2. Mock HF origin server (must receive Bearer token, redirects 302 to mock CDN)
        let hf_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hf_port = hf_listener.local_addr().unwrap().port();
        let hf_saw_token = Arc::new(AtomicBool::new(false));
        let hf_saw_token_srv = hf_saw_token.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = hf_listener.accept().await else {
                    break;
                };
                let saw = hf_saw_token_srv.clone();
                tokio::spawn(async move {
                    let req = read_http_request(&mut sock).await;
                    if req.contains("Bearer hf_secret_token") {
                        saw.store(true, Ordering::SeqCst);
                    }
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{cdn_port}/cdn/blob.gguf\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let dir = std::env::temp_dir().join(format!("bibulm_dl_par_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let part_path = dir.join("model.gguf.part");
        let orig_url = format!("http://127.0.0.1:{hf_port}/org/repo/resolve/main/model.gguf");

        let client = reqwest::Client::builder().no_gzip().build().unwrap();
        let target = probe_download_target(&client, &orig_url, Some("hf_secret_token"))
            .await
            .unwrap();
        assert!(target.supports_range);
        assert_eq!(target.total_size, Some(payload.len() as u64));
        assert!(!target.same_origin);

        let jobs = Arc::new(Mutex::new(HashMap::new()));
        let (tx, _) = broadcast::channel(16);
        let pause_flag = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::new(AtomicBool::new(false));

        let downloaded = download_file_parallel(
            &client,
            "job-1",
            "model.gguf",
            &orig_url,
            Some("hf_secret_token"),
            target,
            &part_path,
            payload.len() as u64,
            64 * 1024,
            4,
            0,
            &pause_flag,
            &cancel_flag,
            &jobs,
            &tx,
        )
        .await
        .unwrap();

        assert_eq!(downloaded, payload.len() as u64);
        assert!(hf_saw_token.load(Ordering::SeqCst));
        assert!(!cdn_auth_leaked.load(Ordering::SeqCst));
        assert_eq!(compute_sha256(&part_path).unwrap(), expected_sha);
        assert_eq!(fs::read(&part_path).unwrap(), payload);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn parallel_range_download_resumes_from_chunk_bitmap_after_pause() {
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let chunk_size = 64 * 1024u64;
        let payload: Vec<u8> = (0..(256 * 1024usize))
            .map(|i| ((i * 7) % 256) as u8)
            .collect();
        let fetched_ranges = Arc::new(Mutex::new(Vec::<(u64, u64)>::new()));
        let fetched_srv = fetched_ranges.clone();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv_payload = Arc::new(payload.clone());

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let data = srv_payload.clone();
                let fetched = fetched_srv.clone();
                tokio::spawn(async move {
                    let req = read_http_request(&mut sock).await;
                    if let Some((start, end)) = parse_range_header(&req) {
                        fetched.lock().await.push((start, end));
                        let total = data.len() as u64;
                        let end_clamped = end.min(total - 1);
                        let slice = &data[start as usize..=end_clamped as usize];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end_clamped}/{total}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    }
                });
            }
        });

        let dir = std::env::temp_dir().join(format!("bibulm_dl_resume_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let part_path = dir.join("model.gguf.part");
        let chunks_path = chunks_sidecar_path(&part_path);

        // Pre-populate chunks 0 and 2 as already completed on disk (4 chunks total).
        {
            let f = File::create(&part_path).unwrap();
            f.set_len(payload.len() as u64).unwrap();
            write_all_at(&f, &payload[0..65536], 0).unwrap();
            write_all_at(&f, &payload[131072..196608], 131072).unwrap();
        }
        save_chunk_bitmap(
            &chunks_path,
            payload.len() as u64,
            chunk_size,
            &[1, 0, 1, 0],
        )
        .unwrap();

        let url = format!("http://127.0.0.1:{port}/model.gguf");
        let client = reqwest::Client::builder().no_gzip().build().unwrap();
        let target = ResolvedTarget {
            final_url: reqwest::Url::parse(&url).unwrap(),
            total_size: Some(payload.len() as u64),
            supports_range: true,
            same_origin: true,
        };

        let jobs = Arc::new(Mutex::new(HashMap::new()));
        let (tx, _) = broadcast::channel(16);
        let pause_flag = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::new(AtomicBool::new(false));

        download_file_parallel(
            &client,
            "job-resume",
            "model.gguf",
            &url,
            None,
            target,
            &part_path,
            payload.len() as u64,
            chunk_size,
            2,
            0,
            &pause_flag,
            &cancel_flag,
            &jobs,
            &tx,
        )
        .await
        .unwrap();

        let mut got = fetched_ranges.lock().await.clone();
        got.sort_unstable();
        assert_eq!(got, vec![(65536, 131071), (196608, 262143)]);
        assert_eq!(fs::read(&part_path).unwrap(), payload);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn falls_back_to_single_stream_when_server_ignores_range() {
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let payload: Vec<u8> = (0..128_000usize).map(|i| (i % 199) as u8).collect();
        let expected_sha = format!("{:x}", Sha256::digest(&payload));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv_payload = Arc::new(payload.clone());

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let data = srv_payload.clone();
                tokio::spawn(async move {
                    let _ = read_http_request(&mut sock).await;
                    // Ignore Range and return full 200 OK
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(&data).await;
                });
            }
        });

        let dir = std::env::temp_dir().join(format!("bibulm_dl_fallback_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let files = vec![HfDownloadFile {
            path: "small.gguf".into(),
            file_name: "small.gguf".into(),
            url: format!("http://127.0.0.1:{port}/small.gguf"),
            size_bytes: payload.len() as u64,
            sha256: Some(expected_sha),
        }];

        let jobs = Arc::new(Mutex::new(HashMap::new()));
        let (tx, _) = broadcast::channel(16);
        let pause_flag = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::new(AtomicBool::new(false));

        run_resumable_job(
            "job-fb",
            &files,
            &dir,
            None,
            &pause_flag,
            &cancel_flag,
            &jobs,
            &tx,
        )
        .await
        .unwrap();

        let final_file = dir.join("small.gguf");
        assert_eq!(fs::read(&final_file).unwrap(), payload);
        assert!(!chunks_sidecar_path(&dir.join("small.gguf.part")).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn try_start_external_job_prevents_concurrent_same_dest_until_finished() {
        let db = Database::open_in_memory().unwrap();
        let dm = DownloadManager::new(db, 2);

        let first = DownloadJobState::runtime_install(
            "vLLM latest (vllm-cuda)".into(),
            "C:/runtimes/vllm-cuda-latest".into(),
            0,
        );
        let duplicate = DownloadJobState::runtime_install(
            "vLLM latest (vllm-cuda)".into(),
            "C:/runtimes/vllm-cuda-latest".into(),
            0,
        );
        let other = DownloadJobState::runtime_install(
            "vLLM qwen4 (vllm-cuda)".into(),
            "C:/runtimes/vllm-cuda-qwen4".into(),
            0,
        );

        assert!(dm.try_start_external_job(first.clone()).await);
        assert!(!dm.try_start_external_job(duplicate).await);
        assert!(dm.try_start_external_job(other).await);

        dm.record_external_job(first.finished(Ok("vllm/vllm-openai:latest".into())))
            .await;

        let retry = DownloadJobState::runtime_install(
            "vLLM latest (vllm-cuda)".into(),
            "C:/runtimes/vllm-cuda-latest".into(),
            0,
        );
        assert!(dm.try_start_external_job(retry).await);
    }
}
