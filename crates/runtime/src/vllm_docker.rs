use crate::cli_builder::{build_vllm_serve_args_with_remap, resolve_vllm_served_model_name};
use crate::github::{
    GitHubError, HardwareMatchContext, LlamaRelease, ReleaseAssetInfo, RuntimeBackendVariant,
};
use crate::installer::{InstallProgress, InstallerError};
use bibulm_core::{CliFlagValue, Database, InstalledRuntimeRecord, LoadConfig};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

pub const VLLM_DOCKER_PREFIX: &str = "docker://";
pub const VLLM_GITHUB_RELEASES_URL: &str =
    "https://api.github.com/repos/vllm-project/vllm/releases?per_page=20";

pub fn is_vllm_backend(backend: &str) -> bool {
    backend.trim().to_ascii_lowercase().starts_with("vllm")
}

pub fn is_vllm_executable(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    raw.starts_with(VLLM_DOCKER_PREFIX)
        || raw.starts_with("docker:\\\\")
        || raw.starts_with("docker:/")
}

pub fn is_vllm_runtime(backend: &str, server_exe: &Path) -> bool {
    is_vllm_backend(backend) || is_vllm_executable(server_exe)
}

pub fn vllm_image_from_server_exe(path: &Path) -> Option<String> {
    let raw = path.to_string_lossy();
    let trimmed = raw
        .strip_prefix(VLLM_DOCKER_PREFIX)
        .or_else(|| raw.strip_prefix("docker:\\\\"))
        .or_else(|| raw.strip_prefix("docker:/"))?
        .trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

pub fn is_hf_repo_path(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    raw.starts_with("hf://") || raw.starts_with("hf:\\\\")
}

pub fn hf_repo_from_path(path: &Path) -> Option<String> {
    if !is_hf_repo_path(path) {
        return None;
    }
    bibulm_core::normalize_hf_repo_id(&path.to_string_lossy())
}

pub fn strip_windows_verbatim_prefix(path: &Path) -> String {
    let s = path.to_string_lossy();
    if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        s.into_owned()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VllmPrerequisites {
    pub os: String,
    pub arch: String,
    pub docker_found: bool,
    pub docker_version: Option<String>,
    pub docker_running: bool,
    pub docker_os_type: Option<String>,
    pub nvidia_gpu_ready: bool,
    pub rocm_gpu_ready: bool,
    pub running_in_docker: bool,
    pub self_container_id: Option<String>,
    pub self_network: Option<String>,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DockerMountInfo {
    pub mount_type: String,
    pub source: String,
    pub destination: String,
}

#[derive(Debug, Clone, Default)]
pub struct DockerExecutionContext {
    pub running_in_docker: bool,
    pub self_container_id: Option<String>,
    pub self_network: Option<String>,
    pub hf_cache_host_dir: Option<PathBuf>,
    pub self_mounts: Vec<DockerMountInfo>,
    pub models_host_volume: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DockerLaunchPlan {
    pub container_name: String,
    pub upstream_host: String,
    pub docker_args: Vec<String>,
    pub redacted_docker_args: Vec<String>,
    pub env_vars: Vec<(String, String)>,
    pub vllm_args: Vec<String>,
    pub served_model_name: String,
}

fn hide_std_console(cmd: &mut std::process::Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

fn hide_tokio_console(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

/// Checks local Docker CLI, daemon reachability, NVIDIA / ROCm GPU readiness,
/// and whether `bibulm-server` itself is running inside a Docker container.
pub fn check_vllm_prerequisites(hw: &HardwareMatchContext) -> VllmPrerequisites {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let running_in_docker = Path::new("/.dockerenv").exists();

    let mut ver_cmd = std::process::Command::new("docker");
    ver_cmd.args(["--version"]);
    hide_std_console(&mut ver_cmd);
    let (docker_found, docker_version) = match ver_cmd.output() {
        Ok(out) if out.status.success() => {
            let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
            (true, (!txt.is_empty()).then_some(txt))
        }
        _ => (false, None),
    };

    let mut docker_running = false;
    let mut docker_os_type = None;
    let mut has_nvidia_runtime = false;
    let mut detail = None;

    if docker_found {
        let mut info_cmd = std::process::Command::new("docker");
        info_cmd.args([
            "info",
            "--format",
            "{{.ServerVersion}}|{{json .Runtimes}}|{{.OSType}}",
        ]);
        hide_std_console(&mut info_cmd);
        match info_cmd.output() {
            Ok(out) if out.status.success() => {
                docker_running = true;
                let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let mut parts = txt.splitn(3, '|');
                let _srv_ver = parts.next();
                let runtimes_json = parts.next().unwrap_or("");
                let os_type = parts.next().unwrap_or("").trim();
                if !os_type.is_empty() {
                    docker_os_type = Some(os_type.to_string());
                }
                has_nvidia_runtime = runtimes_json.to_ascii_lowercase().contains("nvidia");
            }
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                if !err.is_empty() {
                    detail = Some(err);
                }
            }
            Err(e) => {
                detail = Some(e.to_string());
            }
        }
    } else {
        detail = Some("Docker CLI (`docker`) was not found on PATH.".to_string());
    }

    // On Windows/WSL2 Docker Desktop, `--gpus all` works natively via WSL2 CDI even when
    // `docker info .Runtimes` does not explicitly list `"nvidia"`.
    let nvidia_gpu_ready =
        docker_running && hw.has_nvidia && (has_nvidia_runtime || cfg!(target_os = "windows"));
    let rocm_gpu_ready = docker_running
        && hw.has_amd_gpu
        && cfg!(target_os = "linux")
        && Path::new("/dev/kfd").exists()
        && Path::new("/dev/dri").exists();

    let (self_container_id, self_network) = if running_in_docker && docker_running {
        detect_self_container_and_network_sync()
    } else {
        (None, None)
    };

    VllmPrerequisites {
        os,
        arch,
        docker_found,
        docker_version,
        docker_running,
        docker_os_type,
        nvidia_gpu_ready,
        rocm_gpu_ready,
        running_in_docker,
        self_container_id,
        self_network,
        detail,
    }
}

#[derive(Debug, Deserialize)]
struct RawDockerMount {
    #[serde(rename = "Type", default)]
    mount_type: String,
    #[serde(rename = "Source", default)]
    source: String,
    #[serde(rename = "Destination", default)]
    destination: String,
}

fn is_safe_dind_mount(m: &DockerMountInfo) -> bool {
    let dst = m.destination.trim().trim_end_matches('/');
    let src = m.source.trim();
    if src.is_empty() || dst.is_empty() {
        return false;
    }
    let dst_low = dst.to_ascii_lowercase();
    let src_low = src.to_ascii_lowercase();
    !(dst_low == "/data"
        || dst_low.starts_with("/data/")
        || dst_low == "/var/run"
        || dst_low.contains("docker.sock")
        || src_low.contains("docker.sock"))
}

fn extract_container_id_from_proc_line(line: &str) -> Option<String> {
    for marker in ["/docker/containers/", "/containers/"] {
        if let Some((_, rest)) = line.split_once(marker) {
            let cand: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
            if cand.len() >= 12 {
                return Some(cand);
            }
        }
    }
    None
}

fn detect_self_container_id_fallback() -> Option<String> {
    if let Ok(h) = std::env::var("HOSTNAME") {
        let t = h.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    for proc_path in ["/proc/self/mountinfo", "/proc/self/cgroup"] {
        if let Ok(raw) = std::fs::read_to_string(proc_path) {
            for line in raw.lines() {
                if let Some(cid) = extract_container_id_from_proc_line(line) {
                    return Some(cid);
                }
            }
        }
    }
    None
}

fn detect_self_container_and_network_sync() -> (Option<String>, Option<String>) {
    let mut candidates = Vec::new();
    if let Ok(h) = std::env::var("HOSTNAME") {
        let t = h.trim();
        if !t.is_empty() {
            candidates.push(t.to_string());
        }
    }
    for proc_path in ["/proc/self/mountinfo", "/proc/self/cgroup"] {
        if let Ok(raw) = std::fs::read_to_string(proc_path) {
            for line in raw.lines() {
                if let Some(cid) = extract_container_id_from_proc_line(line)
                    && !candidates.contains(&cid)
                {
                    candidates.push(cid);
                }
            }
        }
    }
    for cid in candidates {
        let mut cmd = std::process::Command::new("docker");
        cmd.args([
            "inspect",
            "--format",
            "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
            &cid,
        ]);
        hide_std_console(&mut cmd);
        if let Ok(out) = cmd.output()
            && out.status.success()
        {
            let net = String::from_utf8_lossy(&out.stdout)
                .split_whitespace()
                .next()
                .map(ToOwned::to_owned);
            return (Some(cid), net);
        }
    }
    (detect_self_container_id_fallback(), None)
}

async fn inspect_self_container_async(cid: &str) -> Option<(Option<String>, Vec<DockerMountInfo>)> {
    let mut cmd = Command::new("docker");
    cmd.args([
        "inspect",
        "--format",
        "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}|{{json .Mounts}}",
        cid,
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .kill_on_drop(true);
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = tokio::time::timeout(Duration::from_secs(5), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let (nets_raw, mounts_raw) = txt.trim().split_once('|')?;
    let net = nets_raw.split_whitespace().next().map(ToOwned::to_owned);
    let mounts: Vec<DockerMountInfo> = serde_json::from_str::<Vec<RawDockerMount>>(mounts_raw)
        .unwrap_or_default()
        .into_iter()
        .map(|m| DockerMountInfo {
            mount_type: m.mount_type,
            source: m.source,
            destination: m.destination,
        })
        .filter(is_safe_dind_mount)
        .collect();
    Some((net, mounts))
}

/// Detects host vs Docker-in-Docker context asynchronously without blocking the Tokio runtime.
pub async fn detect_docker_execution_context() -> DockerExecutionContext {
    let running_in_docker = Path::new("/.dockerenv").exists();
    let models_host_volume = std::env::var("BIBULM_VLLM_MODELS_VOLUME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let (self_container_id, self_network, self_mounts) = if running_in_docker {
        let mut candidates = Vec::new();
        if let Ok(h) = std::env::var("HOSTNAME") {
            let t = h.trim();
            if !t.is_empty() {
                candidates.push(t.to_string());
            }
        }
        for proc_path in ["/proc/self/mountinfo", "/proc/self/cgroup"] {
            if let Ok(raw) = tokio::fs::read_to_string(proc_path).await {
                for line in raw.lines() {
                    if let Some(cid) = extract_container_id_from_proc_line(line)
                        && !candidates.contains(&cid)
                    {
                        candidates.push(cid);
                    }
                }
            }
        }
        let mut resolved_cid = candidates.first().cloned();
        let mut resolved_net = None;
        let mut resolved_mounts = Vec::new();
        for cid in candidates {
            if let Some((net, mounts)) = inspect_self_container_async(&cid).await {
                resolved_cid = Some(cid);
                resolved_net = net;
                resolved_mounts = mounts;
                break;
            }
        }
        let env_net = std::env::var("BIBULM_DOCKER_NETWORK")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        (resolved_cid, env_net.or(resolved_net), resolved_mounts)
    } else {
        (None, None, Vec::new())
    };
    let hf_cache_host_dir = resolve_host_hf_cache_dir();
    DockerExecutionContext {
        running_in_docker,
        self_container_id,
        self_network,
        hf_cache_host_dir,
        self_mounts,
        models_host_volume,
    }
}

fn resolve_host_hf_cache_dir() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("BIBULM_VLLM_HF_CACHE") {
        let t = v.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t));
        }
    }
    if let Ok(v) = std::env::var("HF_HOME") {
        let t = v.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t));
        }
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        return Some(PathBuf::from(home).join(".cache").join("huggingface"));
    }
    None
}

#[derive(Debug, Deserialize)]
struct GhVllmRelease {
    tag_name: String,
    name: Option<String>,
    published_at: Option<String>,
    html_url: String,
    body: Option<String>,
    draft: bool,
    prerelease: bool,
}

/// Fetches official `vllm-project/vllm` releases + official Docker rolling channels (`latest`, `nightly`, `qwen4`, ROCm).
pub async fn fetch_vllm_releases(
    github_token: Option<&str>,
    hw: &HardwareMatchContext,
) -> Result<Vec<LlamaRelease>, GitHubError> {
    let mut releases = Vec::new();
    releases.push(build_vllm_channels_release(hw));

    let client = reqwest::Client::builder()
        .user_agent("BibuLM/1.1 (vLLM Docker release manager)")
        .timeout(Duration::from_secs(12))
        .build()?;

    let mut req = client
        .get(VLLM_GITHUB_RELEASES_URL)
        .header("Accept", "application/vnd.github+json");
    if let Some(tok) = github_token.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(tok);
    }

    match req.send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<Vec<GhVllmRelease>>().await {
            Ok(raw) => {
                for gh in raw {
                    if gh.draft {
                        continue;
                    }
                    let variants = build_vllm_tag_variants(&gh.tag_name, hw, !gh.prerelease);
                    releases.push(LlamaRelease {
                        tag_name: gh.tag_name.clone(),
                        name: gh.name.filter(|s| !s.is_empty()).unwrap_or(gh.tag_name),
                        engine: "vllm".to_string(),
                        published_at: gh.published_at.unwrap_or_default(),
                        html_url: gh.html_url,
                        release_notes: gh.body.unwrap_or_default(),
                        variants,
                    });
                }
            }
            Err(e) => {
                tracing::warn!("Failed to parse vLLM GitHub releases JSON: {e}");
            }
        },
        Ok(resp) => {
            tracing::warn!(
                "GitHub releases API for vLLM returned HTTP {}",
                resp.status()
            );
        }
        Err(e) => {
            tracing::warn!("Failed to fetch vLLM GitHub releases: {e}");
        }
    }

    Ok(releases)
}

fn build_vllm_channels_release(hw: &HardwareMatchContext) -> LlamaRelease {
    let cuda_ok = hw.has_nvidia;
    let rocm_ok = hw.has_amd_gpu && cfg!(target_os = "linux");

    let mut variants = vec![
        make_vllm_variant(
            "vllm-cuda-latest",
            "latest",
            "vllm-cuda",
            "vllm/vllm-openai:latest",
            "vLLM OpenAI · Latest Stable (CUDA)",
            "Official vLLM Docker image (CUDA 13 / FlashInfer / Python 3.14)",
            cuda_ok,
            cuda_ok,
        ),
        make_vllm_variant(
            "vllm-cuda-qwen4",
            "qwen4",
            "vllm-cuda",
            "vllm/vllm-openai:qwen4",
            "vLLM OpenAI · Qwen 4 Recipe (CUDA)",
            "vLLM image tagged for Qwen4-35B-A3B / QSA / NVFP4 KV / MTP",
            cuda_ok,
            false,
        ),
        make_vllm_variant(
            "vllm-cuda-nightly",
            "nightly",
            "vllm-cuda",
            "vllm/vllm-openai:nightly",
            "vLLM OpenAI · Nightly (CUDA)",
            "Cutting-edge main branch build with day-0 model kernels",
            cuda_ok,
            false,
        ),
        make_vllm_variant(
            "vllm-rocm-latest",
            "rocm-latest",
            "vllm-rocm",
            "vllm/vllm-openai-rocm:latest",
            "vLLM OpenAI · Latest Stable (AMD ROCm)",
            "Official vLLM ROCm Docker image for AMD Instinct / Radeon GPUs (Linux)",
            rocm_ok,
            rocm_ok && !cuda_ok,
        ),
        make_vllm_variant(
            "vllm-rocm-qwen4",
            "rocm-qwen4",
            "vllm-rocm",
            "vllm/vllm-openai-rocm:qwen4",
            "vLLM OpenAI · Qwen 4 Recipe (AMD ROCm)",
            "Official vLLM ROCm Docker image tagged for Qwen4-35B-A3B (Linux)",
            rocm_ok,
            false,
        ),
    ];
    if !cuda_ok && !rocm_ok {
        for v in &mut variants {
            if v.backend == "vllm-cuda" {
                v.compatible = false;
            }
        }
    }

    LlamaRelease {
        tag_name: "channels".to_string(),
        name: "Official vLLM Docker Channels (latest / qwen4 / nightly / ROCm)".to_string(),
        engine: "vllm".to_string(),
        published_at: String::new(),
        html_url: "https://hub.docker.com/r/vllm/vllm-openai/tags".to_string(),
        release_notes: "Rolling official Docker tags published by vllm-project/vllm.".to_string(),
        variants,
    }
}

fn build_vllm_tag_variants(
    tag: &str,
    hw: &HardwareMatchContext,
    is_stable: bool,
) -> Vec<RuntimeBackendVariant> {
    let clean_tag = tag.trim();
    let safe_id_tag: String = clean_tag
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cuda_image = format!("vllm/vllm-openai:{clean_tag}");
    let rocm_image = format!("vllm/vllm-openai-rocm:{clean_tag}");
    let cuda_ok = hw.has_nvidia;
    let rocm_ok = hw.has_amd_gpu && cfg!(target_os = "linux");

    vec![
        make_vllm_variant(
            &format!("vllm-cuda-{safe_id_tag}"),
            clean_tag,
            "vllm-cuda",
            &cuda_image,
            &format!("vLLM {clean_tag} · NVIDIA CUDA"),
            &format!("Docker image {cuda_image}"),
            cuda_ok,
            is_stable && cuda_ok,
        ),
        make_vllm_variant(
            &format!("vllm-rocm-{safe_id_tag}"),
            clean_tag,
            "vllm-rocm",
            &rocm_image,
            &format!("vLLM {clean_tag} · AMD ROCm (Linux)"),
            &format!("Docker image {rocm_image}"),
            rocm_ok,
            is_stable && rocm_ok && !cuda_ok,
        ),
    ]
}

#[allow(clippy::too_many_arguments)]
fn make_vllm_variant(
    id: &str,
    tag: &str,
    backend: &str,
    image: &str,
    display_name: &str,
    description: &str,
    compatible: bool,
    recommended: bool,
) -> RuntimeBackendVariant {
    RuntimeBackendVariant {
        id: id.to_string(),
        tag: tag.to_string(),
        engine: "vllm".to_string(),
        backend: backend.to_string(),
        display_name: display_name.to_string(),
        description: description.to_string(),
        cuda_version: (backend == "vllm-cuda").then(|| "CUDA".to_string()),
        assets: vec![ReleaseAssetInfo {
            name: image.to_string(),
            download_url: format!("{VLLM_DOCKER_PREFIX}{image}"),
            size_bytes: 0,
        }],
        total_size_bytes: 0,
        compatible,
        recommended,
    }
}

/// Validates that a Docker image name contains only safe registry/tag characters.
pub fn is_valid_docker_image_ref(image: &str) -> bool {
    let trimmed = image.trim();
    !trimmed.is_empty()
        && !trimmed.starts_with('-')
        && !trimmed.starts_with('/')
        && !trimmed.ends_with('/')
        && !trimmed.starts_with(':')
        && !trimmed.ends_with(':')
        && !trimmed.contains("//")
        && !trimmed.contains("..")
        && trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | ':' | '.' | '_' | '-' | '@'))
}

/// Validates that an image reference belongs to the official `vllm/` or `rocm/vllm` namespaces.
pub fn is_official_vllm_docker_image(image: &str) -> bool {
    let trimmed = image.trim();
    is_valid_docker_image_ref(trimmed)
        && (trimmed.starts_with("vllm/") || trimmed.starts_with("rocm/vllm"))
        && trimmed
            .split_once('/')
            .is_some_and(|(_, repo)| !repo.is_empty() && !repo.starts_with(':'))
}

/// Pulls a vLLM Docker image via `docker pull` and registers it in SQLite.
pub async fn install_vllm_variant<F>(
    db: &Database,
    variant: &RuntimeBackendVariant,
    release_notes: Option<String>,
    mut on_progress: F,
) -> Result<InstalledRuntimeRecord, InstallerError>
where
    F: FnMut(InstallProgress) + Send,
{
    let image = variant
        .assets
        .first()
        .and_then(|a| {
            a.download_url
                .strip_prefix(VLLM_DOCKER_PREFIX)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        })
        .ok_or_else(|| {
            InstallerError::InvalidCustomPath("Missing docker:// image reference on variant".into())
        })?;

    if !is_valid_docker_image_ref(&image) {
        return Err(InstallerError::InvalidCustomPath(format!(
            "Invalid Docker image reference: {image}"
        )));
    }

    on_progress(InstallProgress {
        downloaded_bytes: 0,
        total_bytes: 0,
        stage: format!("Pulling Docker image {image}..."),
    });

    pull_and_verify_vllm_image(&image, false, &mut on_progress).await?;
    let size_bytes = inspect_docker_image_size(&image).await.unwrap_or(0);

    let server_exe = format!("{VLLM_DOCKER_PREFIX}{image}");
    let record = InstalledRuntimeRecord {
        id: variant.id.clone(),
        tag: variant.tag.clone(),
        backend: variant.backend.clone(),
        display_name: variant.display_name.clone(),
        install_dir: image,
        server_exe: server_exe.clone(),
        bench_exe: Some(server_exe),
        is_custom: false,
        installed_at: bibulm_core::utc_now_rfc3339(),
        release_notes,
        size_bytes,
    };
    db.upsert_runtime(&record)?;
    on_progress(InstallProgress {
        downloaded_bytes: size_bytes,
        total_bytes: size_bytes,
        stage: "Docker image ready".to_string(),
    });
    Ok(record)
}

/// Registers a custom vLLM Docker image (e.g. `vllm/vllm-openai:v0.35.0` or local tag),
/// inspecting it locally first or pulling it if not present.
pub async fn register_custom_vllm_image(
    db: &Database,
    display_name: String,
    image: &str,
    backend: &str,
) -> Result<InstalledRuntimeRecord, InstallerError> {
    let trimmed = image
        .trim()
        .strip_prefix(VLLM_DOCKER_PREFIX)
        .unwrap_or_else(|| image.trim())
        .to_string();
    if !is_valid_docker_image_ref(&trimmed) {
        return Err(InstallerError::InvalidCustomPath(format!(
            "Invalid Docker image reference: {trimmed}"
        )));
    }

    let existed_locally = inspect_docker_image_size(&trimmed).await.is_some();
    let mut noop_progress = |_: InstallProgress| {};
    pull_and_verify_vllm_image(&trimmed, existed_locally, &mut noop_progress).await?;
    let size_bytes = inspect_docker_image_size(&trimmed).await.unwrap_or(0);

    let norm_backend = if backend.trim().eq_ignore_ascii_case("vllm-rocm") {
        "vllm-rocm".to_string()
    } else {
        "vllm-cuda".to_string()
    };
    let tag = trimmed
        .rsplit_once(':')
        .map(|(_, t)| t.to_string())
        .unwrap_or_else(|| "latest".to_string());
    let server_exe = format!("{VLLM_DOCKER_PREFIX}{trimmed}");
    let id = format!("vllm-custom-{}", &Uuid::new_v4().to_string()[..8]);

    let record = InstalledRuntimeRecord {
        id,
        tag,
        backend: norm_backend,
        display_name: if display_name.trim().is_empty() {
            format!("vLLM ({trimmed})")
        } else {
            display_name.trim().to_string()
        },
        install_dir: trimmed,
        server_exe: server_exe.clone(),
        bench_exe: Some(server_exe),
        is_custom: true,
        installed_at: bibulm_core::utc_now_rfc3339(),
        release_notes: None,
        size_bytes,
    };
    db.upsert_runtime(&record)?;
    Ok(record)
}

const VLLM_INTEGRITY_CHECK_PY: &str = r#"import csv, glob, os, sys
bad = []
seen = set()
for base in sys.path:
    if not base or not os.path.isdir(base):
        continue
    for pat in ('vllm-*.dist-info/RECORD', 'deep_ep-*.dist-info/RECORD'):
        for rec in glob.glob(os.path.join(base, pat)):
            if rec in seen:
                continue
            seen.add(rec)
            try:
                with open(rec, 'r', encoding='utf-8', errors='replace') as fh:
                    for row in csv.reader(fh):
                        if len(row) < 3 or not row[2]:
                            continue
                        rel, _, sz_str = row[0], row[1], row[2]
                        try:
                            expected = int(sz_str)
                        except ValueError:
                            continue
                        if not (rel.endswith('.so') or '.so.' in rel or expected >= 1048576):
                            continue
                        full = os.path.join(base, rel)
                        if os.path.isfile(full):
                            actual = os.path.getsize(full)
                            if actual != expected:
                                bad.append(f'{rel} (expected={expected}, actual={actual})')
            except OSError:
                continue
if bad:
    print('; '.join(bad[:6]))
    sys.exit(2)
"#;

/// Removes a local Docker image (`docker rmi -f <image>`) asynchronously.
pub async fn remove_docker_image(image: &str) -> bool {
    let trimmed = image.trim();
    if !is_valid_docker_image_ref(trimmed) {
        return false;
    }
    let mut cmd = Command::new("docker");
    cmd.args(["rmi", "-f", trimmed])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    hide_tokio_console(&mut cmd);
    matches!(
        tokio::time::timeout(Duration::from_secs(30), cmd.status()).await,
        Ok(Ok(status)) if status.success()
    )
}

/// Best-effort bounded synchronous Docker image removal (`docker rmi -f <image>`).
pub fn remove_docker_image_sync(image: &str) -> bool {
    let trimmed = image.trim();
    if !is_valid_docker_image_ref(trimmed) {
        return false;
    }
    let mut cmd = std::process::Command::new("docker");
    cmd.args(["rmi", "-f", trimmed])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_std_console(&mut cmd);
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Verifies compiled `vllm` and `deep_ep` binaries inside a local Docker image against pip
/// `RECORD` byte sizes, catching silently truncated containerd/Docker Desktop layer files.
pub async fn verify_vllm_docker_image_integrity(image: &str) -> Result<(), String> {
    let trimmed = image.trim();
    if !is_valid_docker_image_ref(trimmed) {
        return Ok(());
    }
    let mut cmd = Command::new("docker");
    cmd.args([
        "run",
        "--rm",
        "--entrypoint",
        "python3",
        trimmed,
        "-c",
        VLLM_INTEGRITY_CHECK_PY,
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);
    hide_tokio_console(&mut cmd);

    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(45), cmd.output()).await else {
        return Ok(());
    };
    if out.status.code() == Some(2) {
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let detail = if stdout.is_empty() {
            String::from_utf8_lossy(&out.stderr).trim().to_string()
        } else {
            stdout
        };
        return Err(if detail.is_empty() {
            "Truncated vLLM shared library detected".to_string()
        } else {
            detail
        });
    }
    Ok(())
}

async fn pull_and_verify_vllm_image<F>(
    image: &str,
    already_local: bool,
    on_progress: &mut F,
) -> Result<(), InstallerError>
where
    F: FnMut(InstallProgress) + Send,
{
    if !already_local {
        pull_docker_image(image, &mut *on_progress).await?;
    }
    on_progress(InstallProgress {
        downloaded_bytes: 0,
        total_bytes: 0,
        stage: "Verifying Docker image integrity...".to_string(),
    });
    if let Err(first_err) = verify_vllm_docker_image_integrity(image).await {
        on_progress(InstallProgress {
            downloaded_bytes: 0,
            total_bytes: 0,
            stage: "Corrupted image layers detected — removing & re-pulling...".to_string(),
        });
        let _ = remove_docker_image(image).await;
        pull_docker_image(image, &mut *on_progress).await?;
        on_progress(InstallProgress {
            downloaded_bytes: 0,
            total_bytes: 0,
            stage: "Re-verifying Docker image integrity...".to_string(),
        });
        if let Err(second_err) = verify_vllm_docker_image_integrity(image).await {
            return Err(InstallerError::InvalidCustomPath(format!(
                "Docker image '{image}' has corrupted/truncated binaries even after a clean re-pull ({second_err}; initial: {first_err}). Check Docker Desktop storage/disk space."
            )));
        }
    }
    Ok(())
}

async fn pull_docker_image<F>(image: &str, mut on_progress: F) -> Result<(), InstallerError>
where
    F: FnMut(InstallProgress) + Send,
{
    let mut cmd = Command::new("docker");
    cmd.args(["pull", image])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().map_err(|e| {
        InstallerError::InvalidCustomPath(format!("Failed to execute `docker pull`: {e}"))
    })?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    let pump_out = stdout.map(|s| {
        let tx = tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                let _ = tx.send(l);
            }
        })
    });
    let pump_err = stderr.map(|s| {
        let tx = tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                let _ = tx.send(l);
            }
        })
    });
    drop(tx);

    let mut last_lines = Vec::new();
    while let Some(line) = rx.recv().await {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            if last_lines.len() >= 12 {
                last_lines.remove(0);
            }
            last_lines.push(trimmed.to_string());
            on_progress(InstallProgress {
                downloaded_bytes: 0,
                total_bytes: 0,
                stage: trimmed.chars().take(110).collect(),
            });
        }
    }
    if let Some(h) = pump_out {
        let _ = h.await;
    }
    if let Some(h) = pump_err {
        let _ = h.await;
    }

    let status = child.wait().await?;
    if !status.success() {
        return Err(InstallerError::InvalidCustomPath(format!(
            "`docker pull {image}` failed ({status}): {}",
            last_lines.join(" | ")
        )));
    }
    Ok(())
}

pub async fn inspect_docker_image_size(image: &str) -> Option<u64> {
    let mut cmd = Command::new("docker");
    cmd.args(["image", "inspect", "--format", "{{.Size}}", image])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = tokio::time::timeout(Duration::from_secs(8), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u64>()
        .ok()
}

fn is_valid_gpu_device_spec(dev: &str) -> bool {
    let t = dev.trim();
    !t.is_empty()
        && t.len() <= 64
        && !t.starts_with('-')
        && t.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
}

fn scalar_from_config_or_extra(config: &LoadConfig, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(val) = config.cli_flags.get(*k) {
            match val {
                CliFlagValue::Value(s) if !s.trim().is_empty() => {
                    return Some(s.trim().to_string());
                }
                CliFlagValue::MultiArg(xs) | CliFlagValue::Repeatable(xs) => {
                    if let Some(first) = xs.iter().find(|s| !s.trim().is_empty()) {
                        return Some(first.trim().to_string());
                    }
                }
                _ => {}
            }
        }
    }
    let tokens: Vec<String> = config
        .extra_args
        .iter()
        .flat_map(|s| crate::cli_builder::split_extra_args(s))
        .collect();
    for (i, tok) in tokens.iter().enumerate() {
        for k in keys {
            if tok == *k
                && let Some(next) = tokens.get(i + 1)
            {
                return Some(next.clone());
            }
            if let Some(val) = tok.strip_prefix(&format!("{k}=")) {
                return Some(val.to_string());
            }
        }
    }
    None
}

fn requested_vllm_parallel_gpus(config: &LoadConfig) -> usize {
    let tp = scalar_from_config_or_extra(config, &["--tensor-parallel-size", "-tp"])
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let pp = scalar_from_config_or_extra(config, &["--pipeline-parallel-size", "-pp"])
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let dp = scalar_from_config_or_extra(config, &["--data-parallel-size", "-dp"])
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    tp.saturating_mul(pp).saturating_mul(dp)
}

pub fn resolve_dind_mount_source(
    ctx: &DockerExecutionContext,
    target_path: &Path,
) -> Option<(String, String)> {
    let target_norm = target_path.to_string_lossy().replace('\\', "/");
    let target_clean = target_norm.trim_end_matches('/');

    let mut best: Option<(&DockerMountInfo, usize)> = None;
    for m in &ctx.self_mounts {
        let dst_norm = m.destination.trim().replace('\\', "/");
        let dst_clean = dst_norm.trim_end_matches('/');
        if dst_clean.is_empty() {
            continue;
        }
        let matches = target_clean == dst_clean
            || target_clean
                .strip_prefix(dst_clean)
                .is_some_and(|rest| rest.starts_with('/'));
        if matches && best.is_none_or(|(_, best_len)| dst_clean.len() > best_len) {
            best = Some((m, dst_clean.len()));
        }
    }
    if let Some((m, _)) = best {
        return Some((
            m.source.clone(),
            m.destination.trim().trim_end_matches('/').to_string(),
        ));
    }
    if let Some(ref vol) = ctx.models_host_volume
        && (target_clean == "/models" || target_clean.starts_with("/models/"))
    {
        return Some((vol.clone(), "/models".to_string()));
    }
    None
}

/// Builds a full `docker run` launch plan for a vLLM container, handling:
/// - local Safetensors directory mounts vs direct `hf://org/repo` IDs
/// - NVIDIA CUDA (`--gpus`) vs AMD ROCm (`/dev/kfd` & `/dev/dri`)
/// - host-mode (`127.0.0.1:port`) vs Docker-in-Docker sibling container mode (`--network` + explicit safe volume mounts)
/// - `HF_TOKEN` injection via child process environment (`env_vars`) and redaction for CLI previews/logs
pub fn build_vllm_docker_run_plan(
    image: &str,
    backend: &str,
    config: &LoadConfig,
    model_id: &str,
    port: u16,
    hf_token: Option<&str>,
    ctx: &DockerExecutionContext,
) -> Result<DockerLaunchPlan, String> {
    let clean_image = image.trim();
    if !is_valid_docker_image_ref(clean_image) {
        return Err(format!(
            "Invalid vLLM Docker image reference: '{clean_image}'"
        ));
    }

    let explicit_devices: Vec<String> = config
        .devices
        .iter()
        .map(|d| d.trim().to_string())
        .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case("all"))
        .collect();
    for dev in &explicit_devices {
        if !is_valid_gpu_device_spec(dev) {
            return Err(format!("Invalid GPU device specification: '{dev}'"));
        }
    }

    let slug: String = model_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .take(28)
        .collect();
    let short_uid = &Uuid::new_v4().to_string()[..6];
    let container_name = format!("bibulm-vllm-{}-{}", slug.trim_matches('-'), short_uid);

    let is_rocm = backend.to_ascii_lowercase().contains("rocm")
        || clean_image.to_ascii_lowercase().contains("rocm");
    let multi_gpu_requested = requested_vllm_parallel_gpus(config) > 1;

    let mut docker_args = vec![
        "run".to_string(),
        "--rm".to_string(),
        "--name".to_string(),
        container_name.clone(),
        "--label".to_string(),
        "bibulm.managed=true".to_string(),
        "--ipc=host".to_string(),
        "-e".to_string(),
        "NO_COLOR=1".to_string(),
        "-e".to_string(),
        "PYTHONFAULTHANDLER=1".to_string(),
    ];

    if is_rocm {
        docker_args.extend([
            "--device".to_string(),
            "/dev/kfd".to_string(),
            "--device".to_string(),
            "/dev/dri".to_string(),
            "--group-add".to_string(),
            "video".to_string(),
            "--security-opt".to_string(),
            "seccomp=unconfined".to_string(),
        ]);
        if !explicit_devices.is_empty() {
            docker_args.push("-e".to_string());
            docker_args.push(format!(
                "HIP_VISIBLE_DEVICES={}",
                explicit_devices.join(",")
            ));
        } else if !multi_gpu_requested && let Some(mg) = config.main_gpu {
            docker_args.push("-e".to_string());
            docker_args.push(format!("HIP_VISIBLE_DEVICES={mg}"));
        }
    } else if !explicit_devices.is_empty() {
        docker_args.push("--gpus".to_string());
        docker_args.push(format!("device={}", explicit_devices.join(",")));
    } else if !multi_gpu_requested && let Some(mg) = config.main_gpu {
        docker_args.push("--gpus".to_string());
        docker_args.push(format!("device={mg}"));
    } else {
        docker_args.push("--gpus".to_string());
        docker_args.push("all".to_string());
    }

    let upstream_host = if ctx.running_in_docker {
        if let Some(ref net) = ctx.self_network {
            docker_args.push("--network".to_string());
            docker_args.push(net.clone());
            container_name.clone()
        } else {
            docker_args.push("--network".to_string());
            docker_args.push("host".to_string());
            "127.0.0.1".to_string()
        }
    } else {
        docker_args.push("-p".to_string());
        docker_args.push(format!("127.0.0.1:{port}:{port}"));
        "127.0.0.1".to_string()
    };

    // Mount HF cache so downloaded weights & tokenizers persist across container runs
    let mut mounted_specs: HashSet<String> = HashSet::new();
    if ctx.running_in_docker {
        let cache_vol = std::env::var("BIBULM_VLLM_HF_CACHE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "bibulm_vllm_hf_cache".to_string());
        let spec = format!("{cache_vol}:/root/.cache/huggingface");
        mounted_specs.insert(spec.clone());
        docker_args.push("-v".to_string());
        docker_args.push(spec);
    } else if let Some(ref cache_dir) = ctx.hf_cache_host_dir {
        let _ = std::fs::create_dir_all(cache_dir);
        let host_cache = strip_windows_verbatim_prefix(cache_dir);
        let spec = format!("{host_cache}:/root/.cache/huggingface");
        mounted_specs.insert(spec.clone());
        docker_args.push("-v".to_string());
        docker_args.push(spec);
    }

    // Resolve model argument inside container without exposing /data or docker.sock via --volumes-from
    let container_model_arg = if let Some(repo) = hf_repo_from_path(&config.model_path) {
        repo
    } else if is_hf_repo_path(&config.model_path) {
        return Err(format!(
            "Invalid HuggingFace repository reference: '{}'",
            config.model_path.display()
        ));
    } else if config.model_path.is_dir() {
        if ctx.running_in_docker {
            let Some((src, dst)) = resolve_dind_mount_source(ctx, &config.model_path) else {
                return Err(format!(
                    "In Docker-in-Docker mode, local model '{}' must reside inside a dedicated mounted models directory (e.g. /models, or set BIBULM_VLLM_MODELS_VOLUME) or use hf://org/repo; refusing to mount /data or docker.sock into vLLM containers.",
                    config.model_path.display()
                ));
            };
            let spec = format!("{src}:{dst}:ro");
            if mounted_specs.insert(spec.clone()) {
                docker_args.push("-v".to_string());
                docker_args.push(spec);
            }
            config.model_path.to_string_lossy().into_owned()
        } else {
            let host_model_dir = strip_windows_verbatim_prefix(&config.model_path);
            let spec = format!("{host_model_dir}:/models/active:ro");
            mounted_specs.insert(spec.clone());
            docker_args.push("-v".to_string());
            docker_args.push(spec);
            "/models/active".to_string()
        }
    } else if config.model_path.is_file() {
        if ctx.running_in_docker {
            let Some((src, dst)) = resolve_dind_mount_source(ctx, &config.model_path) else {
                return Err(format!(
                    "In Docker-in-Docker mode, local model '{}' must reside inside a dedicated mounted models directory (e.g. /models, or set BIBULM_VLLM_MODELS_VOLUME) or use hf://org/repo.",
                    config.model_path.display()
                ));
            };
            let spec = format!("{src}:{dst}:ro");
            if mounted_specs.insert(spec.clone()) {
                docker_args.push("-v".to_string());
                docker_args.push(spec);
            }
            config.model_path.to_string_lossy().into_owned()
        } else if let (Some(parent), Some(fname)) = (
            config.model_path.parent(),
            config.model_path.file_name().and_then(|s| s.to_str()),
        ) {
            let host_parent_dir = strip_windows_verbatim_prefix(parent);
            let spec = format!("{host_parent_dir}:/models/active:ro");
            mounted_specs.insert(spec.clone());
            docker_args.push("-v".to_string());
            docker_args.push(spec);
            format!("/models/active/{fname}")
        } else {
            return Err(format!(
                "Cannot resolve parent directory for model file '{}'",
                config.model_path.display()
            ));
        }
    } else {
        return Err(format!(
            "Model path '{}' does not exist and is not a valid hf://org/repo reference",
            config.model_path.display()
        ));
    };

    // Optional chat template file mount
    let mut cfg_for_vllm = config.clone();
    if let Some(ref tpl_path) = config.chat_template_file
        && tpl_path.is_file()
    {
        if ctx.running_in_docker {
            if let Some((src, dst)) = resolve_dind_mount_source(ctx, tpl_path) {
                let spec = format!("{src}:{dst}:ro");
                if mounted_specs.insert(spec.clone()) {
                    docker_args.push("-v".to_string());
                    docker_args.push(spec);
                }
            } else {
                cfg_for_vllm.chat_template_file = None;
            }
        } else {
            let host_tpl = strip_windows_verbatim_prefix(tpl_path);
            docker_args.push("-v".to_string());
            docker_args.push(format!("{host_tpl}:/models/chat_template.jinja:ro"));
            cfg_for_vllm.chat_template_file = Some(PathBuf::from("/models/chat_template.jinja"));
        }
    }

    // Qwen4 official recipe uses vLLM's Rust frontend for higher throughput
    if clean_image.to_ascii_lowercase().contains("qwen4")
        || model_id.to_ascii_lowercase().contains("qwen4")
        || container_model_arg.to_ascii_lowercase().contains("qwen4")
    {
        docker_args.push("-e".to_string());
        docker_args.push("VLLM_USE_RUST_FRONTEND=1".to_string());
    }

    let mut redacted_docker_args = docker_args.clone();
    let mut env_vars = Vec::new();
    if let Some(tok) = hf_token.map(str::trim).filter(|s| !s.is_empty()) {
        // Pass only the variable name to `docker run -e HF_TOKEN` and inject the value via
        // child-process environment so the secret never appears in `docker run` argv.
        docker_args.push("-e".to_string());
        docker_args.push("HF_TOKEN".to_string());
        env_vars.push(("HF_TOKEN".to_string(), tok.to_string()));
        redacted_docker_args.push("-e".to_string());
        redacted_docker_args.push("HF_TOKEN=***".to_string());
    }

    let served_model_name = resolve_vllm_served_model_name(&cfg_for_vllm, model_id);
    if cfg_for_vllm.custom_cli_args.is_none()
        && cfg_for_vllm
            .model_alias
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        && !cfg_for_vllm.cli_flags.contains_key("--served-model-name")
    {
        cfg_for_vllm.model_alias = Some(served_model_name.clone());
    }

    let vllm_args = build_vllm_serve_args_with_remap(
        &cfg_for_vllm,
        &container_model_arg,
        Some(("0.0.0.0", port)),
        Some(&config.model_path),
        config.chat_template_file.as_deref(),
        cfg_for_vllm.chat_template_file.as_deref(),
    );

    docker_args.push("--entrypoint".to_string());
    docker_args.push("vllm".to_string());
    docker_args.push(clean_image.to_string());
    docker_args.push("serve".to_string());
    docker_args.extend(vllm_args.iter().cloned());

    redacted_docker_args.push("--entrypoint".to_string());
    redacted_docker_args.push("vllm".to_string());
    redacted_docker_args.push(clean_image.to_string());
    redacted_docker_args.push("serve".to_string());
    redacted_docker_args.extend(vllm_args.iter().cloned());

    Ok(DockerLaunchPlan {
        container_name,
        upstream_host,
        docker_args,
        redacted_docker_args,
        env_vars,
        vllm_args,
        served_model_name,
    })
}

/// Removes any orphaned containers previously created with `--label bibulm.managed=true`.
pub async fn cleanup_orphaned_vllm_containers() {
    let mut list_cmd = Command::new("docker");
    list_cmd
        .args(["ps", "-aq", "--filter", "label=bibulm.managed=true"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        list_cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(5), list_cmd.output()).await else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let ids: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if ids.is_empty() {
        return;
    }
    let mut rm_cmd = Command::new("docker");
    rm_cmd
        .args(["rm", "-f"])
        .args(&ids)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        rm_cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = tokio::time::timeout(Duration::from_secs(10), rm_cmd.status()).await;
}

pub async fn force_remove_docker_container(container_name: &str) {
    let mut cmd = Command::new("docker");
    cmd.args(["rm", "-f", container_name])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = tokio::time::timeout(Duration::from_secs(10), cmd.status()).await;
}

/// Best-effort bounded synchronous container removal safe to call from `Drop`.
pub fn force_remove_docker_container_sync(container_name: &str) {
    let mut cmd = std::process::Command::new("docker");
    cmd.args(["rm", "-f", container_name])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_std_console(&mut cmd);
    let Ok(mut child) = cmd.spawn() else {
        return;
    };
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
        }
    }
}
