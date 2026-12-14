use crate::cli_builder::build_vllm_serve_args;
use crate::github::{
    GitHubError, HardwareMatchContext, LlamaRelease, ReleaseAssetInfo, RuntimeBackendVariant,
};
use crate::installer::{InstallProgress, InstallerError};
use bibulm_core::{Database, InstalledRuntimeRecord, LoadConfig};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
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
    raw.starts_with(VLLM_DOCKER_PREFIX) || raw.starts_with("docker:\\\\")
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
    let raw = path.to_string_lossy();
    let stripped = raw
        .strip_prefix("hf://")
        .or_else(|| raw.strip_prefix("hf:\\\\"))?
        .replace('\\', "/");
    let clean = stripped.trim().trim_matches('/').to_string();
    (!clean.is_empty()).then_some(clean)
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

#[derive(Debug, Clone, Default)]
pub struct DockerExecutionContext {
    pub running_in_docker: bool,
    pub self_container_id: Option<String>,
    pub self_network: Option<String>,
    pub hf_cache_host_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct DockerLaunchPlan {
    pub container_name: String,
    pub upstream_host: String,
    pub docker_args: Vec<String>,
    pub redacted_docker_args: Vec<String>,
    pub vllm_args: Vec<String>,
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
    let nvidia_gpu_ready = docker_running
        && hw.has_nvidia
        && (has_nvidia_runtime || cfg!(target_os = "windows"));
    let rocm_gpu_ready = docker_running
        && hw.has_amd_gpu
        && cfg!(target_os = "linux")
        && Path::new("/dev/kfd").exists()
        && Path::new("/dev/dri").exists();

    let (self_container_id, self_network) = if running_in_docker && docker_running {
        detect_self_container_and_network()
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

fn detect_self_container_and_network() -> (Option<String>, Option<String>) {
    let hostname = std::env::var("HOSTNAME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let Some(cid) = hostname else {
        return (None, None);
    };
    let mut cmd = std::process::Command::new("docker");
    cmd.args([
        "inspect",
        "--format",
        "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
        &cid,
    ]);
    hide_std_console(&mut cmd);
    let net = match cmd.output() {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .next()
            .map(ToOwned::to_owned),
        _ => None,
    };
    (Some(cid), net)
}

pub fn detect_docker_execution_context() -> DockerExecutionContext {
    let running_in_docker = Path::new("/.dockerenv").exists();
    let (self_container_id, self_network) = if running_in_docker {
        let (cid, net) = detect_self_container_and_network();
        let env_net = std::env::var("BIBULM_DOCKER_NETWORK")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        (cid, env_net.or(net))
    } else {
        (None, None)
    };
    let hf_cache_host_dir = resolve_host_hf_cache_dir();
    DockerExecutionContext {
        running_in_docker,
        self_container_id,
        self_network,
        hf_cache_host_dir,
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
        .build()?;

    let mut req = client
        .get(VLLM_GITHUB_RELEASES_URL)
        .header("Accept", "application/vnd.github+json");
    if let Some(tok) = github_token.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(tok);
    }

    if let Ok(resp) = req.send().await
        && resp.status().is_success()
        && let Ok(raw) = resp.json::<Vec<GhVllmRelease>>().await
    {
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
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '_' })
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
        && !trimmed.contains("..")
        && trimmed.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '/' | ':' | '.' | '_' | '-' | '@')
        })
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
                .or_else(|| (!a.name.trim().is_empty()).then(|| a.name.trim().to_string()))
        })
        .ok_or_else(|| {
            InstallerError::InvalidCustomPath("Missing Docker image reference on variant".into())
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

    pull_docker_image(&image, &mut on_progress).await?;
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

    let size_bytes = match inspect_docker_image_size(&trimmed).await {
        Some(sz) => sz,
        None => {
            pull_docker_image(&trimmed, |_| {}).await?;
            inspect_docker_image_size(&trimmed).await.unwrap_or(0)
        }
    };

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
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok()
}

/// Builds a full `docker run` launch plan for a vLLM container, handling:
/// - local Safetensors directory mounts vs direct `hf://org/repo` IDs
/// - NVIDIA CUDA (`--gpus`) vs AMD ROCm (`/dev/kfd` & `/dev/dri`)
/// - host-mode (`127.0.0.1:port`) vs Docker-in-Docker sibling container mode (`--network` + `--volumes-from`)
/// - `HF_TOKEN` redaction for CLI previews and logs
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
        return Err(format!("Invalid vLLM Docker image reference: '{clean_image}'"));
    }

    let slug: String = model_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .take(28)
        .collect();
    let short_uid = &Uuid::new_v4().to_string()[..6];
    let container_name = format!("bibulm-vllm-{}-{}", slug.trim_matches('-'), short_uid);

    let is_rocm = backend.to_ascii_lowercase().contains("rocm")
        || clean_image.to_ascii_lowercase().contains("rocm");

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
        if !config.devices.is_empty() && !config.devices.iter().any(|d| d.eq_ignore_ascii_case("all")) {
            docker_args.push("-e".to_string());
            docker_args.push(format!("HIP_VISIBLE_DEVICES={}", config.devices.join(",")));
        } else if let Some(mg) = config.main_gpu {
            docker_args.push("-e".to_string());
            docker_args.push(format!("HIP_VISIBLE_DEVICES={mg}"));
        }
    } else if !config.devices.is_empty() && !config.devices.iter().any(|d| d.eq_ignore_ascii_case("all")) {
        docker_args.push("--gpus".to_string());
        docker_args.push(format!("device={}", config.devices.join(",")));
    } else if config.devices.is_empty()
        && let Some(mg) = config.main_gpu
    {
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
            docker_args.push("-p".to_string());
            docker_args.push(format!("127.0.0.1:{port}:{port}"));
            "127.0.0.1".to_string()
        }
    } else {
        docker_args.push("-p".to_string());
        docker_args.push(format!("127.0.0.1:{port}:{port}"));
        "127.0.0.1".to_string()
    };

    // Mount HF cache so downloaded weights & tokenizers persist across container runs
    if ctx.running_in_docker {
        let cache_vol = std::env::var("BIBULM_VLLM_HF_CACHE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "bibulm_vllm_hf_cache".to_string());
        docker_args.push("-v".to_string());
        docker_args.push(format!("{cache_vol}:/root/.cache/huggingface"));
    } else if let Some(ref cache_dir) = ctx.hf_cache_host_dir {
        let _ = std::fs::create_dir_all(cache_dir);
        let host_cache = strip_windows_verbatim_prefix(cache_dir);
        docker_args.push("-v".to_string());
        docker_args.push(format!("{host_cache}:/root/.cache/huggingface"));
    }

    // Resolve model argument inside container
    let container_model_arg = if let Some(repo) = hf_repo_from_path(&config.model_path) {
        repo
    } else if config.model_path.is_dir() {
        if ctx.running_in_docker {
            if let Some(ref self_cid) = ctx.self_container_id {
                docker_args.push("--volumes-from".to_string());
                docker_args.push(format!("{self_cid}:ro"));
            }
            config.model_path.to_string_lossy().into_owned()
        } else {
            let host_model_dir = strip_windows_verbatim_prefix(&config.model_path);
            docker_args.push("-v".to_string());
            docker_args.push(format!("{host_model_dir}:/models/active:ro"));
            "/models/active".to_string()
        }
    } else if config.model_path.is_file() {
        if ctx.running_in_docker {
            if let Some(ref self_cid) = ctx.self_container_id {
                docker_args.push("--volumes-from".to_string());
                docker_args.push(format!("{self_cid}:ro"));
            }
            config.model_path.to_string_lossy().into_owned()
        } else if let (Some(parent), Some(fname)) = (
            config.model_path.parent(),
            config.model_path.file_name().and_then(|s| s.to_str()),
        ) {
            let host_parent_dir = strip_windows_verbatim_prefix(parent);
            docker_args.push("-v".to_string());
            docker_args.push(format!("{host_parent_dir}:/models/active:ro"));
            format!("/models/active/{fname}")
        } else {
            config.model_path.to_string_lossy().into_owned()
        }
    } else {
        config.model_path.to_string_lossy().into_owned()
    };

    // Optional chat template file mount
    let mut cfg_for_vllm = config.clone();
    if let Some(ref tpl_path) = config.chat_template_file
        && tpl_path.is_file()
        && !ctx.running_in_docker
    {
        let host_tpl = strip_windows_verbatim_prefix(tpl_path);
        docker_args.push("-v".to_string());
        docker_args.push(format!("{host_tpl}:/models/chat_template.jinja:ro"));
        cfg_for_vllm.chat_template_file = Some(PathBuf::from("/models/chat_template.jinja"));
    }

    let mut redacted_docker_args = docker_args.clone();
    if let Some(tok) = hf_token.map(str::trim).filter(|s| !s.is_empty()) {
        docker_args.push("-e".to_string());
        docker_args.push(format!("HF_TOKEN={tok}"));
        redacted_docker_args.push("-e".to_string());
        redacted_docker_args.push("HF_TOKEN=***".to_string());
    }

    let vllm_args = build_vllm_serve_args(&cfg_for_vllm, &container_model_arg, Some(("0.0.0.0", port)));

    docker_args.push(clean_image.to_string());
    docker_args.extend(vllm_args.iter().cloned());

    redacted_docker_args.push(clean_image.to_string());
    redacted_docker_args.extend(vllm_args.iter().cloned());

    Ok(DockerLaunchPlan {
        container_name,
        upstream_host,
        docker_args,
        redacted_docker_args,
        vllm_args,
    })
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

pub fn force_remove_docker_container_sync(container_name: &str) {
    let mut cmd = std::process::Command::new("docker");
    cmd.args(["rm", "-f", container_name])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_std_console(&mut cmd);
    let _ = cmd.status();
}
