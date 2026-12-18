use crate::github::{
    GitHubError, HardwareMatchContext, LlamaRelease, ReleaseAssetInfo, RuntimeBackendVariant,
};
use crate::installer::{InstallProgress, InstallerError};
use bibulm_core::{Database, InstalledRuntimeRecord};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use uuid::Uuid;

pub const STRATA_GITHUB_RELEASES_URL: &str =
    "https://api.github.com/repos/Niko1221/Strata/releases?per_page=15";
pub const STRATA_INSTALL_PS1_URL: &str =
    "https://github.com/Niko1221/Strata/releases/latest/download/install.ps1";
pub const STRATA_INSTALL_SH_URL: &str =
    "https://github.com/Niko1221/Strata/releases/latest/download/install.sh";

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

fn hide_std_console(cmd: &mut StdCommand) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
}

fn hide_tokio_console(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
}

pub fn is_strata_backend(backend: &str) -> bool {
    backend.trim().to_ascii_lowercase().starts_with("strata")
}

pub fn is_strata_executable(path: &Path) -> bool {
    let stem_is_strata = path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| stem.eq_ignore_ascii_case("strata"));
    if stem_is_strata {
        return true;
    }
    let is_server_py = path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("server.py"));
    is_server_py
        && path
            .to_string_lossy()
            .to_ascii_lowercase()
            .contains("strata")
}

pub fn is_strata_runtime(backend: &str, server_exe: &Path) -> bool {
    is_strata_backend(backend) || is_strata_executable(server_exe)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataPrerequisites {
    pub os: String,
    pub arch: String,
    pub os_supported: bool,
    pub cli_found: bool,
    pub cli_path: Option<String>,
    pub cli_version: Option<String>,
    pub gpu_backend_hint: String,
    pub has_supported_gpu: bool,
    pub installer_available: bool,
    pub detail: Option<String>,
}

fn is_strata_engine_kernel_binary(path: &Path) -> bool {
    let norm = path
        .to_string_lossy()
        .to_ascii_lowercase()
        .replace('\\', "/");
    norm.contains("components/engine/")
}

fn resolve_strata_python_entrypoint(exe: &Path) -> Option<(PathBuf, PathBuf)> {
    let is_cmd_or_bat = exe
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
    if !is_cmd_or_bat {
        return None;
    }
    let bin_dir = exe.parent()?;
    let root = bin_dir.parent()?;
    let py = root.join("python").join("python.exe");
    let script = root.join("strata.py");
    if py.is_file() && script.is_file() {
        Some((py, script))
    } else {
        None
    }
}

/// Builds an async `tokio::process::Command` for invoking the Strata CLI across platforms.
///
/// On Windows, when `exe` is `bin\strata.cmd` alongside `<root>\python\python.exe` and
/// `<root>\strata.py`, spawns Python directly to avoid `cmd.exe` quoting quirks.
pub fn build_strata_command(exe: &Path) -> Command {
    let mut cmd = if let Some((py, script)) = resolve_strata_python_entrypoint(exe) {
        let mut c = Command::new(py);
        c.arg(script)
            .env("PYTHONUTF8", "1")
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH");
        c
    } else if cfg!(windows)
        && exe
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"))
    {
        let mut c = Command::new("cmd.exe");
        c.args(["/D", "/C"]).arg(exe);
        c
    } else {
        Command::new(exe)
    };
    hide_tokio_console(&mut cmd);
    cmd
}

/// Builds a synchronous `std::process::Command` for invoking the Strata CLI.
pub fn build_strata_std_command(exe: &Path) -> StdCommand {
    let mut cmd = if let Some((py, script)) = resolve_strata_python_entrypoint(exe) {
        let mut c = StdCommand::new(py);
        c.arg(script)
            .env("PYTHONUTF8", "1")
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH");
        c
    } else if cfg!(windows)
        && exe
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"))
    {
        let mut c = StdCommand::new("cmd.exe");
        c.args(["/D", "/C"]).arg(exe);
        c
    } else {
        StdCommand::new(exe)
    };
    hide_std_console(&mut cmd);
    cmd
}

/// Gracefully stops a detached Strata daemon via `<strata> launch --stop`.
pub async fn stop_strata_server(exe: &Path) {
    let mut cmd = build_strata_command(exe);
    cmd.args(["launch", "--stop"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(10), cmd.status()).await;
}

/// Synchronously stops a detached Strata daemon via `<strata> launch --stop` during supervisor drop.
pub fn stop_strata_server_sync(exe: &Path) {
    let mut cmd = build_strata_std_command(exe);
    cmd.args(["launch", "--stop"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let _ = cmd.status();
}

/// Probes PATH and standard Strata install directories for an existing `strata` CLI binary.
pub fn detect_local_strata_executable() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    // 1. Windows high-priority install paths & fresh User Registry PATH
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
            && !local_app_data.trim().is_empty()
        {
            let local = PathBuf::from(local_app_data.trim());
            let terminal_dir = local.join("Strata").join("terminal");

            let current_bin = terminal_dir.join("current").join("bin");
            for name in ["strata.cmd", "strata.exe", "strata.bat"] {
                candidates.push(current_bin.join(name));
            }

            if let Ok(entries) = fs::read_dir(&terminal_dir) {
                let mut versioned: Vec<(String, PathBuf)> = entries
                    .flatten()
                    .filter_map(|e| {
                        let p = e.path();
                        let name = e.file_name().to_string_lossy().into_owned();
                        if p.is_dir() && !name.eq_ignore_ascii_case("current") {
                            Some((name, p))
                        } else {
                            None
                        }
                    })
                    .collect();
                versioned.sort_by(|a, b| b.0.cmp(&a.0));
                for (_, ver_dir) in versioned {
                    let bin = ver_dir.join("bin");
                    for name in ["strata.cmd", "strata.exe", "strata.bat"] {
                        candidates.push(bin.join(name));
                    }
                }
            }

            let desktop_bin = local
                .join("Programs")
                .join("Strata")
                .join("control")
                .join("bin");
            for name in ["strata.cmd", "strata.exe", "strata.bat"] {
                candidates.push(desktop_bin.join(name));
            }
        }

        // Fresh Windows User Registry PATH (since a running process won't see installer PATH updates)
        let mut reg_cmd = StdCommand::new("powershell.exe");
        reg_cmd
            .args([
                "-NoProfile",
                "-Command",
                "[Environment]::GetEnvironmentVariable('Path', 'User')",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        hide_std_console(&mut reg_cmd);
        if let Ok(out) = reg_cmd.output()
            && out.status.success()
        {
            for dir in String::from_utf8_lossy(&out.stdout).split(';') {
                let trimmed = dir.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let dir_path = PathBuf::from(trimmed);
                for name in ["strata.cmd", "strata.exe", "strata.bat"] {
                    candidates.push(dir_path.join(name));
                }
            }
        }
    }

    // 2. Probe inherited PATH via `where.exe` (Windows) or `which` (Unix)
    let lookup_bin = if cfg!(windows) { "where.exe" } else { "which" };
    let mut cmd = StdCommand::new(lookup_bin);
    cmd.arg("strata")
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hide_std_console(&mut cmd);
    if let Ok(out) = cmd.output()
        && out.status.success()
    {
        let mut where_matches: Vec<PathBuf> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_file() && !is_strata_engine_kernel_binary(p))
            .collect();
        if cfg!(windows) {
            where_matches.sort_by_key(|p| {
                let is_script = p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat")
                });
                u8::from(!is_script)
            });
        }
        candidates.extend(where_matches);
    }

    // 3. Fallback per-user install locations
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
            && !local_app_data.trim().is_empty()
        {
            let base = PathBuf::from(local_app_data.trim()).join("Strata");
            candidates.push(base.join("bin").join("strata.cmd"));
            candidates.push(base.join("bin").join("strata.exe"));
            candidates.push(base.join("strata.cmd"));
            candidates.push(base.join("strata.exe"));
        }
        if let Ok(profile) = std::env::var("USERPROFILE")
            && !profile.trim().is_empty()
        {
            let home = PathBuf::from(profile.trim());
            candidates.push(home.join(".strata").join("bin").join("strata.cmd"));
            candidates.push(home.join(".strata").join("bin").join("strata.exe"));
            candidates.push(home.join(".local").join("bin").join("strata.cmd"));
            candidates.push(home.join(".local").join("bin").join("strata.exe"));
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            let h = PathBuf::from(home.trim());
            candidates.push(h.join(".local").join("bin").join("strata"));
            candidates.push(h.join(".strata").join("bin").join("strata"));
        }
        candidates.push(PathBuf::from("/usr/local/bin/strata"));
        candidates.push(PathBuf::from("/opt/homebrew/bin/strata"));
    }

    candidates
        .into_iter()
        .find(|p| p.is_file() && !is_strata_engine_kernel_binary(p))
}

/// Runs `<exe> --version` and returns the trimmed first non-empty line, if available.
pub fn probe_strata_version(exe: &Path) -> Option<String> {
    if !exe.is_file() {
        return None;
    }
    let mut cmd = build_strata_std_command(exe);
    cmd.arg("--version")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let out = cmd.output().ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|s| s.chars().take(80).collect())
}

fn check_installer_available() -> bool {
    #[cfg(target_os = "windows")]
    {
        let mut cmd = StdCommand::new("powershell.exe");
        cmd.args(["-NoProfile", "-Command", "$PSVersionTable.PSVersion.Major"])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        hide_std_console(&mut cmd);
        cmd.status().is_ok_and(|s| s.success())
    }
    #[cfg(not(target_os = "windows"))]
    {
        let sh_ok = StdCommand::new("sh")
            .args(["-c", "command -v curl >/dev/null 2>&1"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        sh_ok
    }
}

/// Inspects OS/arch, detected local `strata` CLI, GPU acceleration backend hint, and installer readiness.
pub fn check_strata_prerequisites(hw: &HardwareMatchContext) -> StrataPrerequisites {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let os_supported = matches!(
        (os.as_str(), arch.as_str()),
        ("windows", "x86_64") | ("linux", "x86_64") | ("linux", "aarch64") | ("macos", "aarch64")
    );

    let detected_exe = detect_local_strata_executable();
    let cli_found = detected_exe.is_some();
    let cli_version = detected_exe.as_deref().and_then(probe_strata_version);
    let cli_path = detected_exe.map(|p| p.to_string_lossy().into_owned());

    let gpu_backend_hint = if hw.has_nvidia {
        "NVIDIA CUDA".to_string()
    } else if hw.has_amd_gpu {
        "AMD ROCm / HIP".to_string()
    } else if cfg!(target_os = "macos") {
        "Apple Metal".to_string()
    } else if hw.has_intel_gpu {
        "Intel SYCL".to_string()
    } else {
        "CPU / No discrete GPU detected".to_string()
    };
    let has_supported_gpu = hw.has_any_gpu || cfg!(target_os = "macos");
    let installer_available = check_installer_available();

    let detail = if !os_supported {
        Some(format!(
            "Strata CLI prebuilt installers target Windows x64, Linux x64/arm64, and macOS arm64 (current: {os}/{arch})."
        ))
    } else if cli_found {
        Some(format!(
            "Detected local Strata CLI at {}",
            cli_path.as_deref().unwrap_or("strata")
        ))
    } else {
        Some("Install runs the official Strata CLI installer (headless, without desktop GUI) or register an existing strata binary.".to_string())
    };

    StrataPrerequisites {
        os,
        arch,
        os_supported,
        cli_found,
        cli_path,
        cli_version,
        gpu_backend_hint,
        has_supported_gpu,
        installer_available,
        detail,
    }
}

#[derive(Debug, Deserialize)]
struct GhStrataAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

#[derive(Debug, Deserialize)]
struct GhStrataRelease {
    tag_name: String,
    name: Option<String>,
    published_at: Option<String>,
    html_url: String,
    body: Option<String>,
    draft: bool,
    assets: Vec<GhStrataAsset>,
}

/// Fetches official releases from `Niko1221/Strata` on GitHub and surfaces CLI installer variants.
pub async fn fetch_strata_releases(
    github_token: Option<&str>,
    hw: &HardwareMatchContext,
) -> Result<Vec<LlamaRelease>, GitHubError> {
    let client = reqwest::Client::builder()
        .user_agent("BibuLM/0.3 (strata runtime manager)")
        .build()?;

    let mut req = client
        .get(STRATA_GITHUB_RELEASES_URL)
        .header("Accept", "application/vnd.github+json");
    if let Some(tok) = github_token.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(tok);
    }

    let resp = req.send().await?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(GitHubError::ApiStatus {
            status: status.as_u16(),
            body,
        });
    }

    let raw: Vec<GhStrataRelease> = resp.json().await?;
    let prereqs = check_strata_prerequisites(hw);
    let script_name = if cfg!(windows) {
        "install.ps1"
    } else {
        "install.sh"
    };
    let latest_fallback_url = if cfg!(windows) {
        STRATA_INSTALL_PS1_URL
    } else {
        STRATA_INSTALL_SH_URL
    };

    let mut releases = Vec::new();
    let mut is_first_non_draft = true;
    for gh in raw {
        if gh.draft {
            continue;
        }
        let asset_opt = gh
            .assets
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case(script_name))
            .map(|a| ReleaseAssetInfo {
                name: a.name.clone(),
                download_url: a.browser_download_url.clone(),
                size_bytes: a.size,
            })
            .or_else(|| {
                if is_first_non_draft {
                    Some(ReleaseAssetInfo {
                        name: script_name.to_string(),
                        download_url: latest_fallback_url.to_string(),
                        size_bytes: 0,
                    })
                } else {
                    None
                }
            });
        is_first_non_draft = false;

        let Some(asset) = asset_opt else {
            continue;
        };

        let plat_label = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("windows", _) => "Windows x64",
            ("linux", "aarch64") => "Linux ARM64",
            ("linux", _) => "Linux x64",
            ("macos", "aarch64") => "macOS arm64",
            _ => "Current OS",
        };
        let variant = RuntimeBackendVariant {
            id: format!("strata-{}-cli", gh.tag_name),
            tag: gh.tag_name.clone(),
            engine: "strata".to_string(),
            backend: "strata-cli".to_string(),
            display_name: format!("Strata CLI ({plat_label}, headless)"),
            description: format!(
                "Official Strata MoE inference CLI ({}) — headless engine without Strata Desktop UI",
                prereqs.gpu_backend_hint
            ),
            cuda_version: None,
            total_size_bytes: asset.size_bytes,
            assets: vec![asset],
            compatible: prereqs.os_supported,
            recommended: prereqs.os_supported && prereqs.has_supported_gpu,
        };

        releases.push(LlamaRelease {
            name: gh
                .name
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| gh.tag_name.clone()),
            tag_name: gh.tag_name,
            engine: "strata".to_string(),
            published_at: gh.published_at.unwrap_or_default(),
            html_url: gh.html_url,
            release_notes: gh.body.unwrap_or_default(),
            variants: vec![variant],
        });
    }

    Ok(releases)
}

/// Downloads and runs the official Strata CLI installer script headlessly, then registers the detected `strata` CLI.
pub async fn install_strata_variant<F>(
    db: &Database,
    runtimes_dir: &Path,
    variant: &RuntimeBackendVariant,
    release_notes: Option<String>,
    github_token: Option<&str>,
    mut on_progress: F,
) -> Result<InstalledRuntimeRecord, InstallerError>
where
    F: FnMut(InstallProgress) + Send,
{
    let asset = variant.assets.first().ok_or_else(|| {
        InstallerError::InvalidCustomPath("Strata variant has no installer asset".into())
    })?;

    fs::create_dir_all(runtimes_dir)?;
    let temp_dir = runtimes_dir.join(format!(".tmp-strata-{}", Uuid::new_v4()));
    fs::create_dir_all(&temp_dir)?;

    let total_bytes = asset.size_bytes.max(1);
    on_progress(InstallProgress {
        downloaded_bytes: 0,
        total_bytes,
        stage: format!("Downloading {}", asset.name),
    });

    let client = reqwest::Client::builder()
        .user_agent("BibuLM/0.3 (strata runtime installer)")
        .build()?;
    let mut req = client.get(&asset.download_url);
    if let Some(tok) = github_token.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            let _ = fs::remove_dir_all(&temp_dir);
            return Err(e.into());
        }
    };
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let _ = fs::remove_dir_all(&temp_dir);
        return Err(InstallerError::HttpStatus(code, asset.name.clone()));
    }

    let script_path = temp_dir.join(&asset.name);
    let dl_res: Result<(), InstallerError> = async {
        let mut file = tokio::fs::File::create(&script_path).await?;
        let mut stream = resp.bytes_stream();
        let mut downloaded = 0u64;
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            file.write_all(&bytes).await?;
            downloaded = downloaded.saturating_add(bytes.len() as u64);
            on_progress(InstallProgress {
                downloaded_bytes: downloaded.min(total_bytes),
                total_bytes,
                stage: format!("Downloading {}", asset.name),
            });
        }
        file.flush().await?;
        Ok(())
    }
    .await;

    if let Err(e) = dl_res {
        let _ = fs::remove_dir_all(&temp_dir);
        return Err(e);
    }

    on_progress(InstallProgress {
        downloaded_bytes: total_bytes,
        total_bytes,
        stage: "Running official Strata CLI installer (headless, no GUI)...".to_string(),
    });

    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("powershell.exe");
        c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
            .arg(&script_path);
        c
    } else {
        let mut c = Command::new("sh");
        c.arg(&script_path);
        c
    };
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    hide_tokio_console(&mut cmd);

    let output = tokio::time::timeout(std::time::Duration::from_secs(300), cmd.output())
        .await
        .map_err(|_| {
            let _ = fs::remove_dir_all(&temp_dir);
            InstallerError::InvalidCustomPath(
                "Strata CLI installer timed out after 5 minutes".into(),
            )
        })?
        .map_err(|e| {
            let _ = fs::remove_dir_all(&temp_dir);
            InstallerError::InvalidCustomPath(format!("Failed to run Strata installer: {e}"))
        })?;

    let _ = fs::remove_dir_all(&temp_dir);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let combined = if stderr.trim().is_empty() {
            stdout.as_ref()
        } else {
            stderr.as_ref()
        };
        let tail: String = combined
            .chars()
            .rev()
            .take(600)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        return Err(InstallerError::InvalidCustomPath(format!(
            "Strata CLI installer failed (status {:?}): {}",
            output.status.code(),
            tail.trim()
        )));
    }

    let server_exe = tokio::task::spawn_blocking(detect_local_strata_executable)
        .await
        .map_err(|e| InstallerError::InvalidCustomPath(e.to_string()))?
        .ok_or_else(|| {
            InstallerError::InvalidCustomPath(
                "Strata installer completed but `strata` CLI executable could not be located on PATH, %LOCALAPPDATA%\\Strata\\terminal\\current\\bin\\strata.cmd, or %LOCALAPPDATA%\\Strata."
                    .into(),
            )
        })?;

    let install_dir = server_exe
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| runtimes_dir.to_path_buf());
    let size_bytes = fs::metadata(&server_exe).map(|m| m.len()).unwrap_or(0);
    let exe_str = server_exe.to_string_lossy().into_owned();

    let record = InstalledRuntimeRecord {
        id: variant.id.clone(),
        tag: variant.tag.clone(),
        backend: variant.backend.clone(),
        display_name: variant.display_name.clone(),
        install_dir: install_dir.to_string_lossy().into_owned(),
        server_exe: exe_str.clone(),
        bench_exe: Some(exe_str),
        is_custom: false,
        installed_at: bibulm_core::utc_now_rfc3339(),
        release_notes,
        size_bytes,
    };

    db.upsert_runtime(&record)?;
    on_progress(InstallProgress {
        downloaded_bytes: total_bytes,
        total_bytes,
        stage: "Installed".to_string(),
    });
    Ok(record)
}

/// Detects an already-installed local `strata` CLI and registers it in SQLite without reinstalling.
pub fn register_detected_strata_runtime(
    db: &Database,
) -> Result<InstalledRuntimeRecord, InstallerError> {
    let server_exe = detect_local_strata_executable().ok_or_else(|| {
        InstallerError::InvalidCustomPath(
            "No local `strata` CLI executable found on PATH or standard install directories."
                .into(),
        )
    })?;
    let version = probe_strata_version(&server_exe).unwrap_or_else(|| "local".to_string());
    let install_dir = server_exe
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let size_bytes = fs::metadata(&server_exe).map(|m| m.len()).unwrap_or(0);
    let exe_str = server_exe.to_string_lossy().into_owned();

    let record = InstalledRuntimeRecord {
        id: "strata-local-cli".to_string(),
        tag: version,
        backend: "strata-cli".to_string(),
        display_name: "Strata CLI (Detected)".to_string(),
        install_dir: install_dir.to_string_lossy().into_owned(),
        server_exe: exe_str.clone(),
        bench_exe: Some(exe_str),
        is_custom: true,
        installed_at: bibulm_core::utc_now_rfc3339(),
        release_notes: None,
        size_bytes,
    };
    db.upsert_runtime(&record)?;
    Ok(record)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataLaunchTarget {
    pub model_path: PathBuf,
    pub model_size: Option<String>,
    pub family: Option<String>,
}

fn strip_shard_suffix(stem: &str) -> &str {
    if let Some((left, right)) = stem
        .rsplit_once("-of-")
        .or_else(|| stem.rsplit_once("-OF-"))
        && !right.is_empty()
        && right.bytes().all(|b| b.is_ascii_digit())
        && let Some((base, shard_idx)) = left.rsplit_once('-')
        && !shard_idx.is_empty()
        && shard_idx.bytes().all(|b| b.is_ascii_digit())
    {
        return base;
    }
    stem
}

/// Infers Strata's `--model` size selector (and `--family` when needed) from a GGUF path or model name.
pub fn infer_strata_model_and_family(path: &Path) -> (Option<String>, Option<String>) {
    let raw_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .or_else(|| path.to_str())
        .unwrap_or("")
        .trim();
    let cleaned = strip_shard_suffix(raw_stem);
    let lower = cleaned.to_ascii_lowercase();

    const FAMILY_PREFIXES: &[(&str, Option<&str>)] = &[
        ("qwen4-35b-a3b-", Some("qwen4-35b-a3b")),
        ("qwen3.8-flash-next-", None),
        ("qwen38-flash-next-", None),
        ("qwen3.6-35b-a3b-", None),
        ("qwen3.5-35b-a3b-", None),
        ("qwen3-30b-a3b-", None),
        ("qwen3-235b-a22b-", None),
        ("inkling-2-mini-", None),
        ("ornith-1.5-35b-a3b-", None),
        ("hy4-flash-", None),
    ];

    for &(prefix, family) in FAMILY_PREFIXES {
        if lower.starts_with(prefix) {
            let size = cleaned[prefix.len()..].trim();
            if !size.is_empty() {
                return (Some(size.to_string()), family.map(str::to_string));
            }
        }
    }

    (None, None)
}

fn norm_path_str(p: &Path) -> String {
    let s = p.to_string_lossy().trim().replace('\\', "/");
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

fn strata_install_profiles_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
            && !local_app_data.trim().is_empty()
        {
            dirs.push(
                PathBuf::from(local_app_data.trim())
                    .join("Strata")
                    .join("install"),
            );
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            let h = PathBuf::from(home.trim());
            dirs.push(
                h.join(".local")
                    .join("share")
                    .join("strata")
                    .join("install"),
            );
            dirs.push(h.join(".strata").join("install"));
        }
    }
    dirs
}

fn match_strata_install_profile(model_path: &Path) -> Option<(PathBuf, Option<String>)> {
    let target_norm = norm_path_str(model_path);
    for dir in strata_install_profiles_dirs() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with("strata-") || !name.ends_with(".json") || !p.is_file() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&p) else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            let matched = val
                .get("own_gguf_files")
                .and_then(|v| v.as_object())
                .is_some_and(|obj| {
                    obj.values()
                        .filter_map(|v| v.as_str())
                        .any(|s| norm_path_str(Path::new(s)) == target_norm)
                });
            if !matched {
                continue;
            }
            let own_dir = val
                .get("own_gguf_dir")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .filter(|d| d.is_dir())
                .or_else(|| model_path.parent().map(Path::to_path_buf))?;
            let model_name = val
                .get("model_name")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            return Some((own_dir, model_name));
        }
    }
    None
}

fn is_missing_numbered_shard2(model_path: &Path) -> bool {
    let Some(file_name) = model_path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = file_name.to_ascii_lowercase();
    let Some(idx) = lower.find("-00001-of-") else {
        return false;
    };
    let Some(parent) = model_path.parent() else {
        return false;
    };
    let mut shard2_name = String::with_capacity(file_name.len());
    shard2_name.push_str(&file_name[..idx]);
    shard2_name.push_str("-00002-of-");
    shard2_name.push_str(&file_name[idx + "-00001-of-".len()..]);
    !parent.join(shard2_name).is_file()
}

/// Resolves the `--model-path` (plus optional `--model` and `--family`) that `strata launch` expects
/// for both single-file GGUFs and split PLE/ngram layouts (such as Qwen4-35B-A3B).
pub fn resolve_strata_launch_target(
    model_path: &Path,
    ple_path: Option<&Path>,
) -> StrataLaunchTarget {
    if let Some((own_dir, profile_model_name)) = match_strata_install_profile(model_path) {
        let (mut model_size, mut family) = infer_strata_model_and_family(model_path);
        if model_size.is_none()
            && let Some(ref mname) = profile_model_name
        {
            let (ms, fam) = infer_strata_model_and_family(Path::new(mname));
            model_size = ms;
            if family.is_none() {
                family = fam;
            }
        }
        return StrataLaunchTarget {
            model_path: own_dir,
            model_size,
            family,
        };
    }

    let has_ple = ple_path.is_some_and(|p| !p.as_os_str().is_empty());
    let missing_shard2 = is_missing_numbered_shard2(model_path);
    if (has_ple || missing_shard2)
        && let Some(parent) = model_path.parent().filter(|p| !p.as_os_str().is_empty())
    {
        let (model_size, family) = infer_strata_model_and_family(model_path);
        if model_size.is_some() {
            return StrataLaunchTarget {
                model_path: parent.to_path_buf(),
                model_size,
                family,
            };
        }
    }

    StrataLaunchTarget {
        model_path: model_path.to_path_buf(),
        model_size: None,
        family: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_engine_kernel_binary_and_resolves_python_entrypoint() {
        let kernel = Path::new(
            r"C:\Users\dev\AppData\Local\Strata\components\engine\0.1.84-windows-x86_64-cuda-cuda13\strata.exe",
        );
        let cli = Path::new(r"C:\Users\dev\AppData\Local\Strata\terminal\current\bin\strata.cmd");
        assert!(is_strata_engine_kernel_binary(kernel));
        assert!(!is_strata_engine_kernel_binary(cli));

        let tmp = std::env::temp_dir().join(format!("bibulm_strata_py_{}", Uuid::new_v4()));
        let bin_dir = tmp.join("bin");
        let py_dir = tmp.join("python");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&py_dir).unwrap();
        let cmd_path = bin_dir.join("strata.cmd");
        let py_exe = py_dir.join("python.exe");
        let py_script = tmp.join("strata.py");
        fs::write(&cmd_path, b"@echo off\n").unwrap();
        fs::write(&py_exe, b"").unwrap();
        fs::write(&py_script, b"print('strata')\n").unwrap();

        let resolved = resolve_strata_python_entrypoint(&cmd_path).expect("python entrypoint");
        assert_eq!(resolved.0, py_exe);
        assert_eq!(resolved.1, py_script);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolves_strata_launch_target_for_ple_split_and_single_gguf() {
        let qwen4_shard = Path::new(
            "C:/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        );
        let qwen4_ple = Path::new(
            "C:/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-ngram-BF16.gguf",
        );
        let (size, family) = infer_strata_model_and_family(qwen4_shard);
        assert_eq!(size.as_deref(), Some("GSQ-RCO-IQ3_XXS"));
        assert_eq!(family.as_deref(), Some("qwen4-35b-a3b"));

        let target = resolve_strata_launch_target(qwen4_shard, Some(qwen4_ple));
        assert_eq!(
            target.model_path,
            PathBuf::from("C:/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")
        );
        assert_eq!(target.model_size.as_deref(), Some("GSQ-RCO-IQ3_XXS"));
        assert_eq!(target.family.as_deref(), Some("qwen4-35b-a3b"));

        let single = Path::new("C:/models/Qwen3.8-Flash-Next-IQ3_S.gguf");
        let single_target = resolve_strata_launch_target(single, None);
        assert_eq!(single_target.model_path, single);
        assert_eq!(single_target.model_size, None);
        assert_eq!(single_target.family, None);
    }
}
