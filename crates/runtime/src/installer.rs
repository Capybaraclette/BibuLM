use crate::github::{HardwareMatchContext, RuntimeBackendVariant};
use bibulm_core::{Database, DbError, InstalledRuntimeRecord};
use flate2::read::GzDecoder;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};
use tar::Archive;
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use uuid::Uuid;
use zip::ZipArchive;

#[derive(Debug, Error)]
pub enum InstallerError {
    #[error("HTTP download failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("Zip extraction error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("Database error: {0}")]
    Db(#[from] DbError),
    #[error("HTTP status {0} downloading {1}")]
    HttpStatus(u16, String),
    #[error("Installed archive did not contain llama-server or basalt executable")]
    ServerBinaryNotFound,
    #[error("Invalid custom runtime executable path: {0}")]
    InvalidCustomPath(String),
}

#[derive(Debug, Clone)]
pub struct InstallProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub stage: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltPrerequisites {
    pub os: String,
    pub arch: String,
    pub os_supported: bool,
    pub gpu_supported: bool,
    pub gpu_sm_label: Option<String>,
    pub cuda_driver_version: Option<String>,
    pub cuda_driver_ok: bool,
    pub cuda13_runtime_found: bool,
    pub cuda13_runtime_source: Option<String>,
    pub python_found: bool,
    pub python_version: Option<String>,
    pub python_ok: bool,
    pub venv_ready: bool,
}

/// Checks host OS/arch, Blackwell `sm_120`/`sm_121` GPU, CUDA 13 driver + runtime DLLs/libs,
/// Python 3.12+, and `.venv` readiness for Basalt.
pub fn check_basalt_prerequisites(
    runtimes_dir: &Path,
    hw: &HardwareMatchContext,
) -> BasaltPrerequisites {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let os_supported =
        matches!(os.as_str(), "windows" | "linux") && matches!(arch.as_str(), "x86_64" | "aarch64");

    let gpu_supported = hw.has_blackwell_sm12x();
    let gpu_sm_label = match (hw.nvidia_sm_major, hw.nvidia_sm_minor) {
        (Some(maj), Some(min)) => Some(format!("sm_{maj}{min}")),
        _ => None,
    };

    let cuda_driver_version = hw.nvidia_cuda_major.map(|maj| match hw.nvidia_cuda_minor {
        Some(min) => format!("{maj}.{min}"),
        None => format!("{maj}"),
    });
    let cuda_driver_ok = hw.nvidia_cuda_major.is_some_and(|maj| maj >= 13);

    let cuda13_runtime_source = detect_cuda13_runtime_source(runtimes_dir);
    let cuda13_runtime_found = cuda13_runtime_source.is_some();

    let probed_py = probe_highest_python();
    let (python_found, python_version, python_ok) = match probed_py {
        Some((_, _, (maj, min, patch))) => (
            true,
            Some(format!("{maj}.{min}.{patch}")),
            (maj, min) >= (3, 12),
        ),
        None => (false, None, false),
    };

    let venv_ready = has_ready_basalt_venv(runtimes_dir);

    BasaltPrerequisites {
        os,
        arch,
        os_supported,
        gpu_supported,
        gpu_sm_label,
        cuda_driver_version,
        cuda_driver_ok,
        cuda13_runtime_found,
        cuda13_runtime_source,
        python_found,
        python_version,
        python_ok,
        venv_ready,
    }
}

fn dir_contains_cuda13_lib(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if cfg!(windows) {
            name.starts_with("cudart64_13") && name.ends_with(".dll")
        } else {
            name.starts_with("libcudart.so.13")
        }
    })
}

fn detect_cuda13_runtime_source(runtimes_dir: &Path) -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        let arch_sub = if std::env::consts::ARCH == "aarch64" {
            "arm64"
        } else {
            "x64"
        };
        if let Ok(cuda_path) = std::env::var("CUDA_PATH")
            && !cuda_path.trim().is_empty()
        {
            let root = PathBuf::from(cuda_path.trim());
            for sub in [root.join("bin").join(arch_sub), root.join("bin")] {
                if dir_contains_cuda13_lib(&sub) {
                    return Some(sub.display().to_string());
                }
            }
        }
        let prog_files =
            std::env::var("ProgramFiles").unwrap_or_else(|_| r"C:\Program Files".to_string());
        let toolkit_root = PathBuf::from(prog_files)
            .join("NVIDIA GPU Computing Toolkit")
            .join("CUDA");
        if let Ok(entries) = fs::read_dir(&toolkit_root) {
            let mut v13: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|s| s.to_str())
                            .is_some_and(|n| n.starts_with("v13."))
                })
                .collect();
            v13.sort();
            v13.reverse();
            for dir in v13 {
                for sub in [dir.join("bin").join(arch_sub), dir.join("bin")] {
                    if dir_contains_cuda13_lib(&sub) {
                        return Some(sub.display().to_string());
                    }
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        for var in ["CUDA_HOME", "CUDA_PATH"] {
            if let Ok(val) = std::env::var(var)
                && !val.trim().is_empty()
            {
                let p = PathBuf::from(val.trim()).join("lib64");
                if dir_contains_cuda13_lib(&p) {
                    return Some(p.display().to_string());
                }
            }
        }
        if let Ok(ld) = std::env::var("LD_LIBRARY_PATH") {
            for p in std::env::split_paths(&ld) {
                if dir_contains_cuda13_lib(&p) {
                    return Some(p.display().to_string());
                }
            }
        }
        for fixed in [
            "/usr/local/cuda/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib64",
        ] {
            let p = Path::new(fixed);
            if dir_contains_cuda13_lib(p) {
                return Some(fixed.to_string());
            }
        }
        if let Ok(entries) = fs::read_dir("/usr/local") {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("cuda-13"))
                {
                    let lib64 = p.join("lib64");
                    if dir_contains_cuda13_lib(&lib64) {
                        return Some(lib64.display().to_string());
                    }
                }
            }
        }
    }

    // Sibling llama.cpp CUDA 13 runtime directory managed by BibuLM
    if let Ok(entries) = fs::read_dir(runtimes_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.contains("cuda-13"))
                && dir_contains_cuda13_lib(&p)
            {
                return Some(format!("BibuLM runtime: {}", p.display()));
            }
        }
    }

    if let Some(path_env) = std::env::var_os("PATH") {
        for p in std::env::split_paths(&path_env) {
            if dir_contains_cuda13_lib(&p) {
                return Some(p.display().to_string());
            }
        }
    }

    None
}

fn has_ready_basalt_venv(runtimes_dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(runtimes_dir) else {
        return false;
    };
    let venv_py_rel: &[&str] = if cfg!(windows) {
        &[".venv", "Scripts", "python.exe"]
    } else {
        &[".venv", "bin", "python"]
    };
    let has_venv = |dir: &Path| {
        let mut p = dir.to_path_buf();
        for seg in venv_py_rel {
            p.push(seg);
        }
        p.is_file()
    };

    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !name.contains("basalt") {
            continue;
        }
        if has_venv(&p) {
            return true;
        }
        if let Ok(sub_entries) = fs::read_dir(&p) {
            for sub in sub_entries.flatten() {
                if sub.path().is_dir() && has_venv(&sub.path()) {
                    return true;
                }
            }
        }
    }
    false
}

/// Downloads all zip archives in `variant` (e.g. main binary + companion `cudart` DLLs),
/// extracts them into `<runtimes_dir>/<variant.id>/`, locates `llama-server.exe` & `llama-bench.exe`,
/// and registers the runtime in SQLite.
pub async fn install_runtime_variant<F>(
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
    if crate::vllm_docker::is_vllm_backend(&variant.backend) {
        return crate::vllm_docker::install_vllm_variant(db, variant, release_notes, on_progress)
            .await;
    }
    if crate::strata::is_strata_backend(&variant.backend) {
        return crate::strata::install_strata_variant(
            db,
            runtimes_dir,
            variant,
            release_notes,
            github_token,
            on_progress,
        )
        .await;
    }
    fs::create_dir_all(runtimes_dir)?;
    let install_dir = runtimes_dir.join(sanitize_folder_name(&variant.id));
    fs::create_dir_all(&install_dir)?;

    let temp_dir = runtimes_dir.join(format!(".tmp-{}", Uuid::new_v4()));
    fs::create_dir_all(&temp_dir)?;

    let client = reqwest::Client::builder()
        .user_agent("BibuLM/0.3 (llama.cpp runtime installer)")
        .build()?;

    let total_bytes = variant.total_size_bytes.max(1);
    let mut cumulative_downloaded: u64 = 0;
    let mut downloaded_zips = Vec::new();

    let download_result: Result<(), InstallerError> = async {
        for asset in &variant.assets {
            on_progress(InstallProgress {
                downloaded_bytes: cumulative_downloaded,
                total_bytes,
                stage: format!("Downloading {}", asset.name),
            });

            let mut req = client.get(&asset.download_url);
            if let Some(tok) = github_token.map(str::trim).filter(|s| !s.is_empty()) {
                req = req.bearer_auth(tok);
            }
            let resp = req.send().await?;
            if !resp.status().is_success() {
                return Err(InstallerError::HttpStatus(
                    resp.status().as_u16(),
                    asset.name.clone(),
                ));
            }

            let archive_path = temp_dir.join(&asset.name);
            let mut file = tokio::fs::File::create(&archive_path).await?;
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let bytes = chunk?;
                file.write_all(&bytes).await?;
                cumulative_downloaded = cumulative_downloaded.saturating_add(bytes.len() as u64);
                on_progress(InstallProgress {
                    downloaded_bytes: cumulative_downloaded.min(total_bytes),
                    total_bytes,
                    stage: format!("Downloading {}", asset.name),
                });
            }
            file.flush().await?;
            downloaded_zips.push(archive_path);
        }
        Ok(())
    }
    .await;

    if let Err(e) = download_result {
        let _ = fs::remove_dir_all(&temp_dir);
        return Err(e);
    }

    on_progress(InstallProgress {
        downloaded_bytes: total_bytes,
        total_bytes,
        stage: "Extracting binaries & shared libraries...".to_string(),
    });

    // Extract every downloaded archive off the async executor thread.
    let install_dir_clone = install_dir.clone();
    let temp_dir_clone = temp_dir.clone();
    let extract_res = tokio::task::spawn_blocking(move || -> Result<(), InstallerError> {
        for archive_path in &downloaded_zips {
            extract_archive_safely(archive_path, &install_dir_clone)?;
        }
        let _ = fs::remove_dir_all(&temp_dir_clone);
        Ok(())
    })
    .await
    .map_err(|e| io::Error::other(e.to_string()))?;

    let _ = fs::remove_dir_all(&temp_dir);
    extract_res?;

    let is_basalt = crate::github::is_basalt_backend(&variant.backend);
    let server_candidates: &[&str] = if is_basalt {
        &["basalt.exe", "basalt"]
    } else {
        &["llama-server.exe", "llama-server"]
    };
    let bench_candidates: &[&str] = if is_basalt {
        &["basalt-bench.exe", "basalt-bench"]
    } else {
        &["llama-bench.exe", "llama-bench"]
    };

    let server_exe = find_executable(&install_dir, server_candidates)
        .ok_or(InstallerError::ServerBinaryNotFound)?;
    let bench_exe = find_executable(&install_dir, bench_candidates);

    // If llama-server was inside a nested folder while companion libs extracted to root, copy them alongside.
    if let Some(server_dir) = server_exe.parent()
        && server_dir != install_dir
    {
        copy_sibling_dlls(&install_dir, server_dir);
    }

    ensure_executable_permissions(&server_exe);
    if let Some(ref b) = bench_exe {
        ensure_executable_permissions(b);
    }
    if is_basalt {
        for extra in [
            "basalt-vision.exe",
            "basalt-vision",
            "basalt-device.exe",
            "basalt-device",
        ] {
            if let Some(p) = find_executable(&install_dir, &[extra]) {
                ensure_executable_permissions(&p);
            }
        }
        on_progress(InstallProgress {
            downloaded_bytes: total_bytes,
            total_bytes,
            stage: "Setting up Python 3.12+ environment (.venv)...".to_string(),
        });
        let root_for_venv = find_file_named(&install_dir, "requirements.txt")
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| install_dir.clone());
        let _ = tokio::task::spawn_blocking(move || {
            setup_basalt_python_venv(&root_for_venv);
        })
        .await;
    }
    clear_macos_quarantine(&install_dir, true);

    let size_bytes = dir_size_bytes(&install_dir);
    let record = InstalledRuntimeRecord {
        id: variant.id.clone(),
        tag: variant.tag.clone(),
        backend: variant.backend.clone(),
        display_name: variant.display_name.clone(),
        install_dir: install_dir.to_string_lossy().into_owned(),
        server_exe: server_exe.to_string_lossy().into_owned(),
        bench_exe: bench_exe.map(|p| p.to_string_lossy().into_owned()),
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

/// Registers a user-provided local `llama-server`, `basalt`, or `strata` binary (or folder containing it).
pub fn register_custom_runtime(
    db: &Database,
    display_name: String,
    path: &Path,
) -> Result<InstalledRuntimeRecord, InstallerError> {
    let server_exe = if path.is_file() {
        path.to_path_buf()
    } else if path.is_dir() {
        find_executable(
            path,
            &[
                "llama-server.exe",
                "llama-server",
                "basalt.exe",
                "basalt",
                "strata.exe",
                "strata.cmd",
                "strata.bat",
                "strata",
            ],
        )
        .ok_or_else(|| {
            InstallerError::InvalidCustomPath(format!(
                "No llama-server, basalt, or strata executable found in {}",
                path.display()
            ))
        })?
    } else {
        return Err(InstallerError::InvalidCustomPath(
            path.to_string_lossy().into_owned(),
        ));
    };

    let is_basalt = crate::github::is_basalt_executable(&server_exe);
    let is_strata = !is_basalt && crate::strata::is_strata_executable(&server_exe);
    let install_dir = server_exe
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    ensure_executable_permissions(&server_exe);
    clear_macos_quarantine(&server_exe, false);
    let bench_exe = if is_strata {
        Some(server_exe.to_string_lossy().into_owned())
    } else {
        let bench_candidates: &[&str] = if is_basalt {
            &["basalt-bench.exe", "basalt-bench"]
        } else {
            &["llama-bench.exe", "llama-bench"]
        };
        find_executable(&install_dir, bench_candidates).map(|p| {
            ensure_executable_permissions(&p);
            clear_macos_quarantine(&p, false);
            p.to_string_lossy().into_owned()
        })
    };
    clear_macos_quarantine_dylibs(&install_dir);
    let id = format!(
        "{}-{}",
        if is_basalt {
            "basalt-custom"
        } else if is_strata {
            "strata-custom"
        } else {
            "custom"
        },
        &Uuid::new_v4().to_string()[..8]
    );

    let record = InstalledRuntimeRecord {
        id,
        tag: "custom".to_string(),
        backend: if is_basalt {
            "basalt-custom".to_string()
        } else if is_strata {
            "strata-custom".to_string()
        } else {
            "custom".to_string()
        },
        display_name: if display_name.trim().is_empty() {
            format!(
                "{} ({})",
                if is_basalt {
                    "Custom Basalt"
                } else if is_strata {
                    "Custom Strata"
                } else {
                    "Custom"
                },
                install_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("local")
            )
        } else {
            display_name.trim().to_string()
        },
        install_dir: install_dir.to_string_lossy().into_owned(),
        server_exe: server_exe.to_string_lossy().into_owned(),
        bench_exe,
        is_custom: true,
        installed_at: bibulm_core::utc_now_rfc3339(),
        release_notes: None,
        size_bytes: fs::metadata(&server_exe).map(|m| m.len()).unwrap_or(0),
    };
    db.upsert_runtime(&record)?;
    Ok(record)
}

/// Resolves `llama-bench` / `basalt-bench` / `strata` executable path for an installed runtime record, falling back to
/// scanning `install_dir` / `server_exe` parent for runtimes installed before `bench_exe` discovery.
pub fn resolve_bench_exe(rec: &InstalledRuntimeRecord) -> Option<PathBuf> {
    if crate::vllm_docker::is_vllm_runtime(&rec.backend, Path::new(&rec.server_exe))
        || crate::strata::is_strata_runtime(&rec.backend, Path::new(&rec.server_exe))
    {
        return Some(PathBuf::from(&rec.server_exe));
    }
    if let Some(ref b) = rec.bench_exe {
        let p = PathBuf::from(b);
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates: &[&str] =
        if crate::github::is_basalt_runtime(&rec.backend, Path::new(&rec.server_exe)) {
            &["basalt-bench.exe", "basalt-bench"]
        } else {
            &["llama-bench.exe", "llama-bench"]
        };
    if let Some(parent) = Path::new(&rec.server_exe).parent()
        && let Some(found) = find_executable(parent, candidates)
    {
        return Some(found);
    }
    let dir = Path::new(&rec.install_dir);
    if dir.is_dir() {
        return find_executable(dir, candidates);
    }
    None
}

/// Selects the best installed runtime matching `model_path` (`.basalt` -> Basalt, `.gguf` -> llama.cpp).
pub fn select_runtime_for_model<'a>(
    runtimes: &'a [InstalledRuntimeRecord],
    explicit_id: Option<&str>,
    active_id: Option<&str>,
    model_path: &Path,
) -> Result<&'a InstalledRuntimeRecord, String> {
    select_runtime_for_model_with_engine(runtimes, explicit_id, active_id, model_path, None)
}

/// Selects the best installed runtime matching `model_path` and optional `preferred_engine`
/// (`"strata"` vs `"llama.cpp"` for `.gguf`, `.basalt` -> Basalt, dir/`hf://` -> vLLM).
pub fn select_runtime_for_model_with_engine<'a>(
    runtimes: &'a [InstalledRuntimeRecord],
    explicit_id: Option<&str>,
    active_id: Option<&str>,
    model_path: &Path,
    preferred_engine: Option<&str>,
) -> Result<&'a InstalledRuntimeRecord, String> {
    if let Some(id) = explicit_id
        && let Some(rt) = runtimes.iter().find(|r| r.id == id)
    {
        return Ok(rt);
    }

    let model_is_basalt = model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("basalt"));
    let model_is_vllm = crate::vllm_docker::is_hf_repo_path(model_path) || model_path.is_dir();
    let wants_strata = !model_is_basalt
        && !model_is_vllm
        && preferred_engine
            .map(str::trim)
            .is_some_and(|e| e.eq_ignore_ascii_case("strata"));

    let matching: Vec<&InstalledRuntimeRecord> = runtimes
        .iter()
        .filter(|r| {
            let is_b = crate::github::is_basalt_runtime(&r.backend, Path::new(&r.server_exe));
            let is_v = crate::vllm_docker::is_vllm_runtime(&r.backend, Path::new(&r.server_exe));
            let is_s = !is_b
                && !is_v
                && crate::strata::is_strata_runtime(&r.backend, Path::new(&r.server_exe));
            if model_is_basalt {
                is_b
            } else if model_is_vllm {
                is_v
            } else if wants_strata {
                is_s
            } else {
                !is_b && !is_v && !is_s
            }
        })
        .collect();

    if let Some(id) = active_id
        && let Some(rt) = matching.iter().copied().find(|r| r.id == id)
    {
        return Ok(rt);
    }
    if let Some(rt) = matching.into_iter().next() {
        return Ok(rt);
    }

    if model_is_basalt {
        Err("No Basalt runtime installed. Open the Runtime tab to install Basalt (recommended for NVIDIA Blackwell sm120/121 GPUs) or add a custom basalt binary.".to_string())
    } else if model_is_vllm {
        Err("No vLLM (Docker) runtime installed. Open the Runtime tab -> vLLM (Docker) and pull an official vllm/vllm-openai image.".to_string())
    } else if wants_strata {
        Err("No Strata runtime installed. Open the Runtime tab -> Strata to install or detect the Strata CLI.".to_string())
    } else {
        Err("No llama.cpp runtime installed. Open the Runtime tab to download an official ggml-org/llama.cpp build or add a custom llama-server binary.".to_string())
    }
}

/// Normalizes a runtime backend identifier to its runtime family so versioned backends
/// (e.g. `cuda-12.4` and `cuda-13.1`, or `cpu-avx2` and `cpu`) count as the same runtime.
pub fn runtime_family(backend: &str) -> &str {
    let b = backend.trim();
    if b.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("basalt")) {
        "basalt"
    } else if crate::vllm_docker::is_vllm_backend(b) {
        "vllm"
    } else if crate::strata::is_strata_backend(b) {
        "strata"
    } else if b.eq_ignore_ascii_case("cuda")
        || b.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("cuda-"))
    {
        "cuda"
    } else if b.eq_ignore_ascii_case("cpu")
        || b.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("cpu-"))
    {
        "cpu"
    } else {
        b
    }
}

/// Removes older managed runtimes in the same runtime family as `installed`, keeping at most
/// `keep_old` previous builds alongside `installed` (and never removing runtimes in `in_use_ids`).
/// Returns the IDs of removed runtimes.
pub fn prune_old_runtimes(
    db: &Database,
    installed: &InstalledRuntimeRecord,
    keep_old: u32,
    in_use_ids: &[String],
) -> Result<Vec<String>, InstallerError> {
    if installed.is_custom {
        return Ok(Vec::new());
    }
    let target_family = runtime_family(&installed.backend);
    // `list_runtimes()` is ordered newest-first (`installed_at DESC`).
    let mut kept_old = 0usize;
    let mut removed = Vec::new();
    for rt in db.list_runtimes()? {
        if rt.id == installed.id || rt.is_custom {
            continue;
        }
        if !runtime_family(&rt.backend).eq_ignore_ascii_case(target_family) {
            continue;
        }
        if kept_old < keep_old as usize {
            kept_old += 1;
            continue;
        }
        if in_use_ids.iter().any(|id| id == &rt.id) {
            continue;
        }
        uninstall_runtime(db, &rt.id)?;
        removed.push(rt.id);
    }
    Ok(removed)
}

fn resolve_vllm_image(rt: &InstalledRuntimeRecord) -> Option<String> {
    if !crate::vllm_docker::is_vllm_runtime(&rt.backend, Path::new(&rt.server_exe)) {
        return None;
    }
    crate::vllm_docker::vllm_image_from_server_exe(Path::new(&rt.server_exe)).or_else(|| {
        let trimmed = rt.install_dir.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
}

fn unreferenced_vllm_image_for_uninstall(
    runtimes: &[InstalledRuntimeRecord],
    target_id: &str,
) -> Option<String> {
    let target = runtimes.iter().find(|r| r.id == target_id)?;
    if target.is_custom {
        return None;
    }
    let image = resolve_vllm_image(target)?;
    let still_referenced = runtimes.iter().any(|other| {
        other.id != target_id
            && resolve_vllm_image(other).is_some_and(|img| img.eq_ignore_ascii_case(&image))
    });
    (!still_referenced).then_some(image)
}

/// Removes a runtime from the database, deleting its managed folder (or unreferenced vLLM Docker image) if not custom.
pub fn uninstall_runtime(db: &Database, id: &str) -> Result<(), InstallerError> {
    let runtimes = db.list_runtimes()?;
    let vllm_image_to_remove = unreferenced_vllm_image_for_uninstall(&runtimes, id);
    if let Some(rt) = runtimes.into_iter().find(|r| r.id == id) {
        let is_vllm = crate::vllm_docker::is_vllm_runtime(&rt.backend, Path::new(&rt.server_exe));
        let is_strata = crate::strata::is_strata_runtime(&rt.backend, Path::new(&rt.server_exe));
        if !rt.is_custom && !is_vllm && !is_strata {
            let dir = PathBuf::from(&rt.install_dir);
            if dir.is_dir() {
                let _ = fs::remove_dir_all(&dir);
            }
        }
        db.delete_runtime(id)?;
        if let Some(image) = vllm_image_to_remove {
            let _ = crate::vllm_docker::remove_docker_image_sync(&image);
        }
    }
    Ok(())
}

fn sanitize_folder_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn extract_archive_safely(archive_path: &Path, dest_dir: &Path) -> Result<(), InstallerError> {
    let lower = archive_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        extract_targz_safely(archive_path, dest_dir)
    } else {
        extract_zip_safely(archive_path, dest_dir)
    }
}

fn is_safe_relative_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && !path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
}

fn extract_targz_safely(archive_path: &Path, dest_dir: &Path) -> Result<(), InstallerError> {
    let file = File::open(archive_path)?;
    let gz = GzDecoder::new(file);
    let mut archive = Archive::new(gz);
    let mut deferred_hardlinks: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut deferred_symlinks: Vec<(PathBuf, PathBuf)> = Vec::new();

    for entry_res in archive.entries()? {
        let mut entry = entry_res?;
        let rel = entry.path()?.into_owned();
        if !is_safe_relative_path(&rel) {
            continue;
        }
        let kind = entry.header().entry_type();
        if kind.is_symlink() {
            if let Ok(Some(target)) = entry.link_name() {
                let target_buf = target.into_owned();
                if is_safe_symlink_target(&rel, &target_buf) {
                    deferred_symlinks.push((rel, target_buf));
                }
            }
            continue;
        }
        if kind.is_hard_link() {
            if let Ok(Some(target)) = entry.link_name() {
                let target_buf = target.into_owned();
                if is_safe_relative_path(&target_buf) {
                    deferred_hardlinks.push((rel, target_buf));
                }
            }
            continue;
        }
        let out_path = dest_dir.join(&rel);
        if kind.is_dir() {
            fs::create_dir_all(&out_path)?;
        } else if kind.is_file() {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let _ = fs::remove_file(&out_path);
            let mut out_file = File::create(&out_path)?;
            io::copy(&mut entry, &mut out_file)?;
            #[cfg(unix)]
            if let Ok(mode) = entry.header().mode() {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(mode & 0o777));
            }
        }
    }

    // Materialize links after regular files so directory symlinks can never redirect writes.
    for (rel, target) in deferred_hardlinks {
        let src = dest_dir.join(&target);
        let dst = dest_dir.join(&rel);
        if src.is_file() {
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            let _ = fs::remove_file(&dst);
            if fs::hard_link(&src, &dst).is_err() {
                let _ = fs::copy(&src, &dst);
            }
        }
    }

    #[cfg(unix)]
    for (rel, target) in deferred_symlinks {
        let dst = dest_dir.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        let _ = fs::remove_file(&dst);
        std::os::unix::fs::symlink(&target, &dst)?;
    }

    #[cfg(not(unix))]
    let _ = deferred_symlinks;

    Ok(())
}

/// Ensures a tar symlink target is relative and stays within the archive root when resolved from `rel_link`.
fn is_safe_symlink_target(rel_link: &Path, target: &Path) -> bool {
    if target.as_os_str().is_empty() || target.is_absolute() {
        return false;
    }
    let mut depth: usize = 0;
    if let Some(parent) = rel_link.parent() {
        for c in parent.components() {
            match c {
                Component::Normal(_) => depth += 1,
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
            }
        }
    }
    for c in target.components() {
        match c {
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            Component::ParentDir => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    true
}

fn extract_zip_safely(zip_path: &Path, dest_dir: &Path) -> Result<(), InstallerError> {
    let file = File::open(zip_path)?;
    let mut archive = ZipArchive::new(file)?;
    let mut deferred_symlinks: Vec<(PathBuf, PathBuf)> = Vec::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(enclosed) = entry.enclosed_name() else {
            continue;
        };
        if !is_safe_relative_path(&enclosed) {
            continue;
        }
        let unix_mode = entry.unix_mode();
        if unix_mode.is_some_and(|m| (m & 0o170000) == 0o120000) {
            let mut target_str = String::new();
            if io::Read::read_to_string(&mut entry, &mut target_str).is_ok() {
                let target_buf = PathBuf::from(target_str.trim_end_matches('\0'));
                if is_safe_symlink_target(&enclosed, &target_buf) {
                    deferred_symlinks.push((enclosed, target_buf));
                }
            }
            continue;
        }
        let out_path = dest_dir.join(&enclosed);
        if entry.is_dir() {
            fs::create_dir_all(&out_path)?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let _ = fs::remove_file(&out_path);
            let mut out_file = File::create(&out_path)?;
            io::copy(&mut entry, &mut out_file)?;
            #[cfg(unix)]
            if let Some(mode) = unix_mode
                && (mode & 0o777) != 0
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(mode & 0o777));
            }
        }
    }

    #[cfg(unix)]
    for (rel, target) in deferred_symlinks {
        let dst = dest_dir.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        let _ = fs::remove_file(&dst);
        std::os::unix::fs::symlink(&target, &dst)?;
    }

    #[cfg(not(unix))]
    let _ = deferred_symlinks;

    Ok(())
}

/// Removes macOS Gatekeeper quarantine attributes (`com.apple.quarantine`) so downloaded or
/// user-supplied `llama-server` binaries and `.dylib` libraries can launch without Gatekeeper blocks.
fn clear_macos_quarantine(path: &Path, recursive: bool) {
    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("/usr/bin/xattr");
        if recursive {
            cmd.args(["-dr", "com.apple.quarantine"]);
        } else {
            cmd.args(["-d", "com.apple.quarantine"]);
        }
        let _ = cmd.arg(path).status();
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (path, recursive);
}

fn clear_macos_quarantine_dylibs(dir: &Path) {
    #[cfg(target_os = "macos")]
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("dylib"))
            {
                clear_macos_quarantine(&p, false);
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = dir;
}

fn ensure_executable_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o755);
            let _ = fs::set_permissions(path, perms);
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

fn find_file_named(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && let Some(found) = find_file_named(&p, name)
            {
                return Some(found);
            }
        }
    }
    None
}

/// Best-effort creation of `.venv` with `requirements.txt` for Basalt Python server dependencies.
/// Logs warnings on failure instead of aborting installation so offline/custom setups still register.
fn setup_basalt_python_venv(archive_root: &Path) {
    let req_txt = archive_root.join("requirements.txt");
    if !req_txt.is_file() {
        return;
    }
    let venv_dir = archive_root.join(".venv");
    let venv_pip = if cfg!(windows) {
        venv_dir.join("Scripts").join("pip.exe")
    } else {
        venv_dir.join("bin").join("pip")
    };
    if venv_pip.is_file() {
        return;
    }

    let Some((py_bin, prefix_args)) = find_python_312_executable() else {
        tracing::warn!(
            "Python 3.12+ not found on PATH; skipping automatic Basalt .venv setup in {}",
            archive_root.display()
        );
        return;
    };

    let mut mk_venv = std::process::Command::new(&py_bin);
    mk_venv
        .args(&prefix_args)
        .args(["-m", "venv"])
        .arg(&venv_dir);
    hide_console_window(&mut mk_venv);
    match mk_venv.status() {
        Ok(st) if st.success() => {}
        other => {
            tracing::warn!("Basalt venv creation failed ({other:?})");
            return;
        }
    }

    if venv_pip.is_file() {
        let mut pip_cmd = std::process::Command::new(&venv_pip);
        pip_cmd
            .args(["install", "--disable-pip-version-check", "-r"])
            .arg(&req_txt);
        hide_console_window(&mut pip_cmd);
        if let Ok(st) = pip_cmd.status()
            && !st.success()
        {
            tracing::warn!("Basalt pip install -r requirements.txt exited with {st}");
        }
    }
}

type PythonCandidate = (String, Vec<&'static str>, (u32, u32, u32));

fn probe_highest_python() -> Option<PythonCandidate> {
    let candidates: &[(&str, &[&str])] = if cfg!(windows) {
        &[
            ("py", &["-3.13"]),
            ("py", &["-3.12"]),
            ("python3.13", &[]),
            ("python3.12", &[]),
            ("python3", &[]),
            ("python", &[]),
        ]
    } else {
        &[
            ("python3.13", &[]),
            ("python3.12", &[]),
            ("python3", &[]),
            ("python", &[]),
        ]
    };
    let mut best: Option<PythonCandidate> = None;
    for (bin, prefix) in candidates {
        let mut cmd = std::process::Command::new(bin);
        cmd.args(*prefix).args([
            "-c",
            "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')",
        ]);
        hide_console_window(&mut cmd);
        let Ok(out) = cmd.output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let mut parts = s.trim().split('.');
        let (Some(a), Some(b), Some(c)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(maj), Ok(min), Ok(patch)) = (a.parse::<u32>(), b.parse::<u32>(), c.parse::<u32>())
        else {
            continue;
        };
        let ver = (maj, min, patch);
        if best.as_ref().is_none_or(|(_, _, cur)| ver > *cur) {
            best = Some(((*bin).to_string(), prefix.to_vec(), ver));
        }
    }
    best
}

fn find_python_312_executable() -> Option<(String, Vec<&'static str>)> {
    let (bin, prefix, (maj, min, _)) = probe_highest_python()?;
    ((maj, min) >= (3, 12)).then_some((bin, prefix))
}

fn hide_console_window(cmd: &mut std::process::Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

fn find_executable(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let direct = dir.join(c);
        if direct.is_file() {
            return Some(direct);
        }
    }
    // Check 1-2 subdirectories deep (some releases extract into `build/bin/`).
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && let Some(found) = find_executable(&p, candidates)
            {
                return Some(found);
            }
        }
    }
    None
}

fn copy_sibling_dlls(from_dir: &Path, to_dir: &Path) {
    if let Ok(entries) = fs::read_dir(from_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("dll"))
                && let Some(name) = p.file_name()
            {
                let target = to_dir.join(name);
                if !target.exists() {
                    let _ = fs::copy(&p, &target);
                }
            }
        }
    }
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut sum = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                sum = sum.saturating_add(dir_size_bytes(&p));
            } else if let Ok(meta) = p.metadata() {
                sum = sum.saturating_add(meta.len());
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    #[test]
    fn extracts_targz_and_zip_safely_and_finds_llama_bench() {
        let tmp = std::env::temp_dir().join(format!("bibulm_inst_{}", Uuid::new_v4()));
        let dest = tmp.join("out");
        fs::create_dir_all(&dest).unwrap();

        // 1. Build a tar.gz with safe files and a path-traversal entry
        let tgz_path = tmp.join("test.tar.gz");
        {
            let file = File::create(&tgz_path).unwrap();
            let enc = GzEncoder::new(file, Compression::default());
            let mut builder = tar::Builder::new(enc);

            let server_bytes = b"#!/bin/sh\necho ok\n";
            let mut h1 = tar::Header::new_gnu();
            h1.set_size(server_bytes.len() as u64);
            h1.set_mode(0o755);
            h1.set_cksum();
            builder
                .append_data(&mut h1, "build/bin/llama-server", &server_bytes[..])
                .unwrap();

            let bench_bytes = b"#!/bin/sh\necho bench\n";
            let mut h2 = tar::Header::new_gnu();
            h2.set_size(bench_bytes.len() as u64);
            h2.set_mode(0o755);
            h2.set_cksum();
            builder
                .append_data(&mut h2, "build/bin/llama-bench", &bench_bytes[..])
                .unwrap();

            builder.finish().unwrap();
        }

        extract_archive_safely(&tgz_path, &dest).unwrap();
        assert!(find_executable(&dest, &["llama-server"]).is_some());
        assert!(find_executable(&dest, &["llama-bench"]).is_some());

        // 1b. Verify symlink safety validation & Unix symlink extraction in tar.gz
        assert!(is_safe_symlink_target(
            Path::new("llama-b12777/libllama.so.0"),
            Path::new("libllama.so.0.0.12777")
        ));
        assert!(is_safe_symlink_target(
            Path::new("build/bin/libfoo.so"),
            Path::new("../lib/libfoo.so.1")
        ));
        assert!(!is_safe_symlink_target(
            Path::new("llama-b12777/escape"),
            Path::new("../../etc/passwd")
        ));
        assert!(!is_safe_symlink_target(
            Path::new("llama-b12777/abs"),
            Path::new("/etc/passwd")
        ));

        let sym_tgz = tmp.join("symlink.tar.gz");
        {
            let file = File::create(&sym_tgz).unwrap();
            let enc = GzEncoder::new(file, Compression::default());
            let mut builder = tar::Builder::new(enc);

            // Symlink appears BEFORE the target file, just like real tarballs can do
            let mut hs = tar::Header::new_gnu();
            hs.set_entry_type(tar::EntryType::Symlink);
            hs.set_size(0);
            hs.set_mode(0o777);
            hs.set_cksum();
            builder
                .append_link(
                    &mut hs,
                    "llama-b12777/libllama.so.0",
                    "libllama.so.0.0.12777",
                )
                .unwrap();

            // Traversal symlink must be ignored
            let mut h_bad = tar::Header::new_gnu();
            h_bad.set_entry_type(tar::EntryType::Symlink);
            h_bad.set_size(0);
            h_bad.set_mode(0o777);
            h_bad.set_cksum();
            builder
                .append_link(&mut h_bad, "llama-b12777/evil", "../../etc/passwd")
                .unwrap();

            let lib_bytes = b"ELF";
            let mut hlib = tar::Header::new_gnu();
            hlib.set_size(lib_bytes.len() as u64);
            hlib.set_mode(0o755);
            hlib.set_cksum();
            builder
                .append_data(
                    &mut hlib,
                    "llama-b12777/libllama.so.0.0.12777",
                    &lib_bytes[..],
                )
                .unwrap();

            builder.finish().unwrap();
        }
        let sym_dest = tmp.join("sym_out");
        fs::create_dir_all(&sym_dest).unwrap();
        extract_archive_safely(&sym_tgz, &sym_dest).unwrap();
        assert!(
            sym_dest
                .join("llama-b12777/libllama.so.0.0.12777")
                .is_file()
        );
        assert!(!sym_dest.join("llama-b12777/evil").exists());
        #[cfg(unix)]
        {
            let link_meta =
                fs::symlink_metadata(sym_dest.join("llama-b12777/libllama.so.0")).unwrap();
            assert!(link_meta.file_type().is_symlink());
            assert_eq!(
                fs::read(sym_dest.join("llama-b12777/libllama.so.0")).unwrap(),
                b"ELF"
            );
        }

        // 2. Build a zip archive and verify extraction
        let zip_path = tmp.join("test.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("llama-bench.exe", opts).unwrap();
            io::Write::write_all(&mut zw, b"MZ").unwrap();
            zw.finish().unwrap();
        }
        let zip_dest = tmp.join("zip_out");
        fs::create_dir_all(&zip_dest).unwrap();
        extract_archive_safely(&zip_path, &zip_dest).unwrap();
        assert!(find_executable(&zip_dest, &["llama-bench.exe"]).is_some());

        let _ = fs::remove_dir_all(&tmp);
    }

    fn make_record(
        id: &str,
        backend: &str,
        dir: &Path,
        installed_at: &str,
        is_custom: bool,
    ) -> InstalledRuntimeRecord {
        if !is_custom {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("llama-server.exe"), b"stub").unwrap();
        }
        InstalledRuntimeRecord {
            id: id.to_string(),
            tag: id.split('-').next().unwrap_or("b0").to_string(),
            backend: backend.to_string(),
            display_name: id.to_string(),
            install_dir: dir.to_string_lossy().into_owned(),
            server_exe: dir.join("llama-server.exe").to_string_lossy().into_owned(),
            bench_exe: None,
            is_custom,
            installed_at: installed_at.to_string(),
            release_notes: None,
            size_bytes: 4,
        }
    }

    #[test]
    fn runtime_family_groups_versioned_backends() {
        assert_eq!(runtime_family("cuda-12.4"), "cuda");
        assert_eq!(runtime_family("cuda-13.1"), "cuda");
        assert_eq!(runtime_family("cuda"), "cuda");
        assert_eq!(runtime_family("cpu"), "cpu");
        assert_eq!(runtime_family("cpu-avx2"), "cpu");
        assert_eq!(runtime_family("cpu-avx512"), "cpu");
        assert_eq!(runtime_family("basalt-cuda13-sm120"), "basalt");
        assert_eq!(runtime_family("basalt-cuda13-sm121"), "basalt");
        assert_eq!(runtime_family("vulkan"), "vulkan");
        assert_eq!(runtime_family("rocm"), "rocm");
    }

    #[test]
    fn select_runtime_for_model_matches_basalt_and_gguf_separately() {
        let tmp = std::env::temp_dir().join(format!("bibulm_select_rt_{}", Uuid::new_v4()));
        let llama_rt = make_record(
            "b5300-cuda-13.1",
            "cuda-13.1",
            &tmp.join("llama"),
            "2026-01-01T00:00:00Z",
            false,
        );
        let basalt_rt = InstalledRuntimeRecord {
            id: "basalt-v0.7.3-sm120".into(),
            tag: "v0.7.3".into(),
            backend: "basalt-cuda13-sm120".into(),
            display_name: "Basalt sm120".into(),
            install_dir: tmp.join("basalt").to_string_lossy().into_owned(),
            server_exe: tmp
                .join("basalt/bin/basalt.exe")
                .to_string_lossy()
                .into_owned(),
            bench_exe: None,
            is_custom: false,
            installed_at: "2026-01-02T00:00:00Z".into(),
            release_notes: None,
            size_bytes: 100,
        };
        let runtimes = vec![llama_rt.clone(), basalt_rt.clone()];

        let picked_basalt = select_runtime_for_model(
            &runtimes,
            None,
            Some(&llama_rt.id),
            Path::new("C:/models/Qwen4.basalt"),
        )
        .unwrap();
        assert_eq!(picked_basalt.id, basalt_rt.id);

        let picked_gguf = select_runtime_for_model(
            &runtimes,
            None,
            Some(&basalt_rt.id),
            Path::new("C:/models/Qwen4.gguf"),
        )
        .unwrap();
        assert_eq!(picked_gguf.id, llama_rt.id);

        let err = select_runtime_for_model(
            std::slice::from_ref(&llama_rt),
            None,
            None,
            Path::new("C:/models/Qwen4.basalt"),
        )
        .unwrap_err();
        assert!(err.contains("No Basalt runtime installed"));

        let strata_rt = InstalledRuntimeRecord {
            id: "strata-v0.5.0-cli".into(),
            tag: "v0.5.0".into(),
            backend: "strata-cli".into(),
            display_name: "Strata CLI".into(),
            install_dir: tmp.join("strata").to_string_lossy().into_owned(),
            server_exe: tmp.join("strata/strata.exe").to_string_lossy().into_owned(),
            bench_exe: Some(tmp.join("strata/strata.exe").to_string_lossy().into_owned()),
            is_custom: false,
            installed_at: "2026-01-03T00:00:00Z".into(),
            release_notes: None,
            size_bytes: 100,
        };
        let all_rts = vec![llama_rt.clone(), basalt_rt.clone(), strata_rt.clone()];

        // Default .gguf picks llama.cpp even when strata is present
        let default_gguf = select_runtime_for_model_with_engine(
            &all_rts,
            None,
            None,
            Path::new("C:/models/Qwen3.8.gguf"),
            None,
        )
        .unwrap();
        assert_eq!(default_gguf.id, llama_rt.id);

        // Preferred engine "strata" picks Strata for .gguf
        let picked_strata = select_runtime_for_model_with_engine(
            &all_rts,
            None,
            Some(&llama_rt.id),
            Path::new("C:/models/Qwen3.8.gguf"),
            Some("strata"),
        )
        .unwrap();
        assert_eq!(picked_strata.id, strata_rt.id);

        // Explicit runtime_id overrides engine
        let picked_explicit = select_runtime_for_model_with_engine(
            &all_rts,
            Some(&llama_rt.id),
            None,
            Path::new("C:/models/Qwen3.8.gguf"),
            Some("strata"),
        )
        .unwrap();
        assert_eq!(picked_explicit.id, llama_rt.id);

        let strata_err = select_runtime_for_model_with_engine(
            &[llama_rt],
            None,
            None,
            Path::new("C:/models/Qwen3.8.gguf"),
            Some("strata"),
        )
        .unwrap_err();
        assert!(strata_err.contains("No Strata runtime installed"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn prune_old_runtimes_respects_keep_count_family_and_in_use() {
        let tmp = std::env::temp_dir().join(format!("bibulm_prune_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let db = Database::open_in_memory().unwrap();

        let cuda_1 = make_record(
            "b5100-cuda-12.4",
            "cuda-12.4",
            &tmp.join("b5100-cuda-12.4"),
            "2026-01-01T00:00:00Z",
            false,
        );
        let cuda_2 = make_record(
            "b5200-cuda-12.4",
            "cuda-12.4",
            &tmp.join("b5200-cuda-12.4"),
            "2026-01-02T00:00:00Z",
            false,
        );
        let cuda_3 = make_record(
            "b5300-cuda-13.1",
            "cuda-13.1",
            &tmp.join("b5300-cuda-13.1"),
            "2026-01-03T00:00:00Z",
            false,
        );
        let vulkan = make_record(
            "b5100-vulkan",
            "vulkan",
            &tmp.join("b5100-vulkan"),
            "2026-01-01T00:00:00Z",
            false,
        );
        let custom = make_record(
            "custom-1",
            "custom",
            &tmp.join("custom-1"),
            "2026-01-01T00:00:00Z",
            true,
        );

        for r in [&cuda_1, &cuda_2, &cuda_3, &vulkan, &custom] {
            db.upsert_runtime(r).unwrap();
        }

        // keep_old = 1 keeps b5200-cuda-12.4 and removes b5100-cuda-12.4; leaves vulkan and custom intact.
        let removed = prune_old_runtimes(&db, &cuda_3, 1, &[]).unwrap();
        assert_eq!(removed, vec!["b5100-cuda-12.4"]);
        assert!(!tmp.join("b5100-cuda-12.4").exists());
        assert!(tmp.join("b5200-cuda-12.4").exists());
        assert!(tmp.join("b5300-cuda-13.1").exists());
        assert!(tmp.join("b5100-vulkan").exists());

        // keep_old = 0 skips in-use build, then removes it once no longer in use.
        let removed_protected =
            prune_old_runtimes(&db, &cuda_3, 0, &["b5200-cuda-12.4".to_string()]).unwrap();
        assert!(removed_protected.is_empty());
        assert!(tmp.join("b5200-cuda-12.4").exists());

        let removed_all_old = prune_old_runtimes(&db, &cuda_3, 0, &[]).unwrap();
        assert_eq!(removed_all_old, vec!["b5200-cuda-12.4"]);
        assert!(!tmp.join("b5200-cuda-12.4").exists());

        let remaining: Vec<String> = db
            .list_runtimes()
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert!(remaining.contains(&"b5300-cuda-13.1".to_string()));
        assert!(remaining.contains(&"b5100-vulkan".to_string()));
        assert!(remaining.contains(&"custom-1".to_string()));
        assert_eq!(remaining.len(), 3);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn check_basalt_prerequisites_reports_gpu_cuda_and_venv_from_runtimes_dir() {
        let tmp = std::env::temp_dir().join(format!("bibulm_prereqs_{}", Uuid::new_v4()));
        let basalt_venv_scripts = if cfg!(windows) {
            tmp.join("basalt-v0.7.3-sm120")
                .join("basalt-v0.7.3-windows-x64")
                .join(".venv")
                .join("Scripts")
        } else {
            tmp.join("basalt-v0.7.3-sm120")
                .join("basalt-v0.7.3-linux-x64")
                .join(".venv")
                .join("bin")
        };
        fs::create_dir_all(&basalt_venv_scripts).unwrap();
        let py_stub = basalt_venv_scripts.join(if cfg!(windows) {
            "python.exe"
        } else {
            "python"
        });
        fs::write(&py_stub, b"stub").unwrap();

        let cuda13_dir = tmp.join("b13171-cuda-13.5");
        fs::create_dir_all(&cuda13_dir).unwrap();
        let dll_stub = cuda13_dir.join(if cfg!(windows) {
            "cudart64_13.dll"
        } else {
            "libcudart.so.13"
        });
        fs::write(&dll_stub, b"stub").unwrap();

        let hw = HardwareMatchContext {
            has_nvidia: true,
            nvidia_sm_major: Some(12),
            nvidia_sm_minor: Some(0),
            nvidia_cuda_major: Some(13),
            nvidia_cuda_minor: Some(0),
            ..HardwareMatchContext::default()
        };

        let prereqs = check_basalt_prerequisites(&tmp, &hw);
        assert!(prereqs.gpu_supported);
        assert_eq!(prereqs.gpu_sm_label.as_deref(), Some("sm_120"));
        assert!(prereqs.cuda_driver_ok);
        assert_eq!(prereqs.cuda_driver_version.as_deref(), Some("13.0"));
        assert!(prereqs.cuda13_runtime_found);
        assert!(prereqs.venv_ready);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn unreferenced_vllm_image_for_uninstall_handles_custom_shared_and_non_vllm() {
        let make_vllm = |id: &str, image: &str, is_custom: bool| InstalledRuntimeRecord {
            id: id.to_string(),
            tag: "latest".to_string(),
            backend: "vllm-cuda".to_string(),
            display_name: id.to_string(),
            install_dir: image.to_string(),
            server_exe: format!("docker://{image}"),
            bench_exe: Some(format!("docker://{image}")),
            is_custom,
            installed_at: "2026-01-01T00:00:00Z".to_string(),
            release_notes: None,
            size_bytes: 1,
        };

        let sole = make_vllm("vllm-cuda-latest", "vllm/vllm-openai:latest", false);
        assert_eq!(
            unreferenced_vllm_image_for_uninstall(std::slice::from_ref(&sole), "vllm-cuda-latest"),
            Some("vllm/vllm-openai:latest".to_string())
        );

        let custom = make_vllm("vllm-custom-1", "vllm/vllm-openai:latest", true);
        assert_eq!(
            unreferenced_vllm_image_for_uninstall(std::slice::from_ref(&custom), "vllm-custom-1"),
            None
        );

        // Shared image across managed + custom runtime must not remove the image.
        assert_eq!(
            unreferenced_vllm_image_for_uninstall(&[sole, custom], "vllm-cuda-latest"),
            None
        );

        let llama = InstalledRuntimeRecord {
            id: "b5300-cuda".into(),
            tag: "b5300".into(),
            backend: "cuda-13.1".into(),
            display_name: "b5300-cuda".into(),
            install_dir: "C:/runtimes/b5300-cuda".into(),
            server_exe: "C:/runtimes/b5300-cuda/llama-server.exe".into(),
            bench_exe: None,
            is_custom: false,
            installed_at: "2026-01-01T00:00:00Z".into(),
            release_notes: None,
            size_bytes: 4,
        };
        assert_eq!(
            unreferenced_vllm_image_for_uninstall(&[llama], "b5300-cuda"),
            None
        );
    }
}
