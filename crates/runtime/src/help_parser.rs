use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::process::Stdio;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tokio::process::Command;

static VLLM_HELP_CACHE: OnceLock<Mutex<HashMap<String, Vec<DiscoveredCliFlag>>>> = OnceLock::new();

/// CLI flag dynamically discovered from `llama-server --help` or `vllm serve --help=all`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredCliFlag {
    pub flag: String,
    pub aliases: Vec<String>,
    pub value_hint: Option<String>,
    pub description: String,
}

/// Runs `--help` on the specified runtime binary (or `docker run --rm --entrypoint vllm <image> serve --help=all`
/// for vLLM) and parses supported CLI flags.
pub async fn discover_runtime_cli_flags(
    server_exe: &Path,
) -> Result<Vec<DiscoveredCliFlag>, String> {
    if let Some(image) = crate::vllm_docker::vllm_image_from_server_exe(server_exe) {
        if !crate::vllm_docker::is_valid_docker_image_ref(&image) {
            return Err(format!("Invalid vLLM Docker image reference: '{image}'"));
        }
        if let Some(cached) = VLLM_HELP_CACHE
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .ok()
            .and_then(|m| m.get(&image).cloned())
        {
            return Ok(cached);
        }
        let cname = format!(
            "bibulm-vllm-help-{}",
            &uuid::Uuid::new_v4().to_string()[..8]
        );
        let mut cmd = Command::new("docker");
        cmd.args([
            "run",
            "--rm",
            "--name",
            &cname,
            "--label",
            "bibulm.managed=true",
            "--entrypoint",
            "vllm",
            &image,
            "serve",
            "--help=all",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
        #[cfg(target_os = "windows")]
        {
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let output = match tokio::time::timeout(Duration::from_secs(25), cmd.output()).await {
            Ok(res) => res.map_err(|e| {
                format!("Failed to execute `docker run ... vllm serve --help=all`: {e}")
            })?,
            Err(_) => {
                crate::vllm_docker::force_remove_docker_container(&cname).await;
                return Err(format!(
                    "Timed out running `vllm serve --help=all` in {image}"
                ));
            }
        };
        let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
        if combined.trim().is_empty() {
            combined = String::from_utf8_lossy(&output.stderr).into_owned();
        }
        let parsed = parse_vllm_help_output(&combined);
        if !parsed.is_empty()
            && let Ok(mut cache) = VLLM_HELP_CACHE
                .get_or_init(|| Mutex::new(HashMap::new()))
                .lock()
        {
            cache.insert(image, parsed.clone());
        }
        return Ok(parsed);
    }

    if !server_exe.is_file() {
        return Err(format!(
            "Runtime binary not found: {}",
            server_exe.display()
        ));
    }
    let mut cmd = if crate::strata::is_strata_executable(server_exe) {
        let mut c = crate::strata::build_strata_command(server_exe);
        c.arg("launch");
        c
    } else {
        let mut c = Command::new(server_exe);
        if crate::github::is_basalt_executable(server_exe) {
            c.arg("serve");
        }
        c
    };
    cmd.arg("--help")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    crate::configure_runtime_command(&mut cmd, server_exe);

    let output = tokio::time::timeout(Duration::from_secs(6), cmd.output())
        .await
        .map_err(|_| "Timed out running llama-server --help".to_string())?
        .map_err(|e| format!("Failed to execute llama-server --help: {e}"))?;

    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    if combined.trim().is_empty() {
        combined = String::from_utf8_lossy(&output.stderr).into_owned();
    }
    Ok(parse_llama_help_output(&combined))
}

/// Parses `llama-server --help` text output into structured CLI flag specs.
pub fn parse_llama_help_output(help_text: &str) -> Vec<DiscoveredCliFlag> {
    let mut flags: Vec<DiscoveredCliFlag> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();

    for raw_line in help_text.lines() {
        let trimmed = raw_line.trim_start();
        if !trimmed.starts_with('-') || trimmed.starts_with("---") {
            // Continuation line for the previous flag's description
            if !trimmed.is_empty()
                && raw_line.starts_with("      ")
                && let Some(last) = flags.last_mut()
                && !trimmed.starts_with("(env:")
            {
                if !last.description.is_empty() {
                    last.description.push(' ');
                }
                last.description.push_str(trimmed.trim());
            }
            continue;
        }

        // Split flag column from description (separated by >= 2 spaces or tab)
        let (flag_part, desc_part) = split_flag_and_desc(trimmed);
        let mut long_flag: Option<String> = None;
        let mut aliases: Vec<String> = Vec::new();
        let mut value_hint: Option<String> = None;

        for seg in split_top_level_commas(flag_part) {
            let s = seg.trim();
            if s.is_empty() {
                continue;
            }
            let mut tokens = s.split_whitespace();
            let Some(name) = tokens.next() else {
                continue;
            };
            if !name.starts_with('-') {
                continue;
            }
            let rest: Vec<&str> = tokens.collect();
            if !rest.is_empty() && value_hint.is_none() {
                value_hint = Some(rest.join(" "));
            }
            if name.starts_with("--") {
                if long_flag.is_none() {
                    long_flag = Some(name.to_string());
                } else {
                    aliases.push(name.to_string());
                }
            } else {
                aliases.push(name.to_string());
            }
        }

        let Some(canonical) = long_flag.or_else(|| aliases.first().cloned()) else {
            continue;
        };
        if seen.insert(canonical.clone()) {
            flags.push(DiscoveredCliFlag {
                flag: canonical,
                aliases,
                value_hint,
                description: desc_part.trim().to_string(),
            });
        }
    }

    flags
}

/// Parses Python `argparse` / `vllm serve --help=all` output into [`DiscoveredCliFlag`] entries.
pub fn parse_vllm_help_output(help_text: &str) -> Vec<DiscoveredCliFlag> {
    let mut flags: Vec<DiscoveredCliFlag> = Vec::new();
    let mut seen = BTreeSet::new();

    for raw_line in help_text.lines() {
        let trimmed = raw_line.trim_start();
        let indent = raw_line.len().saturating_sub(trimmed.len());
        if !trimmed.starts_with('-') || trimmed.starts_with("---") || indent >= 12 {
            if !trimmed.is_empty()
                && indent >= 10
                && let Some(last) = flags.last_mut()
            {
                if !last.description.is_empty() {
                    last.description.push(' ');
                }
                last.description.push_str(trimmed.trim());
            }
            continue;
        }

        let (flag_part, desc_part) = split_flag_and_desc(trimmed);
        let mut long_flag: Option<String> = None;
        let mut aliases: Vec<String> = Vec::new();
        let mut value_hint: Option<String> = None;

        for seg in split_top_level_commas(flag_part) {
            let s = seg.trim();
            if s.is_empty() {
                continue;
            }
            let mut tokens = s.split_whitespace();
            let Some(name) = tokens.next() else {
                continue;
            };
            if !name.starts_with('-') {
                continue;
            }
            let rest: Vec<&str> = tokens.collect();
            if !rest.is_empty() && value_hint.is_none() {
                value_hint = Some(rest.join(" "));
            }
            if name.starts_with("--") {
                if long_flag.is_none() {
                    long_flag = Some(name.to_string());
                } else {
                    aliases.push(name.to_string());
                }
            } else {
                aliases.push(name.to_string());
            }
        }

        let Some(canonical) = long_flag.or_else(|| aliases.first().cloned()) else {
            continue;
        };
        if seen.insert(canonical.clone()) {
            flags.push(DiscoveredCliFlag {
                flag: canonical,
                aliases,
                value_hint,
                description: desc_part.trim().to_string(),
            });
        }
    }

    flags
}

fn split_top_level_commas(input: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth_brace = 0usize;
    let mut depth_bracket = 0usize;
    let mut start = 0usize;
    for (idx, ch) in input.char_indices() {
        match ch {
            '{' => depth_brace += 1,
            '}' => depth_brace = depth_brace.saturating_sub(1),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = depth_bracket.saturating_sub(1),
            ',' if depth_brace == 0 && depth_bracket == 0 => {
                out.push(&input[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(&input[start..]);
    out
}

fn split_flag_and_desc(trimmed: &str) -> (&str, &str) {
    if let Some(idx) = trimmed.find("  ") {
        let (l, r) = trimmed.split_at(idx);
        (l.trim(), r.trim())
    } else if let Some(idx) = trimmed.find('\t') {
        let (l, r) = trimmed.split_at(idx);
        (l.trim(), r.trim())
    } else {
        (trimmed, "")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_server_help_flags() {
        let help = r#"
usage: llama-server [options]

----- common params -----
-h, --help                              print usage and exit
-c, --ctx-size N                        size of the prompt context (default: 4096)
                                        (env: LLAMA_ARG_CTX_SIZE)
-fa, --flash-attn [on|off|auto]         set Flash Attention use (default: auto)
--n-cpu-moe N                           keep the Mixture of Experts weights of the first N layers in the CPU
--jinja                                 use jinja template for chat
"#;
        let parsed = parse_llama_help_output(help);
        assert_eq!(parsed.len(), 5);
        assert_eq!(parsed[1].flag, "--ctx-size");
        assert_eq!(parsed[1].aliases, vec!["-c"]);
        assert_eq!(parsed[1].value_hint.as_deref(), Some("N"));
        assert!(parsed[1].description.contains("prompt context"));
        assert_eq!(parsed[3].flag, "--n-cpu-moe");
        assert_eq!(parsed[4].flag, "--jinja");
        assert_eq!(parsed[4].value_hint, None);
    }

    #[test]
    fn parses_vllm_serve_argparse_help_flags() {
        let help = r#"
options:
  -tp TENSOR_PARALLEL_SIZE, --tensor-parallel-size TENSOR_PARALLEL_SIZE
                        Number of tensor parallel replicas.
  --kv-cache-dtype {auto,fp8,fp8_e4m3,fp8_e5m2,nvfp4}
                        Data type for kv cache storage.
  --enable-prefix-caching, --no-enable-prefix-caching
                        Enables automatic prefix caching.
  --max-model-len MAX_MODEL_LEN  Model context length.
"#;
        let parsed = parse_vllm_help_output(help);
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].flag, "--tensor-parallel-size");
        assert_eq!(parsed[0].aliases, vec!["-tp"]);
        assert_eq!(
            parsed[0].value_hint.as_deref(),
            Some("TENSOR_PARALLEL_SIZE")
        );
        assert!(parsed[0].description.contains("tensor parallel"));
        assert_eq!(parsed[1].flag, "--kv-cache-dtype");
        assert_eq!(
            parsed[1].value_hint.as_deref(),
            Some("{auto,fp8,fp8_e4m3,fp8_e5m2,nvfp4}")
        );
        assert_eq!(parsed[2].flag, "--enable-prefix-caching");
        assert_eq!(parsed[2].aliases, vec!["--no-enable-prefix-caching"]);
        assert_eq!(parsed[3].flag, "--max-model-len");
        assert!(parsed[3].description.contains("Model context length"));
    }
}
