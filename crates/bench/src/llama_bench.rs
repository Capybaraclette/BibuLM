use crate::quick_test::BenchError;
use bibulm_runtime::split_extra_args;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaBenchRequest {
    pub model_path: PathBuf,
    pub model_id: String,
    pub runtime_tag: String,
    pub prompt_sizes: Vec<u32>,
    pub gen_sizes: Vec<u32>,
    pub n_gpu_layers: Vec<u32>,
    pub flash_attn: Vec<bool>,
    #[serde(default)]
    pub cache_types_k: Vec<String>,
    #[serde(default)]
    pub cache_types_v: Vec<String>,
    pub threads: Option<u32>,
    pub batch_size: Option<u32>,
    pub ubatch_size: Option<u32>,
    pub repetitions: u32,
    #[serde(default)]
    pub ple_path: Option<PathBuf>,
    #[serde(default)]
    pub extra_args: Vec<String>,
    #[serde(default)]
    pub basalt_fixtures: Vec<String>,
    #[serde(default)]
    pub basalt_kv: Option<String>,
    #[serde(default)]
    pub basalt_spec: Option<u32>,
    #[serde(default)]
    pub basalt_max_context: Option<u32>,
    #[serde(default)]
    pub basalt_gpu: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaBenchRow {
    pub model_type: String,
    pub model_size: u64,
    pub n_prompt: u32,
    pub n_gen: u32,
    pub n_gpu_layers: u32,
    pub flash_attn: bool,
    pub type_k: String,
    pub type_v: String,
    pub avg_ts: f64,
    pub stddev_ts: f64,
    pub avg_ns: f64,
    pub test_label: String,
    #[serde(default)]
    pub accept_pct: Option<f64>,
    #[serde(default)]
    pub draft_len: Option<f64>,
}

/// Builds deterministic `llama-bench` CLI arguments requesting JSON output.
pub fn build_llama_bench_args(req: &LlamaBenchRequest) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        req.model_path.to_string_lossy().into_owned(),
        "-o".to_string(),
        "json".to_string(),
        "-r".to_string(),
        req.repetitions.max(1).to_string(),
    ];

    if !req.prompt_sizes.is_empty() {
        args.push("-p".to_string());
        args.push(
            req.prompt_sizes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    if !req.gen_sizes.is_empty() {
        args.push("-n".to_string());
        args.push(
            req.gen_sizes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    if !req.n_gpu_layers.is_empty() {
        args.push("-ngl".to_string());
        args.push(
            req.n_gpu_layers
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    if !req.flash_attn.is_empty() {
        args.push("-fa".to_string());
        args.push(
            req.flash_attn
                .iter()
                .map(|b| if *b { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    if !req.cache_types_k.is_empty() {
        args.push("-ctk".to_string());
        args.push(req.cache_types_k.join(","));
    }
    if !req.cache_types_v.is_empty() {
        args.push("-ctv".to_string());
        args.push(req.cache_types_v.join(","));
    }
    if let Some(t) = req.threads {
        args.push("-t".to_string());
        args.push(t.to_string());
    }
    if let Some(b) = req.batch_size {
        args.push("-b".to_string());
        args.push(b.to_string());
    }
    if let Some(ub) = req.ubatch_size {
        args.push("-ub".to_string());
        args.push(ub.to_string());
    }
    for raw in &req.extra_args {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            args.extend(split_extra_args(trimmed));
        }
    }
    args
}

/// Parses `llama-bench -o json` stdout, tolerating any leading diagnostic lines before `[`.
pub fn parse_llama_bench_json(stdout: &str) -> Result<Vec<LlamaBenchRow>, BenchError> {
    let trimmed = stdout.trim();
    let json_slice = if trimmed.starts_with('[') {
        trimmed
    } else if let Some(idx) = trimmed.find('[') {
        &trimmed[idx..]
    } else {
        return Err(BenchError::Process(format!(
            "llama-bench did not emit a JSON array. Output: {}",
            trimmed.chars().take(400).collect::<String>()
        )));
    };

    let arr: Vec<Value> = serde_json::from_str(json_slice)
        .map_err(|e| BenchError::Process(format!("Failed parsing llama-bench JSON: {e}")))?;

    let mut rows = Vec::with_capacity(arr.len());
    for item in arr {
        let n_prompt = item.get("n_prompt").and_then(Value::as_u64).unwrap_or(0) as u32;
        let n_gen = item.get("n_gen").and_then(Value::as_u64).unwrap_or(0) as u32;
        let test_label = match (n_prompt, n_gen) {
            (p, 0) if p > 0 => format!("pp{p}"),
            (0, g) if g > 0 => format!("tg{g}"),
            (p, g) => format!("pp{p}+tg{g}"),
        };
        let flash_attn = match item.get("flash_attn") {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_u64().unwrap_or(0) != 0,
            _ => false,
        };
        rows.push(LlamaBenchRow {
            model_type: item
                .get("model_type")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            model_size: item.get("model_size").and_then(Value::as_u64).unwrap_or(0),
            n_prompt,
            n_gen,
            n_gpu_layers: item.get("n_gpu_layers").and_then(Value::as_u64).unwrap_or(0) as u32,
            flash_attn,
            type_k: item
                .get("type_k")
                .and_then(Value::as_str)
                .unwrap_or("f16")
                .to_string(),
            type_v: item
                .get("type_v")
                .and_then(Value::as_str)
                .unwrap_or("f16")
                .to_string(),
            avg_ts: item.get("avg_ts").and_then(Value::as_f64).unwrap_or(0.0),
            stddev_ts: item.get("stddev_ts").and_then(Value::as_f64).unwrap_or(0.0),
            avg_ns: item.get("avg_ns").and_then(Value::as_f64).unwrap_or(0.0),
            test_label,
            accept_pct: None,
            draft_len: None,
        });
    }

    Ok(rows)
}

/// Builds deterministic `basalt-bench` CLI arguments requesting JSON output.
pub fn build_basalt_bench_args(req: &LlamaBenchRequest) -> Vec<String> {
    let mut args = vec![
        "--model".to_string(),
        req.model_path.to_string_lossy().into_owned(),
        "-o".to_string(),
        "json".to_string(),
        "-r".to_string(),
        req.repetitions.max(1).to_string(),
    ];

    if !req.prompt_sizes.is_empty() {
        args.push("-p".to_string());
        args.push(
            req.prompt_sizes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }

    let fixtures: Vec<&str> = req
        .basalt_fixtures
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if !fixtures.is_empty() {
        args.push("-t".to_string());
        args.push(fixtures.join(","));
    }

    if let Some(gpu) = req
        .basalt_gpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        args.push("--gpu".to_string());
        args.push(gpu.to_string());
    }

    if let Some(spec) = req.basalt_spec {
        args.push("--spec".to_string());
        args.push(spec.to_string());
    }

    let mut engine_args = Vec::new();
    if let Some(kv) = req
        .basalt_kv
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        engine_args.push("--kv".to_string());
        engine_args.push(kv.to_string());
    }
    if let Some(max_ctx) = req.basalt_max_context.filter(|&c| c > 0) {
        engine_args.push("--max-context".to_string());
        engine_args.push(max_ctx.to_string());
    }
    for raw in &req.extra_args {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            engine_args.extend(split_extra_args(trimmed));
        }
    }
    if !engine_args.is_empty() {
        args.push("--".to_string());
        args.extend(engine_args);
    }

    args
}

fn mean_and_stddev(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    if vals.len() < 2 {
        return (mean, 0.0);
    }
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

fn extract_basalt_summary_entry<'a>(
    summary: Option<&'a serde_json::Map<String, Value>>,
    key: &str,
) -> Option<&'a Value> {
    let map = summary?;
    if let Some(v) = map.get(key) {
        return Some(v);
    }
    if let Some(stripped) = key.strip_prefix("tg:")
        && let Some(v) = map.get(stripped)
    {
        return Some(v);
    }
    if let Some(depth) = key.strip_prefix("pp")
        && let Some(v) = map.get(&format!("prefill_{depth}"))
    {
        return Some(v);
    }
    None
}

/// Parses `basalt-bench -o json` stdout, tolerating leading diagnostic lines before `{`.
pub fn parse_basalt_bench_json(
    stdout: &str,
    kv_fallback: &str,
) -> Result<Vec<LlamaBenchRow>, BenchError> {
    let trimmed = stdout.trim();
    let json_slice = if trimmed.starts_with('{') {
        trimmed
    } else if let Some(idx) = trimmed.find('{') {
        &trimmed[idx..]
    } else {
        return Err(BenchError::Process(format!(
            "basalt-bench did not emit a JSON object. Output: {}",
            trimmed.chars().take(400).collect::<String>()
        )));
    };

    let root: Value = serde_json::from_str(json_slice)
        .map_err(|e| BenchError::Process(format!("Failed parsing basalt-bench JSON: {e}")))?;

    let model_type = root
        .get("model")
        .and_then(Value::as_str)
        .or_else(|| root.get("engine_info").and_then(|e| e.get("model")).and_then(Value::as_str))
        .unwrap_or("basalt")
        .to_string();
    let kv_label = root
        .get("kv")
        .and_then(Value::as_str)
        .or_else(|| root.get("engine_info").and_then(|e| e.get("kv")).and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| if kv_fallback.is_empty() { "auto" } else { kv_fallback })
        .to_string();

    let summary_map = root.get("summary").and_then(Value::as_object);

    #[derive(Default)]
    struct GroupAgg {
        test_label: String,
        is_prefill: bool,
        n_prompt: u32,
        n_gen: u32,
        tok_s_vals: Vec<f64>,
        accept_vals: Vec<f64>,
        draft_len_vals: Vec<f64>,
        dur_ns_vals: Vec<f64>,
    }

    let mut order: Vec<String> = Vec::new();
    let mut groups: std::collections::HashMap<String, GroupAgg> = std::collections::HashMap::new();

    if let Some(results) = root.get("results").and_then(Value::as_array) {
        for item in results {
            let kind = item
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("");
            let name = item
                .get("name")
                .or_else(|| item.get("fixture"))
                .and_then(Value::as_str)
                .unwrap_or(kind);
            let depth_tokens = item.get("depth_tokens").and_then(Value::as_u64).unwrap_or(0) as u32;
            let prompt_tokens = item
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(depth_tokens as u64) as u32;
            let gen_tokens = item.get("tokens").and_then(Value::as_u64).unwrap_or(0) as u32;
            let is_prefill = kind.eq_ignore_ascii_case("prefill") || depth_tokens > 0;

            let label = if is_prefill {
                let d = if depth_tokens > 0 {
                    depth_tokens
                } else {
                    prompt_tokens
                };
                format!("pp{d}")
            } else if name.is_empty() {
                "tg".to_string()
            } else {
                format!("tg:{name}")
            };

            let key = label.clone();
            if !groups.contains_key(&key) {
                order.push(key.clone());
                groups.insert(
                    key.clone(),
                    GroupAgg {
                        test_label: label,
                        is_prefill,
                        n_prompt: if is_prefill { depth_tokens.max(prompt_tokens) } else { prompt_tokens },
                        n_gen: if is_prefill { 0 } else { gen_tokens },
                        ..Default::default()
                    },
                );
            }
            let agg = groups.get_mut(&key).unwrap();
            if prompt_tokens > agg.n_prompt {
                agg.n_prompt = prompt_tokens;
            }
            if !is_prefill && gen_tokens > agg.n_gen {
                agg.n_gen = gen_tokens;
            }
            if let Some(ts) = item
                .get("engine_tok_s")
                .or_else(|| item.get("tok_s"))
                .or_else(|| item.get("wall_tok_s"))
                .and_then(Value::as_f64)
            {
                agg.tok_s_vals.push(ts);
            }
            if let Some(acc) = item.get("acceptance_pct").and_then(Value::as_f64) {
                agg.accept_vals.push(acc);
            }
            if let Some(dl) = item.get("mean_draft_len").and_then(Value::as_f64) {
                agg.draft_len_vals.push(dl);
            }
            let ms = if is_prefill {
                item.get("prompt_ms").and_then(Value::as_f64)
            } else {
                item.get("decode_ms").and_then(Value::as_f64)
            };
            if let Some(m) = ms {
                agg.dur_ns_vals.push(m * 1_000_000.0);
            } else if let Some(ws) = item.get("wall_s").and_then(Value::as_f64) {
                agg.dur_ns_vals.push(ws * 1_000_000_000.0);
            }
        }
    }

    let mut rows = Vec::new();
    for key in order {
        let agg = &groups[&key];
        let (calc_mean, calc_std) = mean_and_stddev(&agg.tok_s_vals);
        let sum_entry = extract_basalt_summary_entry(summary_map, &key);
        let avg_ts = sum_entry
            .and_then(|s| s.get("tok_s_mean"))
            .and_then(Value::as_f64)
            .unwrap_or(calc_mean);
        let stddev_ts = sum_entry
            .and_then(|s| s.get("tok_s_stddev"))
            .and_then(Value::as_f64)
            .unwrap_or(calc_std);
        let accept_pct = sum_entry
            .and_then(|s| s.get("accept_pct_mean"))
            .and_then(Value::as_f64)
            .or_else(|| (!agg.accept_vals.is_empty()).then(|| mean_and_stddev(&agg.accept_vals).0));
        let draft_len = sum_entry
            .and_then(|s| s.get("draft_len_mean"))
            .and_then(Value::as_f64)
            .or_else(|| (!agg.draft_len_vals.is_empty()).then(|| mean_and_stddev(&agg.draft_len_vals).0));
        let avg_ns = mean_and_stddev(&agg.dur_ns_vals).0;

        rows.push(LlamaBenchRow {
            model_type: model_type.clone(),
            model_size: 0,
            n_prompt: agg.n_prompt,
            n_gen: if agg.is_prefill { 0 } else { agg.n_gen },
            n_gpu_layers: 0,
            flash_attn: true,
            type_k: kv_label.clone(),
            type_v: kv_label.clone(),
            avg_ts,
            stddev_ts,
            avg_ns,
            test_label: agg.test_label.clone(),
            accept_pct,
            draft_len,
        });
    }

    // Fallback when only `summary` entries are populated
    if rows.is_empty()
        && let Some(map) = summary_map
    {
        for (name, val) in map {
            let Some(avg_ts) = val.get("tok_s_mean").and_then(Value::as_f64) else {
                continue;
            };
            let stddev_ts = val.get("tok_s_stddev").and_then(Value::as_f64).unwrap_or(0.0);
            let accept_pct = val.get("accept_pct_mean").and_then(Value::as_f64);
            let draft_len = val.get("draft_len_mean").and_then(Value::as_f64);
            let is_prefill = name.starts_with("pp") || name.starts_with("prefill");
            let n_prompt = name
                .trim_start_matches(|c: char| !c.is_ascii_digit())
                .parse::<u32>()
                .unwrap_or(0);
            rows.push(LlamaBenchRow {
                model_type: model_type.clone(),
                model_size: 0,
                n_prompt,
                n_gen: 0,
                n_gpu_layers: 0,
                flash_attn: true,
                type_k: kv_label.clone(),
                type_v: kv_label.clone(),
                avg_ts,
                stddev_ts,
                avg_ns: 0.0,
                test_label: if is_prefill {
                    name.clone()
                } else {
                    format!("tg:{name}")
                },
                accept_pct,
                draft_len,
            });
        }
    }

    if rows.is_empty() {
        return Err(BenchError::Process(
            "basalt-bench returned no benchmark rows in JSON output.".to_string(),
        ));
    }

    Ok(rows)
}

struct TempShardLink(PathBuf);

impl Drop for TempShardLink {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

async fn bench_supports_ple_flag(bench_exe: &Path) -> bool {
    let mut cmd = Command::new(bench_exe);
    cmd.arg("--help")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    bibulm_runtime::configure_runtime_command(&mut cmd, bench_exe);

    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(5), cmd.output()).await else {
        return false;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    stdout.contains("--ple")
        || stdout.contains("--shard")
        || stderr.contains("--ple")
        || stderr.contains("--shard")
}

fn create_temp_shard_link(ple_path: &Path, target: &Path) -> std::io::Result<()> {
    if std::fs::hard_link(ple_path, target).is_ok() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::symlink_file(ple_path, target)
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(ple_path, target)
    }
    #[cfg(not(any(windows, unix)))]
    {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "hard links and symlinks are unsupported on this platform",
        ))
    }
}

fn stage_ple_split_shard(
    model_path: &Path,
    ple_path: &Path,
) -> Result<Option<TempShardLink>, BenchError> {
    if !ple_path.is_file() {
        return Err(BenchError::Process(format!(
            "N-gram / PLE file not found: {}",
            ple_path.display()
        )));
    }
    let file_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| BenchError::Process("Invalid model path for llama-bench".to_string()))?;
    let parent = model_path
        .parent()
        .ok_or_else(|| BenchError::Process("Invalid model parent directory".to_string()))?;

    let Some((prefix, total)) = bibulm_core::parse_split_shard_pattern(file_name) else {
        return Err(BenchError::Process(
            "This llama-bench build does not support --ple/--shard for single-file models; update llama.cpp or use a split GGUF.".to_string(),
        ));
    };

    let missing_target = (2..=total)
        .map(|i| parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf")))
        .find(|p| std::fs::symlink_metadata(p).is_err());

    let Some(target) = missing_target else {
        return Ok(None);
    };

    create_temp_shard_link(ple_path, &target).map_err(|e| {
        BenchError::Process(format!(
            "Failed to stage temporary PLE shard '{}' -> '{}': {e}. Place the N-gram/PLE file on the same drive as the model (or enable Windows Developer Mode for symlinks).",
            target.display(),
            ple_path.display()
        ))
    })?;

    Ok(Some(TempShardLink(target)))
}

/// Runs `llama-bench` as an isolated child process and parses its JSON sweep results.
pub async fn run_llama_bench(
    bench_exe: &Path,
    req: &LlamaBenchRequest,
) -> Result<Vec<LlamaBenchRow>, BenchError> {
    if !bench_exe.is_file() {
        return Err(BenchError::Process(format!(
            "llama-bench binary not found: {}",
            bench_exe.display()
        )));
    }
    let mut args = build_llama_bench_args(req);
    let mut _ple_guard: Option<TempShardLink> = None;

    if let Some(ple_path) = req
        .ple_path
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
    {
        if !ple_path.is_file() {
            return Err(BenchError::Process(format!(
                "N-gram / PLE file not found: {}",
                ple_path.display()
            )));
        }
        if bench_supports_ple_flag(bench_exe).await {
            args.push("--ple".to_string());
            args.push(ple_path.to_string_lossy().into_owned());
        } else {
            _ple_guard = stage_ple_split_shard(&req.model_path, ple_path)?;
        }
    }

    let mut cmd = Command::new(bench_exe);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    bibulm_runtime::configure_runtime_command(&mut cmd, bench_exe);

    let output = tokio::time::timeout(Duration::from_secs(900), cmd.output())
        .await
        .map_err(|_| BenchError::Process("llama-bench timed out after 15 minutes".to_string()))?
        .map_err(|e| BenchError::Process(format!("Failed to spawn llama-bench: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let chars: Vec<char> = stderr.chars().collect();
        let tail: String = chars[chars.len().saturating_sub(1200)..].iter().collect();
        return Err(BenchError::Process(format!(
            "llama-bench exited with status {:?}: {}",
            output.status.code(),
            tail.trim()
        )));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_llama_bench_json(&stdout)
}

/// Runs `basalt-bench` as an isolated child process and parses its JSON results.
pub async fn run_basalt_bench(
    bench_exe: &Path,
    req: &LlamaBenchRequest,
) -> Result<Vec<LlamaBenchRow>, BenchError> {
    if !bench_exe.is_file() {
        return Err(BenchError::Process(format!(
            "basalt-bench binary not found: {}",
            bench_exe.display()
        )));
    }
    let args = build_basalt_bench_args(req);
    let mut cmd = Command::new(bench_exe);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    bibulm_runtime::configure_runtime_command(&mut cmd, bench_exe);

    let output = tokio::time::timeout(Duration::from_secs(900), cmd.output())
        .await
        .map_err(|_| BenchError::Process("basalt-bench timed out after 15 minutes".to_string()))?
        .map_err(|e| BenchError::Process(format!("Failed to spawn basalt-bench: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let combined = if stderr.trim().is_empty() {
            stdout.as_ref()
        } else {
            stderr.as_ref()
        };
        let chars: Vec<char> = combined.chars().collect();
        let tail: String = chars[chars.len().saturating_sub(1200)..].iter().collect();
        return Err(BenchError::Process(format!(
            "basalt-bench exited with status {:?}: {}",
            output.status.code(),
            tail.trim()
        )));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let kv_fallback = req.basalt_kv.as_deref().unwrap_or("");
    parse_basalt_bench_json(&stdout, kv_fallback)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_args_and_parses_noisy_llama_bench_json() {
        let req = LlamaBenchRequest {
            model_path: PathBuf::from("C:/models/qwen.gguf"),
            model_id: "qwen".into(),
            runtime_tag: "b5200".into(),
            prompt_sizes: vec![512, 2048],
            gen_sizes: vec![128],
            n_gpu_layers: vec![99],
            flash_attn: vec![false, true],
            cache_types_k: vec!["f16".into(), "q8_0".into()],
            cache_types_v: vec![],
            threads: Some(8),
            batch_size: None,
            ubatch_size: None,
            repetitions: 3,
            ple_path: None,
            extra_args: vec!["-ncmoe 12".into()],
            basalt_fixtures: Vec::new(),
            basalt_kv: None,
            basalt_spec: None,
            basalt_max_context: None,
            basalt_gpu: None,
        };
        let args = build_llama_bench_args(&req);
        assert!(args.windows(2).any(|w| w == ["-o", "json"]));
        assert!(args.windows(2).any(|w| w == ["-p", "512,2048"]));
        assert!(args.windows(2).any(|w| w == ["-fa", "0,1"]));
        assert!(args.windows(2).any(|w| w == ["-ctk", "f16,q8_0"]));
        assert!(args.windows(2).any(|w| w == ["-ncmoe", "12"]));

        let noisy_stdout = r#"
ggml_cuda_init: found 1 CUDA devices
[
  {
    "model_type": "qwen3moe 30B.A3B Q4_K - Medium",
    "model_size": 18000000000,
    "n_prompt": 512,
    "n_gen": 0,
    "n_gpu_layers": 99,
    "flash_attn": 1,
    "type_k": "q8_0",
    "type_v": "q8_0",
    "avg_ts": 1450.25,
    "stddev_ts": 12.1,
    "avg_ns": 353000000.0
  },
  {
    "model_type": "qwen3moe 30B.A3B Q4_K - Medium",
    "model_size": 18000000000,
    "n_prompt": 0,
    "n_gen": 128,
    "n_gpu_layers": 99,
    "flash_attn": true,
    "type_k": "q8_0",
    "type_v": "q8_0",
    "avg_ts": 74.8,
    "stddev_ts": 0.9,
    "avg_ns": 1711000000.0
  }
]
"#;
        let rows = parse_llama_bench_json(noisy_stdout).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].test_label, "pp512");
        assert!(rows[0].flash_attn);
        assert_eq!(rows[0].avg_ts, 1450.25);
        assert_eq!(rows[1].test_label, "tg128");
        assert_eq!(rows[1].type_k, "q8_0");
    }

    #[test]
    fn stages_temporary_split_shard_for_ple_and_cleans_up_on_drop() {
        let dir = std::env::temp_dir().join(format!("bibulm_bench_ple_{}", uuid::Uuid::new_v4()));
        let ngram_dir = dir.join("ngram");
        std::fs::create_dir_all(&ngram_dir).unwrap();

        let shard1 = dir.join("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf");
        let shard2 = dir.join("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf");
        let ple_file = ngram_dir.join("Qwen4-35B-A3B-ngram-BF16.gguf");
        std::fs::write(&shard1, b"GGUF_SHARD1").unwrap();
        std::fs::write(&ple_file, b"GGUF_PLE_TABLE").unwrap();

        // Stages missing shard 2 and removes it on Drop while preserving original ple_file
        {
            let guard = stage_ple_split_shard(&shard1, &ple_file)
                .unwrap()
                .expect("expected temporary shard link");
            assert!(shard2.is_file());
            assert_eq!(std::fs::read(&shard2).unwrap(), b"GGUF_PLE_TABLE");
            drop(guard);
        }
        assert!(!shard2.exists(), "temporary shard link must be cleaned up");
        assert!(ple_file.is_file(), "original PLE file must remain intact");

        // Pre-existing shard 2 is never overwritten or deleted
        std::fs::write(&shard2, b"EXISTING_SHARD2").unwrap();
        let none_guard = stage_ple_split_shard(&shard1, &ple_file).unwrap();
        assert!(none_guard.is_none());
        assert_eq!(std::fs::read(&shard2).unwrap(), b"EXISTING_SHARD2");

        // Non-split single-file model returns descriptive error
        let single_model = dir.join("Qwen4-35B-single.gguf");
        std::fs::write(&single_model, b"GGUF_SINGLE").unwrap();
        assert!(stage_ple_split_shard(&single_model, &ple_file).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn builds_basalt_bench_args_and_parses_json_output() {
        let req = LlamaBenchRequest {
            model_path: PathBuf::from("C:/models/Gemma-4-12B-it-F8.basalt"),
            model_id: "gemma4-basalt".into(),
            runtime_tag: "v0.7.3".into(),
            prompt_sizes: vec![4096, 16384],
            gen_sizes: vec![],
            n_gpu_layers: vec![],
            flash_attn: vec![],
            cache_types_k: vec![],
            cache_types_v: vec![],
            threads: None,
            batch_size: None,
            ubatch_size: None,
            repetitions: 2,
            ple_path: None,
            extra_args: vec!["--vram-reserve-mib 512".into()],
            basalt_fixtures: vec!["conv".into(), "struct".into()],
            basalt_kv: Some("int8".into()),
            basalt_spec: Some(7),
            basalt_max_context: Some(16384),
            basalt_gpu: Some("0".into()),
        };

        let args = build_basalt_bench_args(&req);
        assert!(args.windows(2).any(|w| w == ["--model", "C:/models/Gemma-4-12B-it-F8.basalt"]));
        assert!(args.windows(2).any(|w| w == ["-o", "json"]));
        assert!(args.windows(2).any(|w| w == ["-p", "4096,16384"]));
        assert!(args.windows(2).any(|w| w == ["-t", "conv,struct"]));
        assert!(args.windows(2).any(|w| w == ["--spec", "7"]));
        let dash_pos = args.iter().position(|a| a == "--").unwrap();
        assert!(args[dash_pos + 1..].windows(2).any(|w| w == ["--kv", "int8"]));
        assert!(args[dash_pos + 1..].windows(2).any(|w| w == ["--max-context", "16384"]));
        assert!(args[dash_pos + 1..].windows(2).any(|w| w == ["--vram-reserve-mib", "512"]));

        let sample_json = r#"
[bench] loading Gemma-4-12B-it-F8.basalt
{
  "engine_version": "0.7.3",
  "model": "Gemma-4-12B",
  "kv": "int8",
  "results": [
    {
      "repetition": 1,
      "kind": "prefill",
      "depth_tokens": 4096,
      "prompt_tokens": 4100,
      "engine_tok_s": 2450.0,
      "prompt_ms": 1673.4
    },
    {
      "repetition": 1,
      "kind": "conv",
      "prompt_tokens": 84,
      "tokens": 1200,
      "engine_tok_s": 82.4,
      "decode_ms": 14563.1,
      "acceptance_pct": 64.5,
      "mean_draft_len": 4.2
    }
  ],
  "summary": {
    "conv": {
      "tok_s_mean": 83.1,
      "tok_s_stddev": 1.4,
      "accept_pct_mean": 65.0,
      "draft_len_mean": 4.3
    }
  }
}
"#;
        let rows = parse_basalt_bench_json(sample_json, "auto").unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].test_label, "pp4096");
        assert_eq!(rows[0].n_prompt, 4100);
        assert_eq!(rows[0].avg_ts, 2450.0);
        assert_eq!(rows[0].type_k, "int8");
        assert_eq!(rows[1].test_label, "tg:conv");
        assert_eq!(rows[1].n_gen, 1200);
        assert_eq!(rows[1].avg_ts, 83.1);
        assert_eq!(rows[1].stddev_ts, 1.4);
        assert_eq!(rows[1].accept_pct, Some(65.0));
        assert_eq!(rows[1].draft_len, Some(4.3));
    }
}
