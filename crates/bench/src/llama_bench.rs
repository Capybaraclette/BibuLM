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
    #[serde(default)]
    pub vllm_num_prompts: Option<u32>,
    #[serde(default)]
    pub vllm_request_rate: Option<String>,
    #[serde(default)]
    pub vllm_max_concurrency: Option<u32>,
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
    #[serde(default)]
    pub mean_ttft_ms: Option<f64>,
    #[serde(default)]
    pub mean_tpot_ms: Option<f64>,
    #[serde(default)]
    pub request_throughput: Option<f64>,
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
            n_gpu_layers: item
                .get("n_gpu_layers")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32,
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
            mean_ttft_ms: None,
            mean_tpot_ms: None,
            request_throughput: None,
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
        .or_else(|| {
            root.get("engine_info")
                .and_then(|e| e.get("model"))
                .and_then(Value::as_str)
        })
        .unwrap_or("basalt")
        .to_string();
    let kv_label = root
        .get("kv")
        .and_then(Value::as_str)
        .or_else(|| {
            root.get("engine_info")
                .and_then(|e| e.get("kv"))
                .and_then(Value::as_str)
        })
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(if kv_fallback.is_empty() {
            "auto"
        } else {
            kv_fallback
        })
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
            let kind = item.get("kind").and_then(Value::as_str).unwrap_or("");
            let name = item
                .get("name")
                .or_else(|| item.get("fixture"))
                .and_then(Value::as_str)
                .unwrap_or(kind);
            let depth_tokens = item
                .get("depth_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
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
                        n_prompt: if is_prefill {
                            depth_tokens.max(prompt_tokens)
                        } else {
                            prompt_tokens
                        },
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
            .or_else(|| {
                (!agg.draft_len_vals.is_empty()).then(|| mean_and_stddev(&agg.draft_len_vals).0)
            });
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
            mean_ttft_ms: None,
            mean_tpot_ms: None,
            request_throughput: None,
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
            let stddev_ts = val
                .get("tok_s_stddev")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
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
                mean_ttft_ms: None,
                mean_tpot_ms: None,
                request_throughput: None,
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

/// Execution context for running `vllm bench serve` inside a vLLM Docker container.
#[derive(Debug, Clone)]
pub struct VllmBenchContext<'a> {
    pub image: &'a str,
    pub upstream_host: &'a str,
    pub port: u16,
    pub served_model_name: &'a str,
    pub tokenizer_path_or_id: Option<&'a str>,
    pub local_model_dir: Option<&'a Path>,
    pub trust_remote_code: bool,
    pub hf_token: Option<&'a str>,
}

/// Builds `vllm bench serve` CLI arguments for a single `(prompt_len, output_len)` matrix point.
pub fn build_vllm_bench_args(
    base_url: &str,
    served_model_name: &str,
    prompt_len: u32,
    output_len: u32,
    req: &LlamaBenchRequest,
    tokenizer: Option<&str>,
    trust_remote_code: bool,
) -> Vec<String> {
    let num_prompts = req.vllm_num_prompts.unwrap_or(10).max(1);
    let request_rate = req
        .vllm_request_rate
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("inf");

    let mut args = vec![
        "bench".to_string(),
        "serve".to_string(),
        "--backend".to_string(),
        "openai".to_string(),
        "--base-url".to_string(),
        base_url.to_string(),
        "--model".to_string(),
        served_model_name.to_string(),
        "--dataset-name".to_string(),
        "random".to_string(),
        "--random-input-len".to_string(),
        prompt_len.max(1).to_string(),
        "--random-output-len".to_string(),
        output_len.max(1).to_string(),
        "--num-prompts".to_string(),
        num_prompts.to_string(),
        "--request-rate".to_string(),
        request_rate.to_string(),
        "--save-result".to_string(),
        "--result-dir".to_string(),
        "/tmp".to_string(),
        "--result-filename".to_string(),
        "bibulm_bench_result.json".to_string(),
    ];

    if let Some(tok) = tokenizer.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--tokenizer".to_string());
        args.push(tok.to_string());
    }
    if trust_remote_code {
        args.push("--trust-remote-code".to_string());
    }

    if let Some(mc) = req.vllm_max_concurrency.filter(|&c| c > 0) {
        args.push("--max-concurrency".to_string());
        args.push(mc.to_string());
    }

    for raw in &req.extra_args {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            args.extend(split_extra_args(trimmed));
        }
    }

    args
}

/// Parses a `vllm bench serve --save-result` JSON file into `pp` and `tg` [`LlamaBenchRow`] entries.
pub fn parse_vllm_bench_json(
    json_str: &str,
    prompt_len: u32,
    output_len: u32,
) -> Result<Vec<LlamaBenchRow>, BenchError> {
    let val: Value = serde_json::from_str(json_str)
        .map_err(|e| BenchError::Process(format!("Failed parsing vllm bench JSON: {e}")))?;

    let model_type = val
        .get("model_id")
        .or_else(|| val.get("model"))
        .and_then(Value::as_str)
        .unwrap_or("vllm")
        .to_string();
    let duration_ns = val.get("duration").and_then(Value::as_f64).unwrap_or(0.0) * 1e9;
    let input_ts = val
        .get("input_throughput")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let output_ts = val
        .get("output_throughput")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let mean_ttft_ms = val.get("mean_ttft_ms").and_then(Value::as_f64);
    let mean_tpot_ms = val.get("mean_tpot_ms").and_then(Value::as_f64);
    let request_throughput = val.get("request_throughput").and_then(Value::as_f64);
    let n_prompt = val
        .get("total_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(prompt_len as u64) as u32;
    let n_gen = val
        .get("total_output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(output_len as u64) as u32;

    let mut rows = Vec::with_capacity(2);
    if input_ts > 0.0 {
        rows.push(LlamaBenchRow {
            model_type: model_type.clone(),
            model_size: 0,
            n_prompt,
            n_gen: 0,
            n_gpu_layers: 99,
            flash_attn: true,
            type_k: "vllm".to_string(),
            type_v: "vllm".to_string(),
            avg_ts: input_ts,
            stddev_ts: 0.0,
            avg_ns: duration_ns,
            test_label: format!("pp{prompt_len}"),
            accept_pct: None,
            draft_len: None,
            mean_ttft_ms,
            mean_tpot_ms,
            request_throughput,
        });
    }
    if output_ts > 0.0 || rows.is_empty() {
        rows.push(LlamaBenchRow {
            model_type,
            model_size: 0,
            n_prompt: 0,
            n_gen,
            n_gpu_layers: 99,
            flash_attn: true,
            type_k: "vllm".to_string(),
            type_v: "vllm".to_string(),
            avg_ts: output_ts,
            stddev_ts: 0.0,
            avg_ns: duration_ns,
            test_label: format!("tg{output_len}"),
            accept_pct: None,
            draft_len: None,
            mean_ttft_ms,
            mean_tpot_ms,
            request_throughput,
        });
    }
    Ok(rows)
}

/// Runs `vllm bench serve` inside the configured vLLM Docker image against a running vLLM server.
pub async fn run_vllm_bench(
    ctx: &VllmBenchContext<'_>,
    req: &LlamaBenchRequest,
) -> Result<Vec<LlamaBenchRow>, BenchError> {
    let clean_image = ctx.image.trim();
    if !bibulm_runtime::is_valid_docker_image_ref(clean_image) {
        return Err(BenchError::Process(format!(
            "Invalid vLLM Docker image: {clean_image}"
        )));
    }
    let prompt_list = if req.prompt_sizes.is_empty() {
        vec![512u32]
    } else {
        req.prompt_sizes.clone()
    };
    let gen_list = if req.gen_sizes.is_empty() {
        vec![128u32]
    } else {
        req.gen_sizes.clone()
    };

    let tmp_dir = std::env::temp_dir().join(format!("bibulm_vllm_bench_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir)
        .map_err(|e| BenchError::Process(format!("Failed creating temp bench dir: {e}")))?;

    struct TempCleanup(PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = TempCleanup(tmp_dir.clone());

    let docker_ctx = bibulm_runtime::detect_docker_execution_context().await;

    let (net_args, base_url): (Vec<String>, String) = if docker_ctx.running_in_docker {
        if let Some(ref net) = docker_ctx.self_network {
            (
                vec!["--network".to_string(), net.clone()],
                format!("http://{}:{}", ctx.upstream_host, ctx.port),
            )
        } else {
            (
                vec!["--network".to_string(), "host".to_string()],
                format!("http://127.0.0.1:{}", ctx.port),
            )
        }
    } else if cfg!(target_os = "linux") {
        (
            vec!["--network".to_string(), "host".to_string()],
            format!("http://127.0.0.1:{}", ctx.port),
        )
    } else {
        (
            vec![
                "--add-host".to_string(),
                "host.docker.internal:host-gateway".to_string(),
            ],
            format!("http://host.docker.internal:{}", ctx.port),
        )
    };

    let mut volume_args = Vec::new();
    if docker_ctx.running_in_docker {
        let cache_vol = std::env::var("BIBULM_VLLM_HF_CACHE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "bibulm_vllm_hf_cache".to_string());
        volume_args.push("-v".to_string());
        volume_args.push(format!("{cache_vol}:/root/.cache/huggingface"));
    } else if let Some(ref cache_dir) = docker_ctx.hf_cache_host_dir {
        let _ = std::fs::create_dir_all(cache_dir);
        let host_cache = bibulm_runtime::strip_windows_verbatim_prefix(cache_dir);
        volume_args.push("-v".to_string());
        volume_args.push(format!("{host_cache}:/root/.cache/huggingface"));
    }

    let mut resolved_tokenizer = ctx.tokenizer_path_or_id.map(str::to_string);
    if let Some(local_dir) = ctx.local_model_dir
        && local_dir.is_dir()
    {
        if docker_ctx.running_in_docker {
            if let Some((src, dst)) =
                bibulm_runtime::resolve_dind_mount_source(&docker_ctx, local_dir)
            {
                volume_args.push("-v".to_string());
                volume_args.push(format!("{src}:{dst}:ro"));
                resolved_tokenizer = Some(local_dir.to_string_lossy().into_owned());
            }
        } else {
            let host_dir = bibulm_runtime::strip_windows_verbatim_prefix(local_dir);
            volume_args.push("-v".to_string());
            volume_args.push(format!("{host_dir}:/models/active:ro"));
            resolved_tokenizer = Some("/models/active".to_string());
        }
    }

    let mut all_rows = Vec::new();
    for &p_len in &prompt_list {
        for &g_len in &gen_list {
            let result_file = tmp_dir.join("result.json");
            let _ = std::fs::remove_file(&result_file);
            let cname = format!(
                "bibulm-vllm-bench-{}",
                &uuid::Uuid::new_v4().to_string()[..8]
            );

            let bench_args = build_vllm_bench_args(
                &base_url,
                ctx.served_model_name,
                p_len,
                g_len,
                req,
                resolved_tokenizer.as_deref(),
                ctx.trust_remote_code,
            );
            let mut docker_args = vec![
                "run".to_string(),
                "--name".to_string(),
                cname.clone(),
                "--label".to_string(),
                "bibulm.managed=true".to_string(),
            ];
            docker_args.extend(net_args.iter().cloned());
            docker_args.extend(volume_args.iter().cloned());
            if ctx.hf_token.map(str::trim).is_some_and(|t| !t.is_empty()) {
                docker_args.push("-e".to_string());
                docker_args.push("HF_TOKEN".to_string());
            }
            docker_args.extend([
                "--entrypoint".to_string(),
                "vllm".to_string(),
                clean_image.to_string(),
            ]);
            docker_args.extend(bench_args);

            let mut cmd = Command::new("docker");
            cmd.args(&docker_args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            if let Some(tok) = ctx.hf_token.map(str::trim).filter(|s| !s.is_empty()) {
                cmd.env("HF_TOKEN", tok);
            }
            #[cfg(target_os = "windows")]
            {
                const CREATE_NO_WINDOW: u32 = 0x08000000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let run_res = tokio::time::timeout(Duration::from_secs(900), cmd.output()).await;
            let output = match run_res {
                Ok(Ok(out)) => out,
                Ok(Err(e)) => {
                    bibulm_runtime::force_remove_docker_container(&cname).await;
                    return Err(BenchError::Process(format!(
                        "Failed to spawn docker vllm bench: {e}"
                    )));
                }
                Err(_) => {
                    bibulm_runtime::force_remove_docker_container(&cname).await;
                    return Err(BenchError::Process(
                        "vllm bench serve timed out after 15 minutes".to_string(),
                    ));
                }
            };

            if !output.status.success() {
                bibulm_runtime::force_remove_docker_container(&cname).await;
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
                    "vllm bench serve exited with status {:?}: {}",
                    output.status.code(),
                    tail.trim()
                )));
            }

            // Copy result JSON out of the container via Docker API so it works identically in DinD and host modes.
            let mut cp_cmd = Command::new("docker");
            cp_cmd
                .args([
                    "cp",
                    &format!("{cname}:/tmp/bibulm_bench_result.json"),
                    &result_file.to_string_lossy(),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            #[cfg(target_os = "windows")]
            {
                const CREATE_NO_WINDOW: u32 = 0x08000000;
                cp_cmd.creation_flags(CREATE_NO_WINDOW);
            }
            let cp_out = tokio::time::timeout(Duration::from_secs(15), cp_cmd.output()).await;
            bibulm_runtime::force_remove_docker_container(&cname).await;

            match cp_out {
                Ok(Ok(o)) if o.status.success() => {}
                Ok(Ok(o)) => {
                    let err = String::from_utf8_lossy(&o.stderr);
                    return Err(BenchError::Process(format!(
                        "vllm bench serve completed but copying result failed: {}",
                        err.trim()
                    )));
                }
                Ok(Err(e)) => {
                    return Err(BenchError::Process(format!(
                        "Failed to run docker cp for bench result: {e}"
                    )));
                }
                Err(_) => {
                    return Err(BenchError::Process(
                        "Timed out copying bench result from container".to_string(),
                    ));
                }
            }

            let json_raw = std::fs::read_to_string(&result_file).map_err(|e| {
                BenchError::Process(format!(
                    "vllm bench serve completed but result.json was not written: {e}"
                ))
            })?;
            let rows = parse_vllm_bench_json(&json_raw, p_len, g_len)?;
            all_rows.extend(rows);
        }
    }

    Ok(all_rows)
}

/// Execution context for running `strata bench run` against a running Strata server.
#[derive(Debug, Clone)]
pub struct StrataBenchContext<'a> {
    pub strata_exe: &'a Path,
    pub upstream_host: &'a str,
    pub port: u16,
    pub model_path: &'a Path,
    pub served_model_name: &'a str,
}

/// Builds `strata bench run` CLI arguments against a running Strata HTTP endpoint.
pub fn build_strata_bench_args(
    ctx: &StrataBenchContext<'_>,
    output_dir: &Path,
    req: &LlamaBenchRequest,
) -> Vec<String> {
    let mut args = vec![
        "bench".to_string(),
        "run".to_string(),
        "--url".to_string(),
        format!("http://{}:{}", ctx.upstream_host, ctx.port),
        "--out".to_string(),
        output_dir.to_string_lossy().into_owned(),
    ];
    let extra_tokens: Vec<String> = req
        .extra_args
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .flat_map(split_extra_args)
        .collect();
    let has_suite = extra_tokens
        .iter()
        .any(|t| t == "--suite" || t.starts_with("--suite="));
    let has_json = extra_tokens.iter().any(|t| t == "--json");
    if !has_suite {
        args.push("--suite".to_string());
        args.push("serving-smoke".to_string());
    }
    if !has_json {
        args.push("--json".to_string());
    }
    args.extend(extra_tokens);
    args
}

/// Parses Strata benchmark output (`results.json` in `output_dir` or JSON/summary on stdout)
/// into normalized [`LlamaBenchRow`] entries.
pub fn parse_strata_bench_results(
    output_dir: &Path,
    stdout: &str,
    model_label: &str,
) -> Result<Vec<LlamaBenchRow>, BenchError> {
    let results_file = output_dir.join("results.json");
    let raw_json = if results_file.is_file() {
        std::fs::read_to_string(&results_file).ok()
    } else {
        None
    };

    let text = raw_json.as_deref().unwrap_or(stdout).trim();
    if let Some(json_start) = text.find(['{', '[']) {
        let candidate = &text[json_start..];
        if let Ok(val) = serde_json::from_str::<Value>(candidate) {
            let mut rows = Vec::new();
            let entries: Vec<&Value> = if let Some(arr) = val.as_array() {
                arr.iter().collect()
            } else if let Some(arr) = val.get("results").and_then(|v| v.as_array()) {
                arr.iter().collect()
            } else if let Some(arr) = val.get("runs").and_then(|v| v.as_array()) {
                arr.iter().collect()
            } else {
                vec![&val]
            };

            for (idx, item) in entries.iter().enumerate() {
                let gen_ts = item
                    .get("gen_tok_s")
                    .or_else(|| item.get("median_gen_tok_s"))
                    .or_else(|| item.get("tg_tok_s"))
                    .or_else(|| item.get("output_throughput"))
                    .or_else(|| item.get("tok_s"))
                    .and_then(|v| v.as_f64());
                let prompt_ts = item
                    .get("prompt_tok_s")
                    .or_else(|| item.get("pp_tok_s"))
                    .or_else(|| item.get("prefill_tok_s"))
                    .or_else(|| item.get("input_throughput"))
                    .and_then(|v| v.as_f64());
                let ttft_ms = item
                    .get("ttft_ms")
                    .or_else(|| item.get("median_ttft_ms"))
                    .or_else(|| item.get("mean_ttft_ms"))
                    .and_then(|v| v.as_f64());
                let n_prompt = item
                    .get("prompt_tokens")
                    .or_else(|| item.get("n_prompt"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(512) as u32;
                let n_gen = item
                    .get("gen_tokens")
                    .or_else(|| item.get("output_tokens"))
                    .or_else(|| item.get("n_gen"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(128) as u32;
                let accept_pct = item
                    .get("accept_pct")
                    .or_else(|| item.get("draft_accept_pct"))
                    .and_then(|v| v.as_f64())
                    .or_else(|| {
                        item.get("accept_rate")
                            .and_then(|v| v.as_f64())
                            .map(|r| if r <= 1.0 { r * 100.0 } else { r })
                    });
                let case_name = item
                    .get("name")
                    .or_else(|| item.get("case"))
                    .or_else(|| item.get("label"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string);

                if let Some(pp) = prompt_ts
                    && pp > 0.0
                {
                    rows.push(LlamaBenchRow {
                        model_type: model_label.to_string(),
                        model_size: 0,
                        n_prompt,
                        n_gen: 0,
                        n_gpu_layers: 999,
                        flash_attn: true,
                        type_k: "strata".to_string(),
                        type_v: "strata".to_string(),
                        avg_ts: pp,
                        stddev_ts: 0.0,
                        avg_ns: 0.0,
                        test_label: case_name.clone().unwrap_or_else(|| format!("pp{n_prompt}")),
                        accept_pct: None,
                        draft_len: None,
                        mean_ttft_ms: ttft_ms,
                        mean_tpot_ms: None,
                        request_throughput: None,
                    });
                }
                if let Some(tg) = gen_ts
                    && tg > 0.0
                {
                    rows.push(LlamaBenchRow {
                        model_type: model_label.to_string(),
                        model_size: 0,
                        n_prompt,
                        n_gen,
                        n_gpu_layers: 999,
                        flash_attn: true,
                        type_k: "strata".to_string(),
                        type_v: "strata".to_string(),
                        avg_ts: tg,
                        stddev_ts: 0.0,
                        avg_ns: 0.0,
                        test_label: case_name.unwrap_or_else(|| format!("tg{n_gen}#{idx}")),
                        accept_pct,
                        draft_len: None,
                        mean_ttft_ms: ttft_ms,
                        mean_tpot_ms: Some(1000.0 / tg),
                        request_throughput: None,
                    });
                }
            }
            if !rows.is_empty() {
                return Ok(rows);
            }
        }
    }

    Err(BenchError::Process(format!(
        "Could not parse Strata benchmark results from output: {}",
        text.chars().take(300).collect::<String>()
    )))
}

/// Runs `strata bench run` against a loaded Strata HTTP server and parses its results.
pub async fn run_strata_bench(
    ctx: &StrataBenchContext<'_>,
    req: &LlamaBenchRequest,
) -> Result<Vec<LlamaBenchRow>, BenchError> {
    if !ctx.strata_exe.is_file() {
        return Err(BenchError::Process(format!(
            "strata binary not found: {}",
            ctx.strata_exe.display()
        )));
    }
    let tmp_dir =
        std::env::temp_dir().join(format!("bibulm_strata_bench_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir)
        .map_err(|e| BenchError::Process(format!("Failed creating temp Strata bench dir: {e}")))?;

    struct TempCleanup(PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = TempCleanup(tmp_dir.clone());

    let run_dir = tmp_dir.join("run");
    let args = build_strata_bench_args(ctx, &run_dir, req);
    let mut cmd = bibulm_runtime::build_strata_command(ctx.strata_exe);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    bibulm_runtime::configure_runtime_command(&mut cmd, ctx.strata_exe);

    let output = tokio::time::timeout(Duration::from_secs(900), cmd.output())
        .await
        .map_err(|_| BenchError::Process("strata bench timed out after 15 minutes".to_string()))?
        .map_err(|e| BenchError::Process(format!("Failed to spawn strata bench: {e}")))?;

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
            "strata bench exited with status {:?}: {}",
            output.status.code(),
            tail.trim()
        )));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_strata_bench_results(&run_dir, &stdout, ctx.served_model_name)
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
            vllm_num_prompts: None,
            vllm_request_rate: None,
            vllm_max_concurrency: None,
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
            vllm_num_prompts: None,
            vllm_request_rate: None,
            vllm_max_concurrency: None,
        };

        let args = build_basalt_bench_args(&req);
        assert!(
            args.windows(2)
                .any(|w| w == ["--model", "C:/models/Gemma-4-12B-it-F8.basalt"])
        );
        assert!(args.windows(2).any(|w| w == ["-o", "json"]));
        assert!(args.windows(2).any(|w| w == ["-p", "4096,16384"]));
        assert!(args.windows(2).any(|w| w == ["-t", "conv,struct"]));
        assert!(args.windows(2).any(|w| w == ["--spec", "7"]));
        let dash_pos = args.iter().position(|a| a == "--").unwrap();
        assert!(
            args[dash_pos + 1..]
                .windows(2)
                .any(|w| w == ["--kv", "int8"])
        );
        assert!(
            args[dash_pos + 1..]
                .windows(2)
                .any(|w| w == ["--max-context", "16384"])
        );
        assert!(
            args[dash_pos + 1..]
                .windows(2)
                .any(|w| w == ["--vram-reserve-mib", "512"])
        );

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

    #[test]
    fn builds_vllm_bench_args_and_parses_result_json() {
        let req = LlamaBenchRequest {
            model_path: PathBuf::from("hf://Qwen/Qwen4-35B-A3B-FP8"),
            model_id: "Qwen/Qwen4-35B-A3B-FP8".into(),
            runtime_tag: "latest".into(),
            prompt_sizes: vec![512],
            gen_sizes: vec![128],
            n_gpu_layers: vec![],
            flash_attn: vec![],
            cache_types_k: vec![],
            cache_types_v: vec![],
            threads: None,
            batch_size: None,
            ubatch_size: None,
            repetitions: 1,
            ple_path: None,
            extra_args: vec!["--ignore-eos".into()],
            basalt_fixtures: vec![],
            basalt_kv: None,
            basalt_spec: None,
            basalt_max_context: None,
            basalt_gpu: None,
            vllm_num_prompts: Some(20),
            vllm_request_rate: Some("inf".into()),
            vllm_max_concurrency: Some(4),
        };
        let args = build_vllm_bench_args(
            "http://host.docker.internal:53000",
            "qwen4",
            512,
            128,
            &req,
            Some("Qwen/Qwen4-35B-A3B-FP8"),
            true,
        );
        assert_eq!(&args[0..2], ["bench", "serve"]);
        assert!(
            args.windows(2)
                .any(|w| w == ["--base-url", "http://host.docker.internal:53000"])
        );
        assert!(args.windows(2).any(|w| w == ["--model", "qwen4"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--tokenizer", "Qwen/Qwen4-35B-A3B-FP8"])
        );
        assert!(args.iter().any(|a| a == "--trust-remote-code"));
        assert!(args.windows(2).any(|w| w == ["--num-prompts", "20"]));
        assert!(args.windows(2).any(|w| w == ["--max-concurrency", "4"]));
        assert!(args.iter().any(|a| a == "--ignore-eos"));

        let sample = r#"{
            "model_id": "qwen4",
            "duration": 4.5,
            "completed": 20,
            "total_input_tokens": 10240,
            "total_output_tokens": 2560,
            "request_throughput": 4.44,
            "input_throughput": 2275.5,
            "output_throughput": 568.9,
            "mean_ttft_ms": 42.3,
            "mean_tpot_ms": 6.8
        }"#;
        let rows = parse_vllm_bench_json(sample, 512, 128).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].test_label, "pp512");
        assert_eq!(rows[0].avg_ts, 2275.5);
        assert_eq!(rows[1].test_label, "tg128");
        assert_eq!(rows[1].avg_ts, 568.9);
        assert_eq!(rows[1].mean_ttft_ms, Some(42.3));
        assert_eq!(rows[1].mean_tpot_ms, Some(6.8));
        assert_eq!(rows[1].request_throughput, Some(4.44));
    }

    #[test]
    fn builds_strata_bench_args_and_parses_results_json() {
        let tmp = std::env::temp_dir().join(format!("bibulm_strata_unit_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let ctx = StrataBenchContext {
            strata_exe: Path::new("strata.exe"),
            upstream_host: "127.0.0.1",
            port: 54000,
            model_path: Path::new("C:/models/qwen38.gguf"),
            served_model_name: "qwen3.8",
        };
        let req = LlamaBenchRequest {
            model_path: PathBuf::from("C:/models/qwen38.gguf"),
            model_id: "qwen3.8".into(),
            runtime_tag: "v0.5.0".into(),
            prompt_sizes: vec![512],
            gen_sizes: vec![128],
            n_gpu_layers: vec![],
            flash_attn: vec![],
            cache_types_k: vec![],
            cache_types_v: vec![],
            threads: None,
            batch_size: None,
            ubatch_size: None,
            repetitions: 1,
            ple_path: None,
            extra_args: vec!["--suite short".into()],
            basalt_fixtures: vec![],
            basalt_kv: None,
            basalt_spec: None,
            basalt_max_context: None,
            basalt_gpu: None,
            vllm_num_prompts: None,
            vllm_request_rate: None,
            vllm_max_concurrency: None,
        };
        let run_dir = tmp.join("run");
        let args = build_strata_bench_args(&ctx, &run_dir, &req);
        assert_eq!(&args[0..2], ["bench", "run"]);
        assert!(
            args.windows(2)
                .any(|w| w == ["--url", "http://127.0.0.1:54000"])
        );
        assert!(args.windows(2).any(|w| w[0] == "--out"));
        assert!(args.iter().any(|a| a == "--json"));
        assert!(args.windows(2).any(|w| w == ["--suite", "short"]));

        let mut req_default = req.clone();
        req_default.extra_args.clear();
        let default_args = build_strata_bench_args(&ctx, &run_dir, &req_default);
        assert!(
            default_args
                .windows(2)
                .any(|w| w == ["--suite", "serving-smoke"])
        );
        assert!(default_args.iter().any(|a| a == "--json"));

        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::write(
            run_dir.join("results.json"),
            r#"{"results":[{"name":"short_chat","prompt_tokens":512,"gen_tokens":128,"prompt_tok_s":640.0,"gen_tok_s":46.5,"ttft_ms":180.0,"accept_pct":74.0}]}"#,
        )
        .unwrap();
        let rows = parse_strata_bench_results(&run_dir, "", "qwen3.8").unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].avg_ts, 640.0);
        assert_eq!(rows[1].avg_ts, 46.5);
        assert_eq!(rows[1].accept_pct, Some(74.0));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
