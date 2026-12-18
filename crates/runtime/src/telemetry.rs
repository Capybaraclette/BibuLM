use reqwest::Client;
use serde::{Deserialize, Serialize};

/// Live slot state returned by `llama-server GET /slots`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaSlotInfo {
    pub id: u32,
    pub is_processing: bool,
    pub n_ctx: u32,
    pub n_past: Option<u32>,
    pub n_decoded: Option<u32>,
    pub id_task: Option<i64>,
}

/// Combined live metrics + active slot breakdown scraped from `llama-server`
/// `/metrics` (Prometheus) and `/slots` (JSON).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlamaServerMetrics {
    pub port: u16,
    pub slots_total: usize,
    pub slots_processing: usize,
    pub kv_cache_usage_ratio: Option<f64>,
    pub kv_cache_tokens: Option<u64>,
    pub prompt_tokens_total: Option<u64>,
    pub predicted_tokens_total: Option<u64>,
    pub prompt_tok_s: Option<f64>,
    pub predicted_tok_s: Option<f64>,
    pub requests_processing: Option<u64>,
    pub requests_deferred: Option<u64>,
    #[serde(default)]
    pub expert_cache_hit_rate: Option<f64>,
    #[serde(default)]
    pub pcie_share: Option<f64>,
    #[serde(default)]
    pub drafts_accepted_rate: Option<f64>,
    pub slots: Vec<LlamaSlotInfo>,
}

#[derive(Debug, Default, PartialEq)]
pub struct ParsedPrometheusMetrics {
    pub kv_cache_usage_ratio: Option<f64>,
    pub kv_cache_tokens: Option<u64>,
    pub prompt_tokens_total: Option<u64>,
    pub predicted_tokens_total: Option<u64>,
    pub prompt_tok_s: Option<f64>,
    pub predicted_tok_s: Option<f64>,
    pub requests_processing: Option<u64>,
    pub requests_deferred: Option<u64>,
    pub expert_cache_hit_rate: Option<f64>,
    pub pcie_share: Option<f64>,
    pub drafts_accepted_rate: Option<f64>,
}

/// Fetches `/slots` and `/metrics` from a running `llama-server` instance on `127.0.0.1:{port}`.
pub async fn fetch_llama_server_metrics(
    client: &Client,
    port: u16,
) -> Result<LlamaServerMetrics, String> {
    fetch_runtime_server_metrics(client, "127.0.0.1", port).await
}

/// Fetches `/slots` (llama.cpp) and `/metrics` (Prometheus: llama.cpp or vLLM) from `{host}:{port}`.
pub async fn fetch_runtime_server_metrics(
    client: &Client,
    host: &str,
    port: u16,
) -> Result<LlamaServerMetrics, String> {
    let clean_host = if host.trim().is_empty() {
        "127.0.0.1"
    } else {
        host.trim()
    };
    let slots_url = format!("http://{clean_host}:{port}/slots");
    let metrics_url = format!("http://{clean_host}:{port}/metrics");

    let (slots_res, metrics_res) = tokio::join!(
        client.get(&slots_url).send(),
        client.get(&metrics_url).send(),
    );

    let mut out = LlamaServerMetrics {
        port,
        ..Default::default()
    };
    let mut got_any = false;

    if let Ok(resp) = slots_res
        && resp.status().is_success()
        && let Ok(val) = resp.json::<serde_json::Value>().await
        && let Some(arr) = val.as_array()
    {
        got_any = true;
        out.slots_total = arr.len();
        for item in arr {
            let id = item.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let is_processing = item
                .get("is_processing")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if is_processing {
                out.slots_processing += 1;
            }
            let n_ctx = item.get("n_ctx").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let n_past = item
                .get("n_past")
                .or_else(|| item.get("next_token").and_then(|nt| nt.get("n_past")))
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            let n_decoded = item
                .get("next_token")
                .and_then(|nt| nt.get("n_decoded"))
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            let id_task = item.get("id_task").and_then(|v| v.as_i64());
            out.slots.push(LlamaSlotInfo {
                id,
                is_processing,
                n_ctx,
                n_past,
                n_decoded,
                id_task,
            });
        }
    }

    if let Ok(resp) = metrics_res
        && resp.status().is_success()
        && let Ok(text) = resp.text().await
    {
        got_any = true;
        let parsed = if text.trim_start().starts_with('{')
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        {
            parse_strata_json_metrics(&val)
        } else {
            parse_prometheus_metrics(&text)
        };
        out.kv_cache_usage_ratio = parsed.kv_cache_usage_ratio;
        out.kv_cache_tokens = parsed.kv_cache_tokens;
        out.prompt_tokens_total = parsed.prompt_tokens_total;
        out.predicted_tokens_total = parsed.predicted_tokens_total;
        out.prompt_tok_s = parsed.prompt_tok_s;
        out.predicted_tok_s = parsed.predicted_tok_s;
        out.requests_processing = parsed.requests_processing;
        out.requests_deferred = parsed.requests_deferred;
        out.expert_cache_hit_rate = parsed.expert_cache_hit_rate;
        out.pcie_share = parsed.pcie_share;
        out.drafts_accepted_rate = parsed.drafts_accepted_rate;
        if out.slots_total == 0
            && let Some(running) = parsed.requests_processing
        {
            out.slots_processing = running as usize;
            out.slots_total = running as usize + parsed.requests_deferred.unwrap_or(0) as usize;
        }
    }

    if !got_any {
        return Err(format!("Unable to query /slots or /metrics on port {port}"));
    }

    Ok(out)
}

/// Parses `llama-server`'s Prometheus text exposition payload into typed metrics.
pub fn parse_prometheus_metrics(text: &str) -> ParsedPrometheusMetrics {
    let mut m = ParsedPrometheusMetrics::default();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(raw_key) = parts.next() else {
            continue;
        };
        let Some(raw_val) = parts.next() else {
            continue;
        };
        let Ok(val) = raw_val.parse::<f64>() else {
            continue;
        };
        let key = raw_key.split('{').next().unwrap_or(raw_key);
        match key {
            "llamacpp:kv_cache_usage_ratio"
            | "vllm:kv_cache_usage_perc"
            | "vllm:gpu_cache_usage_perc"
            | "strata:kv_cache_usage_ratio" => m.kv_cache_usage_ratio = Some(val),
            "llamacpp:kv_cache_tokens" => m.kv_cache_tokens = Some(val.max(0.0) as u64),
            "llamacpp:prompt_tokens_total" | "vllm:prompt_tokens_total" => {
                m.prompt_tokens_total = Some(val.max(0.0) as u64);
            }
            "llamacpp:tokens_predicted_total" | "vllm:generation_tokens_total" => {
                m.predicted_tokens_total = Some(val.max(0.0) as u64);
            }
            "llamacpp:prompt_tokens_seconds"
            | "vllm:avg_prompt_throughput_toks_per_s"
            | "strata:prompt_tok_s" => {
                m.prompt_tok_s = Some(val);
            }
            "llamacpp:predicted_tokens_seconds"
            | "vllm:avg_generation_throughput_toks_per_s"
            | "strata:live_tok_s"
            | "strata:gen_tok_s" => {
                m.predicted_tok_s = Some(val);
            }
            "llamacpp:requests_processing" | "vllm:num_requests_running" => {
                m.requests_processing = Some(val.max(0.0) as u64);
            }
            "llamacpp:requests_deferred" | "vllm:num_requests_waiting" => {
                m.requests_deferred = Some(val.max(0.0) as u64);
            }
            "strata:expert_cache_hit_rate" | "strata:hit_rate" => {
                m.expert_cache_hit_rate = Some(val);
            }
            "strata:pcie_share" => m.pcie_share = Some(val),
            _ => {}
        }
    }
    m
}

/// Parses Strata's JSON `GET /metrics` payload into [`ParsedPrometheusMetrics`].
pub fn parse_strata_json_metrics(val: &serde_json::Value) -> ParsedPrometheusMetrics {
    let f64_at = |keys: &[&str]| -> Option<f64> {
        keys.iter()
            .find_map(|k| val.get(*k).and_then(|v| v.as_f64()))
    };
    let u64_at = |keys: &[&str]| -> Option<u64> {
        keys.iter()
            .find_map(|k| val.get(*k).and_then(|v| v.as_u64()))
    };

    let drafts_offered = f64_at(&["drafts_offered"]);
    let drafts_accepted = f64_at(&["drafts_accepted"]);
    let drafts_accepted_rate = match (drafts_offered, drafts_accepted) {
        (Some(off), Some(acc)) if off > 0.0 => Some((acc / off).clamp(0.0, 1.0)),
        _ => None,
    };

    ParsedPrometheusMetrics {
        kv_cache_usage_ratio: f64_at(&["kv_cache_usage_ratio", "kv_usage"]),
        kv_cache_tokens: u64_at(&["kv_cache_tokens"]),
        prompt_tokens_total: u64_at(&["prompt_tokens_total"]),
        predicted_tokens_total: u64_at(&["predicted_tokens_total", "generated_tokens_total"]),
        prompt_tok_s: f64_at(&["prompt_tok_s", "prefill_tok_s"]),
        predicted_tok_s: f64_at(&["live_tok_s", "gen_tok_s", "predicted_tok_s"]),
        requests_processing: u64_at(&["requests_processing", "active_slots"]),
        requests_deferred: u64_at(&["requests_deferred", "queued_requests"]),
        expert_cache_hit_rate: f64_at(&["hit_rate", "expert_cache_hit_rate"]),
        pcie_share: f64_at(&["pcie_share"]),
        drafts_accepted_rate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_server_prometheus_metrics() {
        let sample = r#"
# HELP llamacpp:kv_cache_usage_ratio KV-cache usage. 1 means 100 percent usage.
# TYPE llamacpp:kv_cache_usage_ratio gauge
llamacpp:kv_cache_usage_ratio 0.245
llamacpp:kv_cache_tokens 2010
llamacpp:prompt_tokens_total 4512
llamacpp:tokens_predicted_total 1290
llamacpp:prompt_tokens_seconds 1420.5
llamacpp:predicted_tokens_seconds 78.2
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
"#;
        let parsed = parse_prometheus_metrics(sample);
        assert_eq!(parsed.kv_cache_usage_ratio, Some(0.245));
        assert_eq!(parsed.kv_cache_tokens, Some(2010));
        assert_eq!(parsed.prompt_tokens_total, Some(4512));
        assert_eq!(parsed.predicted_tokens_total, Some(1290));
        assert_eq!(parsed.prompt_tok_s, Some(1420.5));
        assert_eq!(parsed.predicted_tok_s, Some(78.2));
        assert_eq!(parsed.requests_processing, Some(1));
        assert_eq!(parsed.requests_deferred, Some(0));
    }

    #[test]
    fn parses_vllm_prometheus_metrics() {
        let sample = r#"
vllm:kv_cache_usage_perc{engine="0",model_name="qwen4"} 0.312
vllm:num_requests_running{engine="0",model_name="qwen4"} 3
vllm:num_requests_waiting{engine="0",model_name="qwen4"} 1
vllm:prompt_tokens_total{engine="0",model_name="qwen4"} 8192
vllm:generation_tokens_total{engine="0",model_name="qwen4"} 2048
vllm:avg_prompt_throughput_toks_per_s{engine="0"} 3400.5
vllm:avg_generation_throughput_toks_per_s{engine="0"} 112.4
"#;
        let parsed = parse_prometheus_metrics(sample);
        assert_eq!(parsed.kv_cache_usage_ratio, Some(0.312));
        assert_eq!(parsed.requests_processing, Some(3));
        assert_eq!(parsed.requests_deferred, Some(1));
        assert_eq!(parsed.prompt_tokens_total, Some(8192));
        assert_eq!(parsed.predicted_tokens_total, Some(2048));
        assert_eq!(parsed.prompt_tok_s, Some(3400.5));
        assert_eq!(parsed.predicted_tok_s, Some(112.4));
    }

    #[test]
    fn parses_strata_json_and_prometheus_metrics() {
        let json_val = serde_json::json!({
            "hit_rate": 0.915,
            "pcie_share": 0.08,
            "drafts_offered": 100,
            "drafts_accepted": 72,
            "live_tok_s": 44.8,
            "prompt_tok_s": 620.0,
            "kv_cache_usage_ratio": 0.42
        });
        let parsed_json = parse_strata_json_metrics(&json_val);
        assert_eq!(parsed_json.expert_cache_hit_rate, Some(0.915));
        assert_eq!(parsed_json.pcie_share, Some(0.08));
        assert!((parsed_json.drafts_accepted_rate.unwrap() - 0.72).abs() < 1e-6);
        assert_eq!(parsed_json.predicted_tok_s, Some(44.8));
        assert_eq!(parsed_json.prompt_tok_s, Some(620.0));
        assert_eq!(parsed_json.kv_cache_usage_ratio, Some(0.42));

        let prom =
            "strata:live_tok_s 48.2\nstrata:expert_cache_hit_rate 0.89\nstrata:pcie_share 0.11\n";
        let parsed_prom = parse_prometheus_metrics(prom);
        assert_eq!(parsed_prom.predicted_tok_s, Some(48.2));
        assert_eq!(parsed_prom.expert_cache_hit_rate, Some(0.89));
        assert_eq!(parsed_prom.pcie_share, Some(0.11));
    }
}
