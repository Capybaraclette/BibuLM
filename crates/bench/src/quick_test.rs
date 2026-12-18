use bibulm_core::{
    BenchmarkRunRecord, LoadConfig, MemoryPlacementReport, SamplingParams,
    apply_sampling_to_openai_body, sanitize_openai_body_for_basalt,
    sanitize_openai_body_for_strata,
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Instant;
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum BenchError {
    #[error("HTTP error calling llama-server: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Upstream returned HTTP {status}: {body}")]
    UpstreamStatus { status: u16, body: String },
    #[error("Benchmark process error: {0}")]
    Process(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuickTestRequest {
    pub prompt_preset: String,
    pub custom_prompt: Option<String>,
    pub max_tokens: u32,
    pub reasoning_effort: Option<String>,
    pub sampling: Option<SamplingParams>,
    #[serde(default)]
    pub is_basalt: bool,
    #[serde(default)]
    pub is_strata: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuickTestStreamChunk {
    pub run_id: String,
    pub reasoning_delta: String,
    pub content_delta: String,
    pub elapsed_ms: f64,
    pub approx_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuickTestResult {
    pub record: BenchmarkRunRecord,
    pub reasoning_text: String,
    pub output_text: String,
    pub total_duration_ms: f64,
    pub prompt_eval_ms: f64,
    pub generation_ms: f64,
}

/// Expands a built-in prompt preset name into an actual benchmark prompt string.
pub fn resolve_preset_prompt(preset: &str, custom_prompt: Option<&str>) -> String {
    match preset {
        "Short QA" => "Explain in 3 concise bullet points how Mixture-of-Experts (MoE) sparse routing reduces active FLOPs per token compared to a dense transformer.".to_string(),
        "Code Gen" => "Write a clean, idiomatic Rust implementation of a lock-free ring buffer (SPSC) using std::sync::atomic with Acquire/Release memory ordering, plus a short unit test.".to_string(),
        "Long Prefill (4K)" => build_long_prefill_prompt(4096),
        "Long Prefill (8K)" => build_long_prefill_prompt(8192),
        "Reasoning Test" => "A datacenter has 3 GPU nodes. Node A has 2x the VRAM of Node B. Node C has 16 GB more VRAM than Node B. Together they total 144 GB of VRAM. If a 70B MoE model requires 42 GB for active attention+KV cache on one node and splits its remaining 46 GB of routed experts evenly across the remaining two nodes, determine each node's VRAM capacity and whether the placement fits without spillover. Show your step-by-step reasoning clearly.".to_string(),
        _ => custom_prompt
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Summarize the key architectural differences between KV cache quantization (Q8_0 vs F16) and Flash Attention in modern LLM inference.")
            .to_string(),
    }
}

fn build_long_prefill_prompt(approx_tokens: usize) -> String {
    let unit = "Telemetry log entry: node=gpu0 kv_quant=q8_0 flash_attn=on moe_cpu_layers=12 vram_mib=11840 ram_mib=6420 latency_ms=14.2 throughput_tps=68.4 status=nominal.\n";
    let tokens_per_unit = 36usize;
    let repeats = (approx_tokens / tokens_per_unit).max(16);
    let mut s = String::with_capacity(repeats * unit.len() + 256);
    s.push_str("You are analyzing a high-volume inference telemetry stream. Read all entries carefully and answer the final question in 2 sentences.\n\n");
    for i in 0..repeats {
        if i == repeats / 2 {
            s.push_str("ANOMALY_MARKER: node=gpu0 shared_wddm_spillover_mib=2450 throughput_tps=4.1 status=SPILLOVER_DETECTED.\n");
        } else {
            s.push_str(unit);
        }
    }
    s.push_str("\nQuestion: What anomaly occurred mid-stream, what was the spillover size in MiB, and what happened to throughput?");
    s
}

/// Executes a live streaming OpenAI `/v1/chat/completions` benchmark directly against
/// the managed `llama-server` loopback port and returns exact TTFT, pp/s, tg/s,
/// reasoning vs output token counts, and placement metadata.
#[allow(clippy::too_many_arguments)]
pub async fn run_quick_speed_test<F>(
    port: u16,
    model_id: String,
    runtime_tag: String,
    load_config: LoadConfig,
    placement: MemoryPlacementReport,
    peak_vram_mib: f64,
    peak_ram_mib: f64,
    req: QuickTestRequest,
    on_chunk: F,
) -> Result<QuickTestResult, BenchError>
where
    F: FnMut(QuickTestStreamChunk) + Send,
{
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    run_quick_speed_test_against_url(
        &url,
        &[],
        model_id.clone(),
        model_id,
        runtime_tag,
        load_config,
        placement,
        peak_vram_mib,
        peak_ram_mib,
        req,
        on_chunk,
    )
    .await
}

/// Executes a live streaming OpenAI `/v1/chat/completions` benchmark against an arbitrary
/// URL (local `llama-server` or a remote BibuLM Link peer via the local `tsnet` bridge).
#[allow(clippy::too_many_arguments)]
pub async fn run_quick_speed_test_against_url<F>(
    endpoint_url: &str,
    extra_headers: &[(&str, &str)],
    request_model_id: String,
    record_model_id: String,
    runtime_tag: String,
    load_config: LoadConfig,
    placement: MemoryPlacementReport,
    peak_vram_mib: f64,
    peak_ram_mib: f64,
    req: QuickTestRequest,
    mut on_chunk: F,
) -> Result<QuickTestResult, BenchError>
where
    F: FnMut(QuickTestStreamChunk) + Send,
{
    let run_id = Uuid::new_v4().to_string();
    let prompt_text = resolve_preset_prompt(&req.prompt_preset, req.custom_prompt.as_deref());

    let mut messages = Vec::new();
    if let Some(sp) = req
        .sampling
        .as_ref()
        .map(|s| s.system_prompt.trim())
        .filter(|s| !s.is_empty())
    {
        messages.push(json!({ "role": "system", "content": sp }));
    }
    messages.push(json!({ "role": "user", "content": prompt_text }));

    let mut body = json!({
        "model": request_model_id,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
        "max_tokens": req.max_tokens.max(16),
        "timings_per_token": true,
    });

    if let Some(obj) = body.as_object_mut() {
        if let Some(effort) = req
            .reasoning_effort
            .as_deref()
            .filter(|s| !s.is_empty() && *s != "default")
        {
            obj.insert("reasoning_effort".into(), json!(effort));
        }
        if let Some(s) = &req.sampling {
            apply_sampling_to_openai_body(obj, s, true);
        }
        if req.is_basalt {
            sanitize_openai_body_for_basalt(obj);
        } else if req.is_strata {
            sanitize_openai_body_for_strata(obj);
        }
    }

    let started = Instant::now();
    let resp = post_chat_stream(endpoint_url, &body, extra_headers).await?;

    let mut stream = resp.bytes_stream();
    let mut byte_buf: Vec<u8> = Vec::new();
    let mut ttft_ms: Option<f64> = None;
    let mut reasoning_text = String::new();
    let mut output_text = String::new();
    let mut reasoning_chunks: u32 = 0;
    let mut output_chunks: u32 = 0;

    let mut usage = StreamUsage::default();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        byte_buf.extend_from_slice(&bytes);

        for line in drain_complete_sse_lines(&mut byte_buf) {
            let Some(v) = sse_data_json(&line) else {
                continue;
            };

            let mut r_delta = String::new();
            let mut c_delta = String::new();
            if let Some(delta) = v
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|c| c.get("delta"))
            {
                if let Some(rc) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    reasoning_text.push_str(rc);
                    r_delta = rc.to_string();
                    reasoning_chunks += 1;
                }
                if let Some(cc) = delta.get("content").and_then(Value::as_str)
                    && !cc.is_empty()
                {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    output_text.push_str(cc);
                    c_delta = cc.to_string();
                    output_chunks += 1;
                }
            }

            if !r_delta.is_empty() || !c_delta.is_empty() {
                on_chunk(QuickTestStreamChunk {
                    run_id: run_id.clone(),
                    reasoning_delta: r_delta,
                    content_delta: c_delta,
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                    approx_tokens: reasoning_chunks + output_chunks,
                });
            }

            usage.absorb(&v);
        }
    }

    let total_duration_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft_final = ttft_ms.unwrap_or(total_duration_ms);
    let total_chunks = (reasoning_chunks + output_chunks).max(1);
    let prompt_tokens = usage.prompt_tokens;
    let total_gen_tokens = if usage.completion_tokens > 0 {
        usage.completion_tokens
    } else {
        reasoning_chunks + output_chunks
    };

    // Split total generated tokens accurately between reasoning vs answer.
    let (reasoning_tokens, output_tokens) = if reasoning_chunks == 0 {
        (0, total_gen_tokens)
    } else if output_chunks == 0 {
        (total_gen_tokens, 0)
    } else {
        let r = ((total_gen_tokens as f64) * (reasoning_chunks as f64 / total_chunks as f64))
            .round() as u32;
        (r.min(total_gen_tokens), total_gen_tokens.saturating_sub(r))
    };

    let (pp_ms, gen_ms, prompt_eval_tok_s, generation_tok_s) =
        usage.rates(ttft_final, total_duration_ms, total_gen_tokens);

    let record = BenchmarkRunRecord {
        id: run_id,
        created_at: bibulm_core::utc_now_rfc3339(),
        model_id: record_model_id,
        runtime_tag,
        kind: "quick_test".to_string(),
        prompt_preset: req.prompt_preset,
        prompt_tokens,
        reasoning_tokens,
        output_tokens,
        ttft_ms: ttft_final,
        prompt_eval_tok_s,
        generation_tok_s,
        peak_vram_mib,
        peak_ram_mib,
        placement,
        load_config,
        notes: None,
    };

    Ok(QuickTestResult {
        record,
        reasoning_text,
        output_text,
        total_duration_ms,
        prompt_eval_ms: pp_ms,
        generation_ms: gen_ms,
    })
}

/// POSTs a streaming chat completion; non-2xx replies become `UpstreamStatus` errors.
pub(crate) async fn post_chat_stream(
    endpoint_url: &str,
    body: &Value,
    extra_headers: &[(&str, &str)],
) -> Result<reqwest::Response, BenchError> {
    let mut req_builder = reqwest::Client::new().post(endpoint_url).json(body);
    for (k, v) in extra_headers {
        req_builder = req_builder.header(*k, *v);
    }
    let resp = req_builder.send().await?;
    if !resp.status().is_success() {
        return Err(BenchError::UpstreamStatus {
            status: resp.status().as_u16(),
            body: resp.text().await.unwrap_or_default(),
        });
    }
    Ok(resp)
}

/// JSON payload of one SSE `data:` line; `None` for other lines, blanks and `[DONE]`.
pub(crate) fn sse_data_json(line: &str) -> Option<Value> {
    let data = line.strip_prefix("data:")?.trim();
    if data.is_empty() || data == "[DONE]" {
        return None;
    }
    serde_json::from_str(data).ok()
}

/// Token counts and timings from a streamed completion: OpenAI `usage`, then llama-server's
/// more exact `timings` block, which wins when both are present.
#[derive(Default)]
pub(crate) struct StreamUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    prompt_per_second: Option<f64>,
    predicted_per_second: Option<f64>,
    prompt_ms: Option<f64>,
    predicted_ms: Option<f64>,
}

impl StreamUsage {
    pub(crate) fn absorb(&mut self, v: &Value) {
        let n = |obj: &Value, key: &str| obj.get(key).and_then(Value::as_u64).map(|x| x as u32);
        let f = |obj: &Value, key: &str| obj.get(key).and_then(Value::as_f64);
        if let Some(usage) = v.get("usage") {
            if let Some(x) = n(usage, "prompt_tokens") {
                self.prompt_tokens = x;
            }
            if let Some(x) = n(usage, "completion_tokens") {
                self.completion_tokens = x;
            }
            if let Some(x) = usage
                .get("prompt_tokens_details")
                .and_then(|d| n(d, "cached_tokens"))
            {
                self.cached_tokens = x;
            }
        }
        if let Some(t) = v.get("timings") {
            if let Some(x) = n(t, "cache_n") {
                self.cached_tokens = x;
            }
            if let Some(x) = n(t, "prompt_n") {
                self.prompt_tokens = x;
            }
            if let Some(x) = n(t, "predicted_n") {
                self.completion_tokens = x;
            }
            self.prompt_per_second = f(t, "prompt_per_second").or(self.prompt_per_second);
            self.predicted_per_second = f(t, "predicted_per_second").or(self.predicted_per_second);
            self.prompt_ms = f(t, "prompt_ms").or(self.prompt_ms);
            self.predicted_ms = f(t, "predicted_ms").or(self.predicted_ms);
        }
    }

    /// `(prompt_ms, generation_ms, prompt_tok_s, generation_tok_s)`, estimated from wall-clock
    /// time when the server sent no timings.
    pub(crate) fn rates(
        &self,
        ttft_ms: f64,
        total_ms: f64,
        gen_tokens: u32,
    ) -> (f64, f64, f64, f64) {
        let gen_ms = self
            .predicted_ms
            .unwrap_or_else(|| (total_ms - ttft_ms).max(1.0));
        let pp_ms = self.prompt_ms.unwrap_or(ttft_ms.max(1.0));
        let pp_tok_s = self
            .prompt_per_second
            .unwrap_or_else(|| (self.prompt_tokens as f64) / (pp_ms / 1000.0).max(0.001));
        let gen_tok_s = self
            .predicted_per_second
            .unwrap_or_else(|| (gen_tokens as f64) / (gen_ms / 1000.0).max(0.001));
        (pp_ms, gen_ms, pp_tok_s, gen_tok_s)
    }
}

/// Decodes complete `\n`-delimited lines from a raw byte buffer without splitting multi-byte UTF-8 sequences.
pub fn drain_complete_sse_lines(byte_buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(nl_pos) = byte_buf.iter().position(|&b| b == b'\n') {
        let line_bytes: Vec<u8> = byte_buf.drain(..=nl_pos).collect();
        lines.push(String::from_utf8_lossy(&line_bytes).trim().to_string());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_usage_prefers_server_timings_over_openai_usage() {
        assert!(sse_data_json("data: [DONE]").is_none());
        assert!(sse_data_json(": keep-alive").is_none());
        let mut u = StreamUsage::default();
        u.absorb(&sse_data_json(r#"data: {"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":2}}}"#).unwrap());
        assert_eq!(
            (u.prompt_tokens, u.completion_tokens, u.cached_tokens),
            (10, 5, 2)
        );
        u.absorb(&sse_data_json(r#"data: {"timings":{"prompt_n":12,"predicted_n":6,"cache_n":4,"predicted_per_second":30.0}}"#).unwrap());
        assert_eq!(
            (u.prompt_tokens, u.completion_tokens, u.cached_tokens),
            (12, 6, 4)
        );
        let (_, _, _, gen_tok_s) = u.rates(100.0, 1100.0, 6);
        assert_eq!(gen_tok_s, 30.0);
    }

    #[test]
    fn raw_byte_sse_drain_preserves_split_multibyte_utf8() {
        let emoji_line = "data: {\"content\":\"Café 🚀\"}\n".as_bytes();
        // Split right in the middle of 'é' and '🚀'
        let split_idx = emoji_line.len() - 4;
        let mut buf = Vec::new();
        buf.extend_from_slice(&emoji_line[..split_idx]);
        assert!(drain_complete_sse_lines(&mut buf).is_empty());

        buf.extend_from_slice(&emoji_line[split_idx..]);
        let lines = drain_complete_sse_lines(&mut buf);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("Café 🚀"));
        assert!(!lines[0].contains('\u{FFFD}'));
    }
}
