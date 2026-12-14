/// Returns the supported vLLM `--kv-cache-dtype` values for a given model architecture.
pub fn vllm_supported_kv_dtypes(arch: Option<&str>) -> &'static [&'static str] {
    let low = arch.unwrap_or("").trim().to_ascii_lowercase();
    if low.contains("qwen4") {
        &["auto", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"]
    } else if low.contains("deepseek")
        || low.contains("gemma4")
        || low.contains("kimi")
        || low.contains("inkling")
        || low.contains("hy4")
    {
        &["auto", "fp8", "fp8_e4m3", "fp8_e5m2"]
    } else {
        &["auto", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"]
    }
}

/// Returns the default `--kv-cache-dtype` recommended for `arch` under vLLM.
pub fn vllm_default_kv_dtype(arch: Option<&str>) -> &'static str {
    let low = arch.unwrap_or("").trim().to_ascii_lowercase();
    if low.contains("qwen4") {
        "nvfp4"
    } else if low.contains("deepseek") {
        "fp8"
    } else {
        "auto"
    }
}

/// Returns recommended `(reasoning_parser, tool_call_parser)` for `vllm serve` based on architecture / name.
pub fn vllm_recommended_parsers(
    arch: Option<&str>,
    name: Option<&str>,
) -> (Option<&'static str>, Option<&'static str>) {
    let a = arch.unwrap_or("").trim().to_ascii_lowercase();
    let n = name.unwrap_or("").trim().to_ascii_lowercase();
    if a.contains("qwen4") || n.contains("qwen4") {
        (Some("qwen4"), Some("qwen4"))
    } else if a.contains("qwen3") || n.contains("qwen3") {
        (Some("qwen3"), Some("qwen3_xml"))
    } else if a.contains("qwen") || n.contains("qwen") {
        (None, Some("hermes"))
    } else if a.contains("deepseek") || n.contains("deepseek") {
        (Some("deepseek_r1"), Some("deepseek_v3"))
    } else if a.contains("gemma4") || n.contains("gemma-4") || n.contains("gemma4") {
        (Some("gemma4"), Some("gemma4"))
    } else if a.contains("glm") || n.contains("glm") {
        (Some("glm45"), Some("glm45"))
    } else if a.contains("kimi") || n.contains("kimi") {
        (Some("deepseek_r1"), Some("kimi_k2"))
    } else if a.contains("mistral") || n.contains("mistral") {
        (None, Some("mistral"))
    } else if a.contains("llama") || n.contains("llama") {
        (None, Some("llama3_json"))
    } else {
        (None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommends_qwen4_and_deepseek_vllm_parsers() {
        assert_eq!(
            vllm_recommended_parsers(Some("qwen4_moe_text"), Some("Qwen4-35B-A3B")),
            (Some("qwen4"), Some("qwen4"))
        );
        assert_eq!(vllm_default_kv_dtype(Some("qwen4_moe_text")), "nvfp4");
        assert!(vllm_supported_kv_dtypes(Some("qwen4")).contains(&"nvfp4"));
        assert_eq!(
            vllm_recommended_parsers(Some("deepseek_v4"), None),
            (Some("deepseek_r1"), Some("deepseek_v3"))
        );
    }
}
