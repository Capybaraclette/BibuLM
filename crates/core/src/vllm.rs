/// Validates and normalizes a HuggingFace repository identifier (`org/repo`),
/// stripping an optional `hf://` or `hf:\\` prefix and rejecting path traversal,
/// query strings, fragments, leading `-`/`.`, or extra path segments.
pub fn normalize_hf_repo_id(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    if let Some(rest) = s
        .strip_prefix("hf://")
        .or_else(|| s.strip_prefix("hf:\\\\"))
        .or_else(|| s.strip_prefix("hf:/"))
    {
        s = rest;
    }
    let normalized = s.replace('\\', "/");
    let clean = normalized.trim().trim_matches('/');
    if clean.is_empty() || clean.len() > 160 {
        return None;
    }
    let (org, repo) = clean.split_once('/')?;
    if repo.contains('/') {
        return None;
    }
    let is_valid_seg = |seg: &str| -> bool {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && !seg.contains("..")
            && !seg.starts_with('-')
            && !seg.starts_with('.')
            && seg
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    if !is_valid_seg(org) || !is_valid_seg(repo) {
        return None;
    }
    Some(format!("{org}/{repo}"))
}

/// Returns `true` when `raw` is a valid HuggingFace `org/repo` identifier.
pub fn is_valid_hf_repo_id(raw: &str) -> bool {
    normalize_hf_repo_id(raw).is_some()
}

/// Returns the supported vLLM `--kv-cache-dtype` values for a given model architecture.
pub fn vllm_supported_kv_dtypes(arch: Option<&str>) -> &'static [&'static str] {
    let low = arch.unwrap_or("").trim().to_ascii_lowercase();
    if low.contains("deepseek")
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

/// Returns the safe default `--kv-cache-dtype` recommended for `arch` under vLLM when GPU
/// compute capability is unknown (`fp8` for Qwen4/DeepSeek, `auto` otherwise).
pub fn vllm_default_kv_dtype(arch: Option<&str>) -> &'static str {
    let low = arch.unwrap_or("").trim().to_ascii_lowercase();
    if low.contains("qwen4") || low.contains("deepseek") {
        "fp8"
    } else {
        "auto"
    }
}

/// Returns the recommended `--kv-cache-dtype` for `arch` given the host GPU's NVIDIA compute
/// capability (`nvfp4` only on Blackwell SM100 / SM120; `fp8` on Ada SM89+, Hopper SM90, SM121;
/// `auto` on older NVIDIA GPUs, AMD ROCm, or unknown devices).
pub fn vllm_default_kv_dtype_for_gpu(
    arch: Option<&str>,
    has_nvidia: bool,
    sm_major: Option<u32>,
    sm_minor: Option<u32>,
) -> &'static str {
    let low = arch.unwrap_or("").trim().to_ascii_lowercase();
    if !has_nvidia {
        return "auto";
    }
    let supports_nvfp4 = sm_major == Some(10) || (sm_major == Some(12) && sm_minor == Some(0));
    let supports_fp8 = sm_major.is_some_and(|m| m >= 9)
        || (sm_major == Some(8) && sm_minor.is_some_and(|m| m >= 9));

    if low.contains("qwen4") {
        if supports_nvfp4 {
            "nvfp4"
        } else if supports_fp8 {
            "fp8"
        } else {
            "auto"
        }
    } else if low.contains("deepseek") {
        if supports_fp8 { "fp8" } else { "auto" }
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
    fn recommends_qwen4_and_deepseek_vllm_parsers_and_gpu_kv_dtypes() {
        assert_eq!(
            vllm_recommended_parsers(Some("qwen4_moe_text"), Some("Qwen4-35B-A3B")),
            (Some("qwen4"), Some("qwen4"))
        );
        assert_eq!(vllm_default_kv_dtype(Some("qwen4_moe_text")), "fp8");
        assert_eq!(
            vllm_default_kv_dtype_for_gpu(Some("qwen4_moe_text"), true, Some(12), Some(0)),
            "nvfp4"
        );
        assert_eq!(
            vllm_default_kv_dtype_for_gpu(Some("qwen4_moe_text"), true, Some(10), Some(0)),
            "nvfp4"
        );
        assert_eq!(
            vllm_default_kv_dtype_for_gpu(Some("qwen4_moe_text"), true, Some(12), Some(1)),
            "fp8"
        );
        assert_eq!(
            vllm_default_kv_dtype_for_gpu(Some("qwen4_moe_text"), true, Some(9), Some(0)),
            "fp8"
        );
        assert_eq!(
            vllm_default_kv_dtype_for_gpu(Some("qwen4_moe_text"), true, Some(8), Some(9)),
            "fp8"
        );
        assert_eq!(
            vllm_default_kv_dtype_for_gpu(Some("qwen4_moe_text"), true, Some(8), Some(6)),
            "auto"
        );
        assert_eq!(
            vllm_default_kv_dtype_for_gpu(Some("qwen4_moe_text"), false, None, None),
            "auto"
        );
        assert!(vllm_supported_kv_dtypes(Some("qwen4")).contains(&"nvfp4"));
        assert_eq!(
            vllm_recommended_parsers(Some("deepseek_v4"), None),
            (Some("deepseek_r1"), Some("deepseek_v3"))
        );
    }

    #[test]
    fn validates_and_normalizes_hf_repo_ids() {
        assert_eq!(
            normalize_hf_repo_id("Qwen/Qwen4-35B-A3B").as_deref(),
            Some("Qwen/Qwen4-35B-A3B")
        );
        assert_eq!(
            normalize_hf_repo_id("  hf://Qwen/Qwen4-35B-A3B-FP8/ ").as_deref(),
            Some("Qwen/Qwen4-35B-A3B-FP8")
        );
        assert!(!is_valid_hf_repo_id("../../api/whoami-v2#"));
        assert!(!is_valid_hf_repo_id("-evil/repo"));
        assert!(!is_valid_hf_repo_id("org/-evil"));
        assert!(!is_valid_hf_repo_id("org/repo?token=1"));
        assert!(!is_valid_hf_repo_id("single_segment"));
        assert!(!is_valid_hf_repo_id("a/b/c"));
        assert!(!is_valid_hf_repo_id("org/.."));
    }
}
