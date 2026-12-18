use crate::load_params::LoadConfig;

/// Returns the KV cache formats supported by Strata (`--kv`).
pub fn strata_supported_kv_formats() -> &'static [&'static str] {
    &["auto", "int8", "q4_0", "k8v4", "fp16"]
}

/// Returns the default KV cache format for Strata (`auto`).
pub fn strata_default_kv_format() -> &'static str {
    "auto"
}

/// Returns `true` when `config` explicitly targets the Strata engine or a Strata runtime ID.
pub fn is_strata_load_config(config: &LoadConfig) -> bool {
    config
        .engine
        .as_deref()
        .is_some_and(|e| e.eq_ignore_ascii_case("strata"))
        || config
            .runtime_id
            .as_deref()
            .is_some_and(|r| r.to_ascii_lowercase().starts_with("strata"))
}

/// Returns `true` if a local GGUF model belongs to an MoE family supported by Strata
/// (e.g. Qwen3/Qwen3.5/Qwen3.6/Qwen3.8/Qwen4 MoE, DeepSeek MoE, Inkling, Ornith, Hy4 Flash).
pub fn is_strata_supported_model(
    architecture: Option<&str>,
    display_name: &str,
    is_moe: bool,
    expert_count: Option<u32>,
    format: &str,
) -> bool {
    if !format.eq_ignore_ascii_case("gguf") {
        return false;
    }
    let moe = is_moe || expert_count.is_some_and(|e| e > 1);
    if !moe {
        return false;
    }

    let arch = architecture.unwrap_or("").trim().to_ascii_lowercase();
    let name = display_name.trim().to_ascii_lowercase();

    // Qwen MoE families (Qwen3-Next, Qwen3-MoE, Qwen3.5/3.6/3.8/4 MoE, Flash-Next)
    let is_qwen_moe = matches!(
        arch.as_str(),
        "qwen3next"
            | "qwen3_next"
            | "qwen3moe"
            | "qwen3_moe"
            | "qwen35moe"
            | "qwen3_5_moe"
            | "qwen36"
            | "qwen36moe"
            | "qwen38"
            | "qwen4"
            | "qwen4moe"
            | "qwen4_moe"
            | "qwen4_moe_text"
    ) || arch.starts_with("qwen35")
        || arch.starts_with("qwen36")
        || arch.starts_with("qwen38")
        || arch.starts_with("qwen4")
        || name.contains("qwen3.8")
        || name.contains("qwen3.6")
        || name.contains("qwen3.5")
        || name.contains("qwen4")
        || name.contains("qwen3-next")
        || name.contains("qwen3-coder")
        || name.contains("flash-next")
        || name.contains("qwen3-30b-a3b")
        || name.contains("qwen3-235b");

    // DeepSeek MoE families (DeepSeek V2/V3/R1/V4/DSv4)
    let is_deepseek_moe = matches!(
        arch.as_str(),
        "deepseek2" | "deepseek3" | "deepseek4" | "dsv4"
    ) || arch.starts_with("deepseek")
        || name.contains("deepseek-v3")
        || name.contains("deepseek-v4")
        || name.contains("deepseek-r1")
        || name.contains("dsv4");

    // Inkling, Ornith, and Hy4 Flash MoE families
    let is_other_strata_moe = arch.contains("inkling")
        || name.contains("inkling")
        || arch.contains("ornith")
        || name.contains("ornith")
        || arch.contains("hy4")
        || name.contains("hy4")
        || (arch.contains("hunyuan") && name.contains("flash"));

    is_qwen_moe || is_deepseek_moe || is_other_strata_moe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_strata_supported_moe_ggufs_and_rejects_others() {
        // Dense GGUF -> false
        assert!(!is_strata_supported_model(
            Some("qwen3"),
            "Qwen3-8B-Q4_K_M",
            false,
            None,
            "gguf"
        ));
        // Basalt / Safetensors -> false
        assert!(!is_strata_supported_model(
            Some("qwen4_moe"),
            "Qwen4-35B-A3B",
            true,
            Some(128),
            "basalt"
        ));
        assert!(!is_strata_supported_model(
            Some("qwen4_moe"),
            "Qwen4-35B-A3B",
            true,
            Some(128),
            "safetensors"
        ));
        // Qwen3.8 / Qwen4 / Qwen3-MoE -> true
        assert!(is_strata_supported_model(
            Some("qwen3next"),
            "Qwen3.8-Flash-Next-IQ3_S",
            true,
            Some(512),
            "gguf"
        ));
        assert!(is_strata_supported_model(
            Some("qwen4_moe_text"),
            "Qwen4-35B-A3B-Q4_K_M",
            true,
            Some(128),
            "gguf"
        ));
        assert!(is_strata_supported_model(
            Some("qwen3moe"),
            "Qwen3-30B-A3B-Q4_K_M",
            true,
            Some(128),
            "gguf"
        ));
        // DeepSeek MoE -> true
        assert!(is_strata_supported_model(
            Some("deepseek2"),
            "DeepSeek-V3-Q4_K_M",
            true,
            Some(256),
            "gguf"
        ));
        // Inkling / Ornith -> true
        assert!(is_strata_supported_model(
            Some("inkling"),
            "Inkling-2-Mini-IQ3_S",
            true,
            Some(64),
            "gguf"
        ));
        assert!(is_strata_supported_model(
            None,
            "Ornith-1.5-35B-A3B-UD-Q4_K_XL",
            true,
            Some(128),
            "gguf"
        ));
        // Unknown / unsupported MoE -> false
        assert!(!is_strata_supported_model(
            Some("mixtral"),
            "Mixtral-8x7B-v0.1-Q4_K_M",
            true,
            Some(8),
            "gguf"
        ));
    }
}
