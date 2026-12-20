use bibulm_core::{
    CliFlagValue, FlashAttentionMode, LoadConfig, MoeOffloadMode, ReasoningEffort, ReasoningFormat,
};
use std::path::Path;

/// Deterministically builds `strata launch` CLI arguments from a [`LoadConfig`].
pub fn build_strata_launch_args(config: &LoadConfig, host: &str, port: u16) -> Vec<String> {
    build_strata_launch_args_inner(config, Some((host, port)))
}

/// Builds editable `strata launch` CLI arguments without managed `--host`/`--port`.
pub fn build_editable_strata_args(config: &LoadConfig) -> Vec<String> {
    build_strata_launch_args_inner(config, None)
}

fn append_strata_endpoint_args(args: &mut Vec<String>, host: &str, port: u16) {
    if host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") {
        args.push("--access".to_string());
        args.push("local".to_string());
    } else {
        args.push("--access".to_string());
        args.push("address".to_string());
        args.push("--listen".to_string());
        args.push(host.to_string());
    }
    args.push("--port".to_string());
    args.push(port.to_string());
}

/// Builds `strata` CLI arguments from a raw custom command line, preserving user flags while
/// injecting managed `--no-tui`, `--restart`, `--access`/`--listen`, and `--port` when supervised.
pub fn build_strata_custom_args(raw: &str, endpoint: Option<(&str, u16)>) -> Vec<String> {
    let parsed = split_extra_args(raw);
    let mut args = Vec::with_capacity(parsed.len() + 10);
    let mut iter = parsed.into_iter().peekable();

    if let Some(first) = iter.peek()
        && !first.starts_with('-')
        && first.rsplit(['/', '\\']).next().is_some_and(|n| {
            n.eq_ignore_ascii_case("strata")
                || n.eq_ignore_ascii_case("strata.exe")
                || n.eq_ignore_ascii_case("strata.cmd")
                || n.eq_ignore_ascii_case("strata.bat")
        })
    {
        iter.next();
    }

    if !iter
        .peek()
        .is_some_and(|s| s.eq_ignore_ascii_case("launch") || s.eq_ignore_ascii_case("serve"))
    {
        args.push("launch".to_string());
    }

    let mut has_no_tui = false;
    let mut has_restart = false;
    while let Some(tok) = iter.next() {
        if endpoint.is_some()
            && (tok == "--host" || tok == "--listen" || tok == "--access" || tok == "--port")
        {
            let _ = iter.next();
            continue;
        }
        if endpoint.is_some()
            && (tok.starts_with("--host=")
                || tok.starts_with("--listen=")
                || tok.starts_with("--access=")
                || tok.starts_with("--port="))
        {
            continue;
        }
        if tok == "--no-tui" {
            has_no_tui = true;
        } else if tok == "--restart" {
            has_restart = true;
        }
        args.push(tok);
    }

    if let Some((host, port)) = endpoint {
        if !has_no_tui {
            args.push("--no-tui".to_string());
        }
        if !has_restart {
            args.push("--restart".to_string());
        }
        append_strata_endpoint_args(&mut args, host, port);
    }
    args
}

fn strata_extra_has_flag(config: &LoadConfig, flag: &str) -> bool {
    let eq_prefix = format!("{flag}=");
    config
        .extra_args
        .iter()
        .flat_map(|s| split_extra_args(s))
        .any(|tok| tok == flag || tok.starts_with(&eq_prefix))
}

/// Allowlist of structured `strata launch` flags accepted from the shared [`LoadConfig::cli_flags`]
/// map (which is primarily populated by the `llama.cpp` and `vLLM` catalogs).
/// `config.extra_args` and `config.custom_cli_args` remain open escape hatches for arbitrary/new Strata flags.
fn is_supported_strata_cli_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--kv"
            | "--context"
            | "--model"
            | "--family"
            | "--vision"
            | "--parallel"
            | "--tune"
            | "--preset"
            | "--save-preset"
            | "--set"
            | "--no-api-key"
            | "--plan"
            | "--vram-reserve-mib"
            | "--spec"
    )
}

fn strata_has_user_flag(config: &LoadConfig, flag: &str) -> bool {
    config.cli_flags.contains_key(flag) || strata_extra_has_flag(config, flag)
}

fn build_strata_launch_args_inner(
    config: &LoadConfig,
    endpoint: Option<(&str, u16)>,
) -> Vec<String> {
    if let Some(raw) = &config.custom_cli_args {
        return build_strata_custom_args(raw, endpoint);
    }

    let target =
        crate::strata::resolve_strata_launch_target(&config.model_path, config.ple_path.as_deref());
    let mut args = vec![
        "launch".to_string(),
        "--yes".to_string(),
        "--no-tui".to_string(),
        "--restart".to_string(),
        "--model-path".to_string(),
        target.model_path.to_string_lossy().into_owned(),
    ];

    if let Some(model_size) = target.model_size
        && !strata_has_user_flag(config, "--model")
    {
        args.push("--model".to_string());
        args.push(model_size);
    }

    if let Some(family) = target.family
        && !strata_has_user_flag(config, "--family")
    {
        args.push("--family".to_string());
        args.push(family);
    }

    if !strata_has_user_flag(config, "--vision") {
        let has_mmproj = config
            .mmproj_path
            .as_deref()
            .is_some_and(|p| !p.as_os_str().is_empty());
        if !config.enable_vision || !has_mmproj {
            args.push("--vision".to_string());
            args.push("off".to_string());
        } else {
            args.push("--vision".to_string());
            args.push("on".to_string());
        }
    }

    if let Some((host, port)) = endpoint {
        append_strata_endpoint_args(&mut args, host, port);
    }

    if let Some(CliFlagValue::Value(v)) = config.cli_flags.get("--context")
        && !v.trim().is_empty()
    {
        args.push("--context".to_string());
        args.push(v.trim().to_string());
    } else if config.ctx_size > 0 && !strata_extra_has_flag(config, "--context") {
        args.push("--context".to_string());
        args.push(config.ctx_size.to_string());
    }

    if let Some(kv_val) = config.cli_flags.get("--kv")
        && let CliFlagValue::Value(v) = kv_val
    {
        let trimmed = v.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            args.push("--kv".to_string());
            args.push(trimmed.to_string());
        }
    }

    let skip_managed = [
        "--kv",
        "--context",
        "--host",
        "--listen",
        "--access",
        "--port",
        "--model-path",
        "--no-tui",
        "--restart",
        "--yes",
    ];
    for (flag, value) in &config.cli_flags {
        let key = flag.trim();
        if key.is_empty() || skip_managed.contains(&key) || !is_supported_strata_cli_flag(key) {
            continue;
        }
        match value {
            CliFlagValue::Flag(true) => args.push(key.to_string()),
            CliFlagValue::Flag(false) => {}
            CliFlagValue::Value(v) => {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    args.push(key.to_string());
                    args.push(trimmed.to_string());
                }
            }
            CliFlagValue::MultiArg(values) => {
                let cleaned: Vec<String> = values
                    .iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !cleaned.is_empty() {
                    args.push(key.to_string());
                    args.extend(cleaned);
                }
            }
            CliFlagValue::Repeatable(values) => {
                for raw in values {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty() {
                        args.push(key.to_string());
                        args.push(trimmed.to_string());
                    }
                }
            }
        }
    }

    for raw in &config.extra_args {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            args.extend(split_extra_args(trimmed));
        }
    }
    args
}

/// Deterministically builds `basalt serve` CLI arguments from a [`LoadConfig`].
pub fn build_basalt_serve_args(config: &LoadConfig, host: &str, port: u16) -> Vec<String> {
    build_basalt_serve_args_inner(config, Some((host, port)))
}

/// Builds editable `basalt serve` CLI arguments without managed `--host`/`--port`.
pub fn build_editable_basalt_args(config: &LoadConfig) -> Vec<String> {
    build_basalt_serve_args_inner(config, None)
}

fn build_basalt_custom_args(raw: &str, endpoint: Option<(&str, u16)>) -> Vec<String> {
    let parsed = split_extra_args(raw);
    let mut args = Vec::with_capacity(parsed.len() + 6);
    let mut iter = parsed.into_iter().peekable();

    if let Some(first) = iter.peek()
        && !first.starts_with('-')
        && first.rsplit(['/', '\\']).next().is_some_and(|n| {
            n.eq_ignore_ascii_case("basalt") || n.eq_ignore_ascii_case("basalt.exe")
        })
    {
        iter.next();
    }

    if !iter.peek().is_some_and(|s| s.eq_ignore_ascii_case("serve")) {
        args.push("serve".to_string());
    }

    let mut has_health_loading = false;
    while let Some(tok) = iter.next() {
        if endpoint.is_some() && (tok == "--host" || tok == "--port") {
            let _ = iter.next();
            continue;
        }
        if endpoint.is_some() && (tok.starts_with("--host=") || tok.starts_with("--port=")) {
            continue;
        }
        if tok == "--health-loading" || tok.starts_with("--health-loading=") {
            has_health_loading = true;
        }
        args.push(tok);
    }

    if let Some((host, port)) = endpoint {
        args.push("--host".to_string());
        args.push(host.to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
        if !has_health_loading {
            args.push("--health-loading".to_string());
            args.push("503".to_string());
        }
    }
    args
}

fn build_basalt_serve_args_inner(
    config: &LoadConfig,
    endpoint: Option<(&str, u16)>,
) -> Vec<String> {
    if let Some(raw) = &config.custom_cli_args {
        return build_basalt_custom_args(raw, endpoint);
    }

    let mut args = vec![
        "serve".to_string(),
        config.model_path.to_string_lossy().into_owned(),
    ];

    if let Some(alias) = &config.model_alias
        && !alias.trim().is_empty()
    {
        args.push("--alias".to_string());
        args.push(alias.clone());
    }

    if let Some((host, port)) = endpoint {
        args.push("--host".to_string());
        args.push(host.to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
        if !config.cli_flags.contains_key("--health-loading") {
            args.push("--health-loading".to_string());
            args.push("503".to_string());
        }
    }

    args.push("--max-context".to_string());
    args.push(config.ctx_size.to_string());

    if config.parallel_slots > 1 {
        args.push("--max-running".to_string());
        args.push(config.parallel_slots.to_string());
    }

    if config.enable_vision && !config.cli_flags.contains_key("--vision") {
        args.push("--vision".to_string());
        args.push("dynamic".to_string());
    }

    if !config.cli_flags.contains_key("--gpu") {
        if !config.devices.is_empty() {
            args.push("--gpu".to_string());
            args.push(config.devices.join(","));
        } else if let Some(mg) = config.main_gpu {
            args.push("--gpu".to_string());
            args.push(mg.to_string());
        }
    }

    if config.reasoning.effort != ReasoningEffort::Default
        && !config.cli_flags.contains_key("--reasoning-effort")
    {
        let eff = match config.reasoning.effort {
            ReasoningEffort::Off => "none",
            ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High | ReasoningEffort::XHigh => "high",
            ReasoningEffort::Max => "max",
            ReasoningEffort::Default => "none",
        };
        args.push("--reasoning-effort".to_string());
        args.push(eff.to_string());
    }

    if let Some(budget) = config.reasoning.budget
        && budget > 0
        && !config.cli_flags.contains_key("--reasoning-budget-tokens")
    {
        args.push("--reasoning-budget-tokens".to_string());
        args.push(budget.to_string());
    }

    if let Some(seed) = config.seed {
        args.push("--seed".to_string());
        args.push(seed.to_string());
    }

    if let Some(rope_scaling) = config.rope_scaling {
        args.push("--rope-scaling".to_string());
        args.push(rope_scaling.as_cli_str().to_string());
    }
    if let Some(base) = config.rope_freq_base {
        args.push("--rope-freq-base".to_string());
        args.push(base.to_string());
    }
    if let Some(scale) = config.rope_freq_scale {
        args.push("--rope-freq-scale".to_string());
        args.push(scale.to_string());
    }
    if let Some(v) = config.yarn_ext_factor {
        args.push("--yarn-ext-factor".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = config.yarn_attn_factor {
        args.push("--yarn-attn-factor".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = config.yarn_beta_fast {
        args.push("--yarn-beta-fast".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = config.yarn_beta_slow {
        args.push("--yarn-beta-slow".to_string());
        args.push(v.to_string());
    }

    append_cli_flags_and_extra(&mut args, config);
    args
}

/// Resolves the authoritative `--served-model-name` configured for a vLLM launch.
pub fn resolve_vllm_served_model_name(config: &LoadConfig, fallback_model_id: &str) -> String {
    if let Some(val) = config.cli_flags.get("--served-model-name") {
        let from_flag = match val {
            CliFlagValue::Value(s) => Some(s.trim()),
            CliFlagValue::MultiArg(xs) | CliFlagValue::Repeatable(xs) => {
                xs.first().map(|s| s.trim())
            }
            CliFlagValue::Flag(_) => None,
        };
        if let Some(s) = from_flag.filter(|s| !s.is_empty()) {
            return s.to_string();
        }
    }
    if let Some(alias) = config
        .model_alias
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return alias.to_string();
    }
    fallback_model_id.to_string()
}

/// Deterministically builds arguments passed after `vllm serve` (positional `model_tag` first).
pub fn build_vllm_serve_args(
    config: &LoadConfig,
    model_arg: &str,
    endpoint: Option<(&str, u16)>,
) -> Vec<String> {
    build_vllm_serve_args_inner(config, model_arg, endpoint, None, None, None)
}

/// Builds `vllm serve` arguments while remapping host model/template paths in `custom_cli_args`
/// to their container mount paths.
pub fn build_vllm_serve_args_with_remap(
    config: &LoadConfig,
    model_arg: &str,
    endpoint: Option<(&str, u16)>,
    host_model_path: Option<&Path>,
    host_chat_template: Option<&Path>,
    container_chat_template: Option<&Path>,
) -> Vec<String> {
    build_vllm_serve_args_inner(
        config,
        model_arg,
        endpoint,
        host_model_path,
        host_chat_template,
        container_chat_template,
    )
}

/// Builds editable `vllm serve` CLI arguments without managed `--host`/`--port`.
pub fn build_editable_vllm_args(config: &LoadConfig) -> Vec<String> {
    let model_arg = crate::vllm_docker::hf_repo_from_path(&config.model_path)
        .unwrap_or_else(|| config.model_path.to_string_lossy().into_owned());
    build_vllm_serve_args_inner(config, &model_arg, None, None, None, None)
}

fn path_matches_host(tok: &str, host_path: &Path) -> bool {
    let norm = |s: &str| {
        s.trim()
            .trim_start_matches(r"\\?\")
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_string()
    };
    let a = norm(tok);
    let b = norm(&host_path.to_string_lossy());
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if cfg!(windows) {
        a.eq_ignore_ascii_case(&b)
    } else {
        a == b
    }
}

pub fn build_vllm_custom_args(raw: &str, endpoint: Option<(&str, u16)>) -> Vec<String> {
    build_vllm_custom_args_with_remap(raw, endpoint, None, None, None, None)
}

fn build_vllm_custom_args_with_remap(
    raw: &str,
    endpoint: Option<(&str, u16)>,
    host_model_path: Option<&Path>,
    container_model_arg: Option<&str>,
    host_chat_template: Option<&Path>,
    container_chat_template: Option<&Path>,
) -> Vec<String> {
    let parsed = split_extra_args(raw);
    let mut args = Vec::with_capacity(parsed.len() + 4);
    let mut iter = parsed.into_iter().peekable();

    if let Some(first) = iter.peek()
        && !first.starts_with('-')
        && first
            .rsplit(['/', '\\'])
            .next()
            .is_some_and(|n| n.eq_ignore_ascii_case("vllm"))
    {
        iter.next();
    }
    if iter.peek().is_some_and(|s| s.eq_ignore_ascii_case("serve")) {
        iter.next();
    }

    let remap_tok = |tok: String| -> String {
        if let (Some(hm), Some(cm)) = (host_model_path, container_model_arg)
            && path_matches_host(&tok, hm)
        {
            return cm.to_string();
        }
        if let (Some(ht), Some(ct)) = (host_chat_template, container_chat_template)
            && path_matches_host(&tok, ht)
        {
            return ct.to_string_lossy().into_owned();
        }
        tok
    };

    let mut legacy_model: Option<String> = None;
    while let Some(tok) = iter.next() {
        if endpoint.is_some() && (tok == "--host" || tok == "--port") {
            let _ = iter.next();
            continue;
        }
        if endpoint.is_some() && (tok.starts_with("--host=") || tok.starts_with("--port=")) {
            continue;
        }
        if tok == "--model" {
            if let Some(val) = iter.next() {
                legacy_model = Some(remap_tok(val));
            }
            continue;
        }
        if let Some(val) = tok.strip_prefix("--model=") {
            legacy_model = Some(remap_tok(val.to_string()));
            continue;
        }
        args.push(remap_tok(tok));
    }

    if let Some(m) = legacy_model {
        args.insert(0, m);
    }

    if let Some((host, port)) = endpoint {
        args.push("--host".to_string());
        args.push(host.to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
    }
    args
}

fn build_vllm_serve_args_inner(
    config: &LoadConfig,
    model_arg: &str,
    endpoint: Option<(&str, u16)>,
    host_model_path: Option<&Path>,
    host_chat_template: Option<&Path>,
    container_chat_template: Option<&Path>,
) -> Vec<String> {
    if let Some(raw) = &config.custom_cli_args {
        return build_vllm_custom_args_with_remap(
            raw,
            endpoint,
            host_model_path,
            Some(model_arg),
            host_chat_template,
            container_chat_template,
        );
    }

    // `vllm serve` requires the model tag/path as the first positional argument (deprecated `--model` removed in v0.13+).
    let mut args = vec![model_arg.to_string()];

    if let Some(alias) = &config.model_alias
        && !alias.trim().is_empty()
        && !config.cli_flags.contains_key("--served-model-name")
    {
        args.push("--served-model-name".to_string());
        args.push(alias.trim().to_string());
    }

    if let Some((host, port)) = endpoint {
        args.push("--host".to_string());
        args.push(host.to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
    }

    if config.ctx_size > 0 && !config.cli_flags.contains_key("--max-model-len") {
        args.push("--max-model-len".to_string());
        args.push(config.ctx_size.to_string());
    }

    if config.parallel_slots > 1 && !config.cli_flags.contains_key("--max-num-seqs") {
        args.push("--max-num-seqs".to_string());
        args.push(config.parallel_slots.to_string());
    }

    let explicit_device_count = config
        .devices
        .iter()
        .filter(|d| !d.trim().is_empty() && !d.eq_ignore_ascii_case("all"))
        .count();
    if explicit_device_count > 1
        && !config.cli_flags.contains_key("--tensor-parallel-size")
        && !config.cli_flags.contains_key("-tp")
    {
        args.push("--tensor-parallel-size".to_string());
        args.push(explicit_device_count.to_string());
    }

    if let Some(tpl) = &config.chat_template_file
        && !tpl.as_os_str().is_empty()
        && !config.cli_flags.contains_key("--chat-template")
    {
        args.push("--chat-template".to_string());
        args.push(tpl.to_string_lossy().into_owned());
    }

    if config.mtp_enabled && !config.cli_flags.contains_key("--speculative-config") {
        let num_spec = config.draft_max.unwrap_or(3).max(1);
        args.push("--speculative-config".to_string());
        if model_arg.to_ascii_lowercase().contains("qwen4") {
            args.push(format!(
                "{{\"method\":\"mtp\",\"num_speculative_tokens\":{num_spec},\"index_share_for_mtp_iteration\":true}}"
            ));
        } else {
            args.push(format!(
                "{{\"method\":\"mtp\",\"num_speculative_tokens\":{num_spec}}}"
            ));
        }
    }

    if let Some(seed) = config.seed
        && !config.cli_flags.contains_key("--seed")
    {
        args.push("--seed".to_string());
        args.push(seed.to_string());
    }

    append_cli_flags_and_extra(&mut args, config);
    args
}

fn append_cli_flags_and_extra(args: &mut Vec<String>, config: &LoadConfig) {
    // Structured flag overrides (full catalog coverage).
    for (flag, value) in &config.cli_flags {
        let key = flag.trim();
        if key.is_empty() {
            continue;
        }
        match value {
            CliFlagValue::Flag(true) => {
                args.push(key.to_string());
            }
            CliFlagValue::Flag(false) => {}
            CliFlagValue::Value(v) => {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    args.push(key.to_string());
                    args.push(trimmed.to_string());
                }
            }
            CliFlagValue::MultiArg(values) => {
                let cleaned: Vec<String> = values
                    .iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !cleaned.is_empty() {
                    args.push(key.to_string());
                    args.extend(cleaned);
                }
            }
            CliFlagValue::Repeatable(values) => {
                for raw in values {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty() {
                        args.push(key.to_string());
                        args.push(trimmed.to_string());
                    }
                }
            }
        }
    }

    // Raw escape hatch (tokenized safely if user put multiple args in one string).
    for raw in &config.extra_args {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            args.extend(split_extra_args(trimmed));
        }
    }
}

/// Deterministically builds `llama-server` CLI arguments from a [`LoadConfig`].
///
/// The returned argument list is suitable both for spawning `llama-server.exe` directly
/// and for rendering a live CLI preview in the UI.
pub fn build_llama_server_args(config: &LoadConfig, host: &str, port: u16) -> Vec<String> {
    build_llama_server_args_inner(config, Some((host, port)))
}

/// Builds the editable `llama-server` CLI arguments for a [`LoadConfig`] without managed `--host`/`--port`.
pub fn build_editable_llama_args(config: &LoadConfig) -> Vec<String> {
    build_llama_server_args_inner(config, None)
}

fn build_custom_args(raw: &str, endpoint: Option<(&str, u16)>) -> Vec<String> {
    let parsed = split_extra_args(raw);
    let mut args = Vec::with_capacity(parsed.len() + 4);
    let mut iter = parsed.into_iter().peekable();

    // If the user pasted a full command preview starting with `llama-server(.exe)`, drop the exe token.
    if let Some(first) = iter.peek()
        && !first.starts_with('-')
        && first.rsplit(['/', '\\']).next().is_some_and(|n| {
            n.eq_ignore_ascii_case("llama-server") || n.eq_ignore_ascii_case("llama-server.exe")
        })
    {
        iter.next();
    }

    while let Some(tok) = iter.next() {
        if endpoint.is_some() && (tok == "--host" || tok == "--port") {
            let _ = iter.next();
            continue;
        }
        if endpoint.is_some() && (tok.starts_with("--host=") || tok.starts_with("--port=")) {
            continue;
        }
        args.push(tok);
    }

    if let Some((host, port)) = endpoint {
        args.push("--host".to_string());
        args.push(host.to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
    }
    args
}

fn build_llama_server_args_inner(
    config: &LoadConfig,
    endpoint: Option<(&str, u16)>,
) -> Vec<String> {
    if let Some(raw) = &config.custom_cli_args {
        return build_custom_args(raw, endpoint);
    }

    let mut args = Vec::new();

    args.push("-m".to_string());
    args.push(config.model_path.to_string_lossy().into_owned());

    if let Some(alias) = &config.model_alias
        && !alias.trim().is_empty()
    {
        args.push("--alias".to_string());
        args.push(alias.clone());
    }

    if let Some((host, port)) = endpoint {
        args.push("--host".to_string());
        args.push(host.to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
    }

    if config.enable_vision
        && let Some(mmproj) = &config.mmproj_path
        && !mmproj.as_os_str().is_empty()
    {
        args.push("--mmproj".to_string());
        args.push(mmproj.to_string_lossy().into_owned());
        if !config.offload_mmproj {
            args.push("--no-mmproj-offload".to_string());
        }
    }

    if let Some(ple) = &config.ple_path
        && !ple.as_os_str().is_empty()
    {
        args.push("--ple".to_string());
        args.push(ple.to_string_lossy().into_owned());
    }

    // Context & batching
    args.push("-c".to_string());
    args.push(config.ctx_size.to_string());
    args.push("-b".to_string());
    args.push(config.batch_size.to_string());
    args.push("-ub".to_string());
    args.push(config.ubatch_size.to_string());
    args.push("-np".to_string());
    args.push(config.parallel_slots.max(1).to_string());

    if config.unified_kv_cache {
        args.push("-kvu".to_string());
    }
    if let Some(cache_ram) = config.cache_ram_mib {
        args.push("--cache-ram".to_string());
        args.push(cache_ram.to_string());
    }
    if let Some(ctx_shift) = config.context_shift {
        args.push(if ctx_shift {
            "--context-shift".to_string()
        } else {
            "--no-context-shift".to_string()
        });
    }

    // GPU offload & MoE selective placement
    if let Some(ngl) = config.gpu_layers {
        args.push("-ngl".to_string());
        args.push(ngl.to_string());
    }

    let has_manual_moe_override = !matches!(config.moe_offload, MoeOffloadMode::FullGpu);
    match &config.moe_offload {
        MoeOffloadMode::FullGpu => {}
        MoeOffloadMode::AllExpertsCpu => {
            args.push("--cpu-moe".to_string());
        }
        MoeOffloadMode::FirstNLayersExpertsCpu(n) => {
            args.push("--n-cpu-moe".to_string());
            args.push(n.to_string());
        }
        MoeOffloadMode::CustomOverrides(rules) => {
            for rule in rules {
                if !rule.pattern.trim().is_empty() && !rule.buffer.trim().is_empty() {
                    args.push("-ot".to_string());
                    args.push(format!("{}={}", rule.pattern.trim(), rule.buffer.trim()));
                }
            }
        }
    }

    // Avoid llama.cpp `--fit` overriding explicit MoE/tensor rules unless the user explicitly requested it.
    match (config.auto_fit, has_manual_moe_override) {
        (Some(true), _) => {
            args.push("--fit".to_string());
            args.push("on".to_string());
            if let Some(fit_ctx) = config.fit_ctx {
                args.push("--fit-ctx".to_string());
                args.push(fit_ctx.to_string());
            }
            if let Some(fit_target) = config.fit_target_mib {
                args.push("--fit-target".to_string());
                args.push(fit_target.to_string());
            }
        }
        (Some(false), _) | (None, true) => {
            args.push("--fit".to_string());
            args.push("off".to_string());
        }
        (None, false) => {}
    }

    if let Some(threads) = config.threads {
        args.push("-t".to_string());
        args.push(threads.to_string());
    }
    if let Some(threads_batch) = config.threads_batch {
        args.push("-tb".to_string());
        args.push(threads_batch.to_string());
    }
    if !config.devices.is_empty() {
        args.push("-dev".to_string());
        args.push(config.devices.join(","));
    }
    if let Some(split_mode) = config.split_mode {
        args.push("--split-mode".to_string());
        args.push(split_mode.as_cli_str().to_string());
    }
    if let Some(main_gpu) = config.main_gpu {
        args.push("-mg".to_string());
        args.push(main_gpu.to_string());
    }
    if let Some(ts) = &config.tensor_split
        && !ts.trim().is_empty()
    {
        args.push("-ts".to_string());
        args.push(ts.trim().to_string());
    }

    // KV Cache & Flash Attention
    if !config.offload_kv_cache {
        args.push("--no-kv-offload".to_string());
    }
    if config.flash_attention != FlashAttentionMode::Auto {
        args.push("-fa".to_string());
        args.push(config.flash_attention.as_cli_str().to_string());
    }
    if let Some(ctk) = config.cache_type_k {
        args.push("-ctk".to_string());
        args.push(ctk.as_cli_str().to_string());
    }
    if let Some(ctv) = config.cache_type_v {
        args.push("-ctv".to_string());
        args.push(ctv.as_cli_str().to_string());
    }

    // Memory / IO (skip legacy flags when explicit `--load-mode` is set in `cli_flags`)
    let has_explicit_load_mode = config.cli_flags.contains_key("--load-mode");
    if !has_explicit_load_mode {
        if !config.use_mmap {
            args.push("--no-mmap".to_string());
        }
        if config.use_mlock {
            args.push("--mlock".to_string());
        }
        if config.direct_io {
            args.push("--direct-io".to_string());
        }
    }

    // RoPE & YaRN
    if let Some(rope_scaling) = config.rope_scaling {
        args.push("--rope-scaling".to_string());
        args.push(rope_scaling.as_cli_str().to_string());
    }
    if let Some(base) = config.rope_freq_base {
        args.push("--rope-freq-base".to_string());
        args.push(base.to_string());
    }
    if let Some(scale) = config.rope_freq_scale {
        args.push("--rope-freq-scale".to_string());
        args.push(scale.to_string());
    }
    if let Some(v) = config.yarn_ext_factor {
        args.push("--yarn-ext-factor".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = config.yarn_attn_factor {
        args.push("--yarn-attn-factor".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = config.yarn_beta_fast {
        args.push("--yarn-beta-fast".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = config.yarn_beta_slow {
        args.push("--yarn-beta-slow".to_string());
        args.push(v.to_string());
    }

    // Jinja, templates & reasoning controls
    if config.jinja {
        args.push("--jinja".to_string());
    }
    if let Some(template_file) = &config.chat_template_file
        && !template_file.as_os_str().is_empty()
    {
        args.push("--chat-template-file".to_string());
        args.push(template_file.to_string_lossy().into_owned());
    } else if let Some(template) = &config.chat_template_override
        && !template.trim().is_empty()
    {
        args.push("--chat-template".to_string());
        args.push(template.clone());
    }

    if config.reasoning.format != ReasoningFormat::Auto {
        args.push("--reasoning-format".to_string());
        args.push(config.reasoning.format.as_cli_str().to_string());
    }
    if let Some(budget) = config.reasoning.budget {
        args.push("--reasoning-budget".to_string());
        args.push(budget.to_string());
    }
    if let Some(msg) = &config.reasoning.budget_message
        && !msg.is_empty()
    {
        args.push("--reasoning-budget-message".to_string());
        args.push(msg.clone());
    }

    // Build `--chat-template-kwargs` JSON when reasoning effort or enable_thinking is set.
    let mut template_kwargs = Vec::new();
    if config.reasoning.effort != ReasoningEffort::Default {
        template_kwargs.push(format!(
            "\"reasoning_effort\":\"{}\"",
            config.reasoning.effort.as_cli_str()
        ));
    }
    if let Some(enable_thinking) = config.reasoning.enable_thinking {
        template_kwargs.push(format!("\"enable_thinking\":{enable_thinking}"));
    }
    if !template_kwargs.is_empty() {
        args.push("--chat-template-kwargs".to_string());
        args.push(format!("{{{}}}", template_kwargs.join(",")));
    }

    // Multi-Token Prediction (MTP) & Speculative Decoding
    let spec_type_trimmed = config
        .mtp_spec_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let has_draft_path = config
        .draft_model_path
        .as_deref()
        .is_some_and(|p| !p.as_os_str().is_empty());
    let emit_spec_type = if config.mtp_enabled {
        Some(spec_type_trimmed.unwrap_or("draft-mtp"))
    } else if has_draft_path
        && spec_type_trimmed.is_some_and(bibulm_core::spec_type_uses_external_draft)
    {
        spec_type_trimmed
    } else {
        None
    };
    let emit_external_draft = config.uses_external_draft();

    if let Some(spec_type) = emit_spec_type {
        args.push("--spec-type".to_string());
        args.push(spec_type.to_string());
    }
    if emit_external_draft && let Some(draft) = &config.draft_model_path {
        args.push("-md".to_string());
        args.push(draft.to_string_lossy().into_owned());
        if let Some(ngld) = config.draft_gpu_layers {
            args.push("-ngld".to_string());
            args.push(ngld.to_string());
        }
    }
    if emit_spec_type.is_some() || emit_external_draft {
        if let Some(max) = config.draft_max {
            args.push("--spec-draft-n-max".to_string());
            args.push(max.to_string());
        }
        if let Some(min) = config.draft_min {
            args.push("--spec-draft-n-min".to_string());
            args.push(min.to_string());
        }
        if let Some(p_min) = config.draft_p_min {
            args.push("--spec-draft-p-min".to_string());
            args.push(p_min.to_string());
        }
    }

    // Misc
    if let Some(seed) = config.seed {
        args.push("-s".to_string());
        args.push(seed.to_string());
    }
    if config.embeddings {
        args.push("--embeddings".to_string());
    }

    // Always enable metrics/slots telemetry in llama-server for diagnostics.
    args.push("--metrics".to_string());

    append_cli_flags_and_extra(&mut args, config);

    args
}

/// Safely splits a raw extra-args string respecting single and double quotes.
pub fn split_extra_args(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '\\' if in_double => {
                if let Some(&next) = chars.peek() {
                    if next == '"' || next == '\\' {
                        current.push(chars.next().unwrap());
                    } else {
                        current.push(c);
                    }
                } else {
                    current.push(c);
                }
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(c),
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Formats `args` as a shell-escaped command-line argument string (without the executable).
pub fn format_cli_args(args: &[String]) -> String {
    args.iter()
        .map(|a| quote_arg(a))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Formats a shell-copyable CLI preview string for display in the Load Config modal.
pub fn format_cli_preview(server_exe: Option<&Path>, args: &[String]) -> String {
    let exe = server_exe
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| {
            if cfg!(windows) {
                "llama-server.exe".to_string()
            } else {
                "llama-server".to_string()
            }
        });
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_arg(&exe));
    for a in args {
        parts.push(quote_arg(a));
    }
    parts.join(" ")
}

fn quote_arg(a: &str) -> String {
    if a.is_empty()
        || a.chars()
            .any(|c| c.is_whitespace() || c == '"' || c == '{' || c == '}' || c == '\\')
    {
        // `split_extra_args` treats single-quoted segments literally, preserving UNC `\\` or trailing `\`.
        if (a.contains("\\\\") || a.ends_with('\\')) && !a.contains('\'') {
            format!("'{a}'")
        } else {
            format!("\"{}\"", a.replace('"', "\\\""))
        }
    } else {
        a.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bibulm_core::{KvQuantType, TensorOverride};

    #[test]
    fn builds_moe_hybrid_and_reasoning_flags() {
        let mut cfg = LoadConfig::new("C:/models/qwen3-30b-a3b-q4_k_m.gguf");
        cfg.ctx_size = 32768;
        cfg.moe_offload = MoeOffloadMode::FirstNLayersExpertsCpu(20);
        cfg.flash_attention = FlashAttentionMode::On;
        cfg.cache_type_k = Some(KvQuantType::Q8_0);
        cfg.cache_type_v = Some(KvQuantType::Q8_0);
        cfg.reasoning.effort = ReasoningEffort::High;
        cfg.reasoning.budget = Some(8192);
        cfg.reasoning.format = ReasoningFormat::Deepseek;

        let args = build_llama_server_args(&cfg, "127.0.0.1", 51001);

        assert!(args.windows(2).any(|w| w == ["--n-cpu-moe", "20"]));
        assert!(args.windows(2).any(|w| w == ["--fit", "off"]));
        assert!(args.windows(2).any(|w| w == ["-fa", "on"]));
        assert!(args.windows(2).any(|w| w == ["-ctk", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["-ctv", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-budget", "8192"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--reasoning-format", "deepseek"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--chat-template-kwargs", "{\"reasoning_effort\":\"high\"}"])
        );
    }

    #[test]
    fn builds_custom_tensor_override_flags() {
        let mut cfg = LoadConfig::new("C:/models/deepseek.gguf");
        cfg.moe_offload = MoeOffloadMode::CustomOverrides(vec![TensorOverride {
            pattern: r"blk\.\d+\.ffn_.*_exps\.weight".to_string(),
            buffer: "CPU".to_string(),
        }]);

        let args = build_llama_server_args(&cfg, "127.0.0.1", 51002);
        assert!(
            args.windows(2)
                .any(|w| w == ["-ot", r"blk\.\d+\.ffn_.*_exps\.weight=CPU"])
        );
        assert!(args.windows(2).any(|w| w == ["--fit", "off"]));
    }

    #[test]
    fn splits_quoted_extra_args() {
        let parsed = split_extra_args("--chat-template-kwargs '{\"foo\":\"bar\"}' --no-warmup");
        assert_eq!(
            parsed,
            vec!["--chat-template-kwargs", "{\"foo\":\"bar\"}", "--no-warmup"]
        );
    }

    #[test]
    fn builds_vision_toggle_chat_template_file_and_mtp_flags() {
        let mut cfg = LoadConfig::new("C:/models/qwen3.5-27b-mtp.gguf");
        cfg.mmproj_path = Some("C:/models/mmproj-qwen3.5-f16.gguf".into());
        cfg.enable_vision = false;
        cfg.chat_template_file = Some("C:/templates/qwen35.jinja".into());
        cfg.chat_template_override = Some("chatml".into());
        cfg.mtp_enabled = true;
        cfg.draft_max = Some(3);

        let args = build_llama_server_args(&cfg, "127.0.0.1", 51003);

        assert!(!args.iter().any(|a| a == "--mmproj"));
        assert!(
            args.windows(2)
                .any(|w| w == ["--chat-template-file", "C:/templates/qwen35.jinja"])
        );
        assert!(!args.iter().any(|a| a == "--chat-template"));
        assert!(args.windows(2).any(|w| w == ["--spec-type", "draft-mtp"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "3"]));

        cfg.enable_vision = true;
        cfg.offload_mmproj = false;
        let args_vis = build_llama_server_args(&cfg, "127.0.0.1", 51003);
        assert!(
            args_vis
                .windows(2)
                .any(|w| w == ["--mmproj", "C:/models/mmproj-qwen3.5-f16.gguf"])
        );
        assert!(args_vis.iter().any(|a| a == "--no-mmproj-offload"));
    }

    #[test]
    fn builds_structured_cli_flags_and_modern_draft_flags() {
        let mut cfg = LoadConfig::new("C:/models/main.gguf");
        cfg.draft_model_path = Some("C:/models/draft.gguf".into());
        cfg.draft_gpu_layers = Some(24);
        cfg.draft_max = Some(8);
        cfg.draft_min = Some(2);
        cfg.draft_p_min = Some(0.5);
        cfg.cache_type_k = Some(KvQuantType::F8E4m3);
        cfg.split_mode = Some(bibulm_core::SplitMode::Tensor);
        cfg.use_mmap = false;
        cfg.cli_flags.insert(
            "--load-mode".to_string(),
            CliFlagValue::Value("dio".to_string()),
        );
        cfg.cli_flags
            .insert("--swa-full".to_string(), CliFlagValue::Flag(true));
        cfg.cli_flags
            .insert("--no-warmup".to_string(), CliFlagValue::Flag(true));
        cfg.cli_flags.insert(
            "--control-vector-layer-range".to_string(),
            CliFlagValue::MultiArg(vec!["5".to_string(), "18".to_string()]),
        );
        cfg.cli_flags.insert(
            "--logit-bias".to_string(),
            CliFlagValue::Repeatable(vec!["15043+1".to_string(), "1234-2".to_string()]),
        );

        let args = build_llama_server_args(&cfg, "127.0.0.1", 51004);

        assert!(args.windows(2).any(|w| w == ["-ngld", "24"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "8"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-min", "2"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-p-min", "0.5"]));
        assert!(
            !args
                .iter()
                .any(|a| a == "--draft-max" || a == "--draft-min")
        );
        assert!(args.windows(2).any(|w| w == ["-ctk", "f8_e4m3"]));
        assert!(args.windows(2).any(|w| w == ["--split-mode", "tensor"]));
        assert!(args.windows(2).any(|w| w == ["--load-mode", "dio"]));
        assert!(!args.iter().any(|a| a == "--no-mmap"));
        assert!(args.iter().any(|a| a == "--swa-full"));
        assert!(args.iter().any(|a| a == "--no-warmup"));
        assert!(
            args.windows(3)
                .any(|w| w == ["--control-vector-layer-range", "5", "18"])
        );
        assert!(args.windows(2).any(|w| w == ["--logit-bias", "15043+1"]));
        assert!(args.windows(2).any(|w| w == ["--logit-bias", "1234-2"]));
    }

    #[test]
    fn custom_cli_args_override_generated_flags_and_manage_endpoint() {
        let mut cfg = LoadConfig::new(r"\\nas\models\my model.gguf");
        cfg.ctx_size = 32768;

        let editable = format_cli_args(&build_editable_llama_args(&cfg));
        assert!(!editable.contains("--host"));
        assert!(!editable.contains("--port"));
        assert!(editable.contains("-ctk q8_0"));
        assert!(editable.contains("-ctv q8_0"));
        assert_eq!(
            split_extra_args(&editable),
            build_editable_llama_args(&cfg),
            "editable args should round-trip losslessly"
        );

        cfg.custom_cli_args = Some(
            r#""C:\llama\llama-server.exe" -m "C:\m.gguf" --host 0.0.0.0 --port=9999 -c 4096 --no-warmup"#.into(),
        );
        let args = build_llama_server_args(&cfg, "127.0.0.1", 51005);
        assert_eq!(
            args,
            vec![
                "-m",
                r"C:\m.gguf",
                "-c",
                "4096",
                "--no-warmup",
                "--host",
                "127.0.0.1",
                "--port",
                "51005",
            ]
        );

        cfg.custom_cli_args = Some("/usr/local/bin/llama-server -m /models/m.gguf -c 2048".into());
        assert_eq!(
            build_llama_server_args(&cfg, "127.0.0.1", 51006),
            vec![
                "-m",
                "/models/m.gguf",
                "-c",
                "2048",
                "--host",
                "127.0.0.1",
                "--port",
                "51006"
            ]
        );
    }

    #[test]
    fn emits_spec_type_and_external_draft_together_for_dspark_and_dflash() {
        // Case 1: mtp_enabled=true with draft-dspark and draft_model_path set -> both --spec-type and -md emitted
        let mut cfg = LoadConfig::new("C:/models/inkling2.gguf");
        cfg.mtp_enabled = true;
        cfg.mtp_spec_type = Some("draft-dspark".into());
        cfg.draft_model_path = Some("C:/models/dspark.gguf".into());
        cfg.draft_gpu_layers = Some(99);
        cfg.draft_max = Some(4);
        let args = build_llama_server_args(&cfg, "127.0.0.1", 51007);
        assert!(
            args.windows(2)
                .any(|w| w == ["--spec-type", "draft-dspark"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["-md", "C:/models/dspark.gguf"])
        );
        assert!(args.windows(2).any(|w| w == ["-ngld", "99"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "4"]));

        // Case 2: mtp_enabled=false with draft-dflash and draft_model_path set -> both --spec-type and -md emitted
        let mut cfg2 = LoadConfig::new("C:/models/inkling2.gguf");
        cfg2.mtp_enabled = false;
        cfg2.mtp_spec_type = Some("draft-dflash".into());
        cfg2.draft_model_path = Some("C:/models/dflash.gguf".into());
        let args2 = build_llama_server_args(&cfg2, "127.0.0.1", 51008);
        assert!(
            args2
                .windows(2)
                .any(|w| w == ["--spec-type", "draft-dflash"])
        );
        assert!(
            args2
                .windows(2)
                .any(|w| w == ["-md", "C:/models/dflash.gguf"])
        );

        // Case 3: mtp_enabled=false with stale draft-mtp and draft_model_path -> only -md emitted
        let mut cfg3 = LoadConfig::new("C:/models/main.gguf");
        cfg3.mtp_enabled = false;
        cfg3.mtp_spec_type = Some("draft-mtp".into());
        cfg3.draft_model_path = Some("C:/models/draft.gguf".into());
        let args3 = build_llama_server_args(&cfg3, "127.0.0.1", 51009);
        assert!(!args3.iter().any(|a| a == "--spec-type"));
        assert!(
            args3
                .windows(2)
                .any(|w| w == ["-md", "C:/models/draft.gguf"])
        );

        // Case 4: mtp_enabled=true with draft-mtp and stale draft_model_path -> only --spec-type emitted
        let mut cfg4 = LoadConfig::new("C:/models/main.gguf");
        cfg4.mtp_enabled = true;
        cfg4.mtp_spec_type = Some("draft-mtp".into());
        cfg4.draft_model_path = Some("C:/models/draft.gguf".into());
        let args4 = build_llama_server_args(&cfg4, "127.0.0.1", 51010);
        assert!(args4.windows(2).any(|w| w == ["--spec-type", "draft-mtp"]));
        assert!(!args4.iter().any(|a| a == "-md"));
    }

    #[test]
    fn emits_ple_flag_when_ple_path_is_set() {
        let mut cfg = LoadConfig::new("C:/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf");
        cfg.ple_path = Some("C:/models/ngram/Qwen4-35B-A3B-ngram-BF16.gguf".into());
        let args = build_llama_server_args(&cfg, "127.0.0.1", 51011);
        assert!(
            args.windows(2)
                .any(|w| w == ["--ple", "C:/models/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"])
        );

        cfg.ple_path = None;
        let args_none = build_llama_server_args(&cfg, "127.0.0.1", 51011);
        assert!(!args_none.iter().any(|a| a == "--ple"));
    }

    #[test]
    fn builds_basalt_serve_args_with_health_loading_and_custom_override() {
        let mut cfg = LoadConfig::new("C:/models/Qwen4-35B-A3B-NVFP4.basalt");
        cfg.model_alias = Some("qwen4".into());
        cfg.ctx_size = 32768;
        cfg.parallel_slots = 2;
        // GGUF default cache_type_k=Q8_0 must NOT leak --kv int8 to Basalt unless --kv is explicitly set
        cfg.cache_type_k = Some(KvQuantType::Q8_0);
        cfg.enable_vision = true;
        cfg.reasoning.effort = ReasoningEffort::High;
        cfg.reasoning.budget = Some(4096);

        let args = build_basalt_serve_args(&cfg, "127.0.0.1", 52001);
        assert_eq!(args[0], "serve");
        assert_eq!(args[1], "C:/models/Qwen4-35B-A3B-NVFP4.basalt");
        assert!(args.windows(2).any(|w| w == ["--alias", "qwen4"]));
        assert!(args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args.windows(2).any(|w| w == ["--port", "52001"]));
        assert!(args.windows(2).any(|w| w == ["--health-loading", "503"]));
        assert!(args.windows(2).any(|w| w == ["--max-context", "32768"]));
        assert!(args.windows(2).any(|w| w == ["--max-running", "2"]));
        assert!(!args.iter().any(|a| a == "--kv"));
        assert!(args.windows(2).any(|w| w == ["--vision", "dynamic"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-effort", "high"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--reasoning-budget-tokens", "4096"])
        );

        cfg.cli_flags
            .insert("--kv".into(), CliFlagValue::Value("fp8".into()));
        let args_kv = build_basalt_serve_args(&cfg, "127.0.0.1", 52001);
        assert!(args_kv.windows(2).any(|w| w == ["--kv", "fp8"]));

        let editable = build_editable_basalt_args(&cfg);
        assert!(!editable.iter().any(|a| a == "--host" || a == "--port"));

        cfg.custom_cli_args =
            Some(r#""C:\basalt\bin\basalt.exe" serve C:\m.basalt --kv fp8 --port 9999"#.into());
        let custom = build_basalt_serve_args(&cfg, "127.0.0.1", 52002);
        assert_eq!(
            custom,
            vec![
                "serve",
                r"C:\m.basalt",
                "--kv",
                "fp8",
                "--host",
                "127.0.0.1",
                "--port",
                "52002",
                "--health-loading",
                "503",
            ]
        );
    }

    #[test]
    fn builds_vllm_serve_args_and_docker_run_plan_for_qwen4() {
        let mut cfg = LoadConfig::new("hf://Qwen/Qwen4-35B-A3B-FP8");
        cfg.engine = Some("vllm".into());
        cfg.model_alias = Some("qwen4-35b".into());
        cfg.ctx_size = 65536;
        cfg.parallel_slots = 4;
        cfg.mtp_enabled = true;
        cfg.draft_max = Some(3);
        cfg.cli_flags.insert(
            "--kv-cache-dtype".into(),
            CliFlagValue::Value("nvfp4".into()),
        );
        cfg.cli_flags.insert(
            "--reasoning-parser".into(),
            CliFlagValue::Value("qwen4".into()),
        );
        cfg.cli_flags.insert(
            "--tool-call-parser".into(),
            CliFlagValue::Value("qwen4".into()),
        );
        cfg.cli_flags
            .insert("--enable-auto-tool-choice".into(), CliFlagValue::Flag(true));

        let editable = build_editable_vllm_args(&cfg);
        assert_eq!(
            editable.first().map(String::as_str),
            Some("Qwen/Qwen4-35B-A3B-FP8")
        );
        assert!(!editable.iter().any(|a| a == "--model"));
        assert!(
            editable
                .windows(2)
                .any(|w| w == ["--served-model-name", "qwen4-35b"])
        );
        assert!(
            editable
                .windows(2)
                .any(|w| w == ["--max-model-len", "65536"])
        );
        assert!(editable.windows(2).any(|w| w == ["--max-num-seqs", "4"]));
        assert!(
            editable
                .windows(2)
                .any(|w| w == ["--kv-cache-dtype", "nvfp4"])
        );
        assert!(
            editable
                .windows(2)
                .any(|w| w == ["--reasoning-parser", "qwen4"])
        );
        assert!(
            editable
                .windows(2)
                .any(|w| w == ["--tool-call-parser", "qwen4"])
        );
        assert!(editable.iter().any(|a| a == "--enable-auto-tool-choice"));
        assert!(editable.windows(2).any(|w| {
            w[0] == "--speculative-config"
                && w[1].contains("\"method\":\"mtp\"")
                && w[1].contains("\"index_share_for_mtp_iteration\":true")
        }));

        let ctx = crate::vllm_docker::DockerExecutionContext {
            running_in_docker: false,
            self_container_id: None,
            self_network: None,
            hf_cache_host_dir: Some(std::path::PathBuf::from(
                r"\\?\C:\Users\dev\.cache\huggingface",
            )),
            self_mounts: Vec::new(),
            models_host_volume: None,
        };
        let plan = crate::vllm_docker::build_vllm_docker_run_plan(
            "vllm/vllm-openai:qwen4",
            "vllm-cuda",
            &cfg,
            "Qwen/Qwen4-35B-A3B-FP8",
            53001,
            Some("hf_secret_123"),
            &ctx,
        )
        .unwrap();
        // Secret HF_TOKEN must never appear in docker_args; passed via env_vars instead.
        assert!(!plan.docker_args.iter().any(|a| a.contains("hf_secret_123")));
        assert!(plan.docker_args.windows(2).any(|w| w == ["-e", "HF_TOKEN"]));
        assert_eq!(
            plan.env_vars,
            vec![("HF_TOKEN".to_string(), "hf_secret_123".to_string())]
        );
        assert!(
            !plan
                .redacted_docker_args
                .iter()
                .any(|a| a.contains("hf_secret_123"))
        );
        assert!(
            plan.redacted_docker_args
                .iter()
                .any(|a| a == "HF_TOKEN=***")
        );
        // Verbatim \\?\ prefix must be stripped before passing -v to Docker
        assert!(!plan.docker_args.iter().any(|a| a.contains(r"\\?\")));
        assert!(plan.docker_args.iter().any(|a| a == "--ipc=host"));
        assert!(
            plan.docker_args
                .windows(2)
                .any(|w| w == ["-e", "PYTHONFAULTHANDLER=1"])
        );
        assert!(
            plan.docker_args
                .windows(2)
                .any(|w| w == ["--entrypoint", "vllm"])
        );
        assert!(
            plan.docker_args
                .windows(2)
                .any(|w| w == ["serve", "Qwen/Qwen4-35B-A3B-FP8"])
        );
        assert!(
            plan.docker_args
                .iter()
                .any(|a| a == "VLLM_USE_RUST_FRONTEND=1")
        );
    }

    #[test]
    fn hardens_docker_plan_devices_dind_mounts_and_custom_cli_remap() {
        let mut cfg = LoadConfig::new("hf://Qwen/Qwen4-35B-A3B-FP8");
        cfg.engine = Some("vllm".into());
        cfg.devices = vec!["0,privileged".into()];
        let ctx = crate::vllm_docker::DockerExecutionContext::default();
        assert!(
            crate::vllm_docker::build_vllm_docker_run_plan(
                "vllm/vllm-openai:qwen4",
                "vllm-cuda",
                &cfg,
                "qwen4",
                53002,
                None,
                &ctx,
            )
            .is_err()
        );

        // TP=2 with main_gpu=Some(0) must pass --gpus all instead of pinning 1 GPU
        cfg.devices.clear();
        cfg.main_gpu = Some(0);
        cfg.cli_flags.insert(
            "--tensor-parallel-size".into(),
            CliFlagValue::Value("2".into()),
        );
        let tp_plan = crate::vllm_docker::build_vllm_docker_run_plan(
            "vllm/vllm-openai:qwen4",
            "vllm-cuda",
            &cfg,
            "qwen4",
            53003,
            None,
            &ctx,
        )
        .unwrap();
        assert!(
            tp_plan
                .docker_args
                .windows(2)
                .any(|w| w == ["--gpus", "all"])
        );

        // DinD without safe mount for local dir must error instead of emitting --volumes-from
        let tmp = std::env::temp_dir().join(format!("bibulm_dind_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let mut local_cfg = LoadConfig::new(&tmp);
        local_cfg.engine = Some("vllm".into());
        let dind_ctx = crate::vllm_docker::DockerExecutionContext {
            running_in_docker: true,
            self_container_id: Some("bibulm_self".into()),
            self_network: None,
            hf_cache_host_dir: None,
            self_mounts: Vec::new(),
            models_host_volume: None,
        };
        let err = crate::vllm_docker::build_vllm_docker_run_plan(
            "vllm/vllm-openai:latest",
            "vllm-cuda",
            &local_cfg,
            "local-qwen4",
            53004,
            None,
            &dind_ctx,
        )
        .unwrap_err();
        assert!(err.contains("Docker-in-Docker"));

        // Host local dir + custom CLI remaps host model_path & legacy --model to positional /models/active
        local_cfg.custom_cli_args = Some(format!(
            "vllm serve --model \"{}\" --enforce-eager --port 9000",
            tmp.display()
        ));
        let host_plan = crate::vllm_docker::build_vllm_docker_run_plan(
            "vllm/vllm-openai:latest",
            "vllm-cuda",
            &local_cfg,
            "local-qwen4",
            53005,
            None,
            &ctx,
        )
        .unwrap();
        assert!(!host_plan.docker_args.iter().any(|a| a == "--volumes-from"));
        assert_eq!(
            host_plan.vllm_args.first().map(String::as_str),
            Some("/models/active")
        );
        assert!(!host_plan.vllm_args.iter().any(|a| a == "--model"));
        assert!(!host_plan.vllm_args.iter().any(|a| a == "9000"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn builds_strata_launch_args_with_minimal_controls_and_custom_override() {
        let mut cfg = LoadConfig::new("C:/models/Qwen3.8-Flash-Next-IQ3_S.gguf");
        cfg.engine = Some("strata".into());
        cfg.ctx_size = 32768;
        cfg.cli_flags
            .insert("--kv".into(), CliFlagValue::Value("int8".into()));
        cfg.extra_args = vec!["--vram-reserve-mib 1024".into()];

        let args = build_strata_launch_args(&cfg, "127.0.0.1", 54001);
        assert_eq!(args[0], "launch");
        assert!(args.contains(&"--yes".to_string()));
        assert!(args.contains(&"--no-tui".to_string()));
        assert!(args.contains(&"--restart".to_string()));
        assert!(
            args.windows(2)
                .any(|w| { w == ["--model-path", "C:/models/Qwen3.8-Flash-Next-IQ3_S.gguf"] })
        );
        assert!(args.windows(2).any(|w| w == ["--access", "local"]));
        assert!(args.windows(2).any(|w| w == ["--port", "54001"]));
        assert!(args.windows(2).any(|w| w == ["--vision", "off"]));
        assert!(!args.iter().any(|a| a == "--host"));
        assert!(args.windows(2).any(|w| w == ["--context", "32768"]));
        assert!(args.windows(2).any(|w| w == ["--kv", "int8"]));
        assert!(args.windows(2).any(|w| w == ["--vram-reserve-mib", "1024"]));

        // Qwen4 PLE GGUF resolves parent folder + --model + --family + --vision off
        let mut ple_cfg = LoadConfig::new(
            "C:/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        );
        ple_cfg.engine = Some("strata".into());
        ple_cfg.ple_path =
            Some("C:/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-ngram-BF16.gguf".into());
        ple_cfg.ctx_size = 131072;
        let ple_args = build_strata_launch_args(&ple_cfg, "127.0.0.1", 51000);
        assert!(
            ple_args
                .windows(2)
                .any(|w| w == ["--model-path", "C:/models/Qwen4-35B-A3B-GSQ-RCO-GGUF"])
        );
        assert!(
            ple_args
                .windows(2)
                .any(|w| w == ["--model", "GSQ-RCO-IQ3_XXS"])
        );
        assert!(
            ple_args
                .windows(2)
                .any(|w| w == ["--family", "qwen4-35b-a3b"])
        );
        assert!(ple_args.windows(2).any(|w| w == ["--vision", "off"]));

        let lan_args = build_strata_launch_args(&cfg, "0.0.0.0", 54003);
        assert!(lan_args.windows(2).any(|w| w == ["--access", "address"]));
        assert!(lan_args.windows(2).any(|w| w == ["--listen", "0.0.0.0"]));
        assert!(lan_args.windows(2).any(|w| w == ["--port", "54003"]));

        // "auto" KV omits --kv so Strata uses its own default
        cfg.cli_flags
            .insert("--kv".into(), CliFlagValue::Value("auto".into()));
        let args_auto = build_strata_launch_args(&cfg, "127.0.0.1", 54001);
        assert!(!args_auto.iter().any(|a| a == "--kv"));

        let editable = build_editable_strata_args(&cfg);
        assert!(
            !editable
                .iter()
                .any(|a| a == "--host" || a == "--access" || a == "--listen" || a == "--port")
        );

        cfg.custom_cli_args =
            Some(r#"strata.cmd launch --model-path C:\m.gguf --kv k8v4 --port 9999"#.into());
        let custom = build_strata_launch_args(&cfg, "127.0.0.1", 54002);
        assert_eq!(
            custom,
            vec![
                "launch",
                "--model-path",
                r"C:\m.gguf",
                "--kv",
                "k8v4",
                "--no-tui",
                "--restart",
                "--access",
                "local",
                "--port",
                "54002",
            ]
        );
    }

    #[test]
    fn strata_filters_foreign_cli_flags_and_preserves_supported_and_extra_args() {
        let mut cfg = LoadConfig::new("C:/models/Qwen3.8-Flash-Next-IQ3_S.gguf");
        cfg.engine = Some("strata".into());
        cfg.ctx_size = 32768;

        // Foreign llama.cpp and vLLM flags should be ignored.
        cfg.cli_flags
            .insert("--swa-full".into(), CliFlagValue::Flag(true));
        cfg.cli_flags
            .insert("--no-warmup".into(), CliFlagValue::Flag(true));
        cfg.cli_flags
            .insert("--prio".into(), CliFlagValue::Value("2".into()));
        cfg.cli_flags
            .insert("--load-mode".into(), CliFlagValue::Value("mmap".into()));
        cfg.cli_flags
            .insert("--moe-cache-mib".into(), CliFlagValue::Value("4096".into()));
        cfg.cli_flags.insert(
            "--chat-template-kwargs".into(),
            CliFlagValue::Value("{\"enable_thinking\":false}".into()),
        );
        cfg.cli_flags.insert(
            "--gpu-memory-utilization".into(),
            CliFlagValue::Value("0.90".into()),
        );

        // Supported Strata flags should be forwarded.
        cfg.cli_flags
            .insert("--kv".into(), CliFlagValue::Value("int8".into()));
        cfg.cli_flags.insert(
            "--vram-reserve-mib".into(),
            CliFlagValue::Value("1024".into()),
        );
        cfg.cli_flags
            .insert("--parallel".into(), CliFlagValue::Value("2".into()));
        cfg.cli_flags
            .insert("--set".into(), CliFlagValue::Value("prefill=65536".into()));
        cfg.cli_flags
            .insert("--context".into(), CliFlagValue::Value("65536".into()));

        // Arbitrary extra_args remain an open escape hatch.
        cfg.extra_args = vec!["--custom-strata-flag bar".into()];

        let check = |args: &[String]| {
            for foreign in [
                "--swa-full",
                "--no-warmup",
                "--prio",
                "--load-mode",
                "--moe-cache-mib",
                "--chat-template-kwargs",
                "--gpu-memory-utilization",
            ] {
                assert!(
                    !args.iter().any(|a| a == foreign),
                    "expected foreign flag {foreign} to be stripped from {args:?}"
                );
            }
            assert!(args.windows(2).any(|w| w == ["--kv", "int8"]));
            assert!(args.windows(2).any(|w| w == ["--vram-reserve-mib", "1024"]));
            assert!(args.windows(2).any(|w| w == ["--parallel", "2"]));
            assert!(args.windows(2).any(|w| w == ["--set", "prefill=65536"]));
            assert!(args.windows(2).any(|w| w == ["--context", "65536"]));
            assert_eq!(args.iter().filter(|a| *a == "--context").count(), 1);
            assert!(
                args.windows(2)
                    .any(|w| w == ["--custom-strata-flag", "bar"])
            );
        };

        let launch_args = build_strata_launch_args(&cfg, "127.0.0.1", 54001);
        check(&launch_args);
        let editable_args = build_editable_strata_args(&cfg);
        check(&editable_args);
    }
}
