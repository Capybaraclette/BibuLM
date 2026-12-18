//! `llama.cpp` runtime manager, GitHub release fetcher, binary installer,
//! CLI argument builder, `llama-server` process supervisor, and startup log memory-placement parser.

pub mod cli_builder;
pub mod github;
pub mod help_parser;
pub mod installer;
pub mod placement_parser;
pub mod strata;
pub mod supervisor;
pub mod telemetry;
pub mod vllm_docker;

pub use cli_builder::{
    build_basalt_serve_args, build_editable_basalt_args, build_editable_llama_args,
    build_editable_strata_args, build_editable_vllm_args, build_llama_server_args,
    build_strata_custom_args, build_strata_launch_args, build_vllm_custom_args,
    build_vllm_serve_args, build_vllm_serve_args_with_remap, format_cli_args, format_cli_preview,
    resolve_vllm_served_model_name, split_extra_args,
};
pub use github::{
    BASALT_GITHUB_RELEASES_URL, GitHubError, HardwareMatchContext, LlamaRelease, ReleaseAssetInfo,
    RuntimeBackendVariant, TargetPlatform, categorize_basalt_assets, categorize_platform_assets,
    categorize_win_x64_assets, fetch_basalt_releases, fetch_llama_cpp_releases, is_basalt_backend,
    is_basalt_executable, is_basalt_runtime,
};
pub use help_parser::{
    DiscoveredCliFlag, discover_runtime_cli_flags, parse_llama_help_output, parse_vllm_help_output,
};
pub use installer::{
    BasaltPrerequisites, InstallProgress, InstallerError, check_basalt_prerequisites,
    install_runtime_variant, prune_old_runtimes, register_custom_runtime, resolve_bench_exe,
    runtime_family, select_runtime_for_model, select_runtime_for_model_with_engine,
    uninstall_runtime,
};
pub use placement_parser::{parse_placement_line, parse_placement_logs};
pub use strata::{
    STRATA_GITHUB_RELEASES_URL, STRATA_INSTALL_PS1_URL, STRATA_INSTALL_SH_URL, StrataLaunchTarget,
    StrataPrerequisites, build_strata_command, build_strata_std_command,
    check_strata_prerequisites, detect_local_strata_executable, fetch_strata_releases,
    infer_strata_model_and_family, install_strata_variant, is_strata_backend, is_strata_executable,
    is_strata_runtime, probe_strata_version, register_detected_strata_runtime,
    resolve_strata_launch_target, stop_strata_server, stop_strata_server_sync,
};
pub use supervisor::{
    LoadedModelInfo, ModelSupervisor, ServerLogEntry, SupervisorError, configure_runtime_command,
};
pub use telemetry::{
    LlamaServerMetrics, LlamaSlotInfo, ParsedPrometheusMetrics, fetch_llama_server_metrics,
    fetch_runtime_server_metrics, parse_prometheus_metrics,
};
pub use vllm_docker::{
    DockerExecutionContext, DockerLaunchPlan, DockerMountInfo, VLLM_DOCKER_PREFIX,
    VLLM_GITHUB_RELEASES_URL, VllmPrerequisites, build_vllm_docker_run_plan,
    check_vllm_prerequisites, cleanup_orphaned_vllm_containers, detect_docker_execution_context,
    fetch_vllm_releases, force_remove_docker_container, hf_repo_from_path, install_vllm_variant,
    is_hf_repo_path, is_official_vllm_docker_image, is_valid_docker_image_ref, is_vllm_backend,
    is_vllm_executable, is_vllm_runtime, register_custom_vllm_image, remove_docker_image,
    remove_docker_image_sync, resolve_dind_mount_source, strip_windows_verbatim_prefix,
    verify_vllm_docker_image_integrity, vllm_image_from_server_exe,
};
