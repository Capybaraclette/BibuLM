import { invoke } from '@tauri-apps/api/core';
import type {
  ApiTokenRecord,
  AppSettings,
  AppUpdateInfo,
  BasaltPrerequisites,
  BenchmarkRunRecord,
  DiscoveredCliFlag,
  DownloadJobState,
  DraftCompatibilityReport,
  ExternalModelSource,
  GatewayStatus,
  GgufMetadata,
  GuardrailLevel,
  HfDownloadFile,
  HfModelDetail,
  HfModelFormat,
  HfModelSummary,
  HfSortOrder,
  InstalledRuntimeRecord,
  LinkStatus,
  LiveMemoryBudget,
  LiveMemoryContext,
  LlamaBenchRequest,
  LlamaBenchRow,
  LlamaRelease,
  LlamaServerMetrics,
  LoadConfig,
  LoadedModelInfo,
  LocalModelEntry,
  MemoryComponentBreakdown,
  MemoryEstimate,
  MemoryPlacementReport,
  MoeOffloadMode,
  NamedPresetRecord,
  PlaygroundTurnRequest,
  PlaygroundTurnResult,
  QuickTestRequest,
  QuickTestResult,
  RemoteActionResponse,
  RemoteInstallRuntimeResponse,
  RemoteLoadResponse,
  RemoteModelInspectResponse,
  RemotePeer,
  RemoteRuntimesResponse,
  RuntimeBackendVariant,
  RuntimeEngine,
  ServerLogEntry,
  StrataPrerequisites,
  SystemHardwareProfile,
  TelemetrySnapshot,
  VllmPrerequisites,
} from './types';

export const api = {
  // Hardware & Telemetry
  getHardwareProfile: () => invoke<SystemHardwareProfile>('get_hardware_profile'),
  refreshHardwareProfile: () => invoke<SystemHardwareProfile>('refresh_hardware_profile'),
  getTelemetrySnapshot: () => invoke<TelemetrySnapshot>('get_telemetry_snapshot'),
  formatHardwareSummary: () => invoke<string>('format_hardware_summary'),
  resetVramUsageAverage: () => invoke<LiveMemoryBudget>('reset_vram_usage_average'),

  // App Auto-Updater
  getAppVersion: () => invoke<string>('get_app_version'),
  checkAppUpdate: () => invoke<AppUpdateInfo>('check_app_update'),
  installAppUpdate: (updateInfo: AppUpdateInfo) =>
    invoke<void>('install_app_update', { updateInfo }),

  // Settings & Presets
  getSettings: () => invoke<AppSettings>('get_settings'),
  saveSettings: (settings: AppSettings) => invoke<AppSettings>('save_settings', { settings }),
  getModelPreset: (modelId: string) => invoke<LoadConfig | null>('get_model_preset', { modelId }),
  listNamedPresets: (kind?: string) =>
    invoke<NamedPresetRecord[]>('list_named_presets', { kind: kind ?? null }),
  saveNamedPreset: (id: string | null, name: string, kind: string, payloadJson: string) =>
    invoke<NamedPresetRecord>('save_named_preset', { id, name, kind, payloadJson }),
  deleteNamedPreset: (id: string) => invoke<void>('delete_named_preset', { id }),

  // Local Library & Estimator
  scanLocalLibrary: () => invoke<LocalModelEntry[]>('scan_local_library'),
  listDiscoveredModelSources: () => invoke<ExternalModelSource[]>('list_discovered_model_sources'),
  checkDraftModelCompatibility: (mainPath: string, draftPath: string) =>
    invoke<DraftCompatibilityReport>('check_draft_model_compatibility', {
      mainPath,
      draftPath,
    }),
  estimateModelMemory: (gguf: GgufMetadata, config: LoadConfig, replacingModelId?: string) =>
    invoke<MemoryEstimate>('estimate_model_memory', {
      gguf,
      config,
      replacingModelId: replacingModelId ?? null,
    }),
  estimateModelMemoryWithContext: (
    gguf: GgufMetadata,
    config: LoadConfig,
    liveCtx: LiveMemoryContext,
    guardrail: GuardrailLevel,
    mmprojSizeBytes?: number | null,
    draftSizeBytes?: number | null,
  ) =>
    invoke<MemoryEstimate>('estimate_model_memory_with_context', {
      gguf,
      config,
      liveCtx,
      guardrail,
      mmprojSizeBytes: mmprojSizeBytes ?? null,
      draftSizeBytes: draftSizeBytes ?? null,
    }),
  computeAutoFitMoe: (gguf: GgufMetadata, config: LoadConfig, replacingModelId?: string) =>
    invoke<MoeOffloadMode>('compute_auto_fit_moe', {
      gguf,
      config,
      replacingModelId: replacingModelId ?? null,
    }),
  computeAutoFitMoeWithContext: (
    gguf: GgufMetadata,
    config: LoadConfig,
    liveCtx: LiveMemoryContext,
    mmprojSizeBytes?: number | null,
  ) =>
    invoke<MoeOffloadMode>('compute_auto_fit_moe_with_context', {
      gguf,
      config,
      liveCtx,
      mmprojSizeBytes: mmprojSizeBytes ?? null,
    }),
  previewLlamaCli: (config: LoadConfig) => invoke<string>('preview_llama_cli', { config }),
  formatLlamaCliArgs: (config: LoadConfig) => invoke<string>('format_llama_cli_args', { config }),
  deleteLocalModelFiles: (path: string) => invoke<number>('delete_local_model_files', { path }),
  revealInExplorer: (path: string) => invoke<void>('reveal_in_explorer', { path }),

  // HuggingFace Search & Downloads
  searchHfModels: (
    query: string,
    sort: HfSortOrder,
    extraFilter?: string,
    modelFormat?: HfModelFormat,
  ) =>
    invoke<HfModelSummary[]>('search_hf_models', {
      query,
      sort,
      extraFilter: extraFilter ?? null,
      modelFormat: modelFormat ?? 'gguf',
    }),
  getHfModelDetail: (
    repoId: string,
    targetVramBytes?: number | null,
    targetRamBytes?: number | null,
  ) =>
    invoke<HfModelDetail>('get_hf_model_detail_cmd', {
      repoId,
      targetVramBytes: targetVramBytes ?? null,
      targetRamBytes: targetRamBytes ?? null,
    }),
  inspectHfRepoForVllm: (repoId: string) =>
    invoke<LocalModelEntry>('inspect_hf_repo_for_vllm_cmd', { repoId }),
  enqueueModelDownload: (title: string, repoId: string, files: HfDownloadFile[]) =>
    invoke<DownloadJobState>('enqueue_model_download', { title, repoId, files }),
  listDownloads: () => invoke<DownloadJobState[]>('list_downloads'),
  pauseDownload: (id: string) => invoke<boolean>('pause_download', { id }),
  resumeDownload: (id: string) => invoke<boolean>('resume_download', { id }),
  cancelDownload: (id: string) => invoke<boolean>('cancel_download', { id }),
  clearCompletedDownloads: () => invoke<void>('clear_completed_downloads'),

  // Runtimes
  fetchGithubReleases: (engine?: RuntimeEngine) =>
    invoke<LlamaRelease[]>('fetch_github_releases', { engine: engine ?? 'llama.cpp' }),
  checkBasaltPrerequisites: () =>
    invoke<BasaltPrerequisites>('check_basalt_prerequisites_cmd'),
  checkVllmPrerequisites: () =>
    invoke<VllmPrerequisites>('check_vllm_prerequisites_cmd'),
  checkStrataPrerequisites: () =>
    invoke<StrataPrerequisites>('check_strata_prerequisites_cmd'),
  detectStrataRuntime: () =>
    invoke<InstalledRuntimeRecord>('detect_strata_runtime_cmd'),
  listInstalledRuntimes: () => invoke<InstalledRuntimeRecord[]>('list_installed_runtimes'),
  installRuntime: (variant: RuntimeBackendVariant, releaseNotes: string | null) =>
    invoke<InstalledRuntimeRecord>('install_runtime', { variant, releaseNotes }),
  registerCustomRuntime: (displayName: string, path: string) =>
    invoke<InstalledRuntimeRecord>('register_custom_runtime_cmd', { displayName, path }),
  registerCustomVllmImage: (displayName: string, image: string, backend?: string) =>
    invoke<InstalledRuntimeRecord>('register_custom_vllm_image_cmd', {
      displayName,
      image,
      backend: backend ?? null,
    }),
  uninstallRuntime: (id: string) => invoke<void>('uninstall_runtime_cmd', { id }),
  setActiveRuntime: (runtimeId: string) =>
    invoke<AppSettings>('set_active_runtime', { runtimeId }),
  discoverRuntimeFlags: (runtimeId?: string | null) =>
    invoke<DiscoveredCliFlag[]>('discover_runtime_flags', { runtimeId: runtimeId ?? null }),
  getLoadedModelMetrics: (modelId: string) =>
    invoke<LlamaServerMetrics>('get_loaded_model_metrics', { modelId }),

  // Model Loading & Supervisor
  loadModel: (
    modelId: string,
    displayName: string,
    config: LoadConfig,
    rememberPreset: boolean,
    forceOverride?: boolean,
  ) =>
    invoke<LoadedModelInfo>('load_model_cmd', {
      modelId,
      displayName,
      config,
      rememberPreset,
      forceOverride: forceOverride ?? false,
    }),
  readTextFilePreview: (path: string) => invoke<string>('read_text_file_preview', { path }),
  unloadModel: (modelId: string) => invoke<boolean>('unload_model_cmd', { modelId }),
  listLoadedModels: () => invoke<LoadedModelInfo[]>('list_loaded_models'),
  getServerLogs: () => invoke<ServerLogEntry[]>('get_server_logs'),
  clearServerLogs: () => invoke<void>('clear_server_logs'),

  // Server & Tokens
  getServerStatus: () => invoke<GatewayStatus>('get_server_status'),
  startServer: () => invoke<GatewayStatus>('start_server'),
  stopServer: () => invoke<GatewayStatus>('stop_server'),
  listApiTokens: () => invoke<ApiTokenRecord[]>('list_api_tokens'),
  createApiToken: (name: string) => invoke<ApiTokenRecord>('create_api_token', { name }),
  deleteApiToken: (id: string) => invoke<void>('delete_api_token', { id }),
  setApiTokenEnabled: (id: string, enabled: boolean) =>
    invoke<void>('set_api_token_enabled', { id, enabled }),

  // Benchmarks
  runQuickBenchmark: (modelId: string, request: QuickTestRequest) =>
    invoke<QuickTestResult>('run_quick_benchmark', { modelId, request }),
  runPlaygroundTurn: (modelId: string, request: PlaygroundTurnRequest) =>
    invoke<PlaygroundTurnResult>('run_playground_turn_cmd', { modelId, request }),
  runLlamaBenchMatrix: (runtimeId: string | null, request: LlamaBenchRequest) =>
    invoke<LlamaBenchRow[]>('run_llama_bench_matrix', { runtimeId, request }),
  listBenchmarkHistory: (limit = 50) =>
    invoke<BenchmarkRunRecord[]>('list_benchmark_history', { limit }),
  deleteBenchmarkRun: (id: string) => invoke<void>('delete_benchmark_run', { id }),
  exportBenchmarksCsv: () => invoke<string>('export_benchmarks_csv'),

  // BibuLM Link (BYO Tailscale Mesh)
  getLinkStatus: () => invoke<LinkStatus>('get_link_status'),
  linkConnect: () => invoke<LinkStatus>('link_connect'),
  linkDisconnect: () => invoke<LinkStatus>('link_disconnect'),
  linkLogout: () => invoke<LinkStatus>('link_logout'),
  listLinkPeers: () => invoke<RemotePeer[]>('list_link_peers'),
  refreshLinkPeers: () => invoke<RemotePeer[]>('refresh_link_peers'),
  addDirectServer: (url: string, name?: string | null, apiKey?: string | null) =>
    invoke<RemotePeer>('add_direct_server', {
      url,
      name: name ?? null,
      apiKey: apiKey ?? null,
    }),
  removeDirectServer: (id: string) =>
    invoke<RemotePeer[]>('remove_direct_server', { id }),
  remoteInspectModel: (peerId: string, modelId: string) =>
    invoke<RemoteModelInspectResponse>('remote_inspect_model', { peerId, modelId }),
  remoteLoadModel: (
    peerId: string,
    modelId: string,
    config?: LoadConfig | null,
    rememberPreset?: boolean,
  ) =>
    invoke<RemoteLoadResponse>('remote_load_model', {
      peerId,
      modelId,
      config: config ?? null,
      rememberPreset: rememberPreset ?? false,
    }),
  remoteUnloadModel: (peerId: string, modelId: string) =>
    invoke<RemoteLoadResponse>('remote_unload_model', { peerId, modelId }),
  remoteListRuntimes: (peerId: string) =>
    invoke<RemoteRuntimesResponse>('remote_list_runtimes', { peerId }),
  remoteFetchRuntimeReleases: (peerId: string, engine?: RuntimeEngine) =>
    invoke<LlamaRelease[]>('remote_fetch_runtime_releases', {
      peerId,
      engine: engine ?? 'llama.cpp',
    }),
  remoteCheckBasaltPrerequisites: (peerId: string) =>
    invoke<BasaltPrerequisites>('remote_check_basalt_prerequisites', { peerId }),
  remoteCheckVllmPrerequisites: (peerId: string) =>
    invoke<VllmPrerequisites>('remote_check_vllm_prerequisites', { peerId }),
  remoteCheckStrataPrerequisites: (peerId: string) =>
    invoke<StrataPrerequisites>('remote_check_strata_prerequisites', { peerId }),
  remoteDetectStrataRuntime: (peerId: string) =>
    invoke<InstalledRuntimeRecord>('remote_detect_strata_runtime', { peerId }),
  remoteDiscoverRuntimeFlags: (peerId: string, runtimeId?: string | null) =>
    invoke<DiscoveredCliFlag[]>('remote_discover_runtime_flags', {
      peerId,
      runtimeId: runtimeId ?? null,
    }),
  remoteInspectHfRepoForVllm: (peerId: string, repoId: string) =>
    invoke<LocalModelEntry>('remote_inspect_hf_repo_for_vllm', { peerId, repoId }),
  remoteInstallRuntime: (
    peerId: string,
    variant: RuntimeBackendVariant,
    releaseNotes: string | null,
  ) =>
    invoke<RemoteInstallRuntimeResponse>('remote_install_runtime', {
      peerId,
      variant,
      releaseNotes,
    }),
  remoteSetActiveRuntime: (peerId: string, runtimeId: string) =>
    invoke<RemoteActionResponse>('remote_set_active_runtime', { peerId, runtimeId }),
  remoteUninstallRuntime: (peerId: string, runtimeId: string) =>
    invoke<RemoteActionResponse>('remote_uninstall_runtime', { peerId, runtimeId }),
  remoteEnqueueModelDownload: (
    peerId: string,
    title: string,
    repoId: string,
    files: HfDownloadFile[],
  ) =>
    invoke<DownloadJobState>('remote_enqueue_model_download', {
      peerId,
      title,
      repoId,
      files,
    }),
  remoteListDownloads: (peerId: string) =>
    invoke<DownloadJobState[]>('remote_list_downloads', { peerId }),
  remotePauseDownload: (peerId: string, id: string) =>
    invoke<boolean>('remote_pause_download', { peerId, id }),
  remoteResumeDownload: (peerId: string, id: string) =>
    invoke<boolean>('remote_resume_download', { peerId, id }),
  remoteCancelDownload: (peerId: string, id: string) =>
    invoke<boolean>('remote_cancel_download', { peerId, id }),
  remoteClearCompletedDownloads: (peerId: string) =>
    invoke<void>('remote_clear_completed_downloads', { peerId }),
  remoteDeleteModel: (peerId: string, modelId: string) =>
    invoke<RemoteActionResponse>('remote_delete_model', { peerId, modelId }),
  remoteGetLogs: (peerId: string) =>
    invoke<ServerLogEntry[]>('remote_get_logs', { peerId }),
};

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const val = bytes / Math.pow(1024, idx);
  return `${val >= 100 ? val.toFixed(0) : val.toFixed(2)} ${units[idx]}`;
}

export function formatMiB(mib: number): string {
  if (!Number.isFinite(mib) || mib <= 0) return '0 MiB';
  if (mib >= 1024) return `${(mib / 1024).toFixed(2)} GB`;
  return `${mib.toFixed(0)} MiB`;
}

export function formatParams(n: number | null): string {
  if (!n || n <= 0) return '—';
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)}M`;
  return `${n}`;
}

export function formatEta(secs: number | null): string {
  if (secs == null || !Number.isFinite(secs)) return '—';
  if (secs < 60) return `${secs}s`;
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export function formatRelativeDate(iso: string): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const diffMs = Date.now() - d.getTime();
  const days = Math.floor(diffMs / 86400000);
  if (days <= 0) return 'Today';
  if (days === 1) return 'Yesterday';
  if (days < 30) return `${days}d ago`;
  return d.toLocaleDateString();
}

export function sumBuffers(
  list: { is_gpu: boolean; size_mib: number }[],
  gpu: boolean,
): number {
  return list.filter((b) => b.is_gpu === gpu).reduce((acc, b) => acc + b.size_mib, 0);
}

export function breakdownTotals(b: MemoryComponentBreakdown) {
  const gpuWeights =
    b.dense_vram_mib +
    b.moe_experts_vram_mib +
    b.mtp_vram_mib +
    (b.ple_vram_mib ?? 0) +
    b.vision_vram_mib;
  const cpuWeights =
    b.dense_ram_mib +
    b.moe_experts_ram_mib +
    b.mtp_ram_mib +
    (b.ple_ram_mib ?? 0) +
    b.vision_ram_mib;
  return {
    gpuModel: gpuWeights,
    cpuModel: cpuWeights,
    gpuKv: b.kv_cache_vram_mib,
    cpuKv: b.kv_cache_ram_mib,
    gpuCompute: b.compute_vram_mib,
    cpuCompute: b.compute_ram_mib,
    totalGpu: gpuWeights + b.kv_cache_vram_mib + b.compute_vram_mib,
    totalCpu: cpuWeights + b.kv_cache_ram_mib + b.compute_ram_mib,
  };
}

export function placementTotals(
  p: MemoryPlacementReport,
  breakdown?: MemoryComponentBreakdown | null,
) {
  if (breakdown) {
    const bt = breakdownTotals(breakdown);
    if (bt.totalGpu > 0 || bt.totalCpu > 0) {
      return bt;
    }
  }
  const gpuModel =
    sumBuffers(p.model_buffers ?? [], true) +
    sumBuffers(p.vision_buffers ?? [], true) +
    sumBuffers(p.mtp_buffers ?? [], true);
  const cpuModel =
    sumBuffers(p.model_buffers ?? [], false) +
    sumBuffers(p.vision_buffers ?? [], false) +
    sumBuffers(p.mtp_buffers ?? [], false);
  const gpuKv = sumBuffers(p.kv_buffers ?? [], true);
  const cpuKv = sumBuffers(p.kv_buffers ?? [], false);
  const gpuCompute = sumBuffers(p.compute_buffers ?? [], true);
  const cpuCompute = sumBuffers(p.compute_buffers ?? [], false);
  const totalGpu = gpuModel + gpuKv + gpuCompute;
  const totalCpu = cpuModel + cpuKv + cpuCompute;
  if (totalGpu > 0 || totalCpu > 0) {
    return {
      gpuModel,
      cpuModel,
      gpuKv,
      cpuKv,
      gpuCompute,
      cpuCompute,
      totalGpu,
      totalCpu,
    };
  }
  if (p.estimated_breakdown) {
    return breakdownTotals(p.estimated_breakdown);
  }
  return {
    gpuModel: p.process_vram_mib ?? 0,
    cpuModel: p.process_ram_mib ?? 0,
    gpuKv: 0,
    cpuKv: 0,
    gpuCompute: 0,
    cpuCompute: 0,
    totalGpu: p.process_vram_mib ?? 0,
    totalCpu: p.process_ram_mib ?? 0,
  };
}

export function isBasaltRuntime(
  rt?: { backend?: string | null; server_exe?: string | null; id?: string | null } | null,
): boolean {
  if (!rt) return false;
  const backend = (rt.backend ?? '').toLowerCase();
  const exe = (rt.server_exe ?? '').toLowerCase();
  const id = (rt.id ?? '').toLowerCase();
  return (
    backend.startsWith('basalt') ||
    id.startsWith('basalt-') ||
    exe.endsWith('basalt.exe') ||
    exe.endsWith('/basalt') ||
    exe.endsWith('\\basalt') ||
    exe === 'basalt'
  );
}

export function isVllmRuntime(
  rt?: { backend?: string | null; server_exe?: string | null; id?: string | null } | null,
): boolean {
  if (!rt) return false;
  const backend = (rt.backend ?? '').toLowerCase();
  const exe = (rt.server_exe ?? '').toLowerCase();
  const id = (rt.id ?? '').toLowerCase();
  return (
    backend.startsWith('vllm') ||
    id.startsWith('vllm-') ||
    exe.startsWith('docker://')
  );
}

export function isStrataRuntime(
  rt?: { backend?: string | null; server_exe?: string | null; id?: string | null } | null,
): boolean {
  if (!rt) return false;
  const backend = (rt.backend ?? '').toLowerCase();
  const exe = (rt.server_exe ?? '').toLowerCase();
  const id = (rt.id ?? '').toLowerCase();
  return (
    backend.startsWith('strata') ||
    id.startsWith('strata-') ||
    exe.endsWith('strata.exe') ||
    exe.endsWith('strata.cmd') ||
    exe.endsWith('/strata') ||
    exe.endsWith('\\strata')
  );
}

export function isStrataRecommendedModel(
  model?: { strata_recommended?: boolean | null; format?: string | null } | null,
): boolean {
  if (!model) return false;
  const fmt = (model.format ?? 'gguf').toLowerCase();
  return fmt === 'gguf' && Boolean(model.strata_recommended);
}

export function getStrataKvOptions(): {
  defaultKv: string;
  options: { value: string; label: string }[];
} {
  return {
    defaultKv: 'auto',
    options: [
      { value: 'auto', label: 'auto (Strata default)' },
      { value: 'int8', label: 'int8 (recommended)' },
      { value: 'q4_0', label: 'q4_0 (half memory)' },
      { value: 'k8v4', label: 'k8v4 (tight VRAM)' },
      { value: 'fp16', label: 'fp16 (full precision)' },
    ],
  };
}

export function isVllmModel(
  model?: { format?: string | null; path?: string | null } | null,
): boolean {
  if (!model) return false;
  const fmt = (model.format ?? '').toLowerCase();
  const p = (model.path ?? '').toLowerCase();
  return fmt === 'safetensors' || fmt === 'vllm_hf' || p.startsWith('hf://');
}

export function supportsVllmNvfp4Kv(profile?: SystemHardwareProfile | null): boolean {
  if (!profile) return false;
  return profile.gpus.some(
    (g) =>
      g.vendor === 'NVIDIA' &&
      (g.compute_capability_major === 10 ||
        (g.compute_capability_major === 12 && g.compute_capability_minor === 0)),
  );
}

export function supportsVllmFp8Kv(profile?: SystemHardwareProfile | null): boolean {
  if (!profile) return false;
  return profile.gpus.some(
    (g) =>
      g.vendor === 'NVIDIA' &&
      ((g.compute_capability_major ?? 0) >= 9 ||
        (g.compute_capability_major === 8 && (g.compute_capability_minor ?? 0) >= 9)),
  );
}

export function getVllmKvOptions(
  architecture?: string | null,
  hwProfile?: SystemHardwareProfile | null,
): {
  defaultKv: string;
  options: { value: string; label: string }[];
} {
  const arch = (architecture ?? '').trim().toLowerCase();
  const nvfp4Ok = supportsVllmNvfp4Kv(hwProfile);
  const fp8Ok = supportsVllmFp8Kv(hwProfile);
  if (arch.startsWith('qwen4')) {
    const defaultKv = nvfp4Ok ? 'nvfp4' : fp8Ok || !hwProfile ? 'fp8' : 'auto';
    return {
      defaultKv,
      options: [
        { value: 'nvfp4', label: 'nvfp4 (Blackwell SM100/SM120)' },
        { value: 'fp8', label: fp8Ok ? 'fp8 (recommended)' : 'fp8' },
        { value: 'fp8_e4m3', label: 'fp8_e4m3' },
        { value: 'auto', label: 'auto (model dtype)' },
        { value: 'bfloat16', label: 'bfloat16' },
      ],
    };
  }
  return {
    defaultKv: 'auto',
    options: [
      { value: 'auto', label: 'auto (model dtype)' },
      { value: 'fp8', label: 'fp8 (half KV VRAM)' },
      { value: 'fp8_e4m3', label: 'fp8_e4m3' },
      { value: 'fp8_e5m2', label: 'fp8_e5m2' },
      { value: 'nvfp4', label: 'nvfp4 (Blackwell SM100/SM120)' },
      { value: 'bfloat16', label: 'bfloat16' },
    ],
  };
}

export function getBasaltKvOptions(architecture?: string | null): {
  defaultKv: string;
  options: { value: string; label: string }[];
} {
  const arch = (architecture ?? '').trim().toLowerCase();
  if (arch.startsWith('gemma4') || arch.startsWith('hy4')) {
    return {
      defaultKv: 'fp16',
      options: [
        { value: 'fp16', label: 'fp16 (default)' },
        { value: 'fp8', label: 'fp8' },
      ],
    };
  }
  if (arch.startsWith('deepseek') || arch.startsWith('ernie')) {
    return {
      defaultKv: 'fp8',
      options: [
        { value: 'fp8', label: 'fp8 (default)' },
        { value: 'fp16', label: 'fp16' },
      ],
    };
  }
  if (arch.startsWith('inkling')) {
    return {
      defaultKv: 'fp16',
      options: [
        { value: 'fp16', label: 'fp16 (default)' },
        { value: 'fp8', label: 'fp8' },
        { value: 'int8', label: 'int8' },
        { value: 'nvfp4', label: 'nvfp4' },
      ],
    };
  }
  if (arch.startsWith('qwen4')) {
    return {
      defaultKv: 'fp16',
      options: [
        { value: 'fp16', label: 'fp16 (default)' },
        { value: 'int8', label: 'int8 (recommended)' },
        { value: 'nvfp4', label: 'nvfp4' },
        { value: 'q4_0', label: 'q4_0' },
        { value: 'k8v4', label: 'k8v4' },
        { value: 'k8v5', label: 'k8v5' },
      ],
    };
  }
  if (arch.startsWith('qwen')) {
    return {
      defaultKv: 'fp16',
      options: [
        { value: 'fp16', label: 'fp16 (default)' },
        { value: 'int8', label: 'int8 (recommended)' },
        { value: 'nvfp4', label: 'nvfp4' },
        { value: 'k8v5', label: 'k8v5' },
      ],
    };
  }
  if (arch.startsWith('glm')) {
    return {
      defaultKv: 'fp16',
      options: [{ value: 'fp16', label: 'fp16 (default)' }],
    };
  }
  return {
    defaultKv: 'fp16',
    options: [
      { value: 'fp16', label: 'fp16 (default)' },
      { value: 'fp8', label: 'fp8' },
      { value: 'int8', label: 'int8' },
      { value: 'nvfp4', label: 'nvfp4' },
      { value: 'q4_0', label: 'q4_0' },
    ],
  };
}

export function hasBlackwellSm12x(profile?: SystemHardwareProfile | null): {
  matched: boolean;
  smLabel: string | null;
} {
  if (!profile) return { matched: false, smLabel: null };
  const bw = profile.gpus.find(
    (g) =>
      g.vendor === 'NVIDIA' &&
      g.compute_capability_major === 12 &&
      (g.compute_capability_minor === 0 || g.compute_capability_minor === 1),
  );
  if (!bw) return { matched: false, smLabel: null };
  return {
    matched: true,
    smLabel: `sm_${bw.compute_capability_major}${bw.compute_capability_minor}`,
  };
}

export function defaultLoadConfigForModel(
  model: LocalModelEntry,
  settings?: AppSettings | null,
  hwProfile?: SystemHardwareProfile | null,
  availableRuntimes?: Array<{ id: string; backend?: string | null; server_exe?: string | null }>,
): LoadConfig {
  const isBasalt = model.format === 'basalt' || model.path.toLowerCase().endsWith('.basalt');
  const isVllm = isVllmModel(model);
  const useStrataDefault =
    !isBasalt &&
    !isVllm &&
    isStrataRecommendedModel(model) &&
    Boolean(availableRuntimes?.some((r) => isStrataRuntime(r)));
  const maxCtx = model.max_context_length ?? 32768;
  const arch = (model.architecture ?? '').toLowerCase();
  const vllmFlags: LoadConfig['cli_flags'] = {};
  if (isVllm) {
    vllmFlags['--gpu-memory-utilization'] = { kind: 'value', value: '0.90' };
    vllmFlags['--enable-prefix-caching'] = { kind: 'flag', value: true };
    vllmFlags['--trust-remote-code'] = { kind: 'flag', value: true };
    if (arch.startsWith('qwen4')) {
      const qwen4Kv = supportsVllmNvfp4Kv(hwProfile)
        ? 'nvfp4'
        : supportsVllmFp8Kv(hwProfile) || !hwProfile
          ? 'fp8'
          : 'auto';
      if (qwen4Kv !== 'auto') {
        vllmFlags['--kv-cache-dtype'] = { kind: 'value', value: qwen4Kv };
      }
      vllmFlags['--attention-config.indexer_kv_dtype'] = { kind: 'value', value: 'fp8' };
      vllmFlags['--disable-flashinfer-autotune'] = { kind: 'flag', value: true };
      if (model.supports_reasoning) {
        vllmFlags['--reasoning-parser'] = { kind: 'value', value: 'qwen4' };
      }
      if (model.supports_tools) {
        vllmFlags['--enable-auto-tool-choice'] = { kind: 'flag', value: true };
        vllmFlags['--tool-call-parser'] = { kind: 'value', value: 'qwen4' };
      }
      if (model.has_mtp) {
        vllmFlags['--speculative-config'] = {
          kind: 'value',
          value: JSON.stringify({
            method: 'mtp',
            num_speculative_tokens: 3,
            index_share_for_mtp_iteration: true,
          }),
        };
      }
    } else if (arch.startsWith('qwen3')) {
      if (model.supports_reasoning) {
        vllmFlags['--reasoning-parser'] = { kind: 'value', value: 'qwen3' };
      }
      if (model.supports_tools) {
        vllmFlags['--enable-auto-tool-choice'] = { kind: 'flag', value: true };
        vllmFlags['--tool-call-parser'] = { kind: 'value', value: 'qwen3_xml' };
      }
    } else if (arch.startsWith('gemma4')) {
      if (model.supports_reasoning) {
        vllmFlags['--reasoning-parser'] = { kind: 'value', value: 'gemma4' };
      }
      if (model.supports_tools) {
        vllmFlags['--enable-auto-tool-choice'] = { kind: 'flag', value: true };
        vllmFlags['--tool-call-parser'] = { kind: 'value', value: 'gemma4' };
      }
    } else if (arch.startsWith('deepseek')) {
      if (model.supports_reasoning) {
        vllmFlags['--reasoning-parser'] = { kind: 'value', value: 'deepseek_r1' };
      }
      if (model.supports_tools) {
        vllmFlags['--enable-auto-tool-choice'] = { kind: 'flag', value: true };
        vllmFlags['--tool-call-parser'] = { kind: 'value', value: 'deepseek_v3' };
      }
    }
  }
  const firstStrataId = useStrataDefault
    ? (availableRuntimes?.find((r) => isStrataRuntime(r))?.id ?? null)
    : null;
  return {
    model_path: model.path,
    model_alias: model.id,
    engine: isVllm ? 'vllm' : isBasalt ? 'basalt' : useStrataDefault ? 'strata' : null,
    runtime_id: firstStrataId,
    enable_vision: isBasalt || isVllm ? model.supports_vision : Boolean(model.mmproj_path),
    mmproj_path: model.mmproj_path,
    offload_mmproj: true,
    ple_path: model.ple_path ?? null,
    ctx_size: isVllm
      ? Math.min(65536, maxCtx)
      : isBasalt
        ? Math.min(8192, maxCtx)
        : useStrataDefault
          ? Math.min(32768, maxCtx)
          : Math.min(16384, maxCtx),
    batch_size: 2048,
    ubatch_size: 512,
    parallel_slots: isVllm ? 8 : 1,
    unified_kv_cache: true,
    cache_ram_mib: null,
    context_shift: null,
    gpu_layers: 999,
    moe_offload: { mode: 'full_gpu' },
    auto_fit: null,
    fit_ctx: null,
    fit_target_mib: null,
    threads: null,
    threads_batch: null,
    devices: [],
    split_mode: null,
    main_gpu: null,
    tensor_split: null,
    offload_kv_cache: settings?.default_offload_kv_cache ?? true,
    flash_attention: 'on',
    cache_type_k: isBasalt || isVllm || useStrataDefault ? null : 'q8_0',
    cache_type_v: isBasalt || isVllm || useStrataDefault ? null : 'q8_0',
    use_mmap: true,
    use_mlock: false,
    direct_io: false,
    rope_scaling: null,
    rope_freq_base: null,
    rope_freq_scale: null,
    yarn_ext_factor: null,
    yarn_attn_factor: null,
    yarn_beta_fast: null,
    yarn_beta_slow: null,
    jinja: true,
    chat_template_override: null,
    chat_template_file: null,
    reasoning: {
      effort: 'default',
      format: 'auto',
      budget: null,
      budget_message: null,
      enable_thinking: null,
    },
    mtp_enabled: false,
    mtp_spec_type: null,
    draft_model_path: null,
    draft_gpu_layers: null,
    draft_max: model.has_mtp ? 3 : null,
    draft_min: null,
    draft_p_min: null,
    seed: null,
    embeddings: model.is_embedding,
    cli_flags: vllmFlags,
    extra_args: [],
    custom_cli_args: null,
    sampling_defaults: null,
  };
}
