import React, { Suspense, lazy, useEffect, useRef, useState } from 'react';
import { open } from '@tauri-apps/plugin-dialog';
import {
  Check,
  ChevronLeft,
  Copy,
  Cpu,
  Database,
  Eye,
  EyeOff,
  FolderOpen,
  Link2,
  Pencil,
  RotateCcw,
  Terminal,
  X,
} from 'lucide-react';
import type {
  AppSettings,
  CliFlagValue,
  DiscoveredCliFlag,
  FlashAttentionMode,
  InstalledRuntimeRecord,
  KvQuantType,
  LoadConfig,
  LocalModelEntry,
  MemoryEstimate,
  RemoteModelInspectResponse,
  RemotePeer,
  RopeScalingType,
  SplitMode,
  SystemHardwareProfile,
} from '../types';
import {
  api,
  defaultLoadConfigForModel,
  formatBytes,
  formatMiB,
  getBasaltKvOptions,
  getStrataKvOptions,
  getVllmKvOptions,
  isBasaltRuntime,
  isStrataRecommendedModel,
  isStrataRuntime,
  isVllmModel,
  isVllmRuntime,
  supportsVllmFp8Kv,
  supportsVllmNvfp4Kv,
} from '../api';
import { Toggle } from './Toggle';
const LlamaFlagsCatalogPanel = lazy(() =>
  import('./LlamaFlagsCatalogPanel').then((m) => ({ default: m.LlamaFlagsCatalogPanel })),
);
import {
  FloatField,
  KV_QUANT_OPTIONS,
  NumberField,
  fileNameOnly,
} from './load-config/FieldPrimitives';
import { MemoryPreviewCard } from './load-config/MemoryPreviewCard';
import { MoeOffloadSection, TensorOverridesEditor } from './load-config/MoeOffloadSection';
import { SpeculativeSection } from './load-config/SpeculativeSection';
import { ReasoningSection } from './load-config/ReasoningSection';

const STRATA_SUPPORTED_CLI_FLAGS = new Set([
  '--kv',
  '--context',
  '--model',
  '--family',
  '--vision',
  '--parallel',
  '--tune',
  '--preset',
  '--save-preset',
  '--set',
  '--no-api-key',
  '--plan',
  '--vram-reserve-mib',
  '--spec',
]);

function filterStrataCliFlags(
  flags?: Record<string, CliFlagValue>,
): Record<string, CliFlagValue> {
  const out: Record<string, CliFlagValue> = {};
  if (!flags) return out;
  for (const [rawKey, value] of Object.entries(flags)) {
    const key = rawKey.trim();
    if (STRATA_SUPPORTED_CLI_FLAGS.has(key)) {
      out[key] = value;
    }
  }
  return out;
}

type EngineCliOverrides = {
  cli_flags: Record<string, CliFlagValue>;
  extra_args: string[];
  custom_cli_args: string | null;
};

interface LoadConfigModalProps {
  model: LocalModelEntry;
  localModels: LocalModelEntry[];
  runtimes: InstalledRuntimeRecord[];
  settings: AppSettings;
  cpuLogicalCores: number;
  hwProfile?: SystemHardwareProfile | null;
  remoteTarget?: {
    peer: RemotePeer;
    inspect: RemoteModelInspectResponse;
    onRefreshInspect: () => Promise<RemoteModelInspectResponse>;
  };
  onCancel: () => void;
  onConfirmLoad: (config: LoadConfig, rememberPreset: boolean, forceOverride?: boolean) => void;
}

export const LoadConfigModal: React.FC<LoadConfigModalProps> = ({
  model,
  localModels,
  runtimes,
  settings,
  cpuLogicalCores,
  hwProfile,
  remoteTarget,
  onCancel,
  onConfirmLoad,
}) => {
  const [remoteInspect, setRemoteInspect] = useState<RemoteModelInspectResponse | null>(
    remoteTarget?.inspect ?? null,
  );
  const engineCliStashRef = useRef<Partial<Record<'llama.cpp' | 'strata', EngineCliOverrides>>>(
    {},
  );

  const [config, setConfig] = useState<LoadConfig>(() => {
    if (remoteTarget) {
      const defaults = defaultLoadConfigForModel(
        model,
        {
          ...settings,
          default_offload_kv_cache: remoteTarget.inspect.default_offload_kv_cache,
        },
        null,
        remoteTarget.inspect.runtimes,
      );
      const base =
        remoteTarget.inspect.active_load_config ?? remoteTarget.inspect.saved_preset;
      if (base) {
        const upgradeLegacyToStrata =
          defaults.engine === 'strata' && !base.engine;
        const resolvedEngine = upgradeLegacyToStrata
          ? 'strata'
          : (base.engine ?? defaults.engine);
        if (upgradeLegacyToStrata) {
          engineCliStashRef.current['llama.cpp'] = {
            cli_flags: { ...(base.cli_flags ?? {}) },
            extra_args: [...(base.extra_args ?? [])],
            custom_cli_args: base.custom_cli_args ?? null,
          };
        }
        return {
          ...defaults,
          ...base,
          model_path: model.path,
          mmproj_path: base.mmproj_path ?? defaults.mmproj_path,
          ple_path: base.ple_path ?? defaults.ple_path,
          enable_vision:
            typeof base.enable_vision === 'boolean'
              ? base.enable_vision
              : Boolean(base.mmproj_path ?? defaults.mmproj_path),
          engine: resolvedEngine,
          runtime_id: upgradeLegacyToStrata
            ? defaults.runtime_id
            : (base.runtime_id ?? defaults.runtime_id),
          cache_type_k: upgradeLegacyToStrata ? null : base.cache_type_k,
          cache_type_v: upgradeLegacyToStrata ? null : base.cache_type_v,
          cli_flags: upgradeLegacyToStrata
            ? {}
            : resolvedEngine === 'strata'
              ? filterStrataCliFlags(base.cli_flags)
              : { ...(base.cli_flags ?? {}) },
          extra_args: upgradeLegacyToStrata ? [] : [...(base.extra_args ?? [])],
          custom_cli_args: upgradeLegacyToStrata ? null : (base.custom_cli_args ?? null),
        };
      }
      return defaults;
    }
    return defaultLoadConfigForModel(model, settings, hwProfile, runtimes);
  });
  const [rememberPreset, setRememberPreset] = useState(true);
  const [forceOverride, setForceOverride] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [estimate, setEstimate] = useState<MemoryEstimate | null>(null);
  const [vramRefreshTick, setVramRefreshTick] = useState(0);
  const [resettingVramAvg, setResettingVramAvg] = useState(false);
  const [cliPreview, setCliPreview] = useState('');
  const [copiedCli, setCopiedCli] = useState(false);
  const [discoveredFlags, setDiscoveredFlags] = useState<DiscoveredCliFlag[]>([]);
  const hasInitialEstimateRef = useRef(false);
  const remotePeerId = remoteTarget?.peer.node_id ?? null;
  const [extraArgsText, setExtraArgsText] = useState(() =>
    (config.extra_args ?? []).join(' '),
  );

  useEffect(() => {
    if (remoteTarget?.inspect) {
      setRemoteInspect(remoteTarget.inspect);
    }
  }, [remoteTarget?.inspect]);

  // Load any previously saved per-model preset from SQLite (local models only)
  useEffect(() => {
    if (remotePeerId) return;
    let active = true;
    api.getModelPreset(model.id).then((saved) => {
      if (!active || !saved) return;
      const defaults = defaultLoadConfigForModel(model, settings, hwProfile, effectiveRuntimes);
      const upgradeLegacyToStrata =
        defaults.engine === 'strata' && !saved.engine;
      const resolvedEngine = upgradeLegacyToStrata
        ? 'strata'
        : (saved.engine ?? defaults.engine);
      if (upgradeLegacyToStrata) {
        engineCliStashRef.current['llama.cpp'] = {
          cli_flags: { ...(saved.cli_flags ?? {}) },
          extra_args: [...(saved.extra_args ?? [])],
          custom_cli_args: saved.custom_cli_args ?? null,
        };
      }
      const merged: LoadConfig = {
        ...defaults,
        ...saved,
        model_path: model.path,
        mmproj_path: saved.mmproj_path ?? defaults.mmproj_path,
        ple_path: saved.ple_path ?? defaults.ple_path,
        enable_vision:
          typeof saved.enable_vision === 'boolean'
            ? saved.enable_vision
            : Boolean(saved.mmproj_path ?? defaults.mmproj_path),
        engine: resolvedEngine,
        runtime_id: upgradeLegacyToStrata
          ? defaults.runtime_id
          : (saved.runtime_id ?? defaults.runtime_id),
        cache_type_k: upgradeLegacyToStrata ? null : saved.cache_type_k,
        cache_type_v: upgradeLegacyToStrata ? null : saved.cache_type_v,
        cli_flags: upgradeLegacyToStrata
          ? {}
          : resolvedEngine === 'strata'
            ? filterStrataCliFlags(saved.cli_flags)
            : { ...(saved.cli_flags ?? {}) },
        extra_args: upgradeLegacyToStrata ? [] : [...(saved.extra_args ?? [])],
        custom_cli_args: upgradeLegacyToStrata ? null : (saved.custom_cli_args ?? null),
      };
      setConfig(merged);
      setExtraArgsText((merged.extra_args ?? []).join(' '));
    });
    return () => {
      active = false;
    };
  }, [model, settings, hwProfile, remotePeerId]);

  // Discover supported flags from selected runtime when advanced panel (or vLLM catalog) is open
  useEffect(() => {
    if (!showAdvanced) return;
    let cancelled = false;
    const req = remotePeerId
      ? api.remoteDiscoverRuntimeFlags(remotePeerId, config.runtime_id)
      : api.discoverRuntimeFlags(config.runtime_id);
    req
      .then((flags) => {
        if (!cancelled) setDiscoveredFlags(flags);
      })
      .catch(() => {
        if (!cancelled) setDiscoveredFlags([]);
      });
    return () => {
      cancelled = true;
    };
  }, [showAdvanced, config.runtime_id, remotePeerId]);

  // Live Memory Estimation + Live CLI Preview on every config change (debounced after initial mount)
  useEffect(() => {
    let cancelled = false;
    const runEstimate = () => {
      if (model.gguf) {
        if (remoteInspect) {
          const draftSize =
            remoteInspect.draft_models.find((d) => d.path === config.draft_model_path)
              ?.size_bytes ?? null;
          api
            .estimateModelMemoryWithContext(
              model.gguf,
              config,
              remoteInspect.live_memory,
              remoteInspect.guardrail_level,
              model.mmproj_size_bytes,
              draftSize,
            )
            .then((est) => {
              if (!cancelled) setEstimate(est);
            });
        } else {
          api.estimateModelMemory(model.gguf, config, model.id).then((est) => {
            if (!cancelled) setEstimate(est);
          });
        }
      }
      api.previewLlamaCli(config).then((cmd) => {
        if (!cancelled) setCliPreview(cmd);
      });
    };

    if (!hasInitialEstimateRef.current) {
      hasInitialEstimateRef.current = true;
      runEstimate();
      return () => {
        cancelled = true;
      };
    }

    const timerId = window.setTimeout(runEstimate, 80);
    return () => {
      cancelled = true;
      window.clearTimeout(timerId);
    };
  }, [model.gguf, model.id, model.mmproj_size_bytes, config, vramRefreshTick, remoteInspect]);

  const maxCtx = model.max_context_length ?? 131072;
  const maxLayers = (model.layer_count ?? 64) + 1;
  const maxMoeLayers = Math.max(model.routed_expert_layers, model.layer_count ?? 48);

  const effectiveGuardrail = remoteInspect?.guardrail_level ?? settings.guardrail_level;
  const vramExceedsAvail = Boolean(
    settings.limit_offload_to_dedicated_vram &&
      (effectiveGuardrail === 'balanced' || effectiveGuardrail === 'strict') &&
      estimate &&
      estimate.available_vram_mib > 0 &&
      estimate.total_vram_mib > estimate.available_vram_mib * 1.02,
  );
  const blockedByGuardrail = Boolean(
    !remoteTarget &&
      !forceOverride &&
      estimate &&
      ((effectiveGuardrail === 'strict' && estimate.guardrail_warning) || vramExceedsAvail),
  );

  // Keyboard shortcuts: Esc to cancel, Ctrl+Enter to load
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel();
      if (e.ctrlKey && e.key === 'Enter' && !blockedByGuardrail) {
        e.preventDefault();
        onConfirmLoad(config, rememberPreset, forceOverride);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [config, rememberPreset, forceOverride, blockedByGuardrail, onCancel, onConfirmLoad]);

  const patch = (p: Partial<LoadConfig>) => setConfig((prev) => ({ ...prev, ...p }));

  const effectiveCpuCores = remoteInspect?.cpu_logical_cores ?? cpuLogicalCores;
  const effectiveRuntimes = remoteInspect ? remoteInspect.runtimes : runtimes;
  const isBasaltModel =
    model.format === 'basalt' || model.path.toLowerCase().endsWith('.basalt');
  const isVllmModelEntry = isVllmModel(model);
  const selectedRuntime =
    effectiveRuntimes.find((r) => r.id === config.runtime_id) ??
    effectiveRuntimes.find((r) =>
      isVllmModelEntry || config.engine === 'vllm'
        ? isVllmRuntime(r)
        : isBasaltModel || config.engine === 'basalt'
          ? isBasaltRuntime(r)
          : config.engine === 'strata'
            ? isStrataRuntime(r)
            : !isBasaltRuntime(r) && !isVllmRuntime(r) && !isStrataRuntime(r),
    ) ??
    null;
  const isVllmEngine =
    isVllmModelEntry || config.engine === 'vllm' || isVllmRuntime(selectedRuntime);
  const isBasaltEngine = !isVllmEngine && (isBasaltModel || isBasaltRuntime(selectedRuntime));
  const isStrataEngine =
    !isVllmEngine &&
    !isBasaltEngine &&
    (config.engine === 'strata' || isStrataRuntime(selectedRuntime));
  const strataRecommended = isStrataRecommendedModel(model);
  const hasStrataRuntime = effectiveRuntimes.some((r) => isStrataRuntime(r));
  const vllmRuntimeMissing =
    isVllmModelEntry && !effectiveRuntimes.some((r) => isVllmRuntime(r));
  const basaltRuntimeMissing =
    isBasaltModel && !effectiveRuntimes.some((r) => isBasaltRuntime(r));
  const strataRuntimeMissing = isStrataEngine && !hasStrataRuntime;
  const strataKvMeta = getStrataKvOptions();
  const rawStrataKv =
    config.cli_flags?.['--kv']?.kind === 'value' ? config.cli_flags['--kv'].value : 'auto';
  const strataKvValue = strataKvMeta.options.some((o) => o.value === rawStrataKv)
    ? rawStrataKv
    : 'auto';
  const vllmKvMeta = getVllmKvOptions(model.architecture, remoteTarget ? null : hwProfile);
  const qwen4OptimalKv = !remoteTarget && supportsVllmNvfp4Kv(hwProfile)
    ? 'nvfp4'
    : !remoteTarget && (supportsVllmFp8Kv(hwProfile) || !hwProfile)
      ? 'fp8'
      : 'auto';
  const getVllmFlagVal = (flag: string): string => {
    const entry = config.cli_flags?.[flag];
    return entry?.kind === 'value' ? entry.value : '';
  };
  const getVllmFlagBool = (flag: string): boolean => {
    const entry = config.cli_flags?.[flag];
    return entry?.kind === 'flag' ? entry.value : false;
  };
  const setVllmFlag = (flag: string, value: string | boolean | null, clearOther?: string) => {
    const nextFlags = { ...(config.cli_flags ?? {}) };
    if (clearOther) delete nextFlags[clearOther];
    if (value === null || value === '' || value === false) {
      delete nextFlags[flag];
    } else if (typeof value === 'boolean') {
      nextFlags[flag] = { kind: 'flag', value: true };
    } else {
      nextFlags[flag] = { kind: 'value', value };
    }
    patch({ cli_flags: nextFlags, engine: 'vllm' });
  };
  const basaltKvMeta = getBasaltKvOptions(model.architecture);
  const rawBasaltKv =
    config.cli_flags?.['--kv']?.kind === 'value' ? config.cli_flags['--kv'].value : '';
  const basaltKvValue = basaltKvMeta.options.some((o) => o.value === rawBasaltKv)
    ? rawBasaltKv
    : '';
  const basaltSpecValue =
    config.cli_flags?.['--spec']?.kind === 'value' ? config.cli_flags['--spec'].value : '';
  const basaltGpuModeValue =
    config.cli_flags?.['--gpu-mode']?.kind === 'value'
      ? config.cli_flags['--gpu-mode'].value
      : '';
  const showBasaltGpuMode =
    (config.devices ?? []).length > 1 ||
    (config.devices ?? []).some((d) => d.toLowerCase() === 'all') ||
    Boolean(basaltGpuModeValue);

  useEffect(() => {
    if (!isBasaltEngine || !rawBasaltKv) return;
    if (!basaltKvMeta.options.some((o) => o.value === rawBasaltKv)) {
      setConfig((prev) => {
        const nextFlags = { ...(prev.cli_flags ?? {}) };
        delete nextFlags['--kv'];
        return { ...prev, cli_flags: nextFlags, cache_type_k: null, cache_type_v: null };
      });
    }
  }, [isBasaltEngine, rawBasaltKv, model.architecture]);

  useEffect(() => {
    if (isVllmModelEntry && !config.runtime_id) {
      const match = effectiveRuntimes.find((r) => isVllmRuntime(r));
      if (match) {
        setConfig((prev) =>
          prev.runtime_id ? prev : { ...prev, runtime_id: match.id, engine: 'vllm' },
        );
      }
      return;
    }
    if (!isBasaltModel || config.runtime_id) return;
    const match = effectiveRuntimes.find((r) => isBasaltRuntime(r));
    if (match) {
      setConfig((prev) =>
        prev.runtime_id ? prev : { ...prev, runtime_id: match.id },
      );
    }
  }, [isVllmModelEntry, isBasaltModel, config.runtime_id, effectiveRuntimes]);
  const effectiveDraftModels = remoteInspect
    ? remoteInspect.draft_models
    : localModels
        .filter((m) => m.path !== model.path)
        .map((m) => ({
          id: m.id,
          display_name: m.display_name,
          path: m.path,
          quantization: m.quantization,
          size_bytes: m.size_bytes,
        }));

  const handleAutoFitMoe = async () => {
    if (!model.gguf) return;
    const mode = remoteInspect
      ? await api.computeAutoFitMoeWithContext(
          model.gguf,
          config,
          remoteInspect.live_memory,
          model.mmproj_size_bytes,
        )
      : await api.computeAutoFitMoe(model.gguf, config, model.id);
    patch({
      gpu_layers: 999,
      moe_offload: mode,
      auto_fit: mode.mode === 'full_gpu' ? null : false,
    });
  };

  const handleResetVramAvg = async () => {
    setResettingVramAvg(true);
    try {
      if (remoteTarget) {
        const refreshed = await remoteTarget.onRefreshInspect();
        setRemoteInspect(refreshed);
      } else {
        await api.resetVramUsageAverage();
      }
      setVramRefreshTick((t) => t + 1);
    } finally {
      setResettingVramAvg(false);
    }
  };

  const handleBrowseMmproj = async () => {
    const selected = await open({
      multiple: false,
      title: 'Select Vision Projector (mmproj*.gguf)',
      filters: [{ name: 'GGUF Projector', extensions: ['gguf'] }],
    });
    if (typeof selected === 'string' && selected.trim()) {
      patch({
        mmproj_path: selected,
        enable_vision: true,
      });
    }
  };

  const handleBrowsePle = async () => {
    const selected = await open({
      multiple: false,
      title: 'Select N-gram / PLE Table (*.gguf)',
      filters: [{ name: 'GGUF N-gram / PLE Table', extensions: ['gguf'] }],
    });
    if (typeof selected === 'string' && selected.trim()) {
      patch({ ple_path: selected });
    }
  };

  const copyCli = () => {
    navigator.clipboard.writeText(cliPreview);
    setCopiedCli(true);
    setTimeout(() => setCopiedCli(false), 1500);
  };

  const ctxPresets = [4096, 8192, 16384, 32768, 65536, 131072].filter((c) => c <= maxCtx);
  const hasMmproj = Boolean(config.mmproj_path || model.mmproj_path);
  const embeddedPleBytes = model.gguf?.tensor_summary.per_layer_embd_bytes ?? 0;
  const missingPle = Boolean(model.gguf?.has_per_layer_embd) && embeddedPleBytes === 0 && !config.ple_path;
  const showPleCard = Boolean(
    model.gguf?.has_per_layer_embd || config.ple_path || model.ple_path || showAdvanced,
  );
  const pleSizeLabel =
    (estimate?.ple_available_mib ?? 0) > 0.5
      ? formatMiB(estimate!.ple_available_mib!)
      : config.ple_path && config.ple_path === model.ple_path && model.ple_size_bytes
        ? formatBytes(model.ple_size_bytes)
        : null;

  return (
    <div className="apple-modal-backdrop">
      <div className="w-[840px] max-w-full max-h-[92vh] apple-sheet apple-sheet-scroll flex flex-col">
        {/* Top Title */}
        <div className="px-5 py-3.5 rounded-t-[15px] bg-[var(--bg-surface)] border-b border-[var(--border-hairline)] flex items-center justify-between">
          <button
            type="button"
            onClick={onCancel}
            className="apple-btn-ghost w-8 h-8"
            aria-label="Close configuration"
          >
            <ChevronLeft className="w-5 h-5" />
          </button>
          <div className="text-center min-w-0 px-3">
            <div className="flex items-center justify-center gap-2 flex-wrap">
              <h2 className="text-[14px] font-semibold text-[var(--label-primary)] truncate tracking-tight">
                {model.display_name}
              </h2>
              {remoteTarget && (
                <span className="apple-badge apple-badge-accent text-[10px]">
                  <Link2 className="w-3 h-3" />
                  Remote · {remoteTarget.peer.device_name}
                </span>
              )}
            </div>
            <p className="text-[11px] text-[var(--label-secondary)] mt-0.5">
              {model.architecture ?? (isVllmModelEntry ? 'Safetensors' : isBasaltModel ? 'BASALT' : 'GGUF')} • {model.quantization ?? 'BF16 / Native'}
              {model.is_moe &&
                ` • MoE (${model.expert_count ?? '?'}E / ${model.expert_used_count ?? '?'}A)`}
              {model.has_mtp && ` • MTP (${model.mtp_layer_count || 1}L)`}
              {model.supports_vision && ' • Vision'}
              {(model.gguf?.has_per_layer_embd || config.ple_path) && ' • PLE'}
              {remoteTarget?.peer.gpu_summary ? ` • ${remoteTarget.peer.gpu_summary}` : ''}
            </p>
          </div>
          <div className="w-8" />
        </div>

        {/* Sticky Live Estimated Memory Breakdown Header */}
        <MemoryPreviewCard
          estimate={estimate}
          config={config}
          isBasalt={isBasaltEngine}
          isVllm={isVllmEngine}
          isStrata={isStrataEngine}
          guardrailLevel={effectiveGuardrail}
          limitDedicatedVram={settings.limit_offload_to_dedicated_vram}
          forceOverride={forceOverride}
          onForceOverrideChange={setForceOverride}
          resettingVramAvg={resettingVramAvg}
          isRemote={Boolean(remoteTarget)}
          onResetVramAvg={handleResetVramAvg}
        />

        {/* Scrollable Config Body */}
        <div className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden modal-scroll-body px-5 py-4 space-y-4 text-[12px] bg-[var(--bg-surface)]">
          {!isBasaltModel && !isVllmModelEntry && (
            <div className="apple-card-inset p-3 flex flex-wrap items-center justify-between gap-2">
              <div className="space-y-0.5">
                <span className="font-semibold text-[var(--label-primary)]">Inference Engine</span>
                <div className="text-[11px] text-[var(--label-secondary)]">
                  {strataRecommended
                    ? 'Strata is recommended for this MoE architecture (faster VRAM + RAM tiering).'
                    : 'Choose llama.cpp (universal GGUF) or Strata (specialized MoE tiering).'}
                </div>
              </div>
              <div className="apple-segmented">
                <button
                  type="button"
                  aria-pressed={!isStrataEngine}
                  onClick={() => {
                    if (!isStrataEngine) return;
                    engineCliStashRef.current.strata = {
                      cli_flags: { ...(config.cli_flags ?? {}) },
                      extra_args: [...(config.extra_args ?? [])],
                      custom_cli_args: config.custom_cli_args ?? null,
                    };
                    const restored = engineCliStashRef.current['llama.cpp'] ?? {
                      cli_flags: {},
                      extra_args: [],
                      custom_cli_args: null,
                    };
                    const llamaRt =
                      effectiveRuntimes.find((r) => r.id === settings.active_runtime_id && !isStrataRuntime(r) && !isBasaltRuntime(r) && !isVllmRuntime(r)) ??
                      effectiveRuntimes.find((r) => !isStrataRuntime(r) && !isBasaltRuntime(r) && !isVllmRuntime(r));
                    const nextFlags = { ...restored.cli_flags };
                    delete nextFlags['--kv'];
                    setExtraArgsText(restored.extra_args.join(' '));
                    patch({
                      engine: 'llama.cpp',
                      runtime_id: llamaRt?.id ?? null,
                      cache_type_k: config.cache_type_k ?? 'q8_0',
                      cache_type_v: config.cache_type_v ?? 'q8_0',
                      cli_flags: nextFlags,
                      extra_args: [...restored.extra_args],
                      custom_cli_args: restored.custom_cli_args,
                    });
                  }}
                  className={`apple-segmented-item ${
                    !isStrataEngine
                      ? 'bg-[var(--accent)] text-white shadow-sm hover:!text-white'
                      : 'text-[var(--label-secondary)] hover:text-[var(--label-primary)]'
                  }`}
                >
                  {!isStrataEngine && <Check className="w-3.5 h-3.5" />}
                  <span>llama.cpp</span>
                </button>
                <button
                  type="button"
                  aria-pressed={isStrataEngine}
                  onClick={() => {
                    if (isStrataEngine) return;
                    engineCliStashRef.current['llama.cpp'] = {
                      cli_flags: { ...(config.cli_flags ?? {}) },
                      extra_args: [...(config.extra_args ?? [])],
                      custom_cli_args: config.custom_cli_args ?? null,
                    };
                    const restored = engineCliStashRef.current.strata ?? {
                      cli_flags: {},
                      extra_args: [],
                      custom_cli_args: null,
                    };
                    const strataRt = effectiveRuntimes.find((r) => isStrataRuntime(r));
                    setExtraArgsText(restored.extra_args.join(' '));
                    patch({
                      engine: 'strata',
                      runtime_id: strataRt?.id ?? null,
                      cache_type_k: null,
                      cache_type_v: null,
                      cli_flags: filterStrataCliFlags(restored.cli_flags),
                      extra_args: [...restored.extra_args],
                      custom_cli_args: restored.custom_cli_args,
                    });
                  }}
                  className={`apple-segmented-item ${
                    isStrataEngine
                      ? 'bg-[var(--accent)] text-white shadow-sm hover:!text-white'
                      : 'text-[var(--label-secondary)] hover:text-[var(--label-primary)]'
                  }`}
                >
                  {isStrataEngine && <Check className="w-3.5 h-3.5" />}
                  <span>Strata</span>
                  {strataRecommended && (
                    <span
                      className={`text-[10px] py-0 px-1.5 ml-1 rounded-md border font-medium ${
                        isStrataEngine
                          ? 'bg-white/20 text-white border-white/25'
                          : 'apple-badge apple-badge-green'
                      }`}
                    >
                      Recommandé
                    </span>
                  )}
                </button>
              </div>
            </div>
          )}

          {strataRecommended && !hasStrataRuntime && !isStrataEngine && (
            <div className="rounded-xl bg-[var(--signal-green-soft)] border border-[var(--signal-green-border)] px-3.5 py-2 text-[11px] text-[var(--signal-green)]">
              Ce modèle MoE est supporté par <strong>Strata</strong>. Installe ou détecte Strata dans l'onglet <strong>Runtime</strong> pour obtenir de meilleures performances VRAM + RAM.
            </div>
          )}

          {vllmRuntimeMissing && (
            <div className="rounded-xl bg-[var(--signal-amber-soft)] border border-[var(--signal-amber-border)] px-3.5 py-2.5 text-[12px] text-[var(--signal-amber)]">
              No vLLM Docker runtime is registered yet. Open the <strong>Runtime</strong> tab and select or register a <strong>vLLM (Docker)</strong> image (e.g. <code>vllm/vllm-openai:qwen4</code> or <code>latest</code>).
            </div>
          )}
          {basaltRuntimeMissing && (
            <div className="rounded-xl bg-[var(--signal-amber-soft)] border border-[var(--signal-amber-border)] px-3.5 py-2.5 text-[12px] text-[var(--signal-amber)]">
              No Basalt runtime is installed yet. Open the <strong>Runtime</strong> tab and install <strong>Basalt (.basalt · sm120/121)</strong> before loading this model.
            </div>
          )}
          {strataRuntimeMissing && (
            <div className="rounded-xl bg-[var(--signal-amber-soft)] border border-[var(--signal-amber-border)] px-3.5 py-2.5 text-[12px] text-[var(--signal-amber)]">
              No Strata runtime is registered yet. Open the <strong>Runtime → Strata</strong> tab to install or detect the Strata CLI before loading with Strata.
            </div>
          )}
          {isStrataEngine && !strataRecommended && (
            <div className="rounded-xl bg-[var(--signal-amber-soft)] border border-[var(--signal-amber-border)] px-3.5 py-2 text-[11px] text-[var(--signal-amber)]">
              Strata is specialized for supported MoE architectures (Qwen MoE, DeepSeek MoE, Inkling, Ornith, Hy4 Flash) and may reject dense or unsupported GGUF models.
            </div>
          )}

          {isVllmEngine ? (
            <div className="space-y-4">
              {/* vLLM Core & Quick Recipes */}
              <div className="apple-card-inset p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-[var(--label-primary)]">
                    vLLM (Docker) Configuration
                  </span>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        const nextFlags = { ...(config.cli_flags ?? {}) };
                        if (qwen4OptimalKv === 'auto') {
                          delete nextFlags['--kv-cache-dtype'];
                        } else {
                          nextFlags['--kv-cache-dtype'] = {
                            kind: 'value',
                            value: qwen4OptimalKv,
                          };
                        }
                        nextFlags['--attention-config.indexer_kv_dtype'] = {
                          kind: 'value',
                          value: 'fp8',
                        };
                        nextFlags['--disable-flashinfer-autotune'] = { kind: 'flag', value: true };
                        nextFlags['--gpu-memory-utilization'] = { kind: 'value', value: '0.90' };
                        nextFlags['--enable-prefix-caching'] = { kind: 'flag', value: true };
                        nextFlags['--trust-remote-code'] = { kind: 'flag', value: true };
                        nextFlags['--reasoning-parser'] = { kind: 'value', value: 'qwen4' };
                        nextFlags['--enable-auto-tool-choice'] = { kind: 'flag', value: true };
                        nextFlags['--tool-call-parser'] = { kind: 'value', value: 'qwen4' };
                        if (model.has_mtp) {
                          nextFlags['--speculative-config'] = {
                            kind: 'value',
                            value: JSON.stringify({
                              method: 'mtp',
                              num_speculative_tokens: 3,
                              index_share_for_mtp_iteration: true,
                            }),
                          };
                        }
                        patch({
                          engine: 'vllm',
                          ctx_size: Math.min(65536, maxCtx),
                          parallel_slots: 8,
                          cli_flags: nextFlags,
                        });
                      }}
                      className="bibulm-btn-secondary h-6 px-2 text-[10px]"
                      title="Configure GPU-matched KV cache, QSA Indexer FP8, Qwen4 reasoning/tool parsers, and MTP speculative decoding"
                    >
                      {qwen4OptimalKv === 'nvfp4'
                        ? 'Qwen4 Optimal (NVFP4 + MTP)'
                        : qwen4OptimalKv === 'fp8'
                          ? 'Qwen4 Optimal (FP8 KV + MTP)'
                          : 'Qwen4 Optimal (Auto KV + MTP)'}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const nextFlags = { ...(config.cli_flags ?? {}) };
                        nextFlags['--kv-cache-dtype'] = { kind: 'value', value: 'fp8' };
                        nextFlags['--enable-prefix-caching'] = { kind: 'flag', value: true };
                        nextFlags['--enable-chunked-prefill'] = { kind: 'flag', value: true };
                        nextFlags['--gpu-memory-utilization'] = { kind: 'value', value: '0.92' };
                        patch({
                          engine: 'vllm',
                          ctx_size: Math.min(262144, maxCtx),
                          parallel_slots: 4,
                          cli_flags: nextFlags,
                        });
                      }}
                      className="bibulm-btn-secondary h-6 px-2 text-[10px]"
                      title="Configure FP8 KV cache + chunked prefill for long context"
                    >
                      Long Context (FP8 KV)
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const nextFlags = { ...(config.cli_flags ?? {}) };
                        nextFlags['--kv-cache-dtype'] = { kind: 'value', value: 'fp8' };
                        nextFlags['--enforce-eager'] = { kind: 'flag', value: true };
                        nextFlags['--gpu-memory-utilization'] = { kind: 'value', value: '0.85' };
                        delete nextFlags['--speculative-config'];
                        patch({
                          engine: 'vllm',
                          ctx_size: Math.min(16384, maxCtx),
                          parallel_slots: 2,
                          cli_flags: nextFlags,
                        });
                      }}
                      className="bibulm-btn-secondary h-6 px-2 text-[10px]"
                      title="Save ~1.5 GiB CUDA graph VRAM and reduce concurrency headroom"
                    >
                      Tight VRAM (Eager)
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">vLLM Docker Image</span>
                    <select
                      value={config.runtime_id ?? ''}
                      onChange={(e) =>
                        patch({ runtime_id: e.target.value || null, engine: 'vllm' })
                      }
                      className="w-48 apple-select h-7 font-mono text-[11px]"
                    >
                      <option value="">Default installed vLLM</option>
                      {effectiveRuntimes
                        .filter((r) => isVllmRuntime(r))
                        .map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.tag} ({r.backend})
                          </option>
                        ))}
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      Served Name (--served-model-name)
                    </span>
                    <input
                      value={config.model_alias ?? ''}
                      onChange={(e) => patch({ model_alias: e.target.value || null })}
                      placeholder={model.id}
                      className="w-44 bibulm-input h-7 font-mono"
                    />
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">Weight Dtype (--dtype)</span>
                    <select
                      value={getVllmFlagVal('--dtype') || 'auto'}
                      onChange={(e) =>
                        setVllmFlag('--dtype', e.target.value === 'auto' ? null : e.target.value)
                      }
                      className="w-44 apple-select h-7 font-mono"
                    >
                      <option value="auto">auto (model config)</option>
                      <option value="bfloat16">bfloat16</option>
                      <option value="float16">float16</option>
                      <option value="half">half</option>
                      <option value="float32">float32</option>
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      Quantization (--quantization)
                    </span>
                    <select
                      value={getVllmFlagVal('--quantization')}
                      onChange={(e) => setVllmFlag('--quantization', e.target.value || null)}
                      className="w-44 apple-select h-7 font-mono"
                    >
                      <option value="">auto (from config.json)</option>
                      <option value="fp8">fp8</option>
                      <option value="modelopt_fp4">modelopt_fp4 (NVFP4)</option>
                      <option value="modelopt">modelopt</option>
                      <option value="compressed-tensors">compressed-tensors</option>
                      <option value="awq_marlin">awq_marlin</option>
                      <option value="gptq_marlin">gptq_marlin</option>
                      <option value="mxfp4">mxfp4</option>
                      <option value="bitsandbytes">bitsandbytes</option>
                      <option value="experts_int8">experts_int8</option>
                      <option value="torchao">torchao</option>
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      GPU Memory Util (--gpu-memory-utilization)
                    </span>
                    <input
                      type="number"
                      min={0.1}
                      max={0.99}
                      step={0.02}
                      value={getVllmFlagVal('--gpu-memory-utilization') || '0.90'}
                      onChange={(e) =>
                        setVllmFlag('--gpu-memory-utilization', e.target.value || null)
                      }
                      className="w-24 bibulm-input h-7 text-right font-mono tabular-nums"
                    />
                  </div>

                  <NumberField
                    label="Max Concurrent Seqs (--max-num-seqs)"
                    value={config.parallel_slots}
                    placeholder="8"
                    onChange={(v) => patch({ parallel_slots: Math.max(1, v ?? 8) })}
                  />

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      Tensor Parallel (-tp)
                    </span>
                    <input
                      type="number"
                      min={1}
                      max={16}
                      value={getVllmFlagVal('--tensor-parallel-size')}
                      placeholder="1"
                      onChange={(e) =>
                        setVllmFlag(
                          '--tensor-parallel-size',
                          e.target.value && Number(e.target.value) > 1 ? e.target.value : null,
                        )
                      }
                      className="w-24 bibulm-input h-7 text-right font-mono tabular-nums"
                    />
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      CPU Offload GiB (--cpu-offload-gb)
                    </span>
                    <input
                      type="number"
                      min={0}
                      max={512}
                      step={1}
                      value={getVllmFlagVal('--cpu-offload-gb')}
                      placeholder="0"
                      onChange={(e) =>
                        setVllmFlag(
                          '--cpu-offload-gb',
                          e.target.value && Number(e.target.value) > 0 ? e.target.value : null,
                        )
                      }
                      className="w-24 bibulm-input h-7 text-right font-mono tabular-nums"
                    />
                  </div>

                  <div className="flex items-center justify-between">
                    <span className="text-[var(--label-secondary)]">
                      Enforce Eager (no CUDA Graphs)
                    </span>
                    <Toggle
                      checked={getVllmFlagBool('--enforce-eager')}
                      onChange={(v) => setVllmFlag('--enforce-eager', v ? true : null)}
                    />
                  </div>

                  <div className="flex items-center justify-between">
                    <span className="text-[var(--label-secondary)]">
                      Trust HF Remote Code
                    </span>
                    <Toggle
                      checked={getVllmFlagBool('--trust-remote-code')}
                      onChange={(v) => setVllmFlag('--trust-remote-code', v ? true : null)}
                    />
                  </div>
                </div>
              </div>

              {/* Context Length & KV Cache */}
              <div className="apple-card-inset p-4 space-y-3">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <div>
                      <span className="font-semibold text-[var(--label-primary)]">
                        Max Context Length (--max-model-len)
                      </span>
                      <span className="ml-2 text-[11px] text-[var(--label-tertiary)]">
                        Model supports up to{' '}
                        <code className="text-[var(--label-secondary)]">{maxCtx}</code>
                      </span>
                    </div>
                    <input
                      type="number"
                      min={512}
                      max={maxCtx}
                      step={512}
                      value={config.ctx_size}
                      onChange={(e) =>
                        patch({ ctx_size: Math.max(512, parseInt(e.target.value || '8192', 10)) })
                      }
                      className="w-28 bibulm-input h-7 text-right font-mono tabular-nums"
                    />
                  </div>
                  <input
                    type="range"
                    min={512}
                    max={maxCtx}
                    step={512}
                    value={config.ctx_size}
                    onChange={(e) => patch({ ctx_size: parseInt(e.target.value, 10) })}
                    className="w-full"
                  />
                  <div className="flex flex-wrap gap-1.5">
                    {ctxPresets.map((c) => (
                      <button
                        key={c}
                        type="button"
                        onClick={() => patch({ ctx_size: c })}
                        className={`px-2 py-0.5 rounded-md text-[11px] font-mono tabular-nums transition-colors cursor-pointer ${
                          config.ctx_size === c
                            ? 'bg-[var(--accent)] text-white font-medium'
                            : 'bg-[var(--bg-control)] text-[var(--label-secondary)] hover:text-[var(--label-primary)]'
                        }`}
                      >
                        {c >= 1024 ? `${c / 1024}K` : c}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 pt-2 border-t border-[var(--border-hairline)]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      KV Cache Dtype (--kv-cache-dtype)
                    </span>
                    <select
                      value={getVllmFlagVal('--kv-cache-dtype') || 'auto'}
                      onChange={(e) =>
                        setVllmFlag(
                          '--kv-cache-dtype',
                          e.target.value === 'auto' ? null : e.target.value,
                        )
                      }
                      className="w-44 apple-select h-7 font-mono"
                    >
                      {vllmKvMeta.options.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      QSA Indexer KV (--attention-config)
                    </span>
                    <select
                      value={getVllmFlagVal('--attention-config.indexer_kv_dtype')}
                      onChange={(e) =>
                        setVllmFlag(
                          '--attention-config.indexer_kv_dtype',
                          e.target.value || null,
                        )
                      }
                      className="w-44 apple-select h-7 font-mono"
                    >
                      <option value="">auto</option>
                      <option value="fp8">fp8 (Qwen4 QSA rec.)</option>
                      <option value="bfloat16">bfloat16</option>
                      <option value="float16">float16</option>
                    </select>
                  </div>

                  <div className="flex items-center justify-between">
                    <span className="text-[var(--label-secondary)]">
                      Automatic Prefix Caching
                    </span>
                    <Toggle
                      checked={getVllmFlagBool('--enable-prefix-caching')}
                      onChange={(v) =>
                        setVllmFlag(
                          '--enable-prefix-caching',
                          v ? true : null,
                          '--no-enable-prefix-caching',
                        )
                      }
                    />
                  </div>

                  <div className="flex items-center justify-between">
                    <span className="text-[var(--label-secondary)]">
                      Chunked Prefill
                    </span>
                    <Toggle
                      checked={getVllmFlagBool('--enable-chunked-prefill')}
                      onChange={(v) =>
                        setVllmFlag(
                          '--enable-chunked-prefill',
                          v ? true : null,
                          '--no-enable-chunked-prefill',
                        )
                      }
                    />
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      KV CPU Offload (GiB)
                    </span>
                    <input
                      type="number"
                      min={0}
                      max={512}
                      step={4}
                      value={getVllmFlagVal('--kv-offloading-size')}
                      placeholder="0 (off)"
                      onChange={(e) =>
                        setVllmFlag(
                          '--kv-offloading-size',
                          e.target.value && Number(e.target.value) > 0 ? e.target.value : null,
                        )
                      }
                      className="w-28 bibulm-input h-7 text-right font-mono tabular-nums"
                    />
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      KV Offload Backend
                    </span>
                    <select
                      value={getVllmFlagVal('--kv-offloading-backend')}
                      onChange={(e) =>
                        setVllmFlag('--kv-offloading-backend', e.target.value || null)
                      }
                      className="w-36 apple-select h-7 font-mono"
                    >
                      <option value="">auto</option>
                      <option value="native">native</option>
                      <option value="lmcache">lmcache</option>
                    </select>
                  </div>
                </div>
              </div>

              {/* Reasoning, Tools & Speculative / MTP */}
              <div className="apple-card-inset p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--label-primary)]">
                    Reasoning, Tool Calling &amp; Speculative / MTP
                  </span>
                  {model.has_mtp && (
                    <span className="apple-badge apple-badge-green font-mono text-[10px]">
                      Native MTP ({model.mtp_layer_count || 1}L)
                    </span>
                  )}
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      Reasoning Parser
                    </span>
                    <select
                      value={getVllmFlagVal('--reasoning-parser')}
                      onChange={(e) => setVllmFlag('--reasoning-parser', e.target.value || null)}
                      className="w-44 apple-select h-7 font-mono"
                    >
                      <option value="">None (raw text)</option>
                      <option value="qwen4">qwen4</option>
                      <option value="qwen3">qwen3</option>
                      <option value="deepseek_r1">deepseek_r1</option>
                      <option value="gemma4">gemma4</option>
                      <option value="glm45">glm45</option>
                      <option value="granite">granite</option>
                      <option value="mistral">mistral</option>
                      <option value="openai_gptoss">openai_gptoss</option>
                      <option value="step3">step3</option>
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">
                      Tool Call Parser
                    </span>
                    <select
                      value={getVllmFlagVal('--tool-call-parser')}
                      onChange={(e) => {
                        const val = e.target.value || null;
                        const nextFlags = { ...(config.cli_flags ?? {}) };
                        if (val) {
                          nextFlags['--tool-call-parser'] = { kind: 'value', value: val };
                          nextFlags['--enable-auto-tool-choice'] = { kind: 'flag', value: true };
                        } else {
                          delete nextFlags['--tool-call-parser'];
                          delete nextFlags['--enable-auto-tool-choice'];
                        }
                        patch({ cli_flags: nextFlags, engine: 'vllm' });
                      }}
                      className="w-44 apple-select h-7 font-mono"
                    >
                      <option value="">Disabled</option>
                      <option value="qwen4">qwen4</option>
                      <option value="qwen3_xml">qwen3_xml</option>
                      <option value="qwen3_coder">qwen3_coder</option>
                      <option value="hermes">hermes</option>
                      <option value="deepseek_v3">deepseek_v3</option>
                      <option value="deepseek_v31">deepseek_v31</option>
                      <option value="gemma4">gemma4</option>
                      <option value="llama3_json">llama3_json</option>
                      <option value="llama4_json">llama4_json</option>
                      <option value="mistral">mistral</option>
                      <option value="openai">openai</option>
                      <option value="pythonic">pythonic</option>
                    </select>
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[var(--label-secondary)]">
                      Speculative / MTP Config (<code className="font-mono">--speculative-config</code>)
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setVllmFlag(
                          '--speculative-config',
                          JSON.stringify({
                            method: 'mtp',
                            num_speculative_tokens: 3,
                            index_share_for_mtp_iteration: true,
                          }),
                        )
                      }
                      className="text-[10px] font-medium text-[var(--accent-text)] hover:underline cursor-pointer"
                    >
                      Fill Qwen4 MTP (3 tok)
                    </button>
                  </div>
                  <input
                    value={getVllmFlagVal('--speculative-config')}
                    onChange={(e) => setVllmFlag('--speculative-config', e.target.value || null)}
                    placeholder='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
                    className="w-full bibulm-input h-7 font-mono text-[11px]"
                  />
                </div>
              </div>

              {showAdvanced && (
                <Suspense fallback={null}>
                  <LlamaFlagsCatalogPanel
                    engine="vllm"
                    cliFlags={config.cli_flags ?? {}}
                    discoveredFlags={discoveredFlags}
                    onChange={(next) => patch({ cli_flags: next, engine: 'vllm' })}
                  />
                </Suspense>
              )}

              <div className="space-y-1">
                <span className="text-[var(--label-secondary)]">
                  Extra vLLM CLI Arguments (e.g. <code className="font-mono">--max-num-batched-tokens 16384 --async-scheduling</code>)
                </span>
                <input
                  value={extraArgsText}
                  onChange={(e) => {
                    setExtraArgsText(e.target.value);
                    patch({
                      extra_args: e.target.value.trim() ? [e.target.value.trim()] : [],
                    });
                  }}
                  placeholder="e.g. --disable-custom-all-reduce --enable-sleep-mode"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
            </div>
          ) : isBasaltEngine ? (
            <div className="space-y-4">
              <div className="apple-card-inset p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--label-primary)]">
                    Basalt Engine Configuration
                  </span>
                  <span className="apple-badge apple-badge-accent font-mono text-[10px]">
                    Blackwell sm120/121 · MoE Tiering
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">Runtime</span>
                    <select
                      value={config.runtime_id ?? ''}
                      onChange={(e) => patch({ runtime_id: e.target.value || null })}
                      className="w-44 apple-select h-7"
                    >
                      <option value="">Auto-match Basalt</option>
                      {effectiveRuntimes
                        .filter((r) => isBasaltRuntime(r))
                        .map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.tag} ({r.backend})
                          </option>
                        ))}
                    </select>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">Model Alias (--alias)</span>
                    <input
                      value={config.model_alias ?? ''}
                      onChange={(e) => patch({ model_alias: e.target.value || null })}
                      placeholder={model.id}
                      className="w-44 bibulm-input h-7 font-mono"
                    />
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">KV Quant (--kv)</span>
                    <select
                      value={basaltKvValue}
                      onChange={(e) => {
                        const nextFlags = { ...(config.cli_flags ?? {}) };
                        if (e.target.value) {
                          nextFlags['--kv'] = { kind: 'value', value: e.target.value };
                        } else {
                          delete nextFlags['--kv'];
                        }
                        patch({ cli_flags: nextFlags, cache_type_k: null, cache_type_v: null });
                      }}
                      className="w-44 apple-select h-7"
                    >
                      <option value="">Model Default ({basaltKvMeta.defaultKv})</option>
                      {basaltKvMeta.options.map((o) => (
                        <option key={o.value} value={o.value}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <NumberField
                    label="Max Concurrent Slots (--max-running)"
                    value={config.parallel_slots}
                    onChange={(v) => patch({ parallel_slots: Math.max(1, v ?? 1) })}
                  />
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">GPU IDs (--gpu)</span>
                    <input
                      value={(config.devices ?? []).join(',')}
                      onChange={(e) =>
                        patch({
                          devices: e.target.value
                            .split(',')
                            .map((s) => s.trim())
                            .filter(Boolean),
                        })
                      }
                      placeholder="0 (default) or 0,1 or all"
                      className="w-44 bibulm-input h-7 font-mono"
                    />
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">Spec Window (--spec)</span>
                    <input
                      type="number"
                      min={0}
                      max={16}
                      value={basaltSpecValue}
                      onChange={(e) => {
                        const nextFlags = { ...(config.cli_flags ?? {}) };
                        const v = e.target.value.trim();
                        if (v !== '') {
                          nextFlags['--spec'] = { kind: 'value', value: v };
                        } else {
                          delete nextFlags['--spec'];
                        }
                        patch({ cli_flags: nextFlags });
                      }}
                      placeholder="Model default (0=off)"
                      className="w-44 bibulm-input h-7 text-right font-mono tabular-nums"
                    />
                  </div>
                  {showBasaltGpuMode && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[var(--label-secondary)]">Multi-GPU Mode (--gpu-mode)</span>
                      <select
                        value={basaltGpuModeValue}
                        onChange={(e) => {
                          const nextFlags = { ...(config.cli_flags ?? {}) };
                          if (e.target.value) {
                            nextFlags['--gpu-mode'] = { kind: 'value', value: e.target.value };
                          } else {
                            delete nextFlags['--gpu-mode'];
                          }
                          patch({ cli_flags: nextFlags });
                        }}
                        className="w-44 apple-select h-7"
                      >
                        <option value="">Select mode…</option>
                        <option value="peer">peer</option>
                        <option value="split">split</option>
                        <option value="tensor">tensor</option>
                      </select>
                    </div>
                  )}
                  {model.supports_vision && (
                    <div className="flex items-center justify-between">
                      <span className="text-[var(--label-secondary)]">Enable Vision (--vision dynamic)</span>
                      <Toggle
                        checked={config.enable_vision}
                        onChange={(v) => patch({ enable_vision: v })}
                      />
                    </div>
                  )}
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="font-semibold text-[var(--label-primary)]">
                      Context Length (--max-context)
                    </span>
                    <span className="ml-2 text-[11px] text-[var(--label-tertiary)]">
                      Model supports up to <code className="text-[var(--label-secondary)]">{maxCtx}</code>
                    </span>
                  </div>
                  <input
                    type="number"
                    min={512}
                    max={maxCtx}
                    step={512}
                    value={config.ctx_size}
                    onChange={(e) =>
                      patch({ ctx_size: Math.max(512, parseInt(e.target.value || '8192', 10)) })
                    }
                    className="w-28 bibulm-input h-7 text-right font-mono tabular-nums"
                  />
                </div>
                <input
                  type="range"
                  min={512}
                  max={maxCtx}
                  step={512}
                  value={config.ctx_size}
                  onChange={(e) => patch({ ctx_size: parseInt(e.target.value, 10) })}
                  className="w-full"
                />
                <div className="flex flex-wrap gap-1.5">
                  {ctxPresets.map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => patch({ ctx_size: c })}
                      className={`px-2 py-0.5 rounded-md text-[11px] font-mono tabular-nums transition-colors cursor-pointer ${
                        config.ctx_size === c
                          ? 'bg-[var(--accent)] text-white font-medium'
                          : 'bg-[var(--bg-control)] text-[var(--label-secondary)] hover:text-[var(--label-primary)]'
                      }`}
                    >
                      {c >= 1024 ? `${c / 1024}K` : c}
                    </button>
                  ))}
                </div>
              </div>

              <ReasoningSection
                model={model}
                config={config}
                isRemote={Boolean(remoteTarget)}
                onPatch={patch}
              />

              <div className="space-y-1">
                <span className="text-[var(--label-secondary)]">
                  Extra Basalt CLI Arguments (e.g. <code className="font-mono">--resident-budget-gib 32 --gpu-mode peer</code>)
                </span>
                <input
                  value={extraArgsText}
                  onChange={(e) => {
                    setExtraArgsText(e.target.value);
                    patch({
                      extra_args: e.target.value.trim() ? [e.target.value.trim()] : [],
                    });
                  }}
                  placeholder="e.g. --kv int8 --resident-experts --max-running 2"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
            </div>
          ) : isStrataEngine ? (
            <div className="space-y-4">
              <div className="apple-card-inset p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--label-primary)]">
                    Strata Engine Configuration
                  </span>
                  <span className="apple-badge apple-badge-green font-mono text-[10px]">
                    Auto-Tuned 3-Tier MoE
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">Strata CLI Runtime</span>
                    <select
                      value={config.runtime_id ?? ''}
                      onChange={(e) =>
                        patch({ runtime_id: e.target.value || null, engine: 'strata' })
                      }
                      className="w-48 apple-select h-7 font-mono text-[11px]"
                    >
                      <option value="">Auto-match Strata</option>
                      {effectiveRuntimes
                        .filter((r) => isStrataRuntime(r))
                        .map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.display_name} ({r.tag})
                          </option>
                        ))}
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--label-secondary)]">KV Cache (--kv)</span>
                    <select
                      value={strataKvValue}
                      onChange={(e) => {
                        const nextFlags = { ...(config.cli_flags ?? {}) };
                        if (!e.target.value || e.target.value === 'auto') {
                          delete nextFlags['--kv'];
                        } else {
                          nextFlags['--kv'] = { kind: 'value', value: e.target.value };
                        }
                        patch({
                          cli_flags: nextFlags,
                          cache_type_k: null,
                          cache_type_v: null,
                        });
                      }}
                      className="w-44 apple-select h-7 font-mono"
                    >
                      {strataKvMeta.options.map((o) => (
                        <option key={o.value} value={o.value}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="text-[11px] text-[var(--label-secondary)]">
                  Expert caching, VRAM reserve, and speculative decoding (MTP) are managed automatically by Strata's auto-tuner.
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="font-semibold text-[var(--label-primary)]">
                      Context Length (--context)
                    </span>
                    <span className="ml-2 text-[11px] text-[var(--label-tertiary)]">
                      Model supports up to{' '}
                      <code className="text-[var(--label-secondary)]">{maxCtx}</code>
                    </span>
                  </div>
                  <input
                    type="number"
                    min={512}
                    max={maxCtx}
                    step={512}
                    value={config.ctx_size}
                    onChange={(e) =>
                      patch({ ctx_size: Math.max(512, parseInt(e.target.value || '32768', 10)) })
                    }
                    className="w-28 bibulm-input h-7 text-right font-mono tabular-nums"
                  />
                </div>
                <input
                  type="range"
                  min={512}
                  max={maxCtx}
                  step={512}
                  value={config.ctx_size}
                  onChange={(e) => patch({ ctx_size: parseInt(e.target.value, 10) })}
                  className="w-full"
                />
                <div className="flex flex-wrap gap-1.5">
                  {ctxPresets.map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => patch({ ctx_size: c })}
                      className={`px-2 py-0.5 rounded-md text-[11px] font-mono tabular-nums transition-colors cursor-pointer ${
                        config.ctx_size === c
                          ? 'bg-[var(--accent)] text-white font-medium'
                          : 'bg-[var(--bg-control)] text-[var(--label-secondary)] hover:text-[var(--label-primary)]'
                      }`}
                    >
                      {c >= 1024 ? `${c / 1024}K` : c}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1">
                <span className="text-[var(--label-secondary)]">
                  Extra Strata CLI Arguments (e.g. <code className="font-mono">--vram-reserve-mib 1024 --parallel 2</code>)
                </span>
                <input
                  value={extraArgsText}
                  onChange={(e) => {
                    setExtraArgsText(e.target.value);
                    patch({
                      extra_args: e.target.value.trim() ? [e.target.value.trim()] : [],
                    });
                  }}
                  placeholder="e.g. --vram-reserve-mib 1024 --spec 3"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
            </div>
          ) : (
            <>
          {model.is_moe && (
            <MoeOffloadSection
              config={config}
              maxLayers={maxLayers}
              maxMoeLayers={maxMoeLayers}
              recommendedNCpuMoe={estimate?.recommended_n_cpu_moe ?? null}
              onPatch={patch}
              onAutoFitMoe={handleAutoFitMoe}
            />
          )}

          {/* Context Length & GPU Offload */}
          <div className="space-y-4">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <div>
                  <span className="font-semibold text-[var(--label-primary)]">Context Length</span>
                  <span className="ml-2 text-[11px] text-[var(--label-tertiary)]">
                    Model supports up to{' '}
                    <code className="text-[var(--label-secondary)]">{maxCtx}</code> tokens
                  </span>
                </div>
                <input
                  type="number"
                  min={512}
                  max={maxCtx}
                  step={512}
                  value={config.ctx_size}
                  onChange={(e) =>
                    patch({ ctx_size: Math.max(512, parseInt(e.target.value || '8192', 10)) })
                  }
                  className="w-28 bibulm-input h-7 text-right font-mono tabular-nums"
                />
              </div>
              <input
                type="range"
                min={512}
                max={maxCtx}
                step={512}
                value={config.ctx_size}
                onChange={(e) => patch({ ctx_size: parseInt(e.target.value, 10) })}
                className="w-full"
              />
              <div className="flex flex-wrap gap-1.5">
                {ctxPresets.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => patch({ ctx_size: c })}
                    className={`px-2 py-0.5 rounded-md text-[11px] font-mono tabular-nums transition-colors cursor-pointer ${
                      config.ctx_size === c
                        ? 'bg-[var(--accent)] text-white font-medium'
                        : 'bg-[var(--bg-control)] text-[var(--label-secondary)] hover:text-[var(--label-primary)]'
                    }`}
                  >
                    {c >= 1024 ? `${c / 1024}K` : c}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[var(--label-primary)]">
                  GPU Offload Layers (-ngl)
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => patch({ gpu_layers: 999 })}
                    className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                  >
                    All ({maxLayers})
                  </button>
                  <input
                    type="number"
                    min={0}
                    max={999}
                    value={config.gpu_layers ?? 999}
                    onChange={(e) =>
                      patch({ gpu_layers: Math.max(0, parseInt(e.target.value || '0', 10)) })
                    }
                    className="w-20 bibulm-input h-7 text-right font-mono tabular-nums"
                  />
                </div>
              </div>
              <input
                type="range"
                min={0}
                max={maxLayers}
                value={Math.min(config.gpu_layers ?? maxLayers, maxLayers)}
                onChange={(e) => {
                  const val = parseInt(e.target.value, 10);
                  patch({ gpu_layers: val >= maxLayers ? 999 : val });
                }}
                className="w-full"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <NumberField
                label="CPU Thread Pool Size (-t)"
                value={config.threads}
                placeholder={`Auto (${Math.max(1, Math.floor(effectiveCpuCores / 2))})`}
                onChange={(v) => patch({ threads: v })}
              />
              <NumberField
                label="Batch Threads (-tb)"
                value={config.threads_batch}
                placeholder={`Auto (${effectiveCpuCores})`}
                onChange={(v) => patch({ threads_batch: v })}
              />
              <NumberField
                label="Evaluation Batch Size (-b)"
                value={config.batch_size}
                onChange={(v) => patch({ batch_size: v ?? 2048 })}
              />
              <NumberField
                label="Physical Micro-Batch (-ub)"
                value={config.ubatch_size}
                onChange={(v) => patch({ ubatch_size: v ?? 512 })}
              />
              <NumberField
                label="Max Concurrent Slots (-np)"
                value={config.parallel_slots}
                onChange={(v) => patch({ parallel_slots: Math.max(1, v ?? 1) })}
              />
              <NumberField
                label="Prompt Cache RAM MiB (--cache-ram)"
                value={config.cache_ram_mib}
                placeholder="Default (8192)"
                onChange={(v) => patch({ cache_ram_mib: v })}
              />
            </div>
          </div>

          {/* KV Cache & Flash Attention */}
          <div className="apple-card-inset p-4 space-y-3">
            <div className="font-semibold text-[var(--label-primary)]">
              KV Cache &amp; Flash Attention
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div className="flex items-center justify-between">
                <span className="text-[var(--label-secondary)]">Offload KV Cache to GPU</span>
                <Toggle
                  checked={config.offload_kv_cache}
                  onChange={(v) => patch({ offload_kv_cache: v })}
                />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--label-secondary)]">Unified KV Cache (-kvu)</span>
                <Toggle
                  checked={config.unified_kv_cache}
                  onChange={(v) => patch({ unified_kv_cache: v })}
                />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--label-secondary)]">Flash Attention (-fa)</span>
                <select
                  value={config.flash_attention}
                  onChange={(e) =>
                    patch({ flash_attention: e.target.value as FlashAttentionMode })
                  }
                  className="apple-select h-7"
                >
                  <option value="auto">Auto</option>
                  <option value="on">On</option>
                  <option value="off">Off</option>
                </select>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--label-secondary)]">
                  Context Shift (--context-shift)
                </span>
                <select
                  value={
                    config.context_shift === null ? 'auto' : config.context_shift ? 'on' : 'off'
                  }
                  onChange={(e) =>
                    patch({
                      context_shift: e.target.value === 'auto' ? null : e.target.value === 'on',
                    })
                  }
                  className="apple-select h-7"
                >
                  <option value="auto">Default</option>
                  <option value="on">On (--context-shift)</option>
                  <option value="off">Off (--no-context-shift)</option>
                </select>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--label-secondary)]">Auto-Fit (--fit)</span>
                <select
                  value={config.auto_fit === null ? 'auto' : config.auto_fit ? 'on' : 'off'}
                  onChange={(e) =>
                    patch({
                      auto_fit: e.target.value === 'auto' ? null : e.target.value === 'on',
                    })
                  }
                  className="apple-select h-7"
                >
                  <option value="auto">Smart Default</option>
                  <option value="on">Force On</option>
                  <option value="off">Force Off</option>
                </select>
              </div>
              {config.auto_fit === true && (
                <>
                  <NumberField
                    label="Fit Min Context (--fit-ctx)"
                    value={config.fit_ctx}
                    placeholder="4096"
                    onChange={(v) => patch({ fit_ctx: v })}
                  />
                  <NumberField
                    label="Fit Target Margin MiB (--fit-target)"
                    value={config.fit_target_mib}
                    placeholder="1024"
                    onChange={(v) => patch({ fit_target_mib: v })}
                  />
                </>
              )}
              <div className="flex items-center justify-between">
                <span className="text-[var(--label-secondary)]">K Cache Quant (-ctk)</span>
                <select
                  value={config.cache_type_k ?? ''}
                  onChange={(e) =>
                    patch({
                      cache_type_k: (e.target.value || null) as KvQuantType | null,
                    })
                  }
                  className="apple-select h-7"
                >
                  {KV_QUANT_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--label-secondary)]">V Cache Quant (-ctv)</span>
                <select
                  value={config.cache_type_v ?? ''}
                  onChange={(e) =>
                    patch({
                      cache_type_v: (e.target.value || null) as KvQuantType | null,
                    })
                  }
                  className="apple-select h-7"
                >
                  {KV_QUANT_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* Vision Projector */}
          <div
            className={`rounded-xl border p-4 space-y-3 ${
              hasMmproj && config.enable_vision
                ? 'bg-[var(--signal-amber-soft)] border-[var(--signal-amber-border)]'
                : 'apple-card-inset'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                {config.enable_vision && hasMmproj ? (
                  <Eye className="w-4 h-4 text-[var(--signal-amber)] shrink-0" />
                ) : (
                  <EyeOff className="w-4 h-4 text-[var(--label-tertiary)] shrink-0" />
                )}
                <div className="min-w-0">
                  <div className="font-semibold text-[var(--label-primary)] flex items-center gap-2 flex-wrap">
                    <span>Vision Projector (mmproj)</span>
                    {!config.enable_vision && (estimate?.vision_available_mib ?? 0) > 0.5 && (
                      <span className="apple-badge apple-badge-green font-mono text-[10px]">
                        Disabled · saves {formatMiB(estimate!.vision_available_mib)}
                      </span>
                    )}
                    {config.enable_vision && hasMmproj && model.mmproj_size_bytes && (
                      <span className="apple-badge apple-badge-amber font-mono text-[10px]">
                        {formatBytes(model.mmproj_size_bytes)}
                      </span>
                    )}
                  </div>
                  <div className="text-[11px] text-[var(--label-secondary)] truncate">
                    {config.mmproj_path
                      ? fileNameOnly(config.mmproj_path)
                      : 'No paired mmproj file detected — disable to save VRAM or browse to attach one'}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {!remoteTarget && (
                  <button
                    type="button"
                    onClick={handleBrowseMmproj}
                    className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                    title="Select custom mmproj GGUF file"
                  >
                    <FolderOpen className="w-3 h-3" />
                    <span>Browse</span>
                  </button>
                )}
                <Toggle
                  checked={config.enable_vision && Boolean(config.mmproj_path)}
                  onChange={(v) => {
                    if (v) {
                      patch({
                        enable_vision: true,
                        mmproj_path: config.mmproj_path ?? model.mmproj_path,
                      });
                    } else {
                      patch({ enable_vision: false });
                    }
                  }}
                />
              </div>
            </div>

            {config.enable_vision && config.mmproj_path && (
              <div className="flex items-center justify-between pt-2 border-t border-[var(--border-hairline)]">
                <span className="text-[var(--label-secondary)]">
                  Offload Vision Projector to GPU (off adds <code>--no-mmproj-offload</code>)
                </span>
                <Toggle
                  checked={config.offload_mmproj}
                  onChange={(v) => patch({ offload_mmproj: v })}
                />
              </div>
            )}
          </div>

          {/* N-gram / Per-Layer Embedding Table (--ple) */}
          {showPleCard && (
            <div
              className={`rounded-xl border p-4 ${
                missingPle
                  ? 'bg-[var(--signal-amber-soft)] border-[var(--signal-amber-border)]'
                  : config.ple_path
                    ? 'bg-[var(--accent-soft)] border-[var(--accent-border)]'
                    : 'apple-card-inset'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <Database
                    className={`w-4 h-4 shrink-0 ${
                      missingPle
                        ? 'text-[var(--signal-amber)]'
                        : config.ple_path
                          ? 'text-[var(--accent-text)]'
                          : 'text-[var(--label-tertiary)]'
                    }`}
                  />
                  <div className="min-w-0">
                    <div className="font-semibold text-[var(--label-primary)] flex items-center gap-2 flex-wrap">
                      <span>N-gram / PLE Table (--ple)</span>
                      {pleSizeLabel && (
                        <span className="apple-badge apple-badge-teal font-mono text-[10px]">
                          {pleSizeLabel}
                        </span>
                      )}
                      {missingPle && (
                        <span className="apple-badge apple-badge-amber text-[10px]">
                          Missing
                        </span>
                      )}
                    </div>
                    <div
                      className="text-[11px] text-[var(--label-secondary)] truncate"
                      title={config.ple_path ?? undefined}
                    >
                      {config.ple_path
                        ? fileNameOnly(config.ple_path)
                        : embeddedPleBytes > 0
                          ? `Embedded in model shards (${formatBytes(embeddedPleBytes)}) — browse to override with an external --ple file`
                          : missingPle
                            ? "External N-gram / PLE file required — browse to select the model's ngram/PLE .gguf file"
                            : 'No external --ple shard attached — browse to attach a separate N-gram / PLE GGUF file'}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  {!remoteTarget && (
                    <button
                      type="button"
                      onClick={handleBrowsePle}
                      className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                      title="Select external N-gram / PLE GGUF file"
                    >
                      <FolderOpen className="w-3 h-3" />
                      <span>Browse</span>
                    </button>
                  )}
                  {config.ple_path && (
                    <button
                      type="button"
                      onClick={() => patch({ ple_path: null })}
                      className="bibulm-btn-secondary h-7 w-7 px-0 justify-center text-[var(--label-secondary)] hover:text-[var(--signal-red)]"
                      title="Clear external --ple file"
                      aria-label="Clear external --ple file"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}

          <SpeculativeSection
            model={model}
            config={config}
            draftModels={effectiveDraftModels}
            isRemote={Boolean(remoteTarget)}
            onPatch={patch}
          />

          <ReasoningSection
            model={model}
            config={config}
            isRemote={Boolean(remoteTarget)}
            onPatch={patch}
          />

          {/* Advanced Settings Section */}
          {showAdvanced && (
            <div className="apple-card-inset p-4 space-y-4">
              <div className="flex items-center gap-2 font-semibold text-[var(--label-primary)]">
                <Cpu className="w-4 h-4 text-[var(--accent-text)]" />
                <span>Advanced Engine, Memory, RoPE &amp; Raw CLI Controls</span>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--label-secondary)]">Runtime Override</span>
                  <select
                    value={config.runtime_id ?? ''}
                    onChange={(e) => patch({ runtime_id: e.target.value || null })}
                    className="w-44 apple-select h-7"
                  >
                    <option value="">Active Default Runtime</option>
                    {effectiveRuntimes
                      .filter((r) => !isStrataRuntime(r) && !isBasaltRuntime(r) && !isVllmRuntime(r))
                      .map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.tag} ({r.backend})
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--label-secondary)]">Model Alias (--alias)</span>
                  <input
                    value={config.model_alias ?? ''}
                    onChange={(e) => patch({ model_alias: e.target.value || null })}
                    placeholder={model.id}
                    className="w-44 bibulm-input h-7 font-mono"
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[var(--label-secondary)]">Try mmap()</span>
                  <Toggle checked={config.use_mmap} onChange={(v) => patch({ use_mmap: v })} />
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[var(--label-secondary)]">
                    Keep Model in RAM (--mlock)
                  </span>
                  <Toggle checked={config.use_mlock} onChange={(v) => patch({ use_mlock: v })} />
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[var(--label-secondary)]">Direct I/O (--direct-io)</span>
                  <Toggle checked={config.direct_io} onChange={(v) => patch({ direct_io: v })} />
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[var(--label-secondary)]">
                    Embeddings Mode (--embeddings)
                  </span>
                  <Toggle checked={config.embeddings} onChange={(v) => patch({ embeddings: v })} />
                </div>
              </div>

              {/* RoPE Scaling & Seed */}
              <div className="grid grid-cols-2 gap-3 pt-2 border-t border-[var(--border-hairline)]">
                <div className="flex items-center justify-between">
                  <span className="text-[var(--label-secondary)]">RoPE Scaling</span>
                  <select
                    value={config.rope_scaling ?? ''}
                    onChange={(e) =>
                      patch({
                        rope_scaling: (e.target.value || null) as RopeScalingType | null,
                      })
                    }
                    className="apple-select h-7"
                  >
                    <option value="">Auto</option>
                    <option value="none">None</option>
                    <option value="linear">Linear</option>
                    <option value="yarn">YaRN</option>
                  </select>
                </div>
                <NumberField
                  label="Seed (-s)"
                  value={config.seed}
                  placeholder="Random"
                  onChange={(v) => patch({ seed: v })}
                />
                <FloatField
                  label="RoPE Freq Base (--rope-freq-base)"
                  value={config.rope_freq_base}
                  placeholder="Auto"
                  onChange={(v) => patch({ rope_freq_base: v })}
                />
                <FloatField
                  label="RoPE Freq Scale (--rope-freq-scale)"
                  value={config.rope_freq_scale}
                  placeholder="Auto"
                  onChange={(v) => patch({ rope_freq_scale: v })}
                />
                <FloatField
                  label="YaRN Ext Factor (--yarn-ext-factor)"
                  value={config.yarn_ext_factor}
                  placeholder="-1.0"
                  onChange={(v) => patch({ yarn_ext_factor: v })}
                />
                <FloatField
                  label="YaRN Attn Factor (--yarn-attn-factor)"
                  value={config.yarn_attn_factor}
                  placeholder="-1.0"
                  onChange={(v) => patch({ yarn_attn_factor: v })}
                />
                <FloatField
                  label="YaRN Beta Fast (--yarn-beta-fast)"
                  value={config.yarn_beta_fast}
                  placeholder="-1.0"
                  onChange={(v) => patch({ yarn_beta_fast: v })}
                />
                <FloatField
                  label="YaRN Beta Slow (--yarn-beta-slow)"
                  value={config.yarn_beta_slow}
                  placeholder="-1.0"
                  onChange={(v) => patch({ yarn_beta_slow: v })}
                />
              </div>

              {/* Multi-GPU & Devices */}
              <div className="grid grid-cols-2 gap-3 pt-2 border-t border-[var(--border-hairline)]">
                <div className="flex items-center justify-between">
                  <span className="text-[var(--label-secondary)]">Multi-GPU Split Mode (-sm)</span>
                  <select
                    value={config.split_mode ?? ''}
                    onChange={(e) =>
                      patch({ split_mode: (e.target.value || null) as SplitMode | null })
                    }
                    className="apple-select h-7"
                  >
                    <option value="">Default (layer)</option>
                    <option value="none">None (Single GPU)</option>
                    <option value="layer">Layer</option>
                    <option value="row">Row</option>
                    <option value="tensor">Tensor (Experimental)</option>
                  </select>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--label-secondary)]">Tensor Split (-ts)</span>
                  <input
                    value={config.tensor_split ?? ''}
                    onChange={(e) => patch({ tensor_split: e.target.value || null })}
                    placeholder="e.g. 3,1"
                    className="w-28 bibulm-input h-7 font-mono"
                  />
                </div>
                <NumberField
                  label="Main GPU Index (-mg)"
                  value={config.main_gpu}
                  placeholder="0"
                  onChange={(v) => patch({ main_gpu: v })}
                />
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--label-secondary)]">Offload Devices (-dev)</span>
                  <input
                    value={(config.devices ?? []).join(',')}
                    onChange={(e) =>
                      patch({
                        devices: e.target.value
                          .split(',')
                          .map((s) => s.trim())
                          .filter(Boolean),
                      })
                    }
                    placeholder="e.g. CUDA0,CUDA1 or none"
                    className="w-40 bibulm-input h-7 font-mono"
                  />
                </div>
              </div>

              {!model.is_moe && (
                <div className="space-y-2 pt-2 border-t border-[var(--border-hairline)]">
                  <div className="flex items-center justify-between">
                    <span className="text-[var(--label-primary)] font-medium">
                      Custom Tensor Overrides (-ot)
                    </span>
                    {config.moe_offload.mode !== 'custom_overrides' ? (
                      <button
                        type="button"
                        onClick={() =>
                          patch({
                            moe_offload: {
                              mode: 'custom_overrides',
                              value: [{ pattern: 'blk\\.\\d+\\.ffn_.*_exps\\.weight', buffer: 'CPU' }],
                            },
                            gpu_layers: maxLayers,
                          })
                        }
                        className="text-[11px] font-medium text-[var(--accent-text)] hover:underline cursor-pointer"
                      >
                        + Add Override Rule
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => patch({ moe_offload: { mode: 'full_gpu' } })}
                        className="text-[11px] text-[var(--label-secondary)] hover:text-[var(--signal-red)] cursor-pointer"
                      >
                        Clear Overrides
                      </button>
                    )}
                  </div>
                  {config.moe_offload.mode === 'custom_overrides' && (
                    <TensorOverridesEditor
                      rules={config.moe_offload.value}
                      onChange={(next) =>
                        patch({ moe_offload: { mode: 'custom_overrides', value: next } })
                      }
                    />
                  )}
                </div>
              )}

              <Suspense fallback={null}>
                <LlamaFlagsCatalogPanel
                  cliFlags={config.cli_flags ?? {}}
                  discoveredFlags={discoveredFlags}
                  onChange={(next) => patch({ cli_flags: next })}
                />
              </Suspense>

              <div className="space-y-1 pt-2 border-t border-[var(--border-hairline)]">
                <span className="text-[var(--label-secondary)]">
                  Extra Raw CLI Arguments (Day-1 Escape Hatch)
                </span>
                <input
                  value={extraArgsText}
                  onChange={(e) => {
                    setExtraArgsText(e.target.value);
                    patch({
                      extra_args: e.target.value.trim() ? [e.target.value.trim()] : [],
                    });
                  }}
                  placeholder="e.g. --swa-full --no-warmup --prio 2"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
            </div>
          )}
            </>
          )}

          {/* Live CLI Command Preview / Manual CLI Override */}
          <div className="rounded-xl bg-[var(--bg-terminal)] border border-[var(--border-hairline)] p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#a1a1a6]">
                <Terminal className="w-3.5 h-3.5 text-[#409cff]" />
                <span>
                  {config.custom_cli_args != null
                    ? `Manual ${isVllmEngine ? 'vllm serve (Docker)' : isBasaltEngine ? 'basalt serve' : isStrataEngine ? 'strata launch' : 'llama-server'} Launch Arguments`
                    : `Generated ${isVllmEngine ? 'docker run vLLM' : isBasaltEngine ? 'basalt serve' : isStrataEngine ? 'strata launch' : 'llama-server'} Command Preview`}
                </span>
                {config.custom_cli_args != null && (
                  <span className="apple-badge apple-badge-amber text-[10px] py-0 px-1.5">
                    Manual Override
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3">
                {!remoteTarget &&
                  (config.custom_cli_args != null ? (
                    <button
                      type="button"
                      onClick={() => patch({ custom_cli_args: null })}
                      className="inline-flex items-center gap-1 text-[11px] text-[#ff9f0a] hover:text-white cursor-pointer"
                      title="Discard manual edits and return to auto-generated arguments"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>Reset to auto</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          const rawArgs = await api.formatLlamaCliArgs(config);
                          patch({ custom_cli_args: rawArgs });
                        } catch {
                          patch({ custom_cli_args: '' });
                        }
                      }}
                      className="inline-flex items-center gap-1 text-[11px] text-[#409cff] hover:text-white cursor-pointer"
                      title="Manually edit all llama-server CLI arguments for this model"
                    >
                      <Pencil className="w-3 h-3" />
                      <span>Edit manually</span>
                    </button>
                  ))}
                <button
                  type="button"
                  onClick={copyCli}
                  className="inline-flex items-center gap-1 text-[11px] text-[#a1a1a6] hover:text-white cursor-pointer"
                >
                  {copiedCli ? (
                    <>
                      <Check className="w-3 h-3 text-[#30d158]" />
                      <span className="text-[#30d158]">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copy CLI</span>
                    </>
                  )}
                </button>
              </div>
            </div>
            {config.custom_cli_args != null ? (
              <div className="space-y-1.5">
                <textarea
                  value={config.custom_cli_args}
                  onChange={(e) => patch({ custom_cli_args: e.target.value })}
                  rows={4}
                  spellCheck={false}
                  placeholder="-m path/to/model.gguf -c 16384 -ngl 999 -ctk q8_0 -ctv q8_0 --metrics"
                  className="w-full rounded-lg bg-black/30 border border-white/15 px-2.5 py-2 text-[11px] font-mono text-[#e5e5ea] placeholder-[#636366] focus:outline-none focus:border-[#0a84ff] resize-y"
                  aria-label="Manual llama-server launch arguments"
                />
                <div className="text-[10px] text-[#8e8e93]">
                  Manual arguments override the generated flags above (
                  <code className="text-[#a1a1a6]">--host</code> and{' '}
                  <code className="text-[#a1a1a6]">--port</code> remain managed by BibuLM).
                </div>
              </div>
            ) : (
              <pre className="text-[11px] font-mono text-[#e5e5ea] whitespace-pre-wrap break-all max-h-24 overflow-y-auto">
                {cliPreview}
              </pre>
            )}
          </div>
        </div>

        {/* Footer Actions */}
        <div className="px-5 py-3.5 rounded-b-[15px] bg-[var(--bg-surface-inset)] border-t border-[var(--border-hairline)] flex items-center justify-between gap-4">
          <div className="space-y-1.5">
            <label className="flex items-center gap-2 text-[12px] text-[var(--label-primary)] cursor-pointer">
              <input
                type="checkbox"
                checked={rememberPreset}
                onChange={(e) => setRememberPreset(e.target.checked)}
                className="rounded accent-[var(--accent)]"
              />
              <span>
                {remoteTarget
                  ? `Remember settings on ${remoteTarget.peer.device_name} for `
                  : 'Remember settings for '}
                <code className="apple-badge font-mono text-[11px] py-0 px-1.5">{model.id}</code>
              </span>
            </label>
            <div className="flex items-center gap-2 text-[12px] text-[var(--label-secondary)]">
              <Toggle size="sm" checked={showAdvanced} onChange={setShowAdvanced} />
              <span>
                Show advanced settings &amp; all{' '}
                {isVllmEngine ? 'vLLM' : isStrataEngine ? 'Strata' : 'llama.cpp'} flags
              </span>
              {Object.keys(config.cli_flags ?? {}).length > 0 && (
                <span className="apple-badge apple-badge-accent font-mono text-[10px]">
                  {Object.keys(config.cli_flags ?? {}).length} flag overrides
                </span>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button type="button" onClick={onCancel} className="bibulm-btn-secondary h-9 px-4">
              Cancel
            </button>
            <button
              type="button"
              disabled={blockedByGuardrail || strataRuntimeMissing || basaltRuntimeMissing || vllmRuntimeMissing}
              onClick={() => onConfirmLoad(config, rememberPreset, forceOverride)}
              className="bibulm-btn-primary h-9 px-4 font-semibold"
            >
              <span>
                {remoteTarget
                  ? `${remoteInspect?.active_load_config ? 'Reload' : 'Load'} on ${remoteTarget.peer.device_name}`
                  : isStrataEngine
                    ? 'Load with Strata'
                    : isVllmEngine
                      ? 'Load with vLLM'
                      : isBasaltEngine
                        ? 'Load with Basalt'
                        : 'Load with llama.cpp'}
              </span>
              <span className="text-[10px] opacity-85 font-mono">⌃↵</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
