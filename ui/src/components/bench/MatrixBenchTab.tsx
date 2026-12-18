import React, { useEffect, useMemo, useState } from 'react';
import { open } from '@tauri-apps/plugin-dialog';
import { AlertTriangle, BarChart3, Database, FolderOpen, Loader2, Play, Table2, X } from 'lucide-react';
import type {
  AppSettings,
  InstalledRuntimeRecord,
  LlamaBenchRow,
  LoadedModelInfo,
  LocalModelEntry,
} from '../../types';
import {
  api,
  formatBytes,
  getBasaltKvOptions,
  isBasaltRuntime,
  isStrataRuntime,
  isVllmModel,
  isVllmRuntime,
} from '../../api';
import { fileNameOnly } from '../load-config/FieldPrimitives';

interface MatrixBenchTabProps {
  activeModel: LoadedModelInfo | null;
  localModels: LocalModelEntry[];
  runtimes: InstalledRuntimeRecord[];
  settings: AppSettings | null;
  onOpenQuickLoad: () => void;
}

function parseIntList(raw: string, fallback: number[]): number[] {
  const nums = raw
    .split(',')
    .map((s) => parseInt(s.trim(), 10))
    .filter((n) => Number.isFinite(n) && n >= 0);
  return nums.length > 0 ? nums : fallback;
}

function parseStringList(raw: string, fallback: string[]): string[] {
  const items = raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  return items.length > 0 ? items : fallback;
}

function parseOptionalIntList(raw: string): number[] {
  return raw
    .split(',')
    .map((s) => parseInt(s.trim(), 10))
    .filter((n) => Number.isFinite(n) && n > 0);
}

export const MatrixBenchTab: React.FC<MatrixBenchTabProps> = ({
  activeModel,
  localModels,
  runtimes,
  settings,
  onOpenQuickLoad,
}) => {
  const defaultModelId = useMemo(() => {
    if (activeModel) {
      const match = localModels.find(
        (m) => m.id === activeModel.model_id || m.path === activeModel.load_config.model_path,
      );
      if (match) return match.id;
    }
    return localModels[0]?.id ?? '';
  }, [activeModel?.model_id, localModels]);

  const defaultRuntimeId = useMemo(() => {
    if (settings?.active_runtime_id) {
      const activeRt = runtimes.find((r) => r.id === settings.active_runtime_id);
      if (activeRt) return activeRt.id;
    }
    return runtimes.find((r) => r.bench_exe)?.id ?? runtimes[0]?.id ?? '';
  }, [settings?.active_runtime_id, runtimes]);

  const [selectedModelId, setSelectedModelId] = useState(defaultModelId);
  const [selectedRuntimeId, setSelectedRuntimeId] = useState(defaultRuntimeId);
  const [promptSizesRaw, setPromptSizesRaw] = useState('128, 512');
  const [genSizesRaw, setGenSizesRaw] = useState('64, 128');
  const [nglRaw, setNglRaw] = useState('99');
  const [faOff, setFaOff] = useState(false);
  const [faOn, setFaOn] = useState(true);
  const [cacheTypesKRaw, setCacheTypesKRaw] = useState('f16, q8_0');
  const [repetitions, setRepetitions] = useState(3);
  const [threadsRaw, setThreadsRaw] = useState('');
  const [batchSizeRaw, setBatchSizeRaw] = useState('');
  const [plePath, setPlePath] = useState<string | null>(null);

  // Basalt benchmark controls
  const [basaltPrefillRaw, setBasaltPrefillRaw] = useState('4096, 16384');
  const [basaltFixtures, setBasaltFixtures] = useState<string[]>(['conv', 'struct', 'prose']);
  const [basaltKv, setBasaltKv] = useState('');
  const [basaltSpecRaw, setBasaltSpecRaw] = useState('');
  const [basaltMaxCtxRaw, setBasaltMaxCtxRaw] = useState('');
  const [basaltGpuRaw, setBasaltGpuRaw] = useState('');
  const [basaltReps, setBasaltReps] = useState(1);
  const [basaltExtraArgsRaw, setBasaltExtraArgsRaw] = useState('');

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rows, setRows] = useState<LlamaBenchRow[]>([]);
  const [lastRunWasBasalt, setLastRunWasBasalt] = useState(false);

  // vLLM serve benchmark controls
  const [vllmNumPrompts, setVllmNumPrompts] = useState(32);
  const [vllmInputLen, setVllmInputLen] = useState(1024);
  const [vllmOutputLen, setVllmOutputLen] = useState(256);
  const [vllmRequestRateRaw, setVllmRequestRateRaw] = useState('');
  const [vllmMaxConcurrencyRaw, setVllmMaxConcurrencyRaw] = useState('4');

  useEffect(() => {
    if (!selectedModelId && defaultModelId) setSelectedModelId(defaultModelId);
  }, [defaultModelId, selectedModelId]);

  useEffect(() => {
    if (!selectedRuntimeId && defaultRuntimeId) setSelectedRuntimeId(defaultRuntimeId);
  }, [defaultRuntimeId, selectedRuntimeId]);

  const chosenModel = useMemo(
    () => localModels.find((m) => m.id === selectedModelId) ?? localModels[0] ?? null,
    [localModels, selectedModelId],
  );

  const isVllmModelSelected = Boolean(chosenModel && isVllmModel(chosenModel));
  const isBasaltModel = Boolean(
    !isVllmModelSelected &&
      chosenModel &&
      (chosenModel.format === 'basalt' || chosenModel.path.toLowerCase().endsWith('.basalt')),
  );
  const activeIsStrata = Boolean(
    activeModel &&
      chosenModel &&
      activeModel.model_id === chosenModel.id &&
      activeModel.engine === 'strata',
  );
  const selectedRuntimeIsStrata = Boolean(
    !isVllmModelSelected && !isBasaltModel && isStrataRuntime(runtimes.find((r) => r.id === selectedRuntimeId)),
  );
  const isStrataSelected = activeIsStrata || selectedRuntimeIsStrata;

  const basaltKvMeta = getBasaltKvOptions(chosenModel?.architecture);

  useEffect(() => {
    if (!isBasaltModel || !basaltKv) return;
    if (!basaltKvMeta.options.some((o) => o.value === basaltKv)) {
      setBasaltKv('');
    }
  }, [isBasaltModel, basaltKv, chosenModel?.architecture]);

  const compatibleRuntimes = useMemo(
    () =>
      runtimes.filter((r) =>
        isVllmModelSelected
          ? isVllmRuntime(r)
          : isBasaltModel
            ? isBasaltRuntime(r)
            : !isBasaltRuntime(r) && !isVllmRuntime(r),
      ),
    [runtimes, isBasaltModel, isVllmModelSelected],
  );

  useEffect(() => {
    if (compatibleRuntimes.length === 0) return;
    if (activeIsStrata) {
      const strataRt = compatibleRuntimes.find((r) => isStrataRuntime(r));
      if (strataRt && !isStrataRuntime(compatibleRuntimes.find((r) => r.id === selectedRuntimeId))) {
        setSelectedRuntimeId(strataRt.id);
        return;
      }
    }
    if (!compatibleRuntimes.some((r) => r.id === selectedRuntimeId)) {
      const preferred =
        compatibleRuntimes.find((r) => r.bench_exe)?.id ?? compatibleRuntimes[0].id;
      setSelectedRuntimeId(preferred);
    }
  }, [compatibleRuntimes, selectedRuntimeId, activeIsStrata]);

  const chosenRuntime = useMemo(
    () =>
      compatibleRuntimes.find((r) => r.id === selectedRuntimeId) ??
      compatibleRuntimes[0] ??
      null,
    [compatibleRuntimes, selectedRuntimeId],
  );

  useEffect(() => {
    if (!chosenModel) {
      setPlePath(null);
      return;
    }
    const activeMatch =
      activeModel && activeModel.model_id === chosenModel.id
        ? activeModel.load_config.ple_path
        : null;
    const initial = activeMatch ?? chosenModel.ple_path ?? null;
    setPlePath(initial);

    let cancelled = false;
    api
      .getModelPreset(chosenModel.id)
      .then((saved) => {
        if (!cancelled) {
          setPlePath(saved?.ple_path ?? initial);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [chosenModel?.id, activeModel?.model_id]);

  const handleBrowsePle = async () => {
    const selected = await open({
      multiple: false,
      title: 'Select N-gram / PLE Table (*.gguf)',
      filters: [{ name: 'GGUF N-gram / PLE Table', extensions: ['gguf'] }],
    });
    if (typeof selected === 'string' && selected.trim()) {
      setPlePath(selected);
    }
  };

  const handleRunMatrix = async () => {
    if (!chosenModel || running) return;
    setRunning(true);
    setError(null);
    setRows([]);

    const flashAttnList: boolean[] = [];
    if (faOff) flashAttnList.push(false);
    if (faOn) flashAttnList.push(true);
    if (flashAttnList.length === 0) flashAttnList.push(true);

    const parsedThreads = parseInt(threadsRaw.trim(), 10);
    const parsedBatch = parseInt(batchSizeRaw.trim(), 10);
    const parsedSpec = parseInt(basaltSpecRaw.trim(), 10);
    const parsedMaxCtx = parseInt(basaltMaxCtxRaw.trim(), 10);
    const useVllm = isVllmModelSelected || isVllmRuntime(chosenRuntime);
    const useBasalt = !useVllm && (isBasaltModel || isBasaltRuntime(chosenRuntime));
    const useStrata = !useVllm && !useBasalt && isStrataRuntime(chosenRuntime);
    const parsedReqRate = parseFloat(vllmRequestRateRaw.trim());
    const parsedMaxConc = parseInt(vllmMaxConcurrencyRaw.trim(), 10);

    try {
      const result = await api.runLlamaBenchMatrix(
        chosenRuntime?.id ?? (selectedRuntimeId || null),
        useVllm
          ? {
              model_path: chosenModel.path,
              model_id: chosenModel.id,
              runtime_tag: chosenRuntime?.tag ?? 'active',
              prompt_sizes: [Math.max(16, vllmInputLen)],
              gen_sizes: [Math.max(16, vllmOutputLen)],
              n_gpu_layers: [],
              flash_attn: [],
              cache_types_k: [],
              cache_types_v: [],
              threads: null,
              batch_size: null,
              ubatch_size: null,
              repetitions: 1,
              ple_path: null,
              extra_args: [],
              vllm_num_prompts: Math.max(1, vllmNumPrompts),
              vllm_request_rate:
                Number.isFinite(parsedReqRate) && parsedReqRate > 0 ? parsedReqRate : null,
              vllm_max_concurrency:
                Number.isFinite(parsedMaxConc) && parsedMaxConc > 0 ? parsedMaxConc : null,
            }
          : useBasalt
          ? {
              model_path: chosenModel.path,
              model_id: chosenModel.id,
              runtime_tag: chosenRuntime?.tag ?? 'active',
              prompt_sizes: parseOptionalIntList(basaltPrefillRaw),
              gen_sizes: [],
              n_gpu_layers: [],
              flash_attn: [],
              cache_types_k: [],
              cache_types_v: [],
              threads: null,
              batch_size: null,
              ubatch_size: null,
              repetitions: Math.max(1, basaltReps),
              ple_path: null,
              extra_args: basaltExtraArgsRaw.trim() ? [basaltExtraArgsRaw.trim()] : [],
              basalt_fixtures: basaltFixtures,
              basalt_kv: basaltKv || null,
              basalt_spec: Number.isFinite(parsedSpec) && parsedSpec >= 0 ? parsedSpec : null,
              basalt_max_context:
                Number.isFinite(parsedMaxCtx) && parsedMaxCtx > 0 ? parsedMaxCtx : null,
              basalt_gpu: basaltGpuRaw.trim() || null,
            }
          : useStrata
            ? {
                model_path: chosenModel.path,
                model_id: chosenModel.id,
                runtime_tag: chosenRuntime?.tag ?? 'active',
                prompt_sizes: [],
                gen_sizes: [],
                n_gpu_layers: [],
                flash_attn: [],
                cache_types_k: [],
                cache_types_v: [],
                threads: null,
                batch_size: null,
                ubatch_size: null,
                repetitions: 1,
                ple_path: null,
                extra_args: basaltExtraArgsRaw.trim() ? [basaltExtraArgsRaw.trim()] : [],
              }
            : {
              model_path: chosenModel.path,
              model_id: chosenModel.id,
              runtime_tag: chosenRuntime?.tag ?? 'active',
              prompt_sizes: parseIntList(promptSizesRaw, [128, 512]),
              gen_sizes: parseIntList(genSizesRaw, [64, 128]),
              n_gpu_layers: parseIntList(nglRaw, [99]),
              flash_attn: flashAttnList,
              cache_types_k: parseStringList(cacheTypesKRaw, ['f16']),
              cache_types_v: ['f16'],
              threads: Number.isFinite(parsedThreads) && parsedThreads > 0 ? parsedThreads : null,
              batch_size: Number.isFinite(parsedBatch) && parsedBatch > 0 ? parsedBatch : null,
              ubatch_size: null,
              repetitions: Math.max(1, repetitions),
              ple_path: plePath || null,
              extra_args: [],
            },
      );
      setLastRunWasBasalt(useBasalt || useVllm || useStrata);
      setRows(result);
    } catch (e) {
      setError(String(e));
    } finally {
      setRunning(false);
    }
  };

  const toggleBasaltFixture = (fx: string) => {
    setBasaltFixtures((prev) =>
      prev.includes(fx) ? prev.filter((x) => x !== fx) : [...prev, fx],
    );
  };

  const maxSpeed = Math.max(...rows.map((r) => r.avg_ts), 1);
  const showDraftCols = rows.some((r) => r.accept_pct != null || r.draft_len != null);
  const showVllmCols = rows.some(
    (r) => r.mean_ttft_ms != null || r.mean_tpot_ms != null || r.request_throughput != null,
  );

  return (
    <div className="space-y-4">
      <div className="bibulm-card p-4 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-[13px] font-semibold text-[var(--label-primary)] flex items-center gap-1.5">
              <BarChart3 className="w-4 h-4 text-[var(--accent-text)]" />
              <span>
                {isVllmModelSelected
                  ? 'vllm bench serve Benchmark'
                  : isBasaltModel
                    ? 'basalt-bench Suite'
                    : isStrataSelected
                      ? 'Strata Bench Suite'
                      : 'llama-bench Sweep Matrix'}
              </span>
            </div>
            <div className="text-[11px] text-[var(--label-secondary)] mt-0.5">
              {isVllmModelSelected ? (
                <>
                  Runs <code className="font-mono text-[var(--label-primary)]">vllm bench serve</code>{' '}
                  against your active vLLM Docker container (requires model loaded).
                </>
              ) : isBasaltModel ? (
                <>
                  Runs native <code className="font-mono text-[var(--label-primary)]">basalt-bench -o json</code>{' '}
                  across decode fixtures (<code className="font-mono">conv, struct, prose</code>) and
                  prefill depths with speculative acceptance stats.
                </>
              ) : isStrataSelected ? (
                <>
                  Runs <code className="font-mono text-[var(--label-primary)]">strata bench run</code>{' '}
                  against your loaded Strata server instance (requires model loaded via Strata).
                </>
              ) : (
                <>
                  Runs official <code className="font-mono text-[var(--label-primary)]">llama-bench -o json</code>{' '}
                  sweeps across prompt sizes, generation lengths, GPU layers, Flash Attention, and KV
                  quantization.
                </>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={handleRunMatrix}
            disabled={
              !chosenModel ||
              running ||
              !chosenRuntime?.bench_exe ||
              (isBasaltModel &&
                basaltFixtures.length === 0 &&
                parseOptionalIntList(basaltPrefillRaw).length === 0)
            }
            className="bibulm-btn-primary px-4 font-semibold"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            <span>
              {running
                ? isVllmModelSelected
                  ? 'Running vllm bench…'
                  : isBasaltModel
                    ? 'Running basalt-bench…'
                    : isStrataSelected
                      ? 'Running strata bench…'
                      : 'Running Matrix…'
                : isVllmModelSelected
                  ? 'Run vllm bench serve'
                  : isBasaltModel
                    ? 'Run basalt-bench'
                    : isStrataSelected
                      ? 'Run strata bench'
                      : 'Run llama-bench Sweep'}
            </span>
          </button>
        </div>

        {/* Model & Runtime Selectors */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[12px]">
          <div className="space-y-1">
            <label className="text-[11px] text-[var(--label-secondary)] font-medium">
              Target Local Model
            </label>
            {localModels.length === 0 ? (
              <div className="apple-card-inset flex items-center justify-between p-2 text-[var(--label-secondary)]">
                <span>No local GGUF or Basalt models indexed.</span>
                <button
                  type="button"
                  onClick={onOpenQuickLoad}
                  className="text-[var(--accent-text)] hover:underline text-[11px] cursor-pointer"
                >
                  Open Library
                </button>
              </div>
            ) : (
              <select
                value={chosenModel?.id ?? ''}
                onChange={(e) => setSelectedModelId(e.target.value)}
                className="w-full apple-select"
              >
                {localModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.display_name} (
                    {m.format === 'basalt'
                      ? 'BASALT'
                      : isVllmModel(m)
                        ? 'SAFETENSORS'
                        : 'GGUF'}{' '}
                    · {m.quantization ?? 'Auto'} · {formatBytes(m.size_bytes)})
                  </option>
                ))}
              </select>
            )}
          </div>

          <div className="space-y-1">
            <label className="text-[11px] text-[var(--label-secondary)] font-medium flex items-center justify-between">
              <span>
                {isVllmModelSelected
                  ? 'vLLM Docker Runtime'
                  : isBasaltModel
                    ? 'Basalt Runtime'
                    : isStrataSelected
                      ? 'Strata CLI Runtime'
                      : 'llama.cpp / Strata Runtime'}
              </span>
              {chosenRuntime && (
                <span
                  className={`apple-badge font-mono text-[10px] py-0 px-1.5 ${
                    chosenRuntime.bench_exe ? 'apple-badge-green' : 'apple-badge-amber'
                  }`}
                >
                  {chosenRuntime.bench_exe
                    ? isVllmModelSelected
                      ? 'vllm bench ready'
                      : isBasaltModel
                        ? 'basalt-bench ready'
                        : isStrataSelected
                          ? 'strata bench ready'
                          : 'llama-bench ready'
                    : 'bench_exe missing'}
                </span>
              )}
            </label>
            <select
              value={chosenRuntime?.id ?? ''}
              onChange={(e) => setSelectedRuntimeId(e.target.value)}
              className="w-full apple-select"
            >
              {compatibleRuntimes.length === 0 && (
                <option value="">
                  {isVllmModelSelected
                    ? 'No vLLM runtime registered'
                    : isBasaltModel
                      ? 'No Basalt runtime installed'
                      : 'No llama.cpp runtime installed'}
                </option>
              )}
              {compatibleRuntimes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.display_name} ({r.backend} · {r.tag})
                </option>
              ))}
            </select>
          </div>
        </div>

        {chosenRuntime && !chosenRuntime.bench_exe && (
          <div className="p-2.5 rounded-lg bg-[var(--signal-amber-soft)] border border-[var(--signal-amber-border)] text-[11px] text-[var(--signal-amber)] flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              The selected runtime (<code className="font-mono">{chosenRuntime.tag}</code>) does not
              contain a{' '}
              <code className="font-mono">{isBasaltModel ? 'basalt-bench' : 'llama-bench'}</code>{' '}
              binary. Install or update a runtime release that bundles it.
            </span>
          </div>
        )}

        {(chosenModel?.gguf?.has_per_layer_embd || plePath) && (() => {
          const embeddedPleBytes = chosenModel?.gguf?.tensor_summary.per_layer_embd_bytes ?? 0;
          const missingPle =
            Boolean(chosenModel?.gguf?.has_per_layer_embd) &&
            embeddedPleBytes === 0 &&
            !plePath;
          return (
            <div
              className={`p-2.5 rounded-lg border text-[11px] flex items-center justify-between gap-3 ${
                missingPle
                  ? 'bg-[var(--signal-amber-soft)] border-[var(--signal-amber-border)]'
                  : 'apple-card-inset'
              }`}
            >
              <div className="flex items-center gap-2 min-w-0">
                <Database
                  className={`w-3.5 h-3.5 shrink-0 ${
                    missingPle ? 'text-[var(--signal-amber)]' : 'text-[var(--accent-text)]'
                  }`}
                />
                <div className="min-w-0">
                  <span className="font-medium text-[var(--label-primary)] mr-1.5">
                    N-gram / PLE Table:
                  </span>
                  <span
                    className="text-[var(--label-secondary)] font-mono truncate"
                    title={plePath ?? undefined}
                  >
                    {plePath
                      ? fileNameOnly(plePath)
                      : embeddedPleBytes > 0
                        ? `Embedded in shards (${formatBytes(embeddedPleBytes)})`
                        : 'Missing — browse to select external ngram/PLE .gguf'}
                  </span>
                </div>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={handleBrowsePle}
                  className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                  title="Select external N-gram / PLE GGUF file"
                >
                  <FolderOpen className="w-3 h-3" />
                  <span>Browse</span>
                </button>
                {plePath && (
                  <button
                    type="button"
                    onClick={() => setPlePath(null)}
                    className="bibulm-btn-secondary h-7 w-7 px-0 justify-center text-[var(--label-secondary)] hover:text-[var(--signal-red)]"
                    title="Clear N-gram / PLE file"
                    aria-label="Clear N-gram / PLE file"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          );
        })()}

        {isStrataSelected ? (
          <div className="space-y-2 text-[12px]">
            <div className="apple-card-inset p-3 text-[11px] text-[var(--label-secondary)]">
              <code className="font-mono text-[var(--label-primary)]">strata bench run</code> benchmarks the currently loaded Strata server instance using Strata's benchmark suite and records TTFT, throughput, and MTP acceptance stats.
            </div>
            <div className="space-y-1">
              <label className="text-[11px] text-[var(--label-secondary)]">
                Extra <code className="font-mono">strata bench</code> arguments (optional)
              </label>
              <input
                value={basaltExtraArgsRaw}
                onChange={(e) => setBasaltExtraArgsRaw(e.target.value)}
                placeholder="e.g. --suite short"
                className="w-full bibulm-input font-mono"
              />
            </div>
          </div>
        ) : isVllmModelSelected ? (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-2.5 text-[12px]">
            <div className="space-y-1">
              <label className="text-[11px] text-[var(--label-secondary)]">Num Prompts</label>
              <input
                type="number"
                min={1}
                value={vllmNumPrompts}
                onChange={(e) => setVllmNumPrompts(Math.max(1, parseInt(e.target.value || '32', 10)))}
                className="w-full bibulm-input font-mono"
              />
            </div>
            <div className="space-y-1">
              <label className="text-[11px] text-[var(--label-secondary)]">Input Tokens</label>
              <input
                type="number"
                min={16}
                value={vllmInputLen}
                onChange={(e) => setVllmInputLen(Math.max(16, parseInt(e.target.value || '1024', 10)))}
                className="w-full bibulm-input font-mono"
              />
            </div>
            <div className="space-y-1">
              <label className="text-[11px] text-[var(--label-secondary)]">Output Tokens</label>
              <input
                type="number"
                min={16}
                value={vllmOutputLen}
                onChange={(e) => setVllmOutputLen(Math.max(16, parseInt(e.target.value || '256', 10)))}
                className="w-full bibulm-input font-mono"
              />
            </div>
            <div className="space-y-1">
              <label className="text-[11px] text-[var(--label-secondary)]">Max Concurrency</label>
              <input
                value={vllmMaxConcurrencyRaw}
                onChange={(e) => setVllmMaxConcurrencyRaw(e.target.value)}
                placeholder="4"
                className="w-full bibulm-input font-mono"
              />
            </div>
            <div className="space-y-1">
              <label className="text-[11px] text-[var(--label-secondary)]">Request Rate (req/s)</label>
              <input
                value={vllmRequestRateRaw}
                onChange={(e) => setVllmRequestRateRaw(e.target.value)}
                placeholder="inf (burst)"
                className="w-full bibulm-input font-mono"
              />
            </div>
          </div>
        ) : isBasaltModel ? (
          <div className="space-y-3">
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-2.5 text-[12px]">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">
                  Prefill depths (-p)
                </label>
                <input
                  value={basaltPrefillRaw}
                  onChange={(e) => setBasaltPrefillRaw(e.target.value)}
                  placeholder="4096, 16384"
                  className="w-full bibulm-input font-mono"
                />
              </div>
              <div className="space-y-1 lg:col-span-2">
                <label className="text-[11px] text-[var(--label-secondary)]">
                  Decode fixtures (-t)
                </label>
                <div className="h-[30px] px-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-hairline)] flex items-center gap-3">
                  {['conv', 'struct', 'prose', 'grammar'].map((fx) => (
                    <label
                      key={fx}
                      className="flex items-center gap-1 cursor-pointer text-[11px] text-[var(--label-primary)] font-mono"
                    >
                      <input
                        type="checkbox"
                        checked={basaltFixtures.includes(fx)}
                        onChange={() => toggleBasaltFixture(fx)}
                        className="accent-[var(--accent)]"
                      />
                      {fx}
                    </label>
                  ))}
                </div>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">KV format (--kv)</label>
                <select
                  value={basaltKv}
                  onChange={(e) => setBasaltKv(e.target.value)}
                  className="w-full apple-select"
                >
                  <option value="">Model default ({basaltKvMeta.defaultKv})</option>
                  {basaltKvMeta.options.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">
                  Spec window (--spec)
                </label>
                <input
                  type="number"
                  min={0}
                  max={16}
                  value={basaltSpecRaw}
                  onChange={(e) => setBasaltSpecRaw(e.target.value)}
                  placeholder="Default (8)"
                  className="w-full bibulm-input font-mono text-right tabular-nums"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">
                  Repetitions (-r)
                </label>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={basaltReps}
                  onChange={(e) => setBasaltReps(parseInt(e.target.value || '1', 10))}
                  className="w-full bibulm-input font-mono text-right tabular-nums"
                />
              </div>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 text-[12px]">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">
                  Max Context (--max-context)
                </label>
                <input
                  value={basaltMaxCtxRaw}
                  onChange={(e) => setBasaltMaxCtxRaw(e.target.value)}
                  placeholder="Auto (sized to fixtures)"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">GPUs (--gpu)</label>
                <input
                  value={basaltGpuRaw}
                  onChange={(e) => setBasaltGpuRaw(e.target.value)}
                  placeholder="0 (default) or 0,1 or all"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">
                  Extra Engine Args (after --)
                </label>
                <input
                  value={basaltExtraArgsRaw}
                  onChange={(e) => setBasaltExtraArgsRaw(e.target.value)}
                  placeholder="e.g. --vram-reserve-mib 512"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
            </div>
          </div>
        ) : (
          <>
            {/* Sweep Grid Parameters */}
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-2.5 text-[12px]">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">Prompt sizes (-p)</label>
                <input
                  value={promptSizesRaw}
                  onChange={(e) => setPromptSizesRaw(e.target.value)}
                  placeholder="128, 512"
                  className="w-full bibulm-input font-mono"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">Gen sizes (-n)</label>
                <input
                  value={genSizesRaw}
                  onChange={(e) => setGenSizesRaw(e.target.value)}
                  placeholder="64, 128"
                  className="w-full bibulm-input font-mono"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">GPU layers (-ngl)</label>
                <input
                  value={nglRaw}
                  onChange={(e) => setNglRaw(e.target.value)}
                  placeholder="0, 32, 99"
                  className="w-full bibulm-input font-mono"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">KV type_k (-ctk)</label>
                <input
                  value={cacheTypesKRaw}
                  onChange={(e) => setCacheTypesKRaw(e.target.value)}
                  placeholder="f16, q8_0"
                  className="w-full bibulm-input font-mono"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">Flash Attn (-fa)</label>
                <div className="h-[30px] px-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-hairline)] flex items-center gap-3">
                  <label className="flex items-center gap-1 cursor-pointer text-[11px] text-[var(--label-primary)]">
                    <input
                      type="checkbox"
                      checked={faOff}
                      onChange={(e) => setFaOff(e.target.checked)}
                      className="accent-[var(--accent)]"
                    />
                    Off
                  </label>
                  <label className="flex items-center gap-1 cursor-pointer text-[11px] text-[var(--label-primary)]">
                    <input
                      type="checkbox"
                      checked={faOn}
                      onChange={(e) => setFaOn(e.target.checked)}
                      className="accent-[var(--accent)]"
                    />
                    On
                  </label>
                </div>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">Repetitions (-r)</label>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={repetitions}
                  onChange={(e) => setRepetitions(parseInt(e.target.value || '3', 10))}
                  className="w-full bibulm-input font-mono text-right tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5 text-[12px]">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">Threads (optional)</label>
                <input
                  value={threadsRaw}
                  onChange={(e) => setThreadsRaw(e.target.value)}
                  placeholder="Auto"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--label-secondary)]">
                  Batch size (optional)
                </label>
                <input
                  value={batchSizeRaw}
                  onChange={(e) => setBatchSizeRaw(e.target.value)}
                  placeholder="Auto"
                  className="w-full bibulm-input h-7 font-mono"
                />
              </div>
            </div>
          </>
        )}

        {error && (
          <div className="p-3 rounded-lg bg-[var(--signal-red-soft)] border border-[var(--signal-red-border)] text-[12px] text-[var(--signal-red)] font-mono">
            {error}
          </div>
        )}
      </div>

      {/* Results Table & Visual Comparison */}
      {rows.length > 0 && (
        <div className="bibulm-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold text-[var(--label-primary)] flex items-center gap-1.5">
              <Table2 className="w-4 h-4 text-[var(--signal-green)]" />
              <span>Matrix Results ({rows.length} measurements)</span>
            </span>
          </div>

          <div className="overflow-x-auto border border-[var(--border-hairline)] rounded-xl bg-[var(--bg-surface)]">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[11px] text-[var(--label-secondary)] bg-[var(--bg-surface-inset)]">
                  <th className="px-3 py-2 font-semibold">Test</th>
                  <th className="px-3 py-2 font-semibold text-right">Prompt / Gen</th>
                  <th className="px-3 py-2 font-semibold text-right">NGL</th>
                  <th className="px-3 py-2 font-semibold text-center">FA</th>
                  <th className="px-3 py-2 font-semibold">KV Type</th>
                  {showDraftCols && (
                    <th className="px-3 py-2 font-semibold text-right">Draft / Acc</th>
                  )}
                  {showVllmCols && (
                    <>
                      <th className="px-3 py-2 font-semibold text-right">TTFT (ms)</th>
                      <th className="px-3 py-2 font-semibold text-right">TPOT (ms)</th>
                      <th className="px-3 py-2 font-semibold text-right">Req/s</th>
                    </>
                  )}
                  <th className="px-3 py-2 font-semibold text-right">Throughput (tok/s)</th>
                  <th className="px-3 py-2 font-semibold w-40">Relative</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {rows.map((row, idx) => {
                  const pct = Math.max(4, Math.round((row.avg_ts / maxSpeed) * 100));
                  const isPrompt = row.test_label.startsWith('pp');
                  return (
                    <tr key={idx} className="hover:bg-[var(--bg-control)] transition-colors">
                      <td className="px-3 py-2 font-mono font-semibold">
                        <span
                          className={`apple-badge text-[10px] ${
                            isPrompt ? 'apple-badge-teal' : 'apple-badge-green'
                          }`}
                        >
                          {row.test_label}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-[var(--label-secondary)] tabular-nums">
                        p{row.n_prompt} / n{row.n_gen}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-[var(--label-secondary)] tabular-nums">
                        {lastRunWasBasalt ? '—' : row.n_gpu_layers}
                      </td>
                      <td className="px-3 py-2 text-center font-mono text-[var(--label-secondary)]">
                        {lastRunWasBasalt ? '—' : row.flash_attn ? 'on' : 'off'}
                      </td>
                      <td className="px-3 py-2 font-mono text-[var(--label-tertiary)]">
                        {row.type_k === row.type_v ? row.type_k : `${row.type_k}/${row.type_v}`}
                      </td>
                      {showDraftCols && (
                        <td className="px-3 py-2 text-right font-mono text-[var(--label-secondary)] tabular-nums">
                          {row.accept_pct != null
                            ? `${row.accept_pct.toFixed(0)}%${
                                row.draft_len != null ? ` (${row.draft_len.toFixed(1)}t)` : ''
                              }`
                            : '—'}
                        </td>
                      )}
                      {showVllmCols && (
                        <>
                          <td className="px-3 py-2 text-right font-mono text-[var(--label-secondary)] tabular-nums">
                            {row.mean_ttft_ms != null ? row.mean_ttft_ms.toFixed(1) : '—'}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-[var(--label-secondary)] tabular-nums">
                            {row.mean_tpot_ms != null ? row.mean_tpot_ms.toFixed(1) : '—'}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-[var(--label-secondary)] tabular-nums">
                            {row.request_throughput != null ? row.request_throughput.toFixed(2) : '—'}
                          </td>
                        </>
                      )}
                      <td className="px-3 py-2 text-right font-mono font-bold text-[var(--label-primary)] tabular-nums">
                        {row.avg_ts.toFixed(2)}{' '}
                        <span className="text-[10px] font-normal text-[var(--label-tertiary)]">
                          ± {row.stddev_ts.toFixed(2)}
                        </span>
                      </td>
                      <td className="px-3 py-2">
                        <div className="h-2 rounded-full bg-[var(--bg-control)] overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              isPrompt ? 'bg-[#06b6d4]' : 'bg-[var(--signal-green-fill)]'
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
