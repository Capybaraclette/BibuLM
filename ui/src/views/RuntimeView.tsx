import React, { useCallback, useEffect, useState } from 'react';
import { open } from '@tauri-apps/plugin-dialog';
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  FolderOpen,
  FolderPlus,
  Laptop,
  Loader2,
  Lock,
  RefreshCw,
  Server,
  Sparkles,
  Terminal,
  Trash2,
  XCircle,
} from 'lucide-react';
import type {
  AppSettings,
  BasaltPrerequisites,
  DownloadJobState,
  InstalledRuntimeRecord,
  LlamaRelease,
  RemotePeer,
  RemoteRuntimesResponse,
  RuntimeBackendVariant,
  RuntimeEngine,
  StrataPrerequisites,
  SystemHardwareProfile,
  VllmPrerequisites,
} from '../types';
import {
  api,
  formatBytes,
  formatRelativeDate,
  hasBlackwellSm12x,
  isBasaltRuntime,
  isStrataRuntime,
  isVllmRuntime,
} from '../api';
import { Toggle } from '../components/Toggle';
import { PageHeader } from '../components/PageHeader';

interface RuntimeViewProps {
  installed: InstalledRuntimeRecord[];
  downloads: DownloadJobState[];
  settings: AppSettings;
  hwProfile: SystemHardwareProfile | null;
  linkPeers: RemotePeer[];
  selectedPeerId: string | null;
  onSelectPeerId: (id: string | null) => void;
  onRefreshInstalled: () => Promise<void> | void;
  onRefreshPeers: () => void;
  onOpenPeerDownloads: (peerId: string) => void;
  onSaveSettings: (next: AppSettings) => void;
  onSetActiveRuntime: (id: string) => Promise<void> | void;
}

function formatPlatformLabel(raw?: string | null): string {
  if (!raw) return 'this platform';
  const low = raw.toLowerCase();
  if (low.includes('windows') && (low.includes('x86_64') || low.includes('x64'))) {
    return 'Windows x64';
  }
  if (low.includes('windows') && (low.includes('aarch64') || low.includes('arm64'))) {
    return 'Windows ARM64';
  }
  if (low.includes('linux') && (low.includes('x86_64') || low.includes('x64'))) {
    return 'Linux x64';
  }
  if (low.includes('linux') && (low.includes('aarch64') || low.includes('arm64'))) {
    return 'Linux ARM64';
  }
  if (
    (low.includes('macos') || low.includes('darwin')) &&
    (low.includes('aarch64') || low.includes('arm64'))
  ) {
    return 'macOS arm64';
  }
  if (low.includes('macos') || low.includes('darwin')) return 'macOS x64';
  return raw;
}

export const RuntimeView: React.FC<RuntimeViewProps> = ({
  installed,
  downloads,
  settings,
  hwProfile,
  linkPeers,
  selectedPeerId,
  onSelectPeerId,
  onRefreshInstalled,
  onRefreshPeers,
  onOpenPeerDownloads,
  onSaveSettings,
  onSetActiveRuntime,
}) => {
  const [engineTab, setEngineTab] = useState<RuntimeEngine>('llama.cpp');
  const [releases, setReleases] = useState<LlamaRelease[]>([]);
  const [selectedTag, setSelectedTag] = useState<string>('');
  const [loadingReleases, setLoadingReleases] = useState(false);
  const [releaseError, setReleaseError] = useState<string | null>(null);
  const [compatibleOnly, setCompatibleOnly] = useState(true);
  const [showNotes, setShowNotes] = useState(false);
  const [installingId, setInstallingId] = useState<string | null>(null);
  const [installError, setInstallError] = useState<string | null>(null);
  const [remoteNotice, setRemoteNotice] = useState<string | null>(null);

  const [remoteData, setRemoteData] = useState<RemoteRuntimesResponse | null>(null);
  const [loadingRemote, setLoadingRemote] = useState(false);
  const [basaltPrereqs, setBasaltPrereqs] = useState<BasaltPrerequisites | null>(null);
  const [vllmPrereqs, setVllmPrereqs] = useState<VllmPrerequisites | null>(null);
  const [strataPrereqs, setStrataPrereqs] = useState<StrataPrerequisites | null>(null);
  const [detectingStrata, setDetectingStrata] = useState(false);
  const [loadingPrereqs, setLoadingPrereqs] = useState(false);
  const [showPrereqGuide, setShowPrereqGuide] = useState(false);
  const [customVllmImage, setCustomVllmImage] = useState('');
  const [customVllmBackend, setCustomVllmBackend] = useState<'vllm-cuda' | 'vllm-rocm'>('vllm-cuda');
  const [registeringVllm, setRegisteringVllm] = useState(false);
  const [guideOs, setGuideOs] = useState<'windows' | 'linux' | 'macos'>(() =>
    typeof navigator !== 'undefined' && navigator.userAgent.toLowerCase().includes('linux')
      ? 'linux'
      : typeof navigator !== 'undefined' && navigator.userAgent.toLowerCase().includes('mac')
        ? 'macos'
        : 'windows',
  );

  const onlinePeers = linkPeers.filter((p) => p.online);
  const selectedPeer = selectedPeerId
    ? onlinePeers.find((p) => p.node_id === selectedPeerId) ?? null
    : null;
  const isRemote = Boolean(selectedPeer);
  const remoteManageable = Boolean(selectedPeer?.allow_remote_manage);
  const blackwell = hasBlackwellSm12x(hwProfile);

  useEffect(() => {
    if (selectedPeerId && !selectedPeer) {
      onSelectPeerId(null);
    }
  }, [selectedPeerId, selectedPeer, onSelectPeerId]);

  const refreshBasaltPrereqs = useCallback(async () => {
    if (engineTab !== 'basalt') return;
    if (selectedPeer && !selectedPeer.allow_remote_manage) return;
    setLoadingPrereqs(true);
    try {
      const res = selectedPeer
        ? await api.remoteCheckBasaltPrerequisites(selectedPeer.node_id)
        : await api.checkBasaltPrerequisites();
      setBasaltPrereqs(res);
      if (res.os === 'linux') setGuideOs('linux');
      else if (res.os === 'macos' || res.os === 'darwin') setGuideOs('macos');
      else if (res.os === 'windows') setGuideOs('windows');
      if (
        !res.os_supported ||
        !res.gpu_supported ||
        !res.cuda_driver_ok ||
        !res.cuda13_runtime_found ||
        !res.python_ok
      ) {
        setShowPrereqGuide(true);
      }
    } catch {
      setBasaltPrereqs(null);
    } finally {
      setLoadingPrereqs(false);
    }
  }, [engineTab, selectedPeer?.node_id, selectedPeer?.allow_remote_manage]);

  const refreshVllmPrereqs = useCallback(async () => {
    if (engineTab !== 'vllm') return;
    if (selectedPeer && !selectedPeer.allow_remote_manage) return;
    setLoadingPrereqs(true);
    try {
      const res = selectedPeer
        ? await api.remoteCheckVllmPrerequisites(selectedPeer.node_id)
        : await api.checkVllmPrerequisites();
      setVllmPrereqs(res);
    } catch {
      setVllmPrereqs(null);
    } finally {
      setLoadingPrereqs(false);
    }
  }, [engineTab, selectedPeer?.node_id, selectedPeer?.allow_remote_manage]);

  const refreshStrataPrereqs = useCallback(async () => {
    if (engineTab !== 'strata') return;
    if (selectedPeer && !selectedPeer.allow_remote_manage) return;
    setLoadingPrereqs(true);
    try {
      const res = selectedPeer
        ? await api.remoteCheckStrataPrerequisites(selectedPeer.node_id)
        : await api.checkStrataPrerequisites();
      setStrataPrereqs(res);
    } catch {
      setStrataPrereqs(null);
    } finally {
      setLoadingPrereqs(false);
    }
  }, [engineTab, selectedPeer?.node_id, selectedPeer?.allow_remote_manage]);

  useEffect(() => {
    if (engineTab === 'basalt') {
      refreshBasaltPrereqs();
    } else if (engineTab === 'vllm') {
      refreshVllmPrereqs();
    } else if (engineTab === 'strata') {
      refreshStrataPrereqs();
    }
  }, [engineTab, refreshBasaltPrereqs, refreshVllmPrereqs, refreshStrataPrereqs]);

  const loadDataForTarget = useCallback(async () => {
    setInstallError(null);
    setReleaseError(null);
    setRemoteNotice(null);

    if (selectedPeer) {
      if (!selectedPeer.allow_remote_manage) {
        setRemoteData(null);
        setReleases([]);
        return;
      }
      setLoadingRemote(true);
      setLoadingReleases(true);
      try {
        const [rtRes, relRes] = await Promise.all([
          api.remoteListRuntimes(selectedPeer.node_id),
          api.remoteFetchRuntimeReleases(selectedPeer.node_id, engineTab),
        ]);
        setRemoteData(rtRes);
        setReleases(relRes);
        setSelectedTag((cur) =>
          relRes.some((r) => r.tag_name === cur) ? cur : (relRes[0]?.tag_name ?? ''),
        );
      } catch (e) {
        setReleaseError(String(e));
      } finally {
        setLoadingRemote(false);
        setLoadingReleases(false);
      }
      return;
    }

    setRemoteData(null);
    setLoadingReleases(true);
    try {
      const list = await api.fetchGithubReleases(engineTab);
      setReleases(list);
      setSelectedTag((cur) =>
        list.some((r) => r.tag_name === cur) ? cur : (list[0]?.tag_name ?? ''),
      );
    } catch (e) {
      setReleaseError(String(e));
    } finally {
      setLoadingReleases(false);
    }
  }, [selectedPeer?.node_id, selectedPeer?.allow_remote_manage, engineTab]);

  useEffect(() => {
    loadDataForTarget();
  }, [loadDataForTarget]);

  useEffect(() => {
    if (selectedPeer && selectedPeer.allow_remote_manage) {
      api
        .remoteListRuntimes(selectedPeer.node_id)
        .then(setRemoteData)
        .catch(() => {});
    }
  }, [
    selectedPeer?.node_id,
    selectedPeer?.allow_remote_manage,
    selectedPeer?.runtimes_count,
    selectedPeer?.active_runtime_tag,
  ]);

  const effectiveInstalled = selectedPeer ? (remoteData?.installed ?? []) : installed;
  const effectiveActiveId = selectedPeer
    ? (remoteData?.active_runtime_id ?? null)
    : settings.active_runtime_id;
  const targetPlatformLabel = selectedPeer
    ? formatPlatformLabel(remoteData?.platform || selectedPeer.platform)
    : 'this platform';

  const selectedRelease =
    releases.find((r) => r.tag_name === selectedTag) ?? releases[0] ?? null;

  const visibleVariants = (selectedRelease?.variants ?? []).filter((v) =>
    compatibleOnly ? v.compatible : true,
  );

  const activeLocalRuntimeJobs = downloads.filter(
    (d) =>
      d.kind === 'runtime' &&
      (d.status === 'downloading' || d.status === 'queued' || d.status === 'verifying'),
  );
  const matchingLocalJobFor = (variantId: string) =>
    activeLocalRuntimeJobs.find(
      (d) =>
        d.dest_dir === variantId ||
        d.dest_dir.endsWith(`/${variantId}`) ||
        d.dest_dir.endsWith(`\\${variantId}`),
    ) ?? null;

  const handleInstall = async (variant: RuntimeBackendVariant) => {
    setInstallingId(variant.id);
    setInstallError(null);
    setRemoteNotice(null);
    try {
      if (selectedPeer) {
        await api.remoteInstallRuntime(
          selectedPeer.node_id,
          variant,
          selectedRelease?.release_notes ?? null,
        );
        setRemoteNotice(
          `Started installing ${variant.tag} (${variant.backend}) on ${selectedPeer.device_name}.`,
        );
        onOpenPeerDownloads(selectedPeer.node_id);
      } else {
        const rec = await api.installRuntime(variant, selectedRelease?.release_notes ?? null);
        await onRefreshInstalled();
        if (!isBasaltRuntime(rec) && !isVllmRuntime(rec) && !isStrataRuntime(rec)) {
          await onSetActiveRuntime(rec.id);
        }
      }
    } catch (e) {
      setInstallError(String(e));
    } finally {
      setInstallingId(null);
    }
  };

  const handleSetActive = async (runtimeId: string) => {
    setInstallError(null);
    if (selectedPeer) {
      try {
        await api.remoteSetActiveRuntime(selectedPeer.node_id, runtimeId);
        const fresh = await api.remoteListRuntimes(selectedPeer.node_id);
        setRemoteData(fresh);
        onRefreshPeers();
      } catch (e) {
        setInstallError(String(e));
      }
    } else {
      onSetActiveRuntime(runtimeId);
    }
  };

  const handleUninstall = async (runtimeId: string) => {
    setInstallError(null);
    try {
      if (selectedPeer) {
        await api.remoteUninstallRuntime(selectedPeer.node_id, runtimeId);
        const fresh = await api.remoteListRuntimes(selectedPeer.node_id);
        setRemoteData(fresh);
        onRefreshPeers();
      } else {
        await api.uninstallRuntime(runtimeId);
        onRefreshInstalled();
      }
    } catch (e) {
      setInstallError(String(e));
    }
  };

  const handleAddCustom = async () => {
    const isWindows =
      typeof navigator !== 'undefined' && navigator.userAgent.toLowerCase().includes('windows');
    const selected = await open({
      multiple: false,
      title: isWindows
        ? 'Select custom llama-server.exe, basalt.exe, or strata.exe'
        : 'Select custom llama-server, basalt, or strata binary',
      ...(isWindows ? { filters: [{ name: 'Executable', extensions: ['exe', 'cmd', 'bat'] }] } : {}),
    });
    if (typeof selected === 'string') {
      try {
        const low = selected.toLowerCase();
        const isBasalt = low.endsWith('basalt.exe') || low.endsWith('/basalt') || low.endsWith('\\basalt');
        const isStrata =
          low.endsWith('strata.exe') ||
          low.endsWith('strata.cmd') ||
          low.endsWith('/strata') ||
          low.endsWith('\\strata');
        const rec = await api.registerCustomRuntime(
          isBasalt ? 'Custom Basalt' : isStrata ? 'Custom Strata' : 'Custom llama.cpp',
          selected,
        );
        await onRefreshInstalled();
        if (!isBasalt && !isStrata) {
          await onSetActiveRuntime(rec.id);
        }
      } catch (e) {
        setInstallError(String(e));
      }
    }
  };

  const handleDetectStrata = async () => {
    setDetectingStrata(true);
    setInstallError(null);
    try {
      if (selectedPeer) {
        await api.remoteDetectStrataRuntime(selectedPeer.node_id);
        const fresh = await api.remoteListRuntimes(selectedPeer.node_id);
        setRemoteData(fresh);
        onRefreshPeers();
      } else {
        await api.detectStrataRuntime();
        await onRefreshInstalled();
      }
    } catch (e) {
      setInstallError(String(e));
    } finally {
      setDetectingStrata(false);
    }
  };

  const handleRegisterCustomVllm = async () => {
    const img = customVllmImage.trim();
    if (!img || registeringVllm) return;
    setRegisteringVllm(true);
    setInstallError(null);
    try {
      await api.registerCustomVllmImage(`vLLM (${img})`, img, customVllmBackend);
      setCustomVllmImage('');
      await onRefreshInstalled();
    } catch (e) {
      setInstallError(String(e));
    } finally {
      setRegisteringVllm(false);
    }
  };

  return (
    <div className="h-full flex flex-col overflow-hidden">
      <PageHeader
        icon={<Activity className="w-4 h-4" />}
        title="Runtime Manager"
        subtitle="Manage llama.cpp (GGUF), jesdga95/basalt (.basalt sm120/121), or vLLM Docker images (Safetensors / HF)."
        actions={
          <>
            {!isRemote && (
              <button onClick={handleAddCustom} className="bibulm-btn-secondary">
                <FolderPlus className="w-3.5 h-3.5" />
                <span>Add Custom Binary</span>
              </button>
            )}
            <button
              onClick={loadDataForTarget}
              disabled={loadingReleases}
              className="bibulm-btn-secondary"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingReleases ? 'animate-spin' : ''}`} />
              <span>Check GitHub Releases</span>
            </button>
          </>
        }
      />

      <div className="flex-1 overflow-y-auto p-6">
        <div className="max-w-5xl mx-auto space-y-5">
          {/* Target Machine Selector */}
          {onlinePeers.length > 0 && (
            <div className="bibulm-card p-3 flex flex-wrap items-center gap-2 text-[12px]">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--label-tertiary)] mr-1">
                Target Machine
              </span>
              <div className="apple-segmented flex-wrap">
                <button
                  type="button"
                  onClick={() => onSelectPeerId(null)}
                  className={`apple-segmented-item ${
                    !selectedPeer ? 'apple-segmented-item-active' : ''
                  }`}
                >
                  <Laptop className="w-3.5 h-3.5" />
                  <span>This Machine</span>
                </button>
                {onlinePeers.map((peer) => {
                  const active = selectedPeer?.node_id === peer.node_id;
                  return (
                    <button
                      key={peer.node_id}
                      type="button"
                      onClick={() => onSelectPeerId(peer.node_id)}
                      title={
                        peer.allow_remote_manage
                          ? `${peer.device_name} (${formatPlatformLabel(peer.platform)})`
                          : 'Remote management disabled on this peer'
                      }
                      className={`apple-segmented-item ${
                        active ? 'apple-segmented-item-active' : ''
                      }`}
                    >
                      {peer.is_headless ? (
                        <Server className="w-3.5 h-3.5" />
                      ) : (
                        <Laptop className="w-3.5 h-3.5" />
                      )}
                      <span>{peer.device_name}</span>
                      {peer.platform && (
                        <span className="text-[10px] font-mono opacity-75">
                          ({formatPlatformLabel(peer.platform)})
                        </span>
                      )}
                      {!peer.allow_remote_manage && (
                        <Lock className="w-3 h-3 text-[var(--signal-amber)]" />
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {selectedPeer && !remoteManageable ? (
            <div className="rounded-xl bg-[var(--signal-amber-soft)] border border-[var(--signal-amber-border)] p-4 text-[12px] text-[var(--signal-amber)] flex items-start gap-2.5">
              <Lock className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold">
                  Remote runtime &amp; model management is disabled on {selectedPeer.device_name}
                </div>
                <p className="text-[var(--label-secondary)] mt-1">
                  Enable <strong>Allow remote install &amp; downloads</strong> in that device&apos;s
                  BibuLM Link settings (or restart BibuLM-server without{' '}
                  <code className="font-mono">--no-remote-manage</code>).
                </p>
              </div>
            </div>
          ) : (
            <>
              {selectedPeer && (
                <div className="rounded-xl bg-[var(--accent-soft)] border border-[var(--accent-border)] px-4 py-3 text-[12px] text-[var(--label-primary)] flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Cpu className="w-4 h-4 text-[var(--accent-text)] shrink-0" />
                    <span className="truncate">
                      Managing <strong>{selectedPeer.device_name}</strong> ({targetPlatformLabel})
                      {remoteData?.gpu_summary
                        ? ` — ${
                            remoteData.gpu_summary
                              .split('\n')
                              .find((l) => l.startsWith('GPU #')) ??
                            remoteData.gpu_summary.split('\n')[0]
                          }`
                        : ''}
                    </span>
                  </div>
                  {loadingRemote && (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-text)]" />
                  )}
                </div>
              )}

              {/* Active Runtime Selection Card */}
              <div className="bibulm-card divide-y divide-[var(--border-hairline)] text-[12px]">
                <div className="p-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="font-semibold text-[var(--label-primary)]">
                      {selectedPeer
                        ? `Active Default Runtime on ${selectedPeer.device_name}`
                        : 'Active Default GGUF Runtime'}
                    </div>
                    <div className="text-[11px] text-[var(--label-secondary)]">
                      Used for JIT loading, Model Server, and Quick Load unless overridden per-model.
                    </div>
                  </div>
                  <select
                    value={effectiveActiveId ?? ''}
                    onChange={(e) => e.target.value && handleSetActive(e.target.value)}
                    className="apple-select min-w-[260px]"
                  >
                    {effectiveInstalled.length === 0 && (
                      <option value="">No runtime installed yet</option>
                    )}
                    {effectiveInstalled.map((rt) => (
                      <option key={rt.id} value={rt.id}>
                        {rt.display_name} ({rt.tag})
                      </option>
                    ))}
                  </select>
                </div>

                {!isRemote && (
                  <>
                    <div className="p-4 flex items-center justify-between gap-3">
                      <div>
                        <div className="font-medium text-[var(--label-primary)]">
                          Check for new llama.cpp releases on launch
                        </div>
                        <div className="text-[11px] text-[var(--label-secondary)]">
                          Queries GitHub Releases directly from ggml-org/llama.cpp
                        </div>
                      </div>
                      <Toggle
                        checked={settings.auto_check_runtime_updates}
                        onChange={(v) =>
                          onSaveSettings({ ...settings, auto_check_runtime_updates: v })
                        }
                      />
                    </div>

                    <div className="p-4 flex flex-wrap items-center justify-between gap-3">
                      <div>
                        <div className="font-medium text-[var(--label-primary)]">
                          Old builds to keep per runtime
                        </div>
                        <div className="text-[11px] text-[var(--label-secondary)]">
                          Removes older builds of the same backend (e.g. CUDA, Vulkan, CPU) when
                          installing a new one. Default 0 keeps only the latest.
                        </div>
                      </div>
                      <input
                        type="number"
                        min={0}
                        value={settings.old_runtimes_to_keep ?? 0}
                        onChange={(e) => {
                          const parsed = parseInt(e.target.value, 10);
                          const next = Number.isNaN(parsed) ? 0 : Math.max(0, parsed);
                          onSaveSettings({ ...settings, old_runtimes_to_keep: next });
                        }}
                        className="w-20 bibulm-input h-7 text-right font-mono tabular-nums"
                        aria-label="Old builds to keep per runtime"
                      />
                    </div>
                  </>
                )}
              </div>

              {remoteNotice && (
                <div className="rounded-xl bg-[var(--signal-green-soft)] border border-[var(--signal-green-border)] p-3.5 text-[12px] text-[var(--signal-green)]">
                  {remoteNotice}
                </div>
              )}

              {installError && (
                <div className="rounded-xl bg-[var(--signal-red-soft)] border border-[var(--signal-red-border)] p-3.5 text-[12px] text-[var(--signal-red)]">
                  {installError}
                </div>
              )}

              {/* Installed Runtimes */}
              {effectiveInstalled.length > 0 && (
                <div className="space-y-2.5">
                  <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--label-tertiary)]">
                    Installed Builds ({effectiveInstalled.length})
                  </h2>
                  <div className="bibulm-card divide-y divide-[var(--border-hairline)]">
                    {effectiveInstalled.map((rt) => {
                      const isActive = effectiveActiveId === rt.id;
                      return (
                        <div
                          key={rt.id}
                          className="p-3.5 flex flex-wrap items-center justify-between gap-3 text-[12px]"
                        >
                          <div className="space-y-0.5 min-w-0">
                            <div className="flex items-center gap-2 flex-wrap">
                              <Activity className="w-3.5 h-3.5 text-[var(--accent-text)]" />
                              <span className="font-semibold text-[var(--label-primary)]">
                                {rt.display_name}
                              </span>
                              <span
                                className={`apple-badge font-mono text-[10px] ${
                                  isBasaltRuntime(rt) || isVllmRuntime(rt) || isStrataRuntime(rt)
                                    ? 'apple-badge-accent'
                                    : ''
                                }`}
                              >
                                {isVllmRuntime(rt)
                                  ? 'vllm'
                                  : isBasaltRuntime(rt)
                                    ? 'basalt'
                                    : isStrataRuntime(rt)
                                      ? 'strata'
                                      : 'llama.cpp'}
                              </span>
                              <span className="apple-badge font-mono text-[10px]">{rt.tag}</span>
                              {rt.is_custom && (
                                <span className="apple-badge apple-badge-purple text-[10px]">
                                  Custom
                                </span>
                              )}
                              {isActive && (
                                <span className="apple-badge apple-badge-green text-[10px] font-semibold">
                                  ACTIVE
                                </span>
                              )}
                            </div>
                            <div className="text-[11px] text-[var(--label-tertiary)] font-mono truncate tabular-nums">
                              {rt.server_exe} · {formatBytes(rt.size_bytes)}
                            </div>
                          </div>
                          <div className="flex items-center gap-1.5 shrink-0">
                            {!isActive && !isStrataRuntime(rt) && !isBasaltRuntime(rt) && !isVllmRuntime(rt) && (
                              <button
                                type="button"
                                onClick={() => handleSetActive(rt.id)}
                                className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                              >
                                Set Active
                              </button>
                            )}
                            {!isRemote && !isVllmRuntime(rt) && (
                              <button
                                type="button"
                                onClick={() => api.revealInExplorer(rt.install_dir)}
                                className="apple-btn-ghost w-7 h-7"
                                title="Open folder"
                                aria-label="Open runtime folder"
                              >
                                <FolderOpen className="w-3.5 h-3.5" />
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => handleUninstall(rt.id)}
                              className="apple-btn-ghost w-7 h-7 hover:text-[var(--signal-red)]"
                              title="Remove runtime"
                              aria-label="Remove runtime"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Upstream GitHub Releases Browser */}
              <div className="space-y-3">
                <div className="bibulm-card p-3 flex flex-wrap items-center justify-between gap-3 text-[12px]">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--label-tertiary)] mr-1">
                      Inference Engine
                    </span>
                    <div className="apple-segmented">
                      <button
                        type="button"
                        onClick={() => setEngineTab('llama.cpp')}
                        className={`apple-segmented-item ${
                          engineTab === 'llama.cpp' ? 'apple-segmented-item-active' : ''
                        }`}
                      >
                        <span>llama.cpp (GGUF)</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setEngineTab('basalt')}
                        className={`apple-segmented-item ${
                          engineTab === 'basalt' ? 'apple-segmented-item-active' : ''
                        }`}
                      >
                        <span>Basalt (.basalt · sm120/121)</span>
                        {!isRemote && blackwell.matched && (
                          <span className="apple-badge apple-badge-accent text-[10px] py-0 px-1.5 ml-1">
                            <Sparkles className="w-2.5 h-2.5" /> Recommended
                          </span>
                        )}
                      </button>
                      <button
                        type="button"
                        onClick={() => setEngineTab('vllm')}
                        className={`apple-segmented-item ${
                          engineTab === 'vllm' ? 'apple-segmented-item-active' : ''
                        }`}
                      >
                        <span>vLLM (Docker · Safetensors)</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setEngineTab('strata')}
                        className={`apple-segmented-item ${
                          engineTab === 'strata' ? 'apple-segmented-item-active' : ''
                        }`}
                      >
                        <span>Strata (MoE GGUF)</span>
                      </button>
                    </div>
                  </div>
                  {!isRemote && blackwell.matched && engineTab === 'basalt' && (
                    <span className="text-[11px] text-[var(--accent-text)]">
                      NVIDIA Blackwell ({blackwell.smLabel}) detected — requires CUDA 13 &amp; Python 3.12+
                    </span>
                  )}
                </div>

                {engineTab === 'strata' && (
                  <div className="bibulm-card p-3.5 space-y-3 text-[12px]">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Terminal className="w-4 h-4 text-[var(--accent-text)]" />
                        <span className="font-semibold text-[var(--label-primary)]">
                          Strata CLI Prerequisites ({selectedPeer ? selectedPeer.device_name : 'This Machine'})
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        {strataPrereqs?.cli_found &&
                          !effectiveInstalled.some((r) => isStrataRuntime(r)) && (
                            <button
                              type="button"
                              onClick={handleDetectStrata}
                              disabled={detectingStrata}
                              className="bibulm-btn-primary h-7 px-2.5 text-[11px] font-semibold"
                            >
                              {detectingStrata ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Check className="w-3 h-3" />
                              )}
                              <span>Detect &amp; Register Existing CLI</span>
                            </button>
                          )}
                        <button
                          type="button"
                          onClick={refreshStrataPrereqs}
                          disabled={loadingPrereqs}
                          className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                        >
                          <RefreshCw className={`w-3 h-3 ${loadingPrereqs ? 'animate-spin' : ''}`} />
                          <span>Re-check</span>
                        </button>
                      </div>
                    </div>

                    {strataPrereqs ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {strataPrereqs.os_supported ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-[var(--signal-red)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">OS Platform</div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {strataPrereqs.os} / {strataPrereqs.arch}
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {strataPrereqs.cli_found ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <AlertTriangle className="w-3.5 h-3.5 text-[var(--signal-amber)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">Strata CLI</div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {strataPrereqs.cli_found
                                ? strataPrereqs.cli_version ?? 'Detected'
                                : 'Not installed'}
                            </div>
                            {strataPrereqs.cli_path && (
                              <div
                                className="text-[10px] text-[var(--label-tertiary)] font-mono truncate"
                                title={strataPrereqs.cli_path}
                              >
                                {strataPrereqs.cli_path}
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {strataPrereqs.has_supported_gpu ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <AlertTriangle className="w-3.5 h-3.5 text-[var(--signal-amber)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">Accelerator</div>
                            <div className="text-[var(--label-secondary)] truncate">
                              {strataPrereqs.gpu_backend_hint}
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {strataPrereqs.installer_available ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-[var(--signal-red)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">CLI Installer</div>
                            <div className="text-[var(--label-secondary)] truncate">
                              {strataPrereqs.installer_available
                                ? 'Headless script ready (no GUI)'
                                : 'Shell/PowerShell missing'}
                            </div>
                          </div>
                        </div>
                      </div>
                    ) : loadingPrereqs ? (
                      <div className="text-[11px] text-[var(--label-secondary)] flex items-center gap-1.5">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>Probing Strata CLI &amp; hardware…</span>
                      </div>
                    ) : null}

                    {strataPrereqs?.detail && (
                      <div className="text-[11px] text-[var(--label-secondary)]">
                        {strataPrereqs.detail}
                      </div>
                    )}
                  </div>
                )}

                {engineTab === 'vllm' && (
                  <div className="bibulm-card p-3.5 space-y-3 text-[12px]">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Terminal className="w-4 h-4 text-[var(--accent-text)]" />
                        <span className="font-semibold text-[var(--label-primary)]">
                          vLLM Docker Prerequisites ({selectedPeer ? selectedPeer.device_name : 'This Machine'})
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={refreshVllmPrereqs}
                        disabled={loadingPrereqs}
                        className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                      >
                        <RefreshCw className={`w-3 h-3 ${loadingPrereqs ? 'animate-spin' : ''}`} />
                        <span>Re-check Docker</span>
                      </button>
                    </div>

                    {vllmPrereqs ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {vllmPrereqs.docker_found ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-[var(--signal-red)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">Docker CLI</div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {vllmPrereqs.docker_version ?? 'Not installed'}
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {vllmPrereqs.docker_running ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-[var(--signal-red)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">Docker Daemon</div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {vllmPrereqs.docker_running
                                ? `Running (${vllmPrereqs.docker_os_type ?? 'linux'})`
                                : 'Daemon not running'}
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {vllmPrereqs.nvidia_gpu_ready || vllmPrereqs.rocm_gpu_ready ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <AlertTriangle className="w-3.5 h-3.5 text-[var(--signal-amber)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">Container GPU</div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {vllmPrereqs.nvidia_gpu_ready
                                ? 'NVIDIA CUDA Ready'
                                : vllmPrereqs.rocm_gpu_ready
                                  ? 'AMD ROCm Ready'
                                  : 'Check Container Toolkit'}
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          <CheckCircle2 className="w-3.5 h-3.5 text-[var(--accent-text)] shrink-0 mt-0.5" />
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">Execution Mode</div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {vllmPrereqs.running_in_docker ? 'Docker sibling' : 'Host Docker'}
                            </div>
                          </div>
                        </div>
                      </div>
                    ) : loadingPrereqs ? (
                      <div className="text-[11px] text-[var(--label-secondary)] flex items-center gap-1.5">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>Inspecting Docker daemon &amp; GPU runtime…</span>
                      </div>
                    ) : null}

                    {vllmPrereqs?.detail && (
                      <div className="text-[11px] text-[var(--label-secondary)] apple-card-inset px-3 py-2 font-mono">
                        {vllmPrereqs.detail}
                      </div>
                    )}

                    {!isRemote && (
                      <div className="pt-2 border-t border-[var(--border-hairline)] flex flex-wrap items-center gap-2">
                        <span className="text-[11px] text-[var(--label-secondary)] font-medium">
                          Register Custom vLLM Image:
                        </span>
                        <input
                          value={customVllmImage}
                          onChange={(e) => setCustomVllmImage(e.target.value)}
                          placeholder="e.g. vllm/vllm-openai:v0.35.0 or vllm/vllm-openai:qwen4"
                          className="flex-1 min-w-[220px] bibulm-input h-7 font-mono text-[11px]"
                        />
                        <select
                          value={customVllmBackend}
                          onChange={(e) =>
                            setCustomVllmBackend(e.target.value as 'vllm-cuda' | 'vllm-rocm')
                          }
                          className="apple-select h-7 text-[11px] font-mono"
                        >
                          <option value="vllm-cuda">vllm-cuda</option>
                          <option value="vllm-rocm">vllm-rocm</option>
                        </select>
                        <button
                          type="button"
                          onClick={handleRegisterCustomVllm}
                          disabled={!customVllmImage.trim() || registeringVllm}
                          className="bibulm-btn-secondary h-7 px-3 text-[11px]"
                        >
                          {registeringVllm ? 'Adding…' : 'Register Image'}
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {engineTab === 'basalt' && (
                  <div className="bibulm-card p-3.5 space-y-3 text-[12px]">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Terminal className="w-4 h-4 text-[var(--accent-text)]" />
                        <span className="font-semibold text-[var(--label-primary)]">
                          Basalt Prerequisites ({selectedPeer ? selectedPeer.device_name : 'This Machine'})
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={refreshBasaltPrereqs}
                          disabled={loadingPrereqs}
                          className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                        >
                          <RefreshCw className={`w-3 h-3 ${loadingPrereqs ? 'animate-spin' : ''}`} />
                          <span>Re-check</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setShowPrereqGuide((v) => !v)}
                          className="bibulm-btn-secondary h-7 px-2.5 text-[11px]"
                        >
                          {showPrereqGuide ? (
                            <ChevronDown className="w-3 h-3" />
                          ) : (
                            <ChevronRight className="w-3 h-3" />
                          )}
                          <span>Setup Guide</span>
                        </button>
                      </div>
                    </div>

                    {basaltPrereqs ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {basaltPrereqs.os_supported ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-[var(--signal-red)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">OS Platform</div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {basaltPrereqs.os} / {basaltPrereqs.arch}
                            </div>
                            <div className="text-[10px] text-[var(--label-tertiary)]">
                              {basaltPrereqs.os_supported
                                ? 'Supported (Win/Linux)'
                                : 'macOS unsupported (CUDA 13)'}
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {basaltPrereqs.gpu_supported ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <AlertTriangle className="w-3.5 h-3.5 text-[var(--signal-amber)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">
                              Blackwell GPU
                            </div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {basaltPrereqs.gpu_sm_label ?? 'Not detected'}
                            </div>
                            <div className="text-[10px] text-[var(--label-tertiary)]">
                              Requires sm_120 or sm_121
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {basaltPrereqs.cuda_driver_ok && basaltPrereqs.cuda13_runtime_found ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-[var(--signal-red)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">
                              CUDA 13 Driver &amp; DLLs
                            </div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              Driver {basaltPrereqs.cuda_driver_version ?? '—'} ·{' '}
                              {basaltPrereqs.cuda13_runtime_found ? 'Libs OK' : 'Libs missing'}
                            </div>
                            <div
                              className="text-[10px] text-[var(--label-tertiary)] truncate"
                              title={basaltPrereqs.cuda13_runtime_source ?? undefined}
                            >
                              {basaltPrereqs.cuda13_runtime_source ??
                                'Install CUDA 13 or llama.cpp CUDA 13'}
                            </div>
                          </div>
                        </div>

                        <div className="apple-card-inset p-2.5 flex items-start gap-2">
                          {basaltPrereqs.python_ok ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)] shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-[var(--signal-red)] shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="font-semibold text-[var(--label-primary)]">
                              Python 3.12+ &amp; .venv
                            </div>
                            <div className="text-[var(--label-secondary)] font-mono truncate">
                              {basaltPrereqs.python_version ?? 'Not found'}
                              {basaltPrereqs.venv_ready ? ' · .venv ready' : ''}
                            </div>
                            <div className="text-[10px] text-[var(--label-tertiary)]">
                              {basaltPrereqs.python_ok
                                ? basaltPrereqs.venv_ready
                                  ? 'Python environment ready'
                                  : 'Auto .venv created on install'
                                : 'Python 3.12+ required'}
                            </div>
                          </div>
                        </div>
                      </div>
                    ) : loadingPrereqs ? (
                      <div className="text-[11px] text-[var(--label-secondary)] flex items-center gap-1.5">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>Checking Python &amp; CUDA 13 environment…</span>
                      </div>
                    ) : null}

                    {showPrereqGuide && (
                      <div className="rounded-xl bg-[var(--bg-surface-inset)] border border-[var(--border-hairline)] p-3 space-y-2 text-[11px]">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold text-[var(--label-primary)]">
                            Quick Install Guide (Windows / Linux / macOS)
                          </span>
                          <div className="apple-segmented">
                            {(['windows', 'linux', 'macos'] as const).map((osKey) => (
                              <button
                                key={osKey}
                                type="button"
                                onClick={() => setGuideOs(osKey)}
                                className={`apple-segmented-item py-0.5 px-2.5 text-[11px] ${
                                  guideOs === osKey ? 'apple-segmented-item-active' : ''
                                }`}
                              >
                                {osKey === 'windows'
                                  ? 'Windows'
                                  : osKey === 'linux'
                                    ? 'Linux'
                                    : 'macOS'}
                              </button>
                            ))}
                          </div>
                        </div>

                        {guideOs === 'windows' && (
                          <div className="space-y-1 text-[var(--label-secondary)]">
                            <div>
                              1. <strong>GPU &amp; Driver</strong>: NVIDIA Blackwell (<code className="font-mono">sm_120</code> RTX 50xx / <code className="font-mono">sm_121</code> RTX Spark ARM64) with Driver R580+ (R616+ on ARM64).
                            </div>
                            <div>
                              2. <strong>CUDA 13 DLLs</strong>: Install{' '}
                              <code className="font-mono">NVIDIA CUDA Toolkit 13.x</code>, or simply install any{' '}
                              <code className="font-mono">llama.cpp CUDA 13</code> runtime in the <strong>llama.cpp</strong> tab (BibuLM automatically shares its <code className="font-mono">cudart64_13.dll</code>).
                            </div>
                            <div>
                              3. <strong>Python 3.12+</strong>:{' '}
                              <code className="font-mono select-all">winget install Python.Python.3.12</code>{' '}
                              (BibuLM auto-creates <code className="font-mono">.venv</code> on install; manually:{' '}
                              <code className="font-mono select-all">
                                py -3.12 -m venv .venv &amp;&amp; .venv\Scripts\pip install -r requirements.txt
                              </code>).
                            </div>
                          </div>
                        )}

                        {guideOs === 'linux' && (
                          <div className="space-y-1 text-[var(--label-secondary)]">
                            <div>
                              1. <strong>Distro &amp; Driver</strong>: Ubuntu 24.04+ (<code className="font-mono">glibc &gt;= 2.38</code>, x64 <code className="font-mono">sm_120</code> or DGX Spark ARM64 <code className="font-mono">sm_121</code>), NVIDIA Driver <code className="font-mono">580.95.05+</code>.
                            </div>
                            <div>
                              2. <strong>CUDA 13</strong>:{' '}
                              <code className="font-mono select-all">sudo apt install cuda-toolkit-13-0</code> (or <code className="font-mono">llama.cpp CUDA 13</code> libs in BibuLM).
                            </div>
                            <div>
                              3. <strong>Python 3.12+</strong>:{' '}
                              <code className="font-mono select-all">
                                sudo apt install python3.12 python3.12-venv
                              </code>{' '}
                              (manually:{' '}
                              <code className="font-mono select-all">
                                python3.12 -m venv .venv &amp;&amp; .venv/bin/pip install -r requirements.txt
                              </code>).
                            </div>
                          </div>
                        )}

                        {guideOs === 'macos' && (
                          <div className="text-[var(--signal-amber)]">
                            <strong>Basalt is not supported on macOS.</strong> Basalt runs exclusively on NVIDIA Blackwell (<code className="font-mono">sm_120</code> / <code className="font-mono">sm_121</code>) with CUDA 13 on Windows and Linux. On macOS (Apple Silicon), use <strong>llama.cpp (Metal)</strong> with GGUF models instead.
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {!isRemote && engineTab === 'basalt' && !blackwell.matched && (
                  <div className="rounded-xl bg-[var(--signal-amber-soft)] border border-[var(--signal-amber-border)] px-3.5 py-2.5 text-[11px] text-[var(--signal-amber)]">
                    Switch filter below to &ldquo;Show all builds&rdquo; if inspecting or pre-downloading Basalt packages manually.
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--label-tertiary)]">
                      Official GitHub Releases
                    </h2>
                    {releases.length > 0 && (
                      <select
                        value={selectedRelease?.tag_name ?? ''}
                        onChange={(e) => setSelectedTag(e.target.value)}
                        className="apple-select font-mono"
                      >
                        {releases.map((r, i) => (
                          <option key={r.tag_name} value={r.tag_name}>
                            {r.tag_name} {i === 0 ? '(Latest)' : ''} —{' '}
                            {formatRelativeDate(r.published_at)}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>

                  <select
                    value={compatibleOnly ? 'compatible' : 'all'}
                    onChange={(e) => setCompatibleOnly(e.target.value === 'compatible')}
                    className="apple-select"
                  >
                    <option value="compatible">
                      {selectedPeer
                        ? `Compatible with ${selectedPeer.device_name}`
                        : 'Compatible with my hardware'}
                    </option>
                    <option value="all">
                      {selectedPeer
                        ? `Show all ${targetPlatformLabel} builds`
                        : 'Show all builds for this platform'}
                    </option>
                  </select>
                </div>

                {loadingReleases ? (
                  <div className="bibulm-card py-12 flex flex-col items-center gap-2 text-[12px] text-[var(--label-secondary)]">
                    <Loader2 className="w-5 h-5 animate-spin text-[var(--accent)]" />
                    <span>
                      Fetching latest {engineTab === 'vllm' ? 'Docker images & ' : ''}builds from{' '}
                      {engineTab === 'vllm'
                        ? 'vllm-project/vllm'
                        : engineTab === 'basalt'
                          ? 'github.com/jesdga95/basalt'
                          : engineTab === 'strata'
                            ? 'github.com/Niko1221/Strata'
                            : 'github.com/ggml-org/llama.cpp'}
                      …
                    </span>
                  </div>
                ) : releaseError ? (
                  <div className="rounded-xl bg-[var(--signal-red-soft)] border border-[var(--signal-red-border)] p-4 text-[12px] text-[var(--signal-red)]">
                    Failed to query GitHub Releases: {releaseError}. You can configure a GitHub PAT
                    in Settings if rate-limited.
                  </div>
                ) : selectedRelease ? (
                  <div className="bibulm-card overflow-hidden">
                    <div className="divide-y divide-[var(--border-hairline)]">
                      {visibleVariants.map((v) => {
                        const alreadyInstalled = effectiveInstalled.some((r) => r.id === v.id);
                        const activeJob = !isRemote ? matchingLocalJobFor(v.id) : null;
                        const isBusy = installingId === v.id || activeJob !== null;
                        const anyInstallBusy =
                          installingId !== null || (!isRemote && activeLocalRuntimeJobs.length > 0);
                        return (
                          <div
                            key={v.id}
                            className="p-4 flex flex-wrap items-center justify-between gap-3 text-[12px] hover:bg-[var(--bg-control)] transition-colors"
                          >
                            <div className="space-y-1 min-w-0">
                              <div className="flex items-center gap-2 flex-wrap">
                                <span className="font-semibold text-[var(--label-primary)]">
                                  {v.display_name}
                                </span>
                                <span className="apple-badge font-mono text-[10px]">{v.tag}</span>
                                {v.recommended && (
                                  <span className="apple-badge apple-badge-accent text-[10px] font-medium">
                                    <Sparkles className="w-3 h-3" /> Recommended
                                  </span>
                                )}
                                {!v.compatible && (
                                  <span className="apple-badge apple-badge-amber text-[10px]">
                                    Driver/GPU mismatch
                                  </span>
                                )}
                              </div>
                              <div className="text-[11px] text-[var(--label-secondary)]">
                                {v.description}
                              </div>
                              <div className="text-[10px] text-[var(--label-tertiary)] font-mono">
                                Assets: {v.assets.map((a) => a.name).join(' + ')}
                              </div>
                              {isBusy && activeJob?.current_file && (
                                <div className="text-[11px] text-[var(--accent-text)] font-mono truncate">
                                  {activeJob.current_file}
                                </div>
                              )}
                            </div>

                            <div className="shrink-0">
                              {alreadyInstalled ? (
                                <span className="inline-flex items-center gap-1.5 text-[var(--signal-green)] font-medium px-3 py-1.5">
                                  <Check className="w-4 h-4" /> Installed
                                </span>
                              ) : (
                                <button
                                  type="button"
                                  disabled={anyInstallBusy}
                                  title={activeJob?.current_file ?? undefined}
                                  onClick={() => handleInstall(v)}
                                  className="bibulm-btn-primary px-3.5 font-semibold"
                                >
                                  {isBusy ? (
                                    <>
                                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                      <span>{selectedPeer ? 'Starting…' : 'Installing…'}</span>
                                    </>
                                  ) : (
                                    <>
                                      <Download className="w-3.5 h-3.5" />
                                      <span>
                                        {selectedPeer
                                          ? 'Install on Server'
                                          : v.backend.startsWith('vllm')
                                            ? 'Pull Docker Image'
                                            : 'Install'}{' '}
                                        {v.total_size_bytes > 0
                                          ? formatBytes(v.total_size_bytes)
                                          : ''}
                                      </span>
                                    </>
                                  )}
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {selectedRelease.release_notes && (
                      <div className="border-t border-[var(--border-hairline)] px-4 py-2.5 bg-[var(--bg-surface-inset)]">
                        <button
                          type="button"
                          onClick={() => setShowNotes(!showNotes)}
                          className="flex items-center gap-1 text-[12px] text-[var(--label-secondary)] hover:text-[var(--label-primary)] cursor-pointer"
                        >
                          {showNotes ? (
                            <ChevronDown className="w-3.5 h-3.5" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5" />
                          )}
                          <span>{selectedRelease.tag_name} — Release notes</span>
                        </button>
                        {showNotes && (
                          <pre className="mt-2 text-[11px] font-mono text-[var(--label-secondary)] whitespace-pre-wrap max-h-56 overflow-y-auto">
                            {selectedRelease.release_notes}
                          </pre>
                        )}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="bibulm-card py-10 px-4 text-center space-y-2 text-[12px] text-[var(--label-secondary)]">
                    <div>
                      No matching{' '}
                      {engineTab === 'vllm'
                        ? 'vLLM'
                        : engineTab === 'basalt'
                          ? 'Basalt'
                          : engineTab === 'strata'
                            ? 'Strata'
                            : 'llama.cpp'}{' '}
                      releases found from GitHub.
                    </div>
                    <button
                      type="button"
                      onClick={loadDataForTarget}
                      className="bibulm-btn-secondary inline-flex"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      <span>Retry</span>
                    </button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
