//! Root `BibuApp` shell — 1:1 GPUI port of `ui/src/App.tsx`.

use crate::backend::{
    AppEvent, AppState, AppUpdateInfo, AppUpdateProgress, service_core, service_link,
    service_models,
};
use crate::components::downloads_popover::{
    DownloadsPopoverProps, DownloadsTab, render_downloads_popover,
};
use crate::components::inspector_panel::{InspectorEvent, InspectorPanel};
use crate::components::load_config_modal::{LoadConfigModal, LoadConfigModalEvent};
use crate::components::primitives::{btn_ghost, btn_primary, btn_secondary, icon_svg, status_dot};
use crate::components::top_bar::{
    ActiveRemoteModel, QuickLoadDropdown, TopBarProps, render_quick_load_overlay, render_top_bar,
};
use crate::components::widgets::{mono_font, new_input, spawn_tokio};
use crate::format::format_bytes;
use crate::theme::{BibuTheme, sync_gpui_component_theme};
use crate::views::benchmark::{BenchmarkView, BenchmarkViewEvent};
use crate::views::hardware_view::{HardwareView, HardwareViewEvent};
use crate::views::library_view::{LibraryView, LibraryViewEvent};
use crate::views::link_view::{LinkView, LinkViewEvent};
use crate::views::runtime_view::{RuntimeView, RuntimeViewEvent};
use crate::views::search_view::{SearchView, SearchViewEvent};
use crate::views::server_view::{ServerView, ServerViewEvent};
use crate::views::settings_view::{SettingsView, SettingsViewEvent};
use bibulm_core::{
    AppSettings, InstalledRuntimeRecord, LoadConfig, ReasoningEffort, SamplingParams,
};
use bibulm_hardware::{SystemHardwareProfile, TelemetrySnapshot};
use bibulm_link::{
    LinkConnectionState, LinkStatus, RemoteModelInspectResponse, RemoteModelSummary, RemotePeer,
};
use bibulm_models::{DownloadJobState, JobStatus, LocalModelEntry};
use bibulm_runtime::LoadedModelInfo;
use bibulm_server::GatewayStatus;
use gpui::{
    App, AppContext, Context, Div, Entity, FocusHandle, Focusable, FontWeight, InteractiveElement,
    IntoElement, KeyDownEvent, ParentElement, Render, SharedString, StatefulInteractiveElement,
    Styled, Subscription, Window, WindowAppearance, div, px,
};
use gpui_component::input::{InputEvent, InputState};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavTab {
    Benchmark,
    Server,
    Link,
    Library,
    Search,
    Runtime,
    Hardware,
    Settings,
}

impl NavTab {
    fn from_shortcut(digit: &str) -> Option<Self> {
        match digit {
            "1" => Some(Self::Benchmark),
            "2" => Some(Self::Server),
            "3" => Some(Self::Link),
            "4" => Some(Self::Library),
            "5" => Some(Self::Search),
            "6" => Some(Self::Runtime),
            "7" => Some(Self::Hardware),
            "8" => Some(Self::Settings),
            _ => None,
        }
    }
}

pub struct BibuApp {
    state: Arc<AppState>,
    focus_handle: FocusHandle,
    last_appearance: Option<WindowAppearance>,

    // Shell navigation & overlay state
    tab: NavTab,
    sidebar_collapsed: bool,
    inspector_open: bool,
    quick_load_open: bool,
    downloads_open: bool,
    downloads_tab: DownloadsTab,
    quick_load_dropdown: QuickLoadDropdown,
    downloads_filter: Entity<InputState>,

    // Core app state
    settings: Option<AppSettings>,
    hw_profile: Option<SystemHardwareProfile>,
    telemetry: Option<TelemetrySnapshot>,
    local_models: Vec<LocalModelEntry>,
    scanning_library: bool,
    loaded_models: Vec<LoadedModelInfo>,
    active_model_id: Option<String>,
    active_remote_model: Option<ActiveRemoteModel>,
    last_loaded_model: Option<LocalModelEntry>,
    is_loading_model: bool,
    runtimes: Vec<InstalledRuntimeRecord>,
    server_status: Option<GatewayStatus>,
    link_status: Option<LinkStatus>,
    link_peers: Vec<RemotePeer>,
    downloads: Vec<DownloadJobState>,
    runtime_target_peer_id: Option<String>,
    search_target_peer_id: Option<String>,
    downloads_target_peer_id: Option<String>,
    remote_downloads: HashMap<String, Vec<DownloadJobState>>,
    sampling: SamplingParams,
    reasoning_effort: ReasoningEffort,
    banner_error: Option<String>,

    // Updater state
    app_version: String,
    update_info: Option<AppUpdateInfo>,
    update_progress: Option<AppUpdateProgress>,
    checking_update: bool,
    installing_update: bool,
    update_error: Option<String>,
    update_banner_dismissed: bool,

    // Child views & modals
    inspector: Entity<InspectorPanel>,
    benchmark_view: Entity<BenchmarkView>,
    server_view: Entity<ServerView>,
    link_view: Entity<LinkView>,
    library_view: Entity<LibraryView>,
    search_view: Entity<SearchView>,
    runtime_view: Entity<RuntimeView>,
    hardware_view: Entity<HardwareView>,
    settings_view: Entity<SettingsView>,
    load_modal: Option<ActiveLoadModal>,
    load_modal_sub: Option<Subscription>,
    pending_remote_configure: Option<(RemotePeer, RemoteModelInspectResponse)>,
    _subscriptions: Vec<Subscription>,
}

type ActiveLoadModal = (
    Entity<LoadConfigModal>,
    LocalModelEntry,
    Option<(RemotePeer, RemoteModelInspectResponse)>,
);

impl Focusable for BibuApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl BibuApp {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        let initial_settings = state.settings.try_read().ok().map(|s| s.clone());
        let initial_sampling = initial_settings
            .as_ref()
            .map(|s| s.default_sampling.clone())
            .unwrap_or_default();
        let app_version = service_core::get_app_version();

        let quick_load_dropdown = QuickLoadDropdown::new(window, cx);
        let downloads_filter = new_input(window, cx, "Filter downloads…");

        let inspector = cx.new(|cx| {
            InspectorPanel::new(
                Arc::clone(&state),
                initial_sampling.clone(),
                ReasoningEffort::Default,
                window,
                cx,
            )
        });
        let benchmark_view = cx.new(|cx| BenchmarkView::new(Arc::clone(&state), window, cx));
        let server_view = cx.new(|cx| ServerView::new(Arc::clone(&state), window, cx));
        let link_view = cx.new(|cx| LinkView::new(Arc::clone(&state), window, cx));
        let library_view = cx.new(|cx| LibraryView::new(Arc::clone(&state), window, cx));
        let search_view = cx.new(|cx| SearchView::new(Arc::clone(&state), window, cx));
        let runtime_view = cx.new(|cx| RuntimeView::new(Arc::clone(&state), window, cx));
        let hardware_view = cx.new(|cx| HardwareView::new(Arc::clone(&state), window, cx));
        let settings_view = cx.new(|cx| SettingsView::new(Arc::clone(&state), window, cx));

        let mut subs = Vec::new();
        subs.push(cx.subscribe_in(
            &quick_load_dropdown.search,
            window,
            |_this, _ent, ev: &InputEvent, _win, cx| {
                if let InputEvent::Change = ev {
                    cx.notify();
                }
            },
        ));
        subs.push(cx.subscribe_in(
            &downloads_filter,
            window,
            |_this, _ent, ev: &InputEvent, _win, cx| {
                if let InputEvent::Change = ev {
                    cx.notify();
                }
            },
        ));

        // Inspector events
        subs.push(
            cx.subscribe(&inspector, |this, _, ev: &InspectorEvent, cx| match ev {
                InspectorEvent::Changed(next) => {
                    this.sampling = next.clone();
                    this.sync_benchmark_view(cx);
                    cx.notify();
                }
                InspectorEvent::PersistDefaults(next) => {
                    this.sampling = next.clone();
                    if let Some(mut s) = this.settings.clone() {
                        s.default_sampling = next.clone();
                        this.save_settings(s, cx);
                    }
                }
                InspectorEvent::ReasoningEffortChanged(eff) => {
                    this.reasoning_effort = *eff;
                    this.sync_benchmark_view(cx);
                    cx.notify();
                }
            }),
        );

        // BenchmarkView events
        subs.push(cx.subscribe(
            &benchmark_view,
            |this, _, ev: &BenchmarkViewEvent, cx| match ev {
                BenchmarkViewEvent::OpenQuickLoad => {
                    this.quick_load_open = true;
                    cx.notify();
                }
            },
        ));

        // ServerView events
        subs.push(
            cx.subscribe(&server_view, |this, _, ev: &ServerViewEvent, cx| match ev {
                ServerViewEvent::ToggleServer(start) => {
                    let st = Arc::clone(&this.state);
                    let start = *start;
                    spawn_tokio(
                        &st.clone(),
                        cx,
                        async move {
                            if start {
                                service_core::start_server(&st).await
                            } else {
                                service_core::stop_server(&st).await
                            }
                        },
                        |this, res, cx| match res {
                            Ok(status) => {
                                this.server_status = Some(status);
                                this.sync_all_views(cx);
                            }
                            Err(e) => {
                                this.banner_error = Some(e);
                                cx.notify();
                            }
                        },
                    );
                }
                ServerViewEvent::SaveSettings(next) => this.save_settings(next.clone(), cx),
                ServerViewEvent::OpenQuickLoad => {
                    this.quick_load_open = true;
                    cx.notify();
                }
                ServerViewEvent::OpenLinkTab => {
                    this.tab = NavTab::Link;
                    cx.notify();
                }
                ServerViewEvent::UnloadModel(id) => this.unload_local_model(id.clone(), cx),
            }),
        );

        // LinkView events
        subs.push(cx.subscribe_in(
            &link_view,
            window,
            |this, _, ev: &LinkViewEvent, window, cx| match ev {
                LinkViewEvent::SaveSettings(next) => this.save_settings(next.clone(), cx),
                LinkViewEvent::RefreshSettings => this.refresh_settings(cx),
                LinkViewEvent::StatusChange(st) => {
                    this.link_status = Some(st.clone());
                    this.sync_all_views(cx);
                }
                LinkViewEvent::PeersChange(peers) => this.sync_link_peers(peers.clone(), cx),
                LinkViewEvent::SelectRemoteModel(peer, model) => {
                    this.select_remote_model(peer.clone(), model.clone(), cx);
                }
                LinkViewEvent::ConfigureRemoteModel(peer, model) => {
                    this.request_remote_configure(peer.clone(), model.clone(), window, cx);
                }
                LinkViewEvent::ManagePeerRuntimes(pid) => {
                    this.runtime_target_peer_id = Some(pid.clone());
                    this.tab = NavTab::Runtime;
                    this.sync_all_views(cx);
                }
                LinkViewEvent::DownloadPeerModels(pid) => {
                    this.search_target_peer_id = Some(pid.clone());
                    this.tab = NavTab::Search;
                    this.sync_all_views(cx);
                }
                LinkViewEvent::OpenPeerDownloads(pid) => {
                    this.downloads_target_peer_id = Some(pid.clone());
                    this.refresh_remote_downloads(pid.clone(), cx);
                    this.downloads_open = true;
                    cx.notify();
                }
                LinkViewEvent::NavigateBenchmark => {
                    this.tab = NavTab::Benchmark;
                    cx.notify();
                }
            },
        ));

        // LibraryView events
        subs.push(cx.subscribe_in(
            &library_view,
            window,
            |this, _, ev: &LibraryViewEvent, window, cx| match ev {
                LibraryViewEvent::Rescan => this.refresh_library(cx),
                LibraryViewEvent::SaveSettings(next) => this.save_settings(next.clone(), cx),
                LibraryViewEvent::ConfigureLoad(model) => {
                    this.open_local_load_modal(model.clone(), window, cx);
                }
            },
        ));

        // SearchView events
        subs.push(
            cx.subscribe(&search_view, |this, _, ev: &SearchViewEvent, cx| match ev {
                SearchViewEvent::SelectPeerId(pid) => {
                    this.search_target_peer_id = pid.clone();
                    this.sync_all_views(cx);
                }
                SearchViewEvent::DownloadStarted => {
                    this.downloads_target_peer_id = None;
                    this.refresh_downloads(cx);
                    this.downloads_open = true;
                    cx.notify();
                }
                SearchViewEvent::RemoteDownloadStarted(pid) => {
                    this.downloads_target_peer_id = Some(pid.clone());
                    this.refresh_remote_downloads(pid.clone(), cx);
                    this.downloads_open = true;
                    cx.notify();
                }
            }),
        );

        // RuntimeView events
        subs.push(cx.subscribe(
            &runtime_view,
            |this, _, ev: &RuntimeViewEvent, cx| match ev {
                RuntimeViewEvent::SelectPeerId(pid) => {
                    this.runtime_target_peer_id = pid.clone();
                    this.sync_all_views(cx);
                }
                RuntimeViewEvent::RefreshInstalled => this.refresh_runtimes(cx),
                RuntimeViewEvent::RefreshPeers => this.refresh_link_peers(cx),
                RuntimeViewEvent::OpenPeerDownloads(pid) => {
                    this.downloads_target_peer_id = Some(pid.clone());
                    this.refresh_remote_downloads(pid.clone(), cx);
                    this.downloads_open = true;
                    cx.notify();
                }
                RuntimeViewEvent::SaveSettings(next) => this.save_settings(next.clone(), cx),
                RuntimeViewEvent::SetActiveRuntime(id) => {
                    let st = Arc::clone(&this.state);
                    let id = id.clone();
                    spawn_tokio(
                        &st.clone(),
                        cx,
                        async move { service_models::set_active_runtime(&st, id).await },
                        |this, res, cx| {
                            if let Ok(s) = res {
                                this.settings = Some(s);
                                this.sync_all_views(cx);
                            }
                        },
                    );
                }
            },
        ));

        // HardwareView events
        subs.push(cx.subscribe(
            &hardware_view,
            |this, _, ev: &HardwareViewEvent, cx| match ev {
                HardwareViewEvent::SaveSettings(next) => this.save_settings(next.clone(), cx),
                HardwareViewEvent::RefreshProfile => {
                    let st = Arc::clone(&this.state);
                    spawn_tokio(
                        &st.clone(),
                        cx,
                        async move {
                            tokio::task::spawn_blocking(move || {
                                service_core::refresh_hardware_profile(&st)
                            })
                            .await
                            .ok()
                            .and_then(Result::ok)
                        },
                        |this, prof, cx| {
                            if let Some(p) = prof {
                                this.hw_profile = Some(p);
                                this.sync_all_views(cx);
                            }
                        },
                    );
                }
            },
        ));

        // SettingsView events
        subs.push(cx.subscribe(
            &settings_view,
            |this, _, ev: &SettingsViewEvent, cx| match ev {
                SettingsViewEvent::SaveSettings(next) => this.save_settings(next.clone(), cx),
                SettingsViewEvent::RescanLibrary => this.refresh_library(cx),
                SettingsViewEvent::CheckUpdate => this.check_app_update(cx),
                SettingsViewEvent::InstallUpdate(info) => {
                    this.install_app_update(info.clone(), cx);
                }
            },
        ));

        let mut app = Self {
            state: Arc::clone(&state),
            focus_handle,
            last_appearance: None,
            tab: NavTab::Benchmark,
            sidebar_collapsed: false,
            inspector_open: true,
            quick_load_open: false,
            downloads_open: false,
            downloads_tab: DownloadsTab::All,
            quick_load_dropdown,
            downloads_filter,
            settings: initial_settings,
            hw_profile: None,
            telemetry: None,
            local_models: Vec::new(),
            scanning_library: false,
            loaded_models: Vec::new(),
            active_model_id: None,
            active_remote_model: None,
            last_loaded_model: None,
            is_loading_model: false,
            runtimes: Vec::new(),
            server_status: None,
            link_status: None,
            link_peers: Vec::new(),
            downloads: Vec::new(),
            runtime_target_peer_id: None,
            search_target_peer_id: None,
            downloads_target_peer_id: None,
            remote_downloads: HashMap::new(),
            sampling: initial_sampling,
            reasoning_effort: ReasoningEffort::Default,
            banner_error: None,
            app_version,
            update_info: None,
            update_progress: None,
            checking_update: false,
            installing_update: false,
            update_error: None,
            update_banner_dismissed: false,
            inspector,
            benchmark_view,
            server_view,
            link_view,
            library_view,
            search_view,
            runtime_view,
            hardware_view,
            settings_view,
            load_modal: None,
            load_modal_sub: None,
            pending_remote_configure: None,
            _subscriptions: subs,
        };

        app.sync_all_views(cx);
        app.hydrate(cx);
        app.subscribe_backend_events(cx);
        app.start_remote_downloads_poller(cx);
        app
    }

    fn hydrate(&mut self, cx: &mut Context<Self>) {
        self.refresh_settings(cx);
        self.refresh_library(cx);
        self.refresh_runtimes(cx);
        self.refresh_downloads(cx);

        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move {
                let hw = service_core::get_hardware_profile(&st).ok();
                let tel = service_core::get_telemetry_snapshot(&st).await.ok();
                let loaded = service_models::list_loaded_models(&st)
                    .await
                    .unwrap_or_default();
                let srv = service_core::get_server_status(&st).await.ok();
                let link_st = service_link::get_link_status(&st).await.ok();
                let peers = service_link::list_link_peers(&st).await.unwrap_or_default();
                (hw, tel, loaded, srv, link_st, peers)
            },
            |this, (hw, tel, loaded, srv, link_st, peers), cx| {
                this.hw_profile = hw;
                this.telemetry = tel;
                this.active_model_id = loaded.first().map(|m| m.model_id.clone());
                this.loaded_models = loaded;
                this.server_status = srv;
                this.link_status = link_st;
                this.sync_link_peers(peers, cx);
                this.sync_all_views(cx);
            },
        );
    }

    fn subscribe_backend_events(&mut self, cx: &mut Context<Self>) {
        let mut rx = self.state.subscribe_events();
        let (tx, mut mpsc_rx) = tokio::sync::mpsc::unbounded_channel::<AppEvent>();
        self.state.rt_handle.spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        if tx.send(ev).is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        cx.spawn(async move |this, cx| {
            while let Some(ev) = mpsc_rx.recv().await {
                let ok = this.update(cx, |app, cx| app.handle_backend_event(ev, cx));
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    fn start_remote_downloads_poller(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(2000))
                    .await;
                let peer_ids: Vec<String> = match this.update(cx, |app, _cx| {
                    let mut ids = HashSet::new();
                    if app.downloads_open
                        && let Some(ref pid) = app.downloads_target_peer_id
                    {
                        ids.insert(pid.clone());
                    }
                    for p in &app.link_peers {
                        if p.online && p.allow_remote_manage && p.active_downloads_count > 0 {
                            ids.insert(p.node_id.clone());
                        }
                    }
                    for (pid, jobs) in &app.remote_downloads {
                        if jobs.iter().any(|j| {
                            matches!(
                                j.status,
                                JobStatus::Downloading | JobStatus::Queued | JobStatus::Verifying
                            )
                        }) && app
                            .link_peers
                            .iter()
                            .any(|p| p.node_id == *pid && p.online && p.allow_remote_manage)
                        {
                            ids.insert(pid.clone());
                        }
                    }
                    ids.into_iter().collect()
                }) {
                    Ok(v) => v,
                    Err(_) => break,
                };
                for pid in peer_ids {
                    let _ = this.update(cx, |app, cx| {
                        app.refresh_remote_downloads(pid, cx);
                    });
                }
            }
        })
        .detach();
    }

    fn handle_backend_event(&mut self, ev: AppEvent, cx: &mut Context<Self>) {
        match ev {
            AppEvent::TelemetryUpdate(snap) => {
                self.telemetry = Some(snap.clone());
                let hw_ev = AppEvent::TelemetryUpdate(snap.clone());
                self.benchmark_view
                    .update(cx, |v, cx| v.handle_event(&hw_ev, cx));
                self.hardware_view.update(cx, |v, cx| {
                    v.sync_data(
                        self.hw_profile.clone(),
                        self.telemetry.clone(),
                        self.settings.clone(),
                        cx,
                    );
                });
                cx.notify();
            }
            AppEvent::LoadedModelsChanged(loaded) => {
                if self.active_model_id.is_none()
                    || !loaded
                        .iter()
                        .any(|m| Some(&m.model_id) == self.active_model_id.as_ref())
                {
                    self.active_model_id = loaded.first().map(|m| m.model_id.clone());
                }
                self.loaded_models = loaded;
                self.sync_all_views(cx);
            }
            AppEvent::ServerLog(entry) => {
                self.server_view.update(cx, |v, cx| v.push_log(entry, cx));
            }
            AppEvent::DownloadProgress(job) => {
                if let Some(existing) = self.downloads.iter_mut().find(|d| d.id == job.id) {
                    *existing = job;
                } else {
                    self.downloads.insert(0, job);
                }
                self.runtime_view.update(cx, |v, cx| {
                    v.sync_data(
                        self.runtimes.clone(),
                        self.downloads.clone(),
                        self.settings.clone(),
                        self.hw_profile.clone(),
                        self.link_peers.clone(),
                        self.runtime_target_peer_id.clone(),
                        cx,
                    );
                });
                cx.notify();
            }
            AppEvent::LinkStatusChanged(st) => {
                self.link_status = Some(st);
                self.sync_all_views(cx);
            }
            AppEvent::LinkPeersChanged(peers) => {
                self.sync_link_peers(peers, cx);
            }
            AppEvent::ServerStatusChanged(status) => {
                self.server_status = Some(status);
                self.sync_all_views(cx);
            }
            AppEvent::AppUpdateAvailable(info) => {
                self.update_info = Some(info);
                self.update_banner_dismissed = false;
                cx.notify();
            }
            AppEvent::AppUpdateProgress(prog) => {
                self.update_progress = Some(prog);
                cx.notify();
            }
            AppEvent::AppUpdateError(err) => {
                self.update_error = Some(err);
                self.installing_update = false;
                cx.notify();
            }
            AppEvent::BenchStreamChunk(_) | AppEvent::PlaygroundStreamChunk(_) => {
                self.benchmark_view
                    .update(cx, |v, cx| v.handle_event(&ev, cx));
            }
            AppEvent::RuntimeInstallProgress(_) => {}
            AppEvent::WakeMainWindow => {
                cx.activate(true);
            }
            AppEvent::UnloadAllRequested => {
                let st = Arc::clone(&self.state);
                spawn_tokio(
                    &st.clone(),
                    cx,
                    async move {
                        st.supervisor.unload_all().await;
                        st.link.notify_peers_state_changed();
                    },
                    |this, _, cx| {
                        this.loaded_models.clear();
                        this.active_model_id = None;
                        this.sync_all_views(cx);
                    },
                );
            }
        }
    }

    fn refresh_settings(&mut self, cx: &mut Context<Self>) {
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_core::get_settings(&st).await.ok() },
            |this, res, cx| {
                if let Some(s) = res {
                    this.settings = Some(s);
                    this.sync_all_views(cx);
                }
            },
        );
    }

    fn save_settings(&mut self, next: AppSettings, cx: &mut Context<Self>) {
        self.settings = Some(next.clone());
        self.sync_all_views(cx);
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_core::save_settings(&st, next).await },
            |this, res, cx| match res {
                Ok(saved) => {
                    this.settings = Some(saved);
                    this.sync_all_views(cx);
                }
                Err(e) => {
                    this.banner_error = Some(e);
                    cx.notify();
                }
            },
        );
    }

    fn refresh_library(&mut self, cx: &mut Context<Self>) {
        self.scanning_library = true;
        self.sync_all_views(cx);
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_models::scan_local_library(&st).await },
            |this, res, cx| {
                this.scanning_library = false;
                if let Ok(models) = res {
                    this.local_models = models;
                }
                this.sync_all_views(cx);
            },
        );
    }

    fn refresh_runtimes(&mut self, cx: &mut Context<Self>) {
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_models::list_installed_runtimes(&st).unwrap_or_default() },
            |this, runtimes, cx| {
                this.runtimes = runtimes;
                this.sync_all_views(cx);
            },
        );
    }

    fn refresh_downloads(&mut self, cx: &mut Context<Self>) {
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move {
                service_models::list_downloads(&st)
                    .await
                    .unwrap_or_default()
            },
            |this, jobs, cx| {
                this.downloads = jobs;
                cx.notify();
            },
        );
    }

    fn refresh_link_peers(&mut self, cx: &mut Context<Self>) {
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move {
                service_link::refresh_link_peers(&st)
                    .await
                    .unwrap_or_default()
            },
            |this, peers, cx| {
                this.sync_link_peers(peers, cx);
            },
        );
    }

    fn refresh_remote_downloads(&mut self, peer_id: String, cx: &mut Context<Self>) {
        let st = Arc::clone(&self.state);
        let pid_ret = peer_id.clone();
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_link::remote_list_downloads(&st, peer_id).await },
            |this, res, cx| {
                if let Ok(list) = res {
                    let prev_active: HashSet<String> = this
                        .remote_downloads
                        .get(&pid_ret)
                        .map(|jobs| {
                            jobs.iter()
                                .filter(|j| {
                                    matches!(
                                        j.status,
                                        JobStatus::Downloading
                                            | JobStatus::Queued
                                            | JobStatus::Verifying
                                    )
                                })
                                .map(|j| j.id.clone())
                                .collect()
                        })
                        .unwrap_or_default();
                    let completed_any = list
                        .iter()
                        .any(|j| j.status == JobStatus::Completed && prev_active.contains(&j.id));
                    this.remote_downloads.insert(pid_ret, list);
                    if completed_any {
                        this.refresh_link_peers(cx);
                    }
                    cx.notify();
                }
            },
        );
    }

    fn sync_link_peers(&mut self, peers: Vec<RemotePeer>, cx: &mut Context<Self>) {
        if let Some(ref cur) = self.active_remote_model {
            let next_active = peers
                .iter()
                .find(|p| p.node_id == cur.peer.node_id && p.online && p.expose_local_models)
                .and_then(|peer| {
                    peer.loaded_models
                        .iter()
                        .find(|m| m.id == cur.model.id)
                        .map(|model| ActiveRemoteModel {
                            peer: peer.clone(),
                            model: model.clone(),
                        })
                });
            self.active_remote_model = next_active;
        }
        self.link_peers = peers;
        self.sync_all_views(cx);
    }

    fn check_app_update(&mut self, cx: &mut Context<Self>) {
        self.checking_update = true;
        self.update_error = None;
        cx.notify();
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_core::check_app_update(&st).await },
            |this, res, cx| {
                this.checking_update = false;
                match res {
                    Ok(info) => {
                        this.update_info = Some(info);
                        this.update_banner_dismissed = false;
                    }
                    Err(e) => {
                        this.update_error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn install_app_update(&mut self, info: AppUpdateInfo, cx: &mut Context<Self>) {
        self.installing_update = true;
        self.update_error = None;
        cx.notify();
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_core::install_app_update(&st, info).await },
            |this, res, cx| {
                if let Err(e) = res {
                    this.installing_update = false;
                    this.update_error = Some(e);
                    cx.notify();
                }
            },
        );
    }

    fn unload_local_model(&mut self, model_id: String, cx: &mut Context<Self>) {
        let st = Arc::clone(&self.state);
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_models::unload_model_cmd(&st, model_id).await },
            |this, res, cx| {
                if let Err(e) = res {
                    this.banner_error = Some(e);
                    cx.notify();
                }
            },
        );
    }

    fn select_remote_model(
        &mut self,
        peer: RemotePeer,
        model: RemoteModelSummary,
        cx: &mut Context<Self>,
    ) {
        self.active_remote_model = Some(ActiveRemoteModel { peer, model });
        self.quick_load_open = false;
        self.sync_all_views(cx);
    }

    fn remote_unload_model(
        &mut self,
        peer: RemotePeer,
        model: RemoteModelSummary,
        cx: &mut Context<Self>,
    ) {
        let st = Arc::clone(&self.state);
        let peer_id = peer.node_id;
        let model_id = model.id;
        spawn_tokio(
            &st.clone(),
            cx,
            async move { service_link::remote_unload_model(&st, peer_id, model_id).await },
            |this, res, cx| match res {
                Ok(_) => this.refresh_link_peers(cx),
                Err(e) => {
                    this.banner_error = Some(e);
                    cx.notify();
                }
            },
        );
    }

    fn open_local_load_modal(
        &mut self,
        model: LocalModelEntry,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(settings) = self.settings.clone() else {
            return;
        };
        self.quick_load_open = false;
        let cpu_cores = self
            .hw_profile
            .as_ref()
            .map(|p| p.cpu.logical_cores)
            .unwrap_or(8);
        let state = Arc::clone(&self.state);
        let local_models = self.local_models.clone();
        let runtimes = self.runtimes.clone();
        let hw = self.hw_profile.clone();
        let model_clone = model.clone();
        let modal = cx.new(|cx| {
            LoadConfigModal::new(
                state,
                model_clone,
                local_models,
                runtimes,
                settings,
                cpu_cores,
                hw,
                None,
                window,
                cx,
            )
        });
        let sub = cx.subscribe(&modal, |this, _, ev: &LoadConfigModalEvent, cx| match ev {
            LoadConfigModalEvent::Cancel => {
                this.load_modal = None;
                this.load_modal_sub = None;
                cx.notify();
            }
            LoadConfigModalEvent::ConfirmLoad {
                config,
                remember,
                force_override,
            } => {
                if let Some((_, m, remote)) = this.load_modal.take() {
                    this.load_modal_sub = None;
                    if let Some((peer, inspect)) = remote {
                        this.execute_remote_load(
                            peer,
                            inspect.model,
                            config.clone(),
                            *remember,
                            *force_override,
                            cx,
                        );
                    } else {
                        this.execute_local_load(m, config.clone(), *remember, *force_override, cx);
                    }
                }
            }
        });
        self.load_modal = Some((modal, model, None));
        self.load_modal_sub = Some(sub);
        cx.notify();
    }

    fn request_remote_configure(
        &mut self,
        peer: RemotePeer,
        model: RemoteModelSummary,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.quick_load_open = false;
        let st = Arc::clone(&self.state);
        let peer_id = peer.node_id.clone();
        let model_id = model.id.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let rt = st.rt_handle.clone();
        rt.spawn(async move {
            let res = service_link::remote_inspect_model(&st, peer_id, model_id).await;
            let _ = tx.send(res);
        });
        cx.spawn(async move |this, cx| {
            if let Ok(res) = rx.await {
                match res {
                    Ok(inspect) => {
                        let _ = this.update(cx, |app, cx| {
                            app.pending_remote_modal(peer, inspect, cx);
                        });
                    }
                    Err(e) => {
                        let _ = this.update(cx, |app, cx| {
                            app.banner_error = Some(e);
                            cx.notify();
                        });
                    }
                }
            }
        })
        .detach();
    }

    fn pending_remote_modal(
        &mut self,
        peer: RemotePeer,
        inspect: RemoteModelInspectResponse,
        cx: &mut Context<Self>,
    ) {
        self.banner_error = None;
        self.pending_remote_configure = Some((peer, inspect));
        cx.notify();
    }

    fn open_remote_load_modal(
        &mut self,
        peer: RemotePeer,
        inspect: RemoteModelInspectResponse,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(settings) = self.settings.clone() else {
            return;
        };
        let model = inspect.model.clone();
        let cpu_cores = inspect.cpu_logical_cores as usize;
        let state = Arc::clone(&self.state);
        let local_models = self.local_models.clone();
        let runtimes = self.runtimes.clone();
        let model_clone = model.clone();
        let remote_target = crate::components::load_config_modal::RemoteLoadTarget {
            peer: peer.clone(),
            inspect: inspect.clone(),
        };
        let modal = cx.new(|cx| {
            LoadConfigModal::new(
                state,
                model_clone,
                local_models,
                runtimes,
                settings,
                cpu_cores,
                None,
                Some(remote_target),
                window,
                cx,
            )
        });
        let sub = cx.subscribe(&modal, |this, _, ev: &LoadConfigModalEvent, cx| match ev {
            LoadConfigModalEvent::Cancel => {
                this.load_modal = None;
                this.load_modal_sub = None;
                cx.notify();
            }
            LoadConfigModalEvent::ConfirmLoad {
                config,
                remember,
                force_override,
            } => {
                if let Some((_, m, remote)) = this.load_modal.take() {
                    this.load_modal_sub = None;
                    if let Some((peer, inspect)) = remote {
                        this.execute_remote_load(
                            peer,
                            inspect.model,
                            config.clone(),
                            *remember,
                            *force_override,
                            cx,
                        );
                    } else {
                        this.execute_local_load(m, config.clone(), *remember, *force_override, cx);
                    }
                }
            }
        });
        self.load_modal = Some((modal, model, Some((peer, inspect))));
        self.load_modal_sub = Some(sub);
    }

    fn execute_local_load(
        &mut self,
        model: LocalModelEntry,
        config: LoadConfig,
        remember: bool,
        force_override: bool,
        cx: &mut Context<Self>,
    ) {
        self.is_loading_model = true;
        self.banner_error = None;
        self.last_loaded_model = Some(model.clone());
        cx.notify();
        let st = Arc::clone(&self.state);
        let model_id = model.id;
        let display_name = model.display_name;
        spawn_tokio(
            &st.clone(),
            cx,
            async move {
                service_models::load_model_cmd(
                    &st,
                    model_id,
                    display_name,
                    config,
                    remember,
                    Some(force_override),
                )
                .await
            },
            |this, res, cx| {
                this.is_loading_model = false;
                match res {
                    Ok(info) => {
                        this.active_model_id = Some(info.model_id);
                        this.active_remote_model = None;
                        this.tab = NavTab::Benchmark;
                    }
                    Err(e) => {
                        this.banner_error = Some(e);
                    }
                }
                this.sync_all_views(cx);
            },
        );
    }

    fn execute_remote_load(
        &mut self,
        peer: RemotePeer,
        model: LocalModelEntry,
        config: LoadConfig,
        remember: bool,
        force_override: bool,
        cx: &mut Context<Self>,
    ) {
        self.is_loading_model = true;
        self.banner_error = None;
        cx.notify();
        let st = Arc::clone(&self.state);
        let peer_id = peer.node_id.clone();
        let model_id = model.id;
        spawn_tokio(
            &st.clone(),
            cx,
            async move {
                service_link::remote_load_model(
                    &st,
                    peer_id,
                    model_id,
                    Some(config),
                    Some(remember),
                    Some(force_override),
                )
                .await
            },
            |this, res, cx| {
                this.is_loading_model = false;
                match res {
                    Ok(_) => {
                        this.refresh_link_peers(cx);
                    }
                    Err(e) => {
                        this.banner_error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn sync_benchmark_view(&mut self, cx: &mut Context<Self>) {
        let active_loaded = if self.active_remote_model.is_some() {
            None
        } else {
            self.loaded_models
                .iter()
                .find(|m| Some(&m.model_id) == self.active_model_id.as_ref())
                .or_else(|| self.loaded_models.first())
                .cloned()
        };
        self.benchmark_view.update(cx, |v, cx| {
            v.sync_context(
                active_loaded,
                self.active_remote_model.clone(),
                self.local_models.clone(),
                self.runtimes.clone(),
                self.settings.clone(),
                self.sampling.clone(),
                self.reasoning_effort,
                cx,
            );
        });
    }

    fn sync_all_views(&mut self, cx: &mut Context<Self>) {
        self.sync_benchmark_view(cx);
        self.server_view.update(cx, |v, cx| {
            v.sync_data(
                self.server_status.clone(),
                self.settings.clone(),
                self.loaded_models.clone(),
                self.local_models.clone(),
                self.link_status.clone(),
                self.link_peers.clone(),
                cx,
            );
        });
        let gw_port = self
            .server_status
            .as_ref()
            .map(|s| s.config.port)
            .or_else(|| self.settings.as_ref().map(|s| s.server.port))
            .unwrap_or(1234);
        self.link_view.update(cx, |v, cx| {
            v.sync_data(
                self.link_status.clone(),
                self.link_peers.clone(),
                self.settings.clone(),
                self.active_remote_model.clone(),
                gw_port,
                cx,
            );
        });
        self.library_view.update(cx, |v, cx| {
            v.sync_data(
                self.local_models.clone(),
                self.loaded_models.clone(),
                self.settings.clone(),
                self.scanning_library,
                cx,
            );
        });
        self.search_view.update(cx, |v, cx| {
            v.sync_data(
                self.hw_profile.clone(),
                self.link_peers.clone(),
                self.search_target_peer_id.clone(),
                cx,
            );
        });
        self.runtime_view.update(cx, |v, cx| {
            v.sync_data(
                self.runtimes.clone(),
                self.downloads.clone(),
                self.settings.clone(),
                self.hw_profile.clone(),
                self.link_peers.clone(),
                self.runtime_target_peer_id.clone(),
                cx,
            );
        });
        self.hardware_view.update(cx, |v, cx| {
            v.sync_data(
                self.hw_profile.clone(),
                self.telemetry.clone(),
                self.settings.clone(),
                cx,
            );
        });
        cx.notify();
    }

    fn handle_key_down(&mut self, ev: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let key = ev.keystroke.key.as_str();
        let ctrl = ev.keystroke.modifiers.control;
        let shift = ev.keystroke.modifiers.shift;
        if key == "escape" {
            if self.load_modal.is_some() {
                self.load_modal = None;
                self.load_modal_sub = None;
                cx.notify();
            } else if self.downloads_open {
                self.downloads_open = false;
                cx.notify();
            } else if self.quick_load_open {
                self.quick_load_open = false;
                self.quick_load_dropdown.clear_filter(window, cx);
                cx.notify();
            }
            return;
        }
        if ctrl {
            if !shift && key.eq_ignore_ascii_case("l") {
                self.quick_load_open = !self.quick_load_open;
                if self.quick_load_open {
                    self.downloads_open = false;
                    self.quick_load_dropdown.focus_search(window, cx);
                } else {
                    self.quick_load_dropdown.clear_filter(window, cx);
                }
                cx.notify();
            } else if !shift && key.eq_ignore_ascii_case("r") {
                if let Some(m) = self.last_loaded_model.clone()
                    && !self.is_loading_model
                {
                    self.open_local_load_modal(m, window, cx);
                }
            } else if shift && key.eq_ignore_ascii_case("r") {
                self.tab = NavTab::Runtime;
                cx.notify();
            } else if shift && key.eq_ignore_ascii_case("h") {
                self.tab = NavTab::Hardware;
                cx.notify();
            } else if key == "," {
                self.tab = NavTab::Settings;
                cx.notify();
            } else if let Some(target) = NavTab::from_shortcut(key) {
                self.tab = target;
                cx.notify();
            }
        }
    }

    fn render_sidebar(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let w = if self.sidebar_collapsed {
            px(56.)
        } else {
            px(216.)
        };

        let link_state = self.link_status.as_ref().map(|s| s.state);
        let primary_items: [(NavTab, &str, &str, Option<gpui::Hsla>); 5] = [
            (NavTab::Benchmark, "gauge", "Benchmark", None),
            (NavTab::Server, "server", "Model Server", None),
            (
                NavTab::Link,
                "link-2",
                "Link",
                match link_state {
                    Some(LinkConnectionState::Connected) => Some(theme.signal_green_fill),
                    Some(LinkConnectionState::NeedsLogin) => Some(theme.signal_amber_fill),
                    _ => None,
                },
            ),
            (NavTab::Library, "library", "Library", None),
            (NavTab::Search, "search", "Model Search", None),
        ];

        let system_items: [(NavTab, &str, &str, Option<&str>); 3] = [
            (NavTab::Runtime, "activity", "Runtime", Some("⌃⇧R")),
            (NavTab::Hardware, "cpu", "Hardware", Some("⌃⇧H")),
            (NavTab::Settings, "settings", "Settings", None),
        ];

        let mut nav = div()
            .w(w)
            .flex_shrink_0()
            .bg(theme.bg_sidebar)
            .border_r_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .py(px(12.))
            .px(px(10.))
            .gap(px(2.));

        if !self.sidebar_collapsed {
            nav = nav.child(
                div()
                    .px(px(10.))
                    .pb(px(6.))
                    .text_size(px(11.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_tertiary)
                    .child("WORKSPACE"),
            );
        }

        for (target, icon, label, dot_color) in primary_items {
            let active = self.tab == target;
            let hover_bg = theme.bg_control;
            let hover_fg = theme.label_primary;
            let fg = if active {
                theme.accent_text
            } else {
                theme.label_secondary
            };
            let mut row = div()
                .id(SharedString::from(format!("nav-{label}")))
                .w_full()
                .h(px(32.))
                .px(px(10.))
                .rounded(px(8.))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .text_size(px(13.))
                .cursor_pointer()
                .bg(if active {
                    theme.accent_soft
                } else {
                    gpui::transparent_black()
                })
                .text_color(fg)
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .hover(move |s| {
                    if active {
                        s
                    } else {
                        s.bg(hover_bg).text_color(hover_fg)
                    }
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.tab = target;
                    cx.notify();
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.))
                        .min_w(px(0.))
                        .child(icon_svg(icon, px(16.), fg))
                        .children((!self.sidebar_collapsed).then(|| div().truncate().child(label))),
                );
            if !self.sidebar_collapsed
                && let Some(color) = dot_color
            {
                row = row.child(status_dot(color, px(8.)).flex_shrink_0());
            }
            nav = nav.child(row);
        }

        let mut sys_section = div()
            .mt(px(16.))
            .pt(px(12.))
            .border_t_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(2.));
        if !self.sidebar_collapsed {
            sys_section = sys_section.child(
                div()
                    .px(px(10.))
                    .pb(px(6.))
                    .text_size(px(11.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_tertiary)
                    .child("SYSTEM"),
            );
        }
        for (target, icon, label, shortcut) in system_items {
            let active = self.tab == target;
            let hover_bg = theme.bg_control;
            let hover_fg = theme.label_primary;
            let fg = if active {
                theme.accent_text
            } else {
                theme.label_secondary
            };
            let mut row = div()
                .id(SharedString::from(format!("nav-{label}")))
                .w_full()
                .h(px(32.))
                .px(px(10.))
                .rounded(px(8.))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .text_size(px(13.))
                .cursor_pointer()
                .bg(if active {
                    theme.accent_soft
                } else {
                    gpui::transparent_black()
                })
                .text_color(fg)
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .hover(move |s| {
                    if active {
                        s
                    } else {
                        s.bg(hover_bg).text_color(hover_fg)
                    }
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.tab = target;
                    cx.notify();
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.))
                        .min_w(px(0.))
                        .child(icon_svg(icon, px(16.), fg))
                        .children((!self.sidebar_collapsed).then(|| div().truncate().child(label))),
                );
            if !self.sidebar_collapsed
                && let Some(sc) = shortcut
            {
                row = row.child(
                    div()
                        .font_family(mono_font())
                        .text_size(px(10.))
                        .text_color(if active {
                            theme.accent_text
                        } else {
                            theme.label_tertiary
                        })
                        .child(sc),
                );
            }
            sys_section = sys_section.child(row);
        }

        nav.child(sys_section)
    }

    fn render_footer(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let port = self
            .server_status
            .as_ref()
            .map(|s| s.config.port)
            .or_else(|| self.settings.as_ref().map(|s| s.server.port))
            .unwrap_or(1234);
        let srv_running = self.server_status.as_ref().is_some_and(|s| s.running);
        let online_peers = self.link_peers.iter().filter(|p| p.online).count();
        let link_state = self.link_status.as_ref().map(|s| s.state);
        let link_active = link_state == Some(LinkConnectionState::Connected) || online_peers > 0;
        let runtime_tag = self
            .settings
            .as_ref()
            .and_then(|s| s.active_runtime_id.as_ref())
            .and_then(|id| self.runtimes.iter().find(|r| &r.id == id))
            .or_else(|| self.runtimes.first())
            .map(|r| r.tag.clone())
            .unwrap_or_else(|| "None installed".to_string());

        let tel = self.telemetry.as_ref();
        let vram_used = tel.map(|t| t.vram_used_bytes).unwrap_or(0);
        let vram_total = tel.map(|t| t.vram_total_bytes).unwrap_or(0);
        let shared = tel.map(|t| t.shared_gpu_mem_used_bytes).unwrap_or(0);
        let spillover = tel.is_some_and(|t| t.wddm_spillover_warning);
        let ram_used = tel.map(|t| t.ram_used_bytes).unwrap_or(0);
        let ram_total = tel.map(|t| t.ram_total_bytes).unwrap_or(0);
        let cpu = tel.map(|t| t.cpu_utilization_pct).unwrap_or(0.0);
        let temp = tel.and_then(|t| t.gpu_temp_celsius);

        let update_available = self
            .update_info
            .as_ref()
            .is_some_and(|u| u.update_available);
        let mut right = div()
            .flex()
            .items_center()
            .gap(px(12.))
            .child(
                div()
                    .id("footer-vram")
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.tab = NavTab::Hardware;
                        cx.notify();
                    }))
                    .child("VRAM ")
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.signal_green)
                            .child(format_bytes(vram_used)),
                    )
                    .child(format!("/{}", format_bytes(vram_total)))
                    .children((shared > 0).then(|| {
                        div()
                            .ml(px(6.))
                            .text_color(if spillover {
                                theme.signal_red
                            } else {
                                theme.label_tertiary
                            })
                            .child(format!("({} shared)", format_bytes(shared)))
                    })),
            )
            .child(div().text_color(theme.border_strong).child("|"))
            .child(
                div()
                    .flex()
                    .items_center()
                    .child("RAM ")
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.accent_text)
                            .child(format_bytes(ram_used)),
                    )
                    .child(format!("/{}", format_bytes(ram_total))),
            )
            .child(div().text_color(theme.border_strong).child("|"))
            .child(format!("CPU {cpu:.0}%"));
        if let Some(c) = temp {
            right = right
                .child(div().text_color(theme.border_strong).child("|"))
                .child(format!("{c}°C"));
        }

        div()
            .h(px(28.))
            .flex_shrink_0()
            .bg(theme.bg_sidebar)
            .border_t_1()
            .border_color(theme.border_hairline)
            .px(px(14.))
            .flex()
            .items_center()
            .justify_between()
            .font_family(mono_font())
            .text_size(px(11.))
            .text_color(theme.label_secondary)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(12.))
                    .child(
                        div()
                            .id("footer-server")
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.tab = NavTab::Server;
                                cx.notify();
                            }))
                            .child(status_dot(
                                if srv_running {
                                    theme.signal_green_fill
                                } else {
                                    theme.label_quaternary
                                },
                                px(8.),
                            ))
                            .child(format!("Server :{port}")),
                    )
                    .child(div().text_color(theme.border_strong).child("|"))
                    .child(
                        div()
                            .id("footer-link")
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.tab = NavTab::Link;
                                cx.notify();
                            }))
                            .child(status_dot(
                                if link_active {
                                    theme.signal_green_fill
                                } else if link_state == Some(LinkConnectionState::NeedsLogin) {
                                    theme.signal_amber_fill
                                } else {
                                    theme.label_quaternary
                                },
                                px(8.),
                            ))
                            .child(if link_active {
                                format!(
                                    "Link: {} peer{}",
                                    online_peers,
                                    if online_peers == 1 { "" } else { "s" }
                                )
                            } else if link_state == Some(LinkConnectionState::NeedsLogin) {
                                "Link: Sign in".to_string()
                            } else {
                                "Link: Off".to_string()
                            }),
                    )
                    .child(div().text_color(theme.border_strong).child("|"))
                    .child(
                        div()
                            .id("footer-runtime")
                            .cursor_pointer()
                            .truncate()
                            .max_w(px(200.))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.tab = NavTab::Runtime;
                                cx.notify();
                            }))
                            .child(format!("Runtime: {runtime_tag}")),
                    )
                    .child(div().text_color(theme.border_strong).child("|"))
                    .child(
                        div()
                            .id("footer-version")
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.tab = NavTab::Settings;
                                cx.notify();
                            }))
                            .child(format!("v{}", self.app_version))
                            .children(update_available.then(|| status_dot(theme.accent, px(6.)))),
                    ),
            )
            .child(right)
    }
}

impl Render for BibuApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let appearance = window.appearance();
        if self.last_appearance != Some(appearance) {
            self.last_appearance = Some(appearance);
            sync_gpui_component_theme(appearance, cx);
        }
        if let Some((peer, inspect)) = self.pending_remote_configure.take() {
            self.open_remote_load_modal(peer, inspect, window, cx);
        }

        let theme = BibuTheme::for_appearance(appearance);

        // Push latest updater/settings slice to SettingsView before rendering it
        if self.tab == NavTab::Settings {
            self.settings_view.update(cx, |v, cx| {
                v.sync_data(
                    self.settings.clone(),
                    self.app_version.clone(),
                    self.update_info.clone(),
                    self.update_progress.clone(),
                    self.checking_update,
                    self.installing_update,
                    self.update_error.clone(),
                    window,
                    cx,
                );
            });
        }

        let focused = window.is_window_active();
        let maximized = window.is_maximized();
        let remote_active_dl: usize = self
            .link_peers
            .iter()
            .filter(|p| p.online && p.allow_remote_manage)
            .map(|p| p.active_downloads_count)
            .sum();

        let this_ent = cx.entity().clone();
        let this_ent2 = cx.entity().clone();
        let this_ent3 = cx.entity().clone();
        let this_ent4 = cx.entity().clone();
        let this_ent5 = cx.entity().clone();
        let this_ent6 = cx.entity().clone();
        let this_ent7 = cx.entity().clone();
        let this_ent8 = cx.entity().clone();
        let this_ent9 = cx.entity().clone();
        let this_ent10 = cx.entity().clone();
        let this_ent11 = cx.entity().clone();
        let this_ent12 = cx.entity().clone();
        let this_ent13 = cx.entity().clone();
        let state_close = Arc::clone(&self.state);

        let top_bar_props = TopBarProps {
            app_version: Some(env!("CARGO_PKG_VERSION")),
            loaded_models: &self.loaded_models,
            active_model_id: self.active_model_id.as_deref(),
            active_remote_model: self.active_remote_model.as_ref(),
            local_models: &self.local_models,
            link_status: self.link_status.as_ref(),
            link_peers: &self.link_peers,
            downloads: &self.downloads,
            remote_active_downloads_count: remote_active_dl,
            is_loading_model: self.is_loading_model,
            quick_load_open: self.quick_load_open,
            downloads_open: self.downloads_open,
            sidebar_collapsed: self.sidebar_collapsed,
            inspector_open: self.inspector_open,
            can_reload_last: self.last_loaded_model.is_some(),
            window_focused: focused,
            window_maximized: maximized,
            on_toggle_sidebar: Arc::new(move |_, cx| {
                this_ent.update(cx, |a, cx| {
                    a.sidebar_collapsed = !a.sidebar_collapsed;
                    cx.notify();
                });
            }),
            on_toggle_quick_load: Arc::new(move |window, cx| {
                this_ent2.update(cx, |a, cx| {
                    a.quick_load_open = !a.quick_load_open;
                    if a.quick_load_open {
                        a.downloads_open = false;
                        a.quick_load_dropdown.focus_search(window, cx);
                    } else {
                        a.quick_load_dropdown.clear_filter(window, cx);
                    }
                    cx.notify();
                });
            }),
            on_toggle_downloads: Arc::new(move |_, cx| {
                this_ent3.update(cx, |a, cx| {
                    a.downloads_open = !a.downloads_open;
                    if a.downloads_open {
                        a.refresh_downloads(cx);
                    }
                    cx.notify();
                });
            }),
            on_toggle_inspector: Arc::new(move |_, cx| {
                this_ent4.update(cx, |a, cx| {
                    a.inspector_open = !a.inspector_open;
                    cx.notify();
                });
            }),
            on_select_active_model: Arc::new(move |id, _, cx| {
                this_ent5.update(cx, |a, cx| {
                    a.active_model_id = Some(id);
                    a.active_remote_model = None;
                    a.quick_load_open = false;
                    a.sync_all_views(cx);
                });
            }),
            on_select_remote_model: Arc::new(move |peer, model, _, cx| {
                this_ent6.update(cx, |a, cx| a.select_remote_model(peer, model, cx));
            }),
            on_remote_load_model: Arc::new(move |peer, model, window, cx| {
                this_ent7.update(cx, |a, cx| {
                    a.request_remote_configure(peer, model, window, cx)
                });
            }),
            on_configure_remote_model: Arc::new(move |peer, model, window, cx| {
                this_ent8.update(cx, |a, cx| {
                    a.request_remote_configure(peer, model, window, cx)
                });
            }),
            on_remote_unload_model: Arc::new(move |peer, model, _, cx| {
                this_ent9.update(cx, |a, cx| a.remote_unload_model(peer, model, cx));
            }),
            on_configure_model: Arc::new(move |model, window, cx| {
                this_ent10.update(cx, |a, cx| a.open_local_load_modal(model, window, cx));
            }),
            on_unload_model: Arc::new(move |id, _, cx| {
                this_ent11.update(cx, |a, cx| a.unload_local_model(id, cx));
            }),
            on_reload_last: Arc::new(move |window, cx| {
                this_ent12.update(cx, |a, cx| {
                    if let Some(m) = a.last_loaded_model.clone() {
                        a.open_local_load_modal(m, window, cx);
                    }
                });
            }),
            on_open_link_tab: Arc::new(move |_, cx| {
                this_ent13.update(cx, |a, cx| {
                    a.tab = NavTab::Link;
                    a.quick_load_open = false;
                    cx.notify();
                });
            }),
            on_minimize: Arc::new(|win, _| win.minimize_window()),
            on_toggle_maximize: Arc::new(|win, _| win.zoom_window()),
            on_close: Arc::new(move |win, cx| {
                let minimize = state_close
                    .settings
                    .try_read()
                    .map(|s| s.minimize_to_tray)
                    .unwrap_or(true);
                if minimize {
                    state_close.window_open.store(false, Ordering::Release);
                    win.remove_window();
                    crate::tray::trim_working_set();
                } else {
                    state_close.allow_exit.store(true, Ordering::Release);
                    let st = Arc::clone(&state_close);
                    let rt = st.rt_handle.clone();
                    rt.spawn(async move {
                        let cfg = st.settings.read().await.link.clone();
                        st.link.disconnect(&cfg).await;
                        st.gateway.stop().await;
                        st.supervisor.unload_all().await;
                    });
                    cx.quit();
                }
            }),
        };
        let top_bar_el = render_top_bar(&theme, &top_bar_props, &self.quick_load_dropdown, cx);

        let main_view: gpui::AnyElement = match self.tab {
            NavTab::Benchmark => self.benchmark_view.clone().into_any_element(),
            NavTab::Server => self.server_view.clone().into_any_element(),
            NavTab::Link => self.link_view.clone().into_any_element(),
            NavTab::Library => self.library_view.clone().into_any_element(),
            NavTab::Search => self.search_view.clone().into_any_element(),
            NavTab::Runtime => self.runtime_view.clone().into_any_element(),
            NavTab::Hardware => self.hardware_view.clone().into_any_element(),
            NavTab::Settings => self.settings_view.clone().into_any_element(),
        };

        let mut root = div()
            .id("bibulm-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(|this, ev, win, cx| this.handle_key_down(ev, win, cx)))
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .overflow_hidden()
            .bg(theme.bg_canvas)
            .text_color(theme.label_primary)
            .child(top_bar_el);

        // Update banner
        if let Some(ref info) = self.update_info
            && info.update_available
            && !self.update_banner_dismissed
        {
            let info_upd = info.clone();
            let mut banner_actions = div().flex().items_center().gap(px(8.)).flex_shrink_0();
            if info.asset_url.is_some() {
                banner_actions = banner_actions.child(
                    btn_primary(
                        &theme,
                        "banner-update-now",
                        if self.installing_update {
                            "Updating…"
                        } else {
                            "Update & Restart"
                        },
                        self.installing_update,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.install_app_update(info_upd.clone(), cx);
                    })),
                );
            }
            banner_actions = banner_actions.child(
                btn_secondary(&theme, "banner-update-details", "Details", false).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.tab = NavTab::Settings;
                        cx.notify();
                    }),
                ),
            );
            if !self.installing_update {
                banner_actions = banner_actions.child(
                    btn_ghost(&theme, "banner-update-dismiss")
                        .child(icon_svg("x", px(14.), theme.label_secondary))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.update_banner_dismissed = true;
                            cx.notify();
                        })),
                );
            }
            root = root.child(
                div()
                    .px(px(16.))
                    .py(px(8.))
                    .bg(theme.accent_soft)
                    .border_b_1()
                    .border_color(theme.accent_border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .text_size(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.))
                            .min_w(px(0.))
                            .child(icon_svg("arrow-down-to-line", px(15.), theme.accent_text))
                            .child(format!(
                                "BibuLM v{} is available (current v{}).",
                                info.latest_version, info.current_version
                            )),
                    )
                    .child(banner_actions),
            );
        }

        // Global error banner
        if let Some(ref err) = self.banner_error {
            root = root.child(
                div()
                    .px(px(16.))
                    .py(px(8.))
                    .bg(theme.signal_red_soft)
                    .border_b_1()
                    .border_color(theme.signal_red_border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .text_size(px(12.))
                    .text_color(theme.signal_red)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .min_w(px(0.))
                            .child(icon_svg("alert-triangle", px(15.), theme.signal_red))
                            .child(div().truncate().child(err.clone())),
                    )
                    .child(
                        btn_ghost(&theme, "banner-error-dismiss")
                            .child(icon_svg("x", px(14.), theme.signal_red))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.banner_error = None;
                                cx.notify();
                            })),
                    ),
            );
        }

        // Middle 3-column shell
        let mut middle = div()
            .flex_1()
            .min_h(px(0.))
            .flex()
            .overflow_hidden()
            .child(self.render_sidebar(&theme, cx))
            .child(
                div()
                    .flex_1()
                    .min_w(px(0.))
                    .h_full()
                    .overflow_hidden()
                    .bg(theme.bg_canvas)
                    .child(main_view),
            );
        if self.inspector_open {
            middle = middle.child(self.inspector.clone());
        }

        root = root.child(middle).child(self.render_footer(&theme, cx));

        // Quick-Load Spotlight popover overlay (rendered above views & backdrop)
        if self.quick_load_open {
            root = root.child(render_quick_load_overlay(
                &theme,
                &top_bar_props,
                &self.quick_load_dropdown,
                cx,
            ));
        }

        // Downloads popover overlay
        if self.downloads_open {
            let e_backdrop = cx.entity().clone();
            let e_close = cx.entity().clone();
            let e_tab = cx.entity().clone();
            let e_sel_peer = cx.entity().clone();
            let e_ref = cx.entity().clone();
            let e_ref_r = cx.entity().clone();
            let e_ref_p = cx.entity().clone();
            let e_pause = cx.entity().clone();
            let e_resume = cx.entity().clone();
            let e_cancel = cx.entity().clone();
            let e_clear = cx.entity().clone();
            let e_scan = cx.entity().clone();
            let models_dir = self
                .settings
                .as_ref()
                .and_then(|s| s.models_dirs.first())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();

            root = root.child(
                div()
                    .id("downloads-backdrop")
                    .absolute()
                    .inset_0()
                    .occlude()
                    .on_click(move |_, _, cx| {
                        e_backdrop.update(cx, |a, cx| {
                            a.downloads_open = false;
                            cx.notify();
                        });
                    }),
            );
            root = root.child(render_downloads_popover(
                &theme,
                &DownloadsPopoverProps {
                    open: true,
                    downloads: &self.downloads,
                    models_dir: &models_dir,
                    link_peers: &self.link_peers,
                    remote_downloads: &self.remote_downloads,
                    selected_peer_id: self.downloads_target_peer_id.as_deref(),
                    tab: self.downloads_tab,
                    filter: &self.downloads_filter,
                    on_close: Arc::new(move |_, cx| {
                        e_close.update(cx, |a, cx| {
                            a.downloads_open = false;
                            cx.notify();
                        });
                    }),
                    on_select_tab: Arc::new(move |tab, _, cx| {
                        e_tab.update(cx, |a, cx| {
                            a.downloads_tab = tab;
                            cx.notify();
                        });
                    }),
                    on_select_peer_id: Arc::new(move |pid, _, cx| {
                        e_sel_peer.update(cx, |a, cx| {
                            a.downloads_target_peer_id = pid;
                            cx.notify();
                        });
                    }),
                    on_refresh: Arc::new(move |_, cx| {
                        e_ref.update(cx, |a, cx| a.refresh_downloads(cx));
                    }),
                    on_refresh_remote: Arc::new(move |pid, _, cx| {
                        e_ref_r.update(cx, |a, cx| a.refresh_remote_downloads(pid, cx));
                    }),
                    on_refresh_peers: Arc::new(move |_, cx| {
                        e_ref_p.update(cx, |a, cx| a.refresh_link_peers(cx));
                    }),
                    on_pause: Arc::new(move |peer, id, _, cx| {
                        e_pause.update(cx, |a, cx| {
                            let st = Arc::clone(&a.state);
                            spawn_tokio(
                                &st.clone(),
                                cx,
                                async move {
                                    if let Some(pid) = peer {
                                        let _ =
                                            service_link::remote_pause_download(&st, pid, id).await;
                                    } else {
                                        let _ = service_models::pause_download(&st, id).await;
                                    }
                                },
                                |a, _, cx| a.refresh_downloads(cx),
                            );
                        });
                    }),
                    on_resume: Arc::new(move |peer, id, _, cx| {
                        e_resume.update(cx, |a, cx| {
                            let st = Arc::clone(&a.state);
                            spawn_tokio(
                                &st.clone(),
                                cx,
                                async move {
                                    if let Some(pid) = peer {
                                        let _ = service_link::remote_resume_download(&st, pid, id)
                                            .await;
                                    } else {
                                        let _ = service_models::resume_download(&st, id).await;
                                    }
                                },
                                |a, _, cx| a.refresh_downloads(cx),
                            );
                        });
                    }),
                    on_cancel: Arc::new(move |peer, id, _, cx| {
                        e_cancel.update(cx, |a, cx| {
                            let st = Arc::clone(&a.state);
                            spawn_tokio(
                                &st.clone(),
                                cx,
                                async move {
                                    if let Some(pid) = peer {
                                        let _ = service_link::remote_cancel_download(&st, pid, id)
                                            .await;
                                    } else {
                                        let _ = service_models::cancel_download(&st, id).await;
                                    }
                                },
                                |a, _, cx| a.refresh_downloads(cx),
                            );
                        });
                    }),
                    on_clear_completed: Arc::new(move |peer, _, cx| {
                        e_clear.update(cx, |a, cx| {
                            let st = Arc::clone(&a.state);
                            spawn_tokio(
                                &st.clone(),
                                cx,
                                async move {
                                    if let Some(pid) = peer {
                                        let _ = service_link::remote_clear_completed_downloads(
                                            &st, pid,
                                        )
                                        .await;
                                    } else {
                                        let _ =
                                            service_models::clear_completed_downloads(&st).await;
                                    }
                                },
                                |a, _, cx| a.refresh_downloads(cx),
                            );
                        });
                    }),
                    on_model_ready_scan: Arc::new(move |_, cx| {
                        e_scan.update(cx, |a, cx| {
                            a.refresh_library(cx);
                            a.tab = NavTab::Library;
                            a.downloads_open = false;
                            cx.notify();
                        });
                    }),
                },
                cx,
            ));
        }

        // LoadConfigModal overlay
        if let Some((ref modal, _, _)) = self.load_modal {
            root = root.child(modal.clone());
        }

        root
    }
}
