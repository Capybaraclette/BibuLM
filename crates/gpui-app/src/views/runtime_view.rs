//! 1:1 GPUI 0.3.0 + `gpui-component` 1.0.0 port of `ui/src/views/RuntimeView.tsx`.

use std::path::Path;
use std::sync::Arc;

use bibulm_core::{AppSettings, InstalledRuntimeRecord};
use bibulm_hardware::SystemHardwareProfile;
use bibulm_link::{RemotePeer, RemoteRuntimesResponse};
use bibulm_models::{DownloadJobState, JobKind};
use bibulm_runtime::{
    BasaltPrerequisites, LlamaRelease, RuntimeBackendVariant, StrataPrerequisites,
    VllmPrerequisites, is_basalt_runtime, is_strata_runtime, is_vllm_runtime,
};
use gpui::prelude::FluentBuilder;
use gpui::{
    Context, Div, ElementId, Entity, EventEmitter, FontWeight, Hsla, InteractiveElement,
    IntoElement, ParentElement, Render, SharedString, Stateful, StatefulInteractiveElement, Styled,
    Subscription, Window, div, px,
};
use gpui_component::input::{InputEvent, InputState};

use crate::backend::{AppState, service_link, service_models};
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_accent, badge_amber, badge_green, badge_purple,
    btn_ghost, card, card_inset, icon_svg, page_header, section_label, segmented_bar,
    toggle_switch,
};
use crate::components::widgets::{
    input_value, mono_font, new_input, select_dropdown_panel, select_option_row, select_trigger,
    set_input_value, spawn_tokio, styled_input_sm,
};
use crate::format::format_bytes;
use crate::theme::{BibuTheme, c_hex};

/// Events emitted by [`RuntimeView`] to its host shell.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimeViewEvent {
    SelectPeerId(Option<String>),
    RefreshInstalled,
    RefreshPeers,
    OpenPeerDownloads(String),
    SaveSettings(AppSettings),
    SetActiveRuntime(String),
}

impl EventEmitter<RuntimeViewEvent> for RuntimeView {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuntimeEngine {
    LlamaCpp,
    Basalt,
    Vllm,
    Strata,
}

impl RuntimeEngine {
    fn as_api_str(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Basalt => "basalt",
            Self::Vllm => "vllm",
            Self::Strata => "strata",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Basalt => "Basalt",
            Self::Vllm => "vLLM",
            Self::Strata => "Strata",
        }
    }

    fn repo_label(self) -> &'static str {
        match self {
            Self::LlamaCpp => "github.com/ggml-org/llama.cpp",
            Self::Basalt => "github.com/jesdga95/basalt",
            Self::Vllm => "vllm-project/vllm",
            Self::Strata => "github.com/Niko1221/Strata",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuideOs {
    Windows,
    Linux,
    Macos,
}

impl GuideOs {
    fn current() -> Self {
        match std::env::consts::OS {
            "linux" => Self::Linux,
            "macos" => Self::Macos,
            _ => Self::Windows,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Windows => "Windows",
            Self::Linux => "Linux",
            Self::Macos => "macOS",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VllmBackend {
    Cuda,
    Rocm,
}

impl VllmBackend {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "vllm-cuda",
            Self::Rocm => "vllm-rocm",
        }
    }
}

fn format_platform_label(raw: Option<&str>) -> String {
    let Some(raw) = raw.filter(|s| !s.is_empty()) else {
        return "this platform".to_string();
    };
    let low = raw.to_ascii_lowercase();
    if low.contains("windows") && (low.contains("x86_64") || low.contains("x64")) {
        return "Windows x64".to_string();
    }
    if low.contains("windows") && (low.contains("aarch64") || low.contains("arm64")) {
        return "Windows ARM64".to_string();
    }
    if low.contains("linux") && (low.contains("x86_64") || low.contains("x64")) {
        return "Linux x64".to_string();
    }
    if low.contains("linux") && (low.contains("aarch64") || low.contains("arm64")) {
        return "Linux ARM64".to_string();
    }
    if (low.contains("macos") || low.contains("darwin"))
        && (low.contains("aarch64") || low.contains("arm64"))
    {
        return "macOS arm64".to_string();
    }
    if low.contains("macos") || low.contains("darwin") {
        return "macOS x64".to_string();
    }
    raw.to_string()
}

fn format_relative_date(iso: &str) -> String {
    if iso.is_empty() {
        return "—".to_string();
    }
    let Ok(parsed) =
        time::OffsetDateTime::parse(iso, &time::format_description::well_known::Rfc3339)
    else {
        return iso.to_string();
    };
    let diff_secs = time::OffsetDateTime::now_utc().unix_timestamp() - parsed.unix_timestamp();
    let days = diff_secs / 86_400;
    if days <= 0 {
        "Today".to_string()
    } else if days == 1 {
        "Yesterday".to_string()
    } else if days < 30 {
        format!("{days}d ago")
    } else {
        format!(
            "{:04}-{:02}-{:02}",
            parsed.year(),
            parsed.month() as u8,
            parsed.day()
        )
    }
}

fn has_blackwell_sm12x(profile: Option<&SystemHardwareProfile>) -> (bool, Option<String>) {
    let Some(profile) = profile else {
        return (false, None);
    };
    match profile.gpus.iter().find(|g| g.is_blackwell_sm12x()) {
        Some(gpu) => (true, gpu.compute_capability_label()),
        None => (false, None),
    }
}

fn is_basalt_rec(rt: &InstalledRuntimeRecord) -> bool {
    is_basalt_runtime(&rt.backend, Path::new(&rt.server_exe))
}

fn is_vllm_rec(rt: &InstalledRuntimeRecord) -> bool {
    is_vllm_runtime(&rt.backend, Path::new(&rt.server_exe))
}

fn is_strata_rec(rt: &InstalledRuntimeRecord) -> bool {
    is_strata_runtime(&rt.backend, Path::new(&rt.server_exe))
}

fn short_gpu_summary(summary: &str) -> &str {
    summary
        .lines()
        .find(|line| line.starts_with("GPU #"))
        .or_else(|| summary.lines().next())
        .unwrap_or("")
}

/// Primary button with a leading SVG icon (mirrors `.bibulm-btn-primary`).
fn icon_btn_primary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    icon_size: f32,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let white = c_hex(0xffffff);
    let hover_bg = theme.accent_hover;
    let btn = div()
        .id(id)
        .h(px(30.))
        .px(px(12.))
        .rounded(px(8.))
        .bg(theme.accent)
        .text_color(white)
        .text_size(px(12.))
        .font_weight(FontWeight::SEMIBOLD)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.))
        .cursor_pointer()
        .child(icon_svg(icon_name, px(icon_size), white))
        .child(label.into());
    if disabled {
        btn.opacity(0.45).cursor_not_allowed()
    } else {
        btn.hover(move |s| s.bg(hover_bg))
    }
}

/// Secondary button with a leading SVG icon (mirrors `.bibulm-btn-secondary`).
fn icon_btn_secondary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    icon_size: f32,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let hover_bg = theme.bg_control_hover;
    let hover_border = theme.border_strong;
    let btn = div()
        .id(id)
        .h(px(30.))
        .px(px(12.))
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_color(theme.label_primary)
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.))
        .cursor_pointer()
        .child(icon_svg(icon_name, px(icon_size), theme.label_secondary))
        .child(label.into());
    if disabled {
        btn.opacity(0.45).cursor_not_allowed()
    } else {
        btn.hover(move |s| s.bg(hover_bg).border_color(hover_border))
    }
}

/// Segmented control item that accepts arbitrary leading/trailing children.
fn seg_item(theme: &BibuTheme, id: impl Into<ElementId>, active: bool) -> Stateful<Div> {
    let item = div()
        .id(id)
        .py(px(4.))
        .px(px(10.))
        .rounded(px(7.))
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .cursor_pointer();
    if active {
        item.bg(theme.bg_segmented_active)
            .text_color(theme.label_primary)
            .border_1()
            .border_color(theme.border_strong)
    } else {
        let hover_fg = theme.label_primary;
        item.text_color(theme.label_secondary)
            .hover(move |s| s.text_color(hover_fg))
    }
}

/// Status banner used for notice / warning / error cards.
fn alert_banner(
    bg: Hsla,
    border: Hsla,
    fg: Hsla,
    icon_name: &str,
    message: impl Into<SharedString>,
) -> Div {
    div()
        .rounded(px(12.))
        .bg(bg)
        .border_1()
        .border_color(border)
        .px(px(14.))
        .py(px(12.))
        .flex()
        .items_start()
        .gap(px(8.))
        .text_size(px(12.))
        .text_color(fg)
        .child(
            div()
                .mt(px(1.))
                .flex_shrink_0()
                .child(icon_svg(icon_name, px(14.), fg)),
        )
        .child(div().flex_1().min_w_0().child(message.into()))
}

/// Single prerequisite tile matching `.apple-card-inset p-2.5 flex items-start gap-2`.
fn prereq_tile(
    theme: &BibuTheme,
    icon_name: &str,
    icon_color: Hsla,
    title: &'static str,
    value: impl Into<SharedString>,
    sub: Option<String>,
    mono: bool,
) -> Div {
    card_inset(theme)
        .flex_1()
        .min_w(px(180.))
        .p(px(10.))
        .flex()
        .items_start()
        .gap(px(8.))
        .child(
            div()
                .mt(px(2.))
                .flex_shrink_0()
                .child(icon_svg(icon_name, px(14.), icon_color)),
        )
        .child(
            div()
                .min_w_0()
                .flex_1()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .text_size(px(11.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(11.))
                        .text_color(theme.label_secondary)
                        .when(mono, |d| d.font_family(mono_font()))
                        .truncate()
                        .child(value.into()),
                )
                .when_some(sub, |col, text| {
                    col.child(
                        div()
                            .text_size(px(10.))
                            .text_color(theme.label_tertiary)
                            .truncate()
                            .child(text),
                    )
                }),
        )
}

/// Inline monospace code chip for setup guide instructions.
fn code_chip(theme: &BibuTheme, text: &'static str) -> Div {
    div()
        .px(px(4.))
        .py(px(1.))
        .rounded(px(4.))
        .bg(theme.bg_control)
        .font_family(mono_font())
        .text_size(px(10.))
        .text_color(theme.label_primary)
        .child(text)
}

/// Native GPUI Runtime Manager view (`llama.cpp`, `Basalt`, `vLLM`, `Strata`).
pub struct RuntimeView {
    state: Arc<AppState>,

    // Props synced from host shell
    installed: Vec<InstalledRuntimeRecord>,
    downloads: Vec<DownloadJobState>,
    settings: Option<AppSettings>,
    hw_profile: Option<SystemHardwareProfile>,
    link_peers: Vec<RemotePeer>,
    selected_peer_id: Option<String>,

    // View state
    engine_tab: RuntimeEngine,
    releases: Vec<LlamaRelease>,
    selected_tag: String,
    loading_releases: bool,
    release_error: Option<String>,
    compatible_only: bool,
    show_notes: bool,
    installing_id: Option<String>,
    install_error: Option<String>,
    remote_notice: Option<String>,

    remote_data: Option<RemoteRuntimesResponse>,
    loading_remote: bool,
    basalt_prereqs: Option<BasaltPrerequisites>,
    vllm_prereqs: Option<VllmPrerequisites>,
    strata_prereqs: Option<StrataPrerequisites>,
    detecting_strata: bool,
    loading_prereqs: bool,
    show_prereq_guide: bool,
    guide_os: GuideOs,

    custom_vllm_image_input: Entity<InputState>,
    custom_vllm_image_draft: String,
    custom_vllm_backend: VllmBackend,
    registering_vllm: bool,

    // Inline dropdown states (gpui 0.3 has no native <select>)
    active_rt_dropdown_open: bool,
    vllm_backend_dropdown_open: bool,
    release_dropdown_open: bool,
    compat_dropdown_open: bool,

    // Stale-request & effect guards
    releases_req_seq: u64,
    prereqs_req_seq: u64,
    last_loaded_target: Option<(Option<String>, bool, RuntimeEngine)>,
    last_peer_rt_sig: Option<(String, bool, usize, Option<String>)>,

    _subscriptions: Vec<Subscription>,
}

impl RuntimeView {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let custom_vllm_image_input = new_input(
            window,
            cx,
            "e.g. vllm/vllm-openai:v0.35.0 or vllm/vllm-openai:qwen4",
        );
        let mut subs = Vec::new();
        subs.push(cx.subscribe_in(
            &custom_vllm_image_input,
            window,
            |this, entity, event: &InputEvent, window, cx| match event {
                InputEvent::Change => {
                    this.custom_vllm_image_draft = input_value(entity, cx);
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    this.handle_register_custom_vllm(window, cx);
                }
                _ => {}
            },
        ));

        let mut view = Self {
            state,
            installed: Vec::new(),
            downloads: Vec::new(),
            settings: None,
            hw_profile: None,
            link_peers: Vec::new(),
            selected_peer_id: None,
            engine_tab: RuntimeEngine::LlamaCpp,
            releases: Vec::new(),
            selected_tag: String::new(),
            loading_releases: false,
            release_error: None,
            compatible_only: true,
            show_notes: false,
            installing_id: None,
            install_error: None,
            remote_notice: None,
            remote_data: None,
            loading_remote: false,
            basalt_prereqs: None,
            vllm_prereqs: None,
            strata_prereqs: None,
            detecting_strata: false,
            loading_prereqs: false,
            show_prereq_guide: false,
            guide_os: GuideOs::current(),
            custom_vllm_image_input,
            custom_vllm_image_draft: String::new(),
            custom_vllm_backend: VllmBackend::Cuda,
            registering_vllm: false,
            active_rt_dropdown_open: false,
            vllm_backend_dropdown_open: false,
            release_dropdown_open: false,
            compat_dropdown_open: false,
            releases_req_seq: 0,
            prereqs_req_seq: 0,
            last_loaded_target: None,
            last_peer_rt_sig: None,
            _subscriptions: subs,
        };

        view.last_loaded_target = Some((None, false, RuntimeEngine::LlamaCpp));
        view.load_data_for_target(cx);
        view
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync_data(
        &mut self,
        installed: Vec<InstalledRuntimeRecord>,
        downloads: Vec<DownloadJobState>,
        settings: Option<AppSettings>,
        hw_profile: Option<SystemHardwareProfile>,
        link_peers: Vec<RemotePeer>,
        selected_peer_id: Option<String>,
        cx: &mut Context<Self>,
    ) {
        self.installed = installed;
        self.downloads = downloads;
        self.settings = settings;
        self.hw_profile = hw_profile;
        self.link_peers = link_peers;
        self.selected_peer_id = selected_peer_id;

        // If the selected peer disappeared or went offline, revert to local machine.
        if let Some(ref pid) = self.selected_peer_id {
            let still_online = self
                .link_peers
                .iter()
                .any(|p| p.online && &p.node_id == pid);
            if !still_online {
                self.selected_peer_id = None;
                cx.emit(RuntimeViewEvent::SelectPeerId(None));
            }
        }

        let target_key = self.current_target_key();
        if self.last_loaded_target.as_ref() != Some(&target_key) {
            self.last_loaded_target = Some(target_key);
            self.load_data_for_target(cx);
            self.refresh_active_prereqs(cx);
        } else if let Some(peer) = self.selected_peer_cloned()
            && peer.allow_remote_manage
        {
            let sig = (
                peer.node_id.clone(),
                peer.allow_remote_manage,
                peer.runtimes_count,
                peer.active_runtime_tag.clone(),
            );
            if self.last_peer_rt_sig.as_ref() != Some(&sig) {
                self.last_peer_rt_sig = Some(sig);
                self.refresh_remote_runtimes(peer.node_id, cx);
            }
        } else {
            self.last_peer_rt_sig = None;
        }

        cx.notify();
    }

    fn selected_peer_cloned(&self) -> Option<RemotePeer> {
        let id = self.selected_peer_id.as_deref()?;
        self.link_peers
            .iter()
            .find(|p| p.online && p.node_id == id)
            .cloned()
    }

    fn current_target_key(&self) -> (Option<String>, bool, RuntimeEngine) {
        match self.selected_peer_cloned() {
            Some(peer) => (
                Some(peer.node_id),
                peer.allow_remote_manage,
                self.engine_tab,
            ),
            None => (None, false, self.engine_tab),
        }
    }

    fn set_engine_tab(&mut self, tab: RuntimeEngine, cx: &mut Context<Self>) {
        if self.engine_tab == tab {
            return;
        }
        self.engine_tab = tab;
        self.release_dropdown_open = false;
        self.compat_dropdown_open = false;
        self.show_notes = false;
        self.last_loaded_target = Some(self.current_target_key());
        self.load_data_for_target(cx);
        self.refresh_active_prereqs(cx);
        cx.notify();
    }

    fn select_peer(&mut self, peer_id: Option<String>, cx: &mut Context<Self>) {
        self.selected_peer_id = peer_id.clone();
        self.active_rt_dropdown_open = false;
        self.release_dropdown_open = false;
        self.compat_dropdown_open = false;
        cx.emit(RuntimeViewEvent::SelectPeerId(peer_id));
        self.last_loaded_target = Some(self.current_target_key());
        self.load_data_for_target(cx);
        self.refresh_active_prereqs(cx);
        cx.notify();
    }

    fn refresh_remote_runtimes(&mut self, peer_id: String, cx: &mut Context<Self>) {
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_link::remote_list_runtimes(&state, peer_id).await },
            |this, res, cx| {
                if let Ok(fresh) = res {
                    this.remote_data = Some(fresh);
                    cx.notify();
                }
            },
        );
    }

    fn load_data_for_target(&mut self, cx: &mut Context<Self>) {
        self.install_error = None;
        self.release_error = None;
        self.remote_notice = None;
        self.releases_req_seq = self.releases_req_seq.wrapping_add(1);
        let req_seq = self.releases_req_seq;
        let engine = self.engine_tab.as_api_str().to_string();

        if let Some(peer) = self.selected_peer_cloned() {
            if !peer.allow_remote_manage {
                self.remote_data = None;
                self.releases.clear();
                self.loading_remote = false;
                self.loading_releases = false;
                cx.notify();
                return;
            }
            self.loading_remote = true;
            self.loading_releases = true;
            let state = Arc::clone(&self.state);
            let peer_id = peer.node_id;
            spawn_tokio(
                &state.clone(),
                cx,
                async move {
                    let (rt_res, rel_res) = tokio::join!(
                        service_link::remote_list_runtimes(&state, peer_id.clone()),
                        service_link::remote_fetch_runtime_releases(&state, peer_id, Some(engine)),
                    );
                    (rt_res, rel_res)
                },
                move |this, (rt_res, rel_res), cx| {
                    if this.releases_req_seq != req_seq {
                        return;
                    }
                    this.loading_remote = false;
                    this.loading_releases = false;
                    match (rt_res, rel_res) {
                        (Ok(rt_data), Ok(rel_list)) => {
                            this.remote_data = Some(rt_data);
                            this.apply_releases(rel_list);
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            this.release_error = Some(e);
                        }
                    }
                    cx.notify();
                },
            );
            cx.notify();
            return;
        }

        self.remote_data = None;
        self.loading_remote = false;
        self.loading_releases = true;
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_models::fetch_github_releases(&state, Some(engine)).await },
            move |this, res, cx| {
                if this.releases_req_seq != req_seq {
                    return;
                }
                this.loading_releases = false;
                match res {
                    Ok(list) => this.apply_releases(list),
                    Err(e) => this.release_error = Some(e),
                }
                cx.notify();
            },
        );
        cx.notify();
    }

    fn apply_releases(&mut self, list: Vec<LlamaRelease>) {
        let keep_cur =
            !self.selected_tag.is_empty() && list.iter().any(|r| r.tag_name == self.selected_tag);
        if !keep_cur {
            self.selected_tag = list.first().map(|r| r.tag_name.clone()).unwrap_or_default();
        }
        self.releases = list;
    }

    fn refresh_active_prereqs(&mut self, cx: &mut Context<Self>) {
        match self.engine_tab {
            RuntimeEngine::Basalt => self.refresh_basalt_prereqs(cx),
            RuntimeEngine::Vllm => self.refresh_vllm_prereqs(cx),
            RuntimeEngine::Strata => self.refresh_strata_prereqs(cx),
            RuntimeEngine::LlamaCpp => {}
        }
    }

    fn refresh_basalt_prereqs(&mut self, cx: &mut Context<Self>) {
        if self.engine_tab != RuntimeEngine::Basalt {
            return;
        }
        let peer = self.selected_peer_cloned();
        if let Some(ref p) = peer
            && !p.allow_remote_manage
        {
            return;
        }
        self.prereqs_req_seq = self.prereqs_req_seq.wrapping_add(1);
        let req_seq = self.prereqs_req_seq;
        self.loading_prereqs = true;
        let state = Arc::clone(&self.state);
        let peer_id = peer.map(|p| p.node_id);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                match peer_id {
                    Some(pid) => service_link::remote_check_basalt_prerequisites(&state, pid).await,
                    None => service_models::check_basalt_prerequisites_cmd(&state).await,
                }
            },
            move |this, res, cx| {
                if this.prereqs_req_seq != req_seq {
                    return;
                }
                this.loading_prereqs = false;
                match res {
                    Ok(prereqs) => {
                        match prereqs.os.as_str() {
                            "linux" => this.guide_os = GuideOs::Linux,
                            "macos" | "darwin" => this.guide_os = GuideOs::Macos,
                            "windows" => this.guide_os = GuideOs::Windows,
                            _ => {}
                        }
                        if !prereqs.os_supported
                            || !prereqs.gpu_supported
                            || !prereqs.cuda_driver_ok
                            || !prereqs.cuda13_runtime_found
                            || !prereqs.python_ok
                        {
                            this.show_prereq_guide = true;
                        }
                        this.basalt_prereqs = Some(prereqs);
                    }
                    Err(_) => {
                        this.basalt_prereqs = None;
                    }
                }
                cx.notify();
            },
        );
        cx.notify();
    }

    fn refresh_vllm_prereqs(&mut self, cx: &mut Context<Self>) {
        if self.engine_tab != RuntimeEngine::Vllm {
            return;
        }
        let peer = self.selected_peer_cloned();
        if let Some(ref p) = peer
            && !p.allow_remote_manage
        {
            return;
        }
        self.prereqs_req_seq = self.prereqs_req_seq.wrapping_add(1);
        let req_seq = self.prereqs_req_seq;
        self.loading_prereqs = true;
        let state = Arc::clone(&self.state);
        let peer_id = peer.map(|p| p.node_id);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                match peer_id {
                    Some(pid) => service_link::remote_check_vllm_prerequisites(&state, pid).await,
                    None => service_models::check_vllm_prerequisites_cmd(&state).await,
                }
            },
            move |this, res, cx| {
                if this.prereqs_req_seq != req_seq {
                    return;
                }
                this.loading_prereqs = false;
                this.vllm_prereqs = res.ok();
                cx.notify();
            },
        );
        cx.notify();
    }

    fn refresh_strata_prereqs(&mut self, cx: &mut Context<Self>) {
        if self.engine_tab != RuntimeEngine::Strata {
            return;
        }
        let peer = self.selected_peer_cloned();
        if let Some(ref p) = peer
            && !p.allow_remote_manage
        {
            return;
        }
        self.prereqs_req_seq = self.prereqs_req_seq.wrapping_add(1);
        let req_seq = self.prereqs_req_seq;
        self.loading_prereqs = true;
        let state = Arc::clone(&self.state);
        let peer_id = peer.map(|p| p.node_id);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                match peer_id {
                    Some(pid) => service_link::remote_check_strata_prerequisites(&state, pid).await,
                    None => service_models::check_strata_prerequisites_cmd(&state).await,
                }
            },
            move |this, res, cx| {
                if this.prereqs_req_seq != req_seq {
                    return;
                }
                this.loading_prereqs = false;
                this.strata_prereqs = res.ok();
                cx.notify();
            },
        );
        cx.notify();
    }

    fn handle_install(
        &mut self,
        variant: RuntimeBackendVariant,
        release_notes: Option<String>,
        cx: &mut Context<Self>,
    ) {
        self.installing_id = Some(variant.id.clone());
        self.install_error = None;
        self.remote_notice = None;
        let state = Arc::clone(&self.state);

        if let Some(peer) = self.selected_peer_cloned() {
            let peer_id = peer.node_id;
            let emit_peer_id = peer_id.clone();
            let device_name = peer.device_name;
            let tag = variant.tag.clone();
            let backend = variant.backend.clone();
            spawn_tokio(
                &state.clone(),
                cx,
                async move {
                    service_link::remote_install_runtime(&state, peer_id, variant, release_notes)
                        .await
                },
                move |this, res, cx| {
                    this.installing_id = None;
                    match res {
                        Ok(_) => {
                            this.remote_notice = Some(format!(
                                "Started installing {tag} ({backend}) on {device_name}."
                            ));
                            cx.emit(RuntimeViewEvent::OpenPeerDownloads(emit_peer_id));
                        }
                        Err(e) => this.install_error = Some(e),
                    }
                    cx.notify();
                },
            );
        } else {
            spawn_tokio(
                &state.clone(),
                cx,
                async move { service_models::install_runtime(&state, variant, release_notes).await },
                |this, res, cx| {
                    this.installing_id = None;
                    match res {
                        Ok(rec) => {
                            cx.emit(RuntimeViewEvent::RefreshInstalled);
                            if !is_basalt_rec(&rec) && !is_vllm_rec(&rec) && !is_strata_rec(&rec) {
                                cx.emit(RuntimeViewEvent::SetActiveRuntime(rec.id));
                            }
                        }
                        Err(e) => this.install_error = Some(e),
                    }
                    cx.notify();
                },
            );
        }
        cx.notify();
    }

    fn handle_set_active(&mut self, runtime_id: String, cx: &mut Context<Self>) {
        self.install_error = None;
        if let Some(peer) = self.selected_peer_cloned() {
            let state = Arc::clone(&self.state);
            let peer_id = peer.node_id;
            spawn_tokio(
                &state.clone(),
                cx,
                async move {
                    service_link::remote_set_active_runtime(&state, peer_id.clone(), runtime_id)
                        .await?;
                    service_link::remote_list_runtimes(&state, peer_id).await
                },
                |this, res, cx| {
                    match res {
                        Ok(fresh) => {
                            this.remote_data = Some(fresh);
                            cx.emit(RuntimeViewEvent::RefreshPeers);
                        }
                        Err(e) => this.install_error = Some(e),
                    }
                    cx.notify();
                },
            );
        } else {
            cx.emit(RuntimeViewEvent::SetActiveRuntime(runtime_id));
        }
        cx.notify();
    }

    fn handle_uninstall(&mut self, runtime_id: String, cx: &mut Context<Self>) {
        self.install_error = None;
        let state = Arc::clone(&self.state);
        if let Some(peer) = self.selected_peer_cloned() {
            let peer_id = peer.node_id;
            spawn_tokio(
                &state.clone(),
                cx,
                async move {
                    service_link::remote_uninstall_runtime(&state, peer_id.clone(), runtime_id)
                        .await?;
                    service_link::remote_list_runtimes(&state, peer_id).await
                },
                |this, res, cx| {
                    match res {
                        Ok(fresh) => {
                            this.remote_data = Some(fresh);
                            cx.emit(RuntimeViewEvent::RefreshPeers);
                        }
                        Err(e) => this.install_error = Some(e),
                    }
                    cx.notify();
                },
            );
        } else {
            spawn_tokio(
                &state.clone(),
                cx,
                async move { service_models::uninstall_runtime_cmd(&state, runtime_id).await },
                |this, res, cx| {
                    match res {
                        Ok(()) => cx.emit(RuntimeViewEvent::RefreshInstalled),
                        Err(e) => this.install_error = Some(e),
                    }
                    cx.notify();
                },
            );
        }
        cx.notify();
    }

    fn handle_add_custom(&mut self, cx: &mut Context<Self>) {
        self.install_error = None;
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                let picked = tokio::task::spawn_blocking(|| {
                    let is_windows = cfg!(windows);
                    let mut dialog = rfd::FileDialog::new().set_title(if is_windows {
                        "Select custom llama-server.exe, basalt.exe, or strata.exe"
                    } else {
                        "Select custom llama-server, basalt, or strata binary"
                    });
                    if is_windows {
                        dialog = dialog.add_filter("Executable", &["exe", "cmd", "bat"]);
                    }
                    dialog.pick_file()
                })
                .await
                .ok()
                .flatten();

                let Some(path) = picked else {
                    return Ok(None);
                };
                let selected = path.to_string_lossy().into_owned();
                let low = selected.to_ascii_lowercase();
                let is_basalt = low.ends_with("basalt.exe")
                    || low.ends_with("/basalt")
                    || low.ends_with("\\basalt");
                let is_strata = low.ends_with("strata.exe")
                    || low.ends_with("strata.cmd")
                    || low.ends_with("/strata")
                    || low.ends_with("\\strata");
                let display_name = if is_basalt {
                    "Custom Basalt"
                } else if is_strata {
                    "Custom Strata"
                } else {
                    "Custom llama.cpp"
                };
                let rec = service_models::register_custom_runtime_cmd(
                    &state,
                    display_name.to_string(),
                    selected,
                )
                .await?;
                Ok::<Option<(InstalledRuntimeRecord, bool, bool)>, String>(Some((
                    rec, is_basalt, is_strata,
                )))
            },
            |this, res, cx| {
                match res {
                    Ok(Some((rec, is_basalt, is_strata))) => {
                        cx.emit(RuntimeViewEvent::RefreshInstalled);
                        if !is_basalt && !is_strata {
                            cx.emit(RuntimeViewEvent::SetActiveRuntime(rec.id));
                        }
                    }
                    Ok(None) => {}
                    Err(e) => this.install_error = Some(e),
                }
                cx.notify();
            },
        );
    }

    fn handle_detect_strata(&mut self, cx: &mut Context<Self>) {
        self.detecting_strata = true;
        self.install_error = None;
        let state = Arc::clone(&self.state);
        if let Some(peer) = self.selected_peer_cloned() {
            let peer_id = peer.node_id;
            spawn_tokio(
                &state.clone(),
                cx,
                async move {
                    service_link::remote_detect_strata_runtime(&state, peer_id.clone()).await?;
                    service_link::remote_list_runtimes(&state, peer_id).await
                },
                |this, res, cx| {
                    this.detecting_strata = false;
                    match res {
                        Ok(fresh) => {
                            this.remote_data = Some(fresh);
                            cx.emit(RuntimeViewEvent::RefreshPeers);
                        }
                        Err(e) => this.install_error = Some(e),
                    }
                    cx.notify();
                },
            );
        } else {
            spawn_tokio(
                &state.clone(),
                cx,
                async move { service_models::detect_strata_runtime_cmd(&state).await },
                |this, res, cx| {
                    this.detecting_strata = false;
                    match res {
                        Ok(_) => cx.emit(RuntimeViewEvent::RefreshInstalled),
                        Err(e) => this.install_error = Some(e),
                    }
                    cx.notify();
                },
            );
        }
        cx.notify();
    }

    fn handle_register_custom_vllm(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let img = self.custom_vllm_image_draft.trim().to_string();
        if img.is_empty() || self.registering_vllm {
            return;
        }
        self.registering_vllm = true;
        self.install_error = None;
        self.custom_vllm_image_draft.clear();
        set_input_value(&self.custom_vllm_image_input, "", window, cx);
        let backend = self.custom_vllm_backend.as_str().to_string();
        let display = format!("vLLM ({img})");
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_models::register_custom_vllm_image_cmd(&state, display, img, Some(backend))
                    .await
            },
            |this, res, cx| {
                this.registering_vllm = false;
                match res {
                    Ok(_) => cx.emit(RuntimeViewEvent::RefreshInstalled),
                    Err(e) => this.install_error = Some(e),
                }
                cx.notify();
            },
        );
        cx.notify();
    }

    fn matching_local_job_for(&self, variant_id: &str) -> Option<&DownloadJobState> {
        let slash = format!("/{variant_id}");
        let backslash = format!("\\{variant_id}");
        self.downloads.iter().find(|d| {
            d.kind == JobKind::Runtime
                && d.status.is_active()
                && (d.dest_dir == variant_id
                    || d.dest_dir.ends_with(&slash)
                    || d.dest_dir.ends_with(&backslash))
        })
    }

    fn has_active_local_runtime_job(&self) -> bool {
        self.downloads
            .iter()
            .any(|d| d.kind == JobKind::Runtime && d.status.is_active())
    }

    // --- Section renderers --------------------------------------------------

    fn render_target_selector(
        &self,
        theme: &BibuTheme,
        online_peers: &[RemotePeer],
        selected_peer: Option<&RemotePeer>,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut bar = segmented_bar(theme).flex_wrap();
        let local_active = selected_peer.is_none();
        bar = bar.child(
            seg_item(theme, "rt-target-local", local_active)
                .child(icon_svg(
                    "laptop",
                    px(14.),
                    if local_active {
                        theme.label_primary
                    } else {
                        theme.label_secondary
                    },
                ))
                .child("This Machine")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.select_peer(None, cx);
                })),
        );

        for peer in online_peers {
            let active = selected_peer.is_some_and(|s| s.node_id == peer.node_id);
            let peer_id = peer.node_id.clone();
            let icon = if peer.is_headless { "server" } else { "laptop" };
            let icon_color = if active {
                theme.label_primary
            } else {
                theme.label_secondary
            };
            let platform_label = (!peer.platform.is_empty())
                .then(|| format!("({})", format_platform_label(Some(&peer.platform))));
            bar = bar.child(
                seg_item(theme, format!("rt-target-{}", peer.node_id), active)
                    .child(icon_svg(icon, px(14.), icon_color))
                    .child(peer.device_name.clone())
                    .when_some(platform_label, |el, label| {
                        el.child(
                            div()
                                .text_size(px(10.))
                                .font_family(mono_font())
                                .opacity(0.75)
                                .child(label),
                        )
                    })
                    .when(!peer.allow_remote_manage, |el| {
                        el.child(icon_svg("lock", px(12.), theme.signal_amber))
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_peer(Some(peer_id.clone()), cx);
                    })),
            );
        }

        card(theme)
            .p(px(12.))
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.))
            .text_size(px(12.))
            .child(section_label(theme, "TARGET MACHINE").mr(px(4.)))
            .child(bar)
    }

    fn render_active_runtime_card(
        &self,
        theme: &BibuTheme,
        selected_peer: Option<&RemotePeer>,
        effective_installed: &[InstalledRuntimeRecord],
        effective_active_id: Option<&str>,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_remote = selected_peer.is_some();
        let active_label = effective_active_id
            .and_then(|id| effective_installed.iter().find(|r| r.id == id))
            .map(|rt| format!("{} ({})", rt.display_name, rt.tag))
            .unwrap_or_else(|| {
                if effective_installed.is_empty() {
                    "No runtime installed yet".to_string()
                } else {
                    "Select runtime…".to_string()
                }
            });

        let mut select_col = div().min_w(px(260.)).flex().flex_col().gap(px(4.)).child(
            select_trigger(theme, "rt-active-select", active_label).on_click(cx.listener(
                |this, _, _, cx| {
                    this.active_rt_dropdown_open = !this.active_rt_dropdown_open;
                    cx.notify();
                },
            )),
        );

        if self.active_rt_dropdown_open {
            let mut panel = select_dropdown_panel(theme);
            if effective_installed.is_empty() {
                panel = panel.child(
                    div()
                        .px(px(8.))
                        .py(px(6.))
                        .text_size(px(11.))
                        .text_color(theme.label_tertiary)
                        .child("No runtime installed yet"),
                );
            } else {
                for rt in effective_installed {
                    let rt_id = rt.id.clone();
                    let selected = effective_active_id == Some(rt.id.as_str());
                    panel = panel.child(
                        select_option_row(
                            theme,
                            format!("rt-active-opt-{}", rt.id),
                            format!("{} ({})", rt.display_name, rt.tag),
                            selected,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.active_rt_dropdown_open = false;
                            this.handle_set_active(rt_id.clone(), cx);
                        })),
                    );
                }
            }
            select_col = select_col.child(panel);
        }

        let title = match selected_peer {
            Some(p) => format!("Active Default Runtime on {}", p.device_name),
            None => "Active Default GGUF Runtime".to_string(),
        };

        let mut c = card(theme).text_size(px(12.)).child(
            div()
                .p(px(16.))
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.label_primary)
                                .child(title),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.label_secondary)
                                .child("Used for JIT loading, Model Server, and Quick Load unless overridden per-model."),
                        ),
                )
                .child(select_col),
        );

        if !is_remote {
            let auto_check = self
                .settings
                .as_ref()
                .is_some_and(|s| s.auto_check_runtime_updates);
            let old_keep = self
                .settings
                .as_ref()
                .map(|s| s.old_runtimes_to_keep)
                .unwrap_or(0);

            let auto_row = div()
                .p(px(16.))
                .border_t_1()
                .border_color(theme.border_hairline)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.label_primary)
                                .child("Check for new llama.cpp releases on launch"),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.label_secondary)
                                .child("Queries GitHub Releases directly from ggml-org/llama.cpp"),
                        ),
                )
                .child(
                    toggle_switch(
                        theme,
                        "rt-auto-check-toggle",
                        auto_check,
                        ToggleColor::Accent,
                        ToggleSize::Md,
                        self.settings.is_none(),
                    )
                    .when_some(self.settings.clone(), |sw, cur| {
                        sw.on_click(cx.listener(move |this, _, _, cx| {
                            let mut next = cur.clone();
                            next.auto_check_runtime_updates = !next.auto_check_runtime_updates;
                            this.settings = Some(next.clone());
                            cx.emit(RuntimeViewEvent::SaveSettings(next));
                            cx.notify();
                        }))
                    }),
                );

            let hover_bg = theme.bg_control_hover;
            let keep_row = div()
                .p(px(16.))
                .border_t_1()
                .border_color(theme.border_hairline)
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.label_primary)
                                .child("Old builds to keep per runtime"),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.label_secondary)
                                .child("Removes older builds of the same backend (e.g. CUDA, Vulkan, CPU) when installing a new one. Default 0 keeps only the latest."),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .rounded(px(8.))
                        .bg(theme.bg_surface_inset)
                        .border_1()
                        .border_color(theme.border_hairline)
                        .p(px(2.))
                        .gap(px(2.))
                        .child(
                            div()
                                .id("rt-keep-dec")
                                .size(px(24.))
                                .rounded(px(6.))
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(13.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.label_primary)
                                .cursor_pointer()
                                .when(old_keep == 0 || self.settings.is_none(), |d| {
                                    d.opacity(0.4).cursor_not_allowed()
                                })
                                .when(old_keep > 0 && self.settings.is_some(), |d| {
                                    d.hover(move |s| s.bg(hover_bg))
                                })
                                .child("−")
                                .when_some(self.settings.clone(), |btn, cur| {
                                    btn.on_click(cx.listener(move |this, _, _, cx| {
                                        if cur.old_runtimes_to_keep == 0 {
                                            return;
                                        }
                                        let mut next = cur.clone();
                                        next.old_runtimes_to_keep =
                                            next.old_runtimes_to_keep.saturating_sub(1);
                                        this.settings = Some(next.clone());
                                        cx.emit(RuntimeViewEvent::SaveSettings(next));
                                        cx.notify();
                                    }))
                                }),
                        )
                        .child(
                            div()
                                .min_w(px(32.))
                                .px(px(6.))
                                .text_center()
                                .font_family(mono_font())
                                .text_size(px(12.))
                                .text_color(theme.label_primary)
                                .child(old_keep.to_string()),
                        )
                        .child(
                            div()
                                .id("rt-keep-inc")
                                .size(px(24.))
                                .rounded(px(6.))
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(13.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.label_primary)
                                .cursor_pointer()
                                .when(self.settings.is_none(), |d| {
                                    d.opacity(0.4).cursor_not_allowed()
                                })
                                .when(self.settings.is_some(), |d| {
                                    d.hover(move |s| s.bg(hover_bg))
                                })
                                .child("+")
                                .when_some(self.settings.clone(), |btn, cur| {
                                    btn.on_click(cx.listener(move |this, _, _, cx| {
                                        let mut next = cur.clone();
                                        next.old_runtimes_to_keep =
                                            next.old_runtimes_to_keep.saturating_add(1);
                                        this.settings = Some(next.clone());
                                        cx.emit(RuntimeViewEvent::SaveSettings(next));
                                        cx.notify();
                                    }))
                                }),
                        ),
                );

            c = c.child(auto_row).child(keep_row);
        }

        c
    }

    fn render_installed_section(
        &self,
        theme: &BibuTheme,
        is_remote: bool,
        effective_installed: &[InstalledRuntimeRecord],
        effective_active_id: Option<&str>,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut list = card(theme).overflow_hidden();
        for (idx, rt) in effective_installed.iter().enumerate() {
            let is_active = effective_active_id == Some(rt.id.as_str());
            let is_vllm = is_vllm_rec(rt);
            let is_basalt = is_basalt_rec(rt);
            let is_strata = is_strata_rec(rt);
            let engine_label = if is_vllm {
                "vllm"
            } else if is_basalt {
                "basalt"
            } else if is_strata {
                "strata"
            } else {
                "llama.cpp"
            };
            let engine_badge = if is_vllm || is_basalt || is_strata {
                badge_accent(theme, engine_label).font_family(mono_font())
            } else {
                badge(theme, engine_label).font_family(mono_font())
            };

            let rt_id_active = rt.id.clone();
            let rt_id_remove = rt.id.clone();
            let install_dir = rt.install_dir.clone();
            let hover_bg = theme.bg_control_hover;
            let hover_border = theme.border_strong;
            let red_soft = theme.signal_red_soft;

            let row = div()
                .p(px(14.))
                .when(idx > 0, |d| {
                    d.border_t_1().border_color(theme.border_hairline)
                })
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .text_size(px(12.))
                .child(
                    div()
                        .min_w_0()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .gap(px(3.))
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .items_center()
                                .gap(px(8.))
                                .child(icon_svg("activity", px(14.), theme.accent_text))
                                .child(
                                    div()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.label_primary)
                                        .child(rt.display_name.clone()),
                                )
                                .child(engine_badge.text_size(px(10.)))
                                .child(
                                    badge(theme, rt.tag.clone())
                                        .font_family(mono_font())
                                        .text_size(px(10.)),
                                )
                                .when(rt.is_custom, |r| {
                                    r.child(badge_purple(theme, "Custom").text_size(px(10.)))
                                })
                                .when(is_active, |r| {
                                    r.child(
                                        badge_green(theme, "ACTIVE")
                                            .text_size(px(10.))
                                            .font_weight(FontWeight::SEMIBOLD),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_family(mono_font())
                                .text_color(theme.label_tertiary)
                                .truncate()
                                .child(format!(
                                    "{} · {}",
                                    rt.server_exe,
                                    format_bytes(rt.size_bytes)
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .flex_shrink_0()
                        .when(
                            !is_active && !is_strata && !is_basalt && !is_vllm,
                            |actions| {
                                actions.child(
                                    div()
                                        .id(format!("rt-set-active-{}", rt.id))
                                        .h(px(28.))
                                        .px(px(10.))
                                        .rounded(px(7.))
                                        .bg(theme.bg_surface)
                                        .border_1()
                                        .border_color(theme.border_hairline)
                                        .text_size(px(11.))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.label_primary)
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .cursor_pointer()
                                        .hover(move |s| s.bg(hover_bg).border_color(hover_border))
                                        .child("Set Active")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.handle_set_active(rt_id_active.clone(), cx);
                                        })),
                                )
                            },
                        )
                        .when(!is_remote && !is_vllm, |actions| {
                            actions.child(
                                btn_ghost(theme, format!("rt-open-{}", rt.id))
                                    .size(px(28.))
                                    .child(icon_svg("folder-open", px(14.), theme.label_secondary))
                                    .on_click(move |_, _, _| {
                                        let _ =
                                            service_models::reveal_in_explorer(install_dir.clone());
                                    }),
                            )
                        })
                        .child(
                            btn_ghost(theme, format!("rt-remove-{}", rt.id))
                                .size(px(28.))
                                .hover(move |s| s.bg(red_soft))
                                .child(icon_svg("trash-2", px(14.), theme.label_secondary))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.handle_uninstall(rt_id_remove.clone(), cx);
                                })),
                        ),
                );
            list = list.child(row);
        }

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(section_label(
                theme,
                format!("INSTALLED BUILDS ({})", effective_installed.len()),
            ))
            .child(list)
    }

    fn render_engine_selector(
        &self,
        theme: &BibuTheme,
        is_remote: bool,
        blackwell_matched: bool,
        sm_label: Option<&str>,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut bar = segmented_bar(theme).flex_wrap();

        let tabs = [
            (RuntimeEngine::LlamaCpp, "llama.cpp (GGUF)"),
            (RuntimeEngine::Basalt, "Basalt (.basalt · sm120/121)"),
            (RuntimeEngine::Vllm, "vLLM (Docker · Safetensors)"),
            (RuntimeEngine::Strata, "Strata (MoE GGUF)"),
        ];

        for (engine, label) in tabs {
            let active = self.engine_tab == engine;
            let show_rec = engine == RuntimeEngine::Basalt && !is_remote && blackwell_matched;
            bar = bar.child(
                seg_item(theme, format!("rt-engine-{}", engine.as_api_str()), active)
                    .child(label)
                    .when(show_rec, |el| {
                        el.child(
                            badge_accent(theme, "Recommended")
                                .py(px(0.))
                                .px(px(6.))
                                .text_size(px(10.))
                                .child(icon_svg("sparkles", px(10.), theme.accent_text)),
                        )
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.set_engine_tab(engine, cx);
                    })),
            );
        }

        card(theme)
            .p(px(12.))
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(12.))
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.))
                    .child(section_label(theme, "INFERENCE ENGINE").mr(px(4.)))
                    .child(bar),
            )
            .when(
                !is_remote && blackwell_matched && self.engine_tab == RuntimeEngine::Basalt,
                |c| {
                    c.child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.accent_text)
                            .child(format!(
                                "NVIDIA Blackwell ({}) detected — requires CUDA 13 & Python 3.12+",
                                sm_label.unwrap_or("sm_120")
                            )),
                    )
                },
            )
    }

    fn render_strata_prereqs(
        &self,
        theme: &BibuTheme,
        selected_peer: Option<&RemotePeer>,
        effective_installed: &[InstalledRuntimeRecord],
        cx: &mut Context<Self>,
    ) -> Div {
        let host = selected_peer
            .map(|p| p.device_name.as_str())
            .unwrap_or("This Machine");
        let has_strata = effective_installed.iter().any(is_strata_rec);
        let can_detect = self.strata_prereqs.as_ref().is_some_and(|p| p.cli_found) && !has_strata;

        let mut header_actions = div().flex().items_center().gap(px(8.));
        if can_detect {
            header_actions = header_actions.child(
                icon_btn_primary(
                    theme,
                    "rt-detect-strata",
                    if self.detecting_strata {
                        "loader-2"
                    } else {
                        "check"
                    },
                    12.,
                    "Detect & Register Existing CLI",
                    self.detecting_strata,
                )
                .h(px(28.))
                .px(px(10.))
                .text_size(px(11.))
                .on_click(cx.listener(|this, _, _, cx| {
                    if !this.detecting_strata {
                        this.handle_detect_strata(cx);
                    }
                })),
            );
        }
        header_actions = header_actions.child(
            icon_btn_secondary(
                theme,
                "rt-recheck-strata",
                "refresh-cw",
                12.,
                "Re-check",
                self.loading_prereqs,
            )
            .h(px(28.))
            .px(px(10.))
            .text_size(px(11.))
            .on_click(cx.listener(|this, _, _, cx| {
                if !this.loading_prereqs {
                    this.refresh_strata_prereqs(cx);
                }
            })),
        );

        let mut c = card(theme)
            .p(px(14.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(icon_svg("terminal", px(16.), theme.accent_text))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(format!("Strata CLI Prerequisites ({host})")),
                            ),
                    )
                    .child(header_actions),
            );

        if let Some(ref p) = self.strata_prereqs {
            let cli_val = if p.cli_found {
                p.cli_version
                    .clone()
                    .unwrap_or_else(|| "Detected".to_string())
            } else {
                "Not installed".to_string()
            };
            let installer_val = if p.installer_available {
                "Headless script ready (no GUI)"
            } else {
                "Shell/PowerShell missing"
            };
            c = c.child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(8.))
                    .child(prereq_tile(
                        theme,
                        if p.os_supported {
                            "check-circle-2"
                        } else {
                            "x-circle"
                        },
                        if p.os_supported {
                            theme.signal_green
                        } else {
                            theme.signal_red
                        },
                        "OS Platform",
                        format!("{} / {}", p.os, p.arch),
                        None,
                        true,
                    ))
                    .child(prereq_tile(
                        theme,
                        if p.cli_found {
                            "check-circle-2"
                        } else {
                            "alert-triangle"
                        },
                        if p.cli_found {
                            theme.signal_green
                        } else {
                            theme.signal_amber
                        },
                        "Strata CLI",
                        cli_val,
                        p.cli_path.clone(),
                        true,
                    ))
                    .child(prereq_tile(
                        theme,
                        if p.has_supported_gpu {
                            "check-circle-2"
                        } else {
                            "alert-triangle"
                        },
                        if p.has_supported_gpu {
                            theme.signal_green
                        } else {
                            theme.signal_amber
                        },
                        "Accelerator",
                        p.gpu_backend_hint.clone(),
                        None,
                        false,
                    ))
                    .child(prereq_tile(
                        theme,
                        if p.installer_available {
                            "check-circle-2"
                        } else {
                            "x-circle"
                        },
                        if p.installer_available {
                            theme.signal_green
                        } else {
                            theme.signal_red
                        },
                        "CLI Installer",
                        installer_val,
                        None,
                        false,
                    )),
            );
            if let Some(ref detail) = p.detail {
                c = c.child(
                    div()
                        .text_size(px(11.))
                        .text_color(theme.label_secondary)
                        .child(detail.clone()),
                );
            }
        } else if self.loading_prereqs {
            c = c.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(11.))
                    .text_color(theme.label_secondary)
                    .child(icon_svg("loader-2", px(14.), theme.label_secondary))
                    .child("Probing Strata CLI & hardware…"),
            );
        }

        c
    }

    fn render_vllm_prereqs(
        &self,
        theme: &BibuTheme,
        selected_peer: Option<&RemotePeer>,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_remote = selected_peer.is_some();
        let host = selected_peer
            .map(|p| p.device_name.as_str())
            .unwrap_or("This Machine");

        let mut c = card(theme)
            .p(px(14.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(icon_svg("terminal", px(16.), theme.accent_text))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(format!("vLLM Docker Prerequisites ({host})")),
                            ),
                    )
                    .child(
                        icon_btn_secondary(
                            theme,
                            "rt-recheck-vllm",
                            "refresh-cw",
                            12.,
                            "Re-check Docker",
                            self.loading_prereqs,
                        )
                        .h(px(28.))
                        .px(px(10.))
                        .text_size(px(11.))
                        .on_click(cx.listener(|this, _, _, cx| {
                            if !this.loading_prereqs {
                                this.refresh_vllm_prereqs(cx);
                            }
                        })),
                    ),
            );

        if let Some(ref p) = self.vllm_prereqs {
            let gpu_ok = p.nvidia_gpu_ready || p.rocm_gpu_ready;
            let gpu_val = if p.nvidia_gpu_ready {
                "NVIDIA CUDA Ready"
            } else if p.rocm_gpu_ready {
                "AMD ROCm Ready"
            } else {
                "Check Container Toolkit"
            };
            let daemon_val = if p.docker_running {
                format!(
                    "Running ({})",
                    p.docker_os_type.as_deref().unwrap_or("linux")
                )
            } else {
                "Daemon not running".to_string()
            };

            c = c.child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(8.))
                    .child(prereq_tile(
                        theme,
                        if p.docker_found {
                            "check-circle-2"
                        } else {
                            "x-circle"
                        },
                        if p.docker_found {
                            theme.signal_green
                        } else {
                            theme.signal_red
                        },
                        "Docker CLI",
                        p.docker_version
                            .clone()
                            .unwrap_or_else(|| "Not installed".to_string()),
                        None,
                        true,
                    ))
                    .child(prereq_tile(
                        theme,
                        if p.docker_running {
                            "check-circle-2"
                        } else {
                            "x-circle"
                        },
                        if p.docker_running {
                            theme.signal_green
                        } else {
                            theme.signal_red
                        },
                        "Docker Daemon",
                        daemon_val,
                        None,
                        true,
                    ))
                    .child(prereq_tile(
                        theme,
                        if gpu_ok {
                            "check-circle-2"
                        } else {
                            "alert-triangle"
                        },
                        if gpu_ok {
                            theme.signal_green
                        } else {
                            theme.signal_amber
                        },
                        "Container GPU",
                        gpu_val,
                        None,
                        true,
                    ))
                    .child(prereq_tile(
                        theme,
                        "check-circle-2",
                        theme.accent_text,
                        "Execution Mode",
                        if p.running_in_docker {
                            "Docker sibling"
                        } else {
                            "Host Docker"
                        },
                        None,
                        true,
                    )),
            );
            if let Some(ref detail) = p.detail {
                c = c.child(
                    card_inset(theme)
                        .px(px(12.))
                        .py(px(8.))
                        .font_family(mono_font())
                        .text_size(px(11.))
                        .text_color(theme.label_secondary)
                        .child(detail.clone()),
                );
            }
        } else if self.loading_prereqs {
            c = c.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(11.))
                    .text_color(theme.label_secondary)
                    .child(icon_svg("loader-2", px(14.), theme.label_secondary))
                    .child("Inspecting Docker daemon & GPU runtime…"),
            );
        }

        if !is_remote {
            let can_register =
                !self.custom_vllm_image_draft.trim().is_empty() && !self.registering_vllm;
            let mut backend_picker = div().w(px(132.)).flex().flex_col().gap(px(4.)).child(
                select_trigger(
                    theme,
                    "rt-vllm-backend-select",
                    self.custom_vllm_backend.as_str(),
                )
                .h(px(26.))
                .font_family(mono_font())
                .text_size(px(11.))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.vllm_backend_dropdown_open = !this.vllm_backend_dropdown_open;
                    cx.notify();
                })),
            );
            if self.vllm_backend_dropdown_open {
                backend_picker = backend_picker.child(
                    select_dropdown_panel(theme)
                        .child(
                            select_option_row(
                                theme,
                                "rt-vllm-backend-cuda",
                                "vllm-cuda",
                                self.custom_vllm_backend == VllmBackend::Cuda,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.custom_vllm_backend = VllmBackend::Cuda;
                                this.vllm_backend_dropdown_open = false;
                                cx.notify();
                            })),
                        )
                        .child(
                            select_option_row(
                                theme,
                                "rt-vllm-backend-rocm",
                                "vllm-rocm",
                                self.custom_vllm_backend == VllmBackend::Rocm,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.custom_vllm_backend = VllmBackend::Rocm;
                                this.vllm_backend_dropdown_open = false;
                                cx.notify();
                            })),
                        ),
                );
            }

            let hover_bg = theme.bg_control_hover;
            let hover_border = theme.border_strong;
            c = c.child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .flex_wrap()
                    .items_start()
                    .gap(px(8.))
                    .child(
                        div()
                            .h(px(26.))
                            .flex()
                            .items_center()
                            .text_size(px(11.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.label_secondary)
                            .child("Register Custom vLLM Image:"),
                    )
                    .child(
                        styled_input_sm(&self.custom_vllm_image_input, theme)
                            .flex_1()
                            .min_w(px(220.))
                            .font_family(mono_font()),
                    )
                    .child(backend_picker)
                    .child(
                        div()
                            .id("rt-register-vllm-btn")
                            .h(px(26.))
                            .px(px(12.))
                            .rounded(px(7.))
                            .bg(theme.bg_surface)
                            .border_1()
                            .border_color(theme.border_hairline)
                            .text_size(px(11.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.label_primary)
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .when(!can_register, |b| b.opacity(0.45).cursor_not_allowed())
                            .when(can_register, |b| {
                                b.hover(move |s| s.bg(hover_bg).border_color(hover_border))
                            })
                            .child(if self.registering_vllm {
                                "Adding…"
                            } else {
                                "Register Image"
                            })
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.handle_register_custom_vllm(window, cx);
                            })),
                    ),
            );
        }

        c
    }

    fn render_basalt_prereqs(
        &self,
        theme: &BibuTheme,
        selected_peer: Option<&RemotePeer>,
        cx: &mut Context<Self>,
    ) -> Div {
        let host = selected_peer
            .map(|p| p.device_name.as_str())
            .unwrap_or("This Machine");

        let mut c = card(theme)
            .p(px(14.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(icon_svg("terminal", px(16.), theme.accent_text))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(format!("Basalt Prerequisites ({host})")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(
                                icon_btn_secondary(
                                    theme,
                                    "rt-recheck-basalt",
                                    "refresh-cw",
                                    12.,
                                    "Re-check",
                                    self.loading_prereqs,
                                )
                                .h(px(28.))
                                .px(px(10.))
                                .text_size(px(11.))
                                .on_click(cx.listener(
                                    |this, _, _, cx| {
                                        if !this.loading_prereqs {
                                            this.refresh_basalt_prereqs(cx);
                                        }
                                    },
                                )),
                            )
                            .child(
                                icon_btn_secondary(
                                    theme,
                                    "rt-toggle-basalt-guide",
                                    if self.show_prereq_guide {
                                        "chevron-down"
                                    } else {
                                        "chevron-right"
                                    },
                                    12.,
                                    "Setup Guide",
                                    false,
                                )
                                .h(px(28.))
                                .px(px(10.))
                                .text_size(px(11.))
                                .on_click(cx.listener(
                                    |this, _, _, cx| {
                                        this.show_prereq_guide = !this.show_prereq_guide;
                                        cx.notify();
                                    },
                                )),
                            ),
                    ),
            );

        if let Some(ref p) = self.basalt_prereqs {
            let cuda_ok = p.cuda_driver_ok && p.cuda13_runtime_found;
            let python_val = format!(
                "{}{}",
                p.python_version.as_deref().unwrap_or("Not found"),
                if p.venv_ready { " · .venv ready" } else { "" }
            );
            let python_sub = if p.python_ok {
                if p.venv_ready {
                    "Python environment ready"
                } else {
                    "Auto .venv created on install"
                }
            } else {
                "Python 3.12+ required"
            };

            c =
                c.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(8.))
                        .child(prereq_tile(
                            theme,
                            if p.os_supported {
                                "check-circle-2"
                            } else {
                                "x-circle"
                            },
                            if p.os_supported {
                                theme.signal_green
                            } else {
                                theme.signal_red
                            },
                            "OS Platform",
                            format!("{} / {}", p.os, p.arch),
                            Some(
                                if p.os_supported {
                                    "Supported (Win/Linux)"
                                } else {
                                    "macOS unsupported (CUDA 13)"
                                }
                                .to_string(),
                            ),
                            true,
                        ))
                        .child(prereq_tile(
                            theme,
                            if p.gpu_supported {
                                "check-circle-2"
                            } else {
                                "alert-triangle"
                            },
                            if p.gpu_supported {
                                theme.signal_green
                            } else {
                                theme.signal_amber
                            },
                            "Blackwell GPU",
                            p.gpu_sm_label
                                .clone()
                                .unwrap_or_else(|| "Not detected".to_string()),
                            Some("Requires sm_120 or sm_121".to_string()),
                            true,
                        ))
                        .child(prereq_tile(
                            theme,
                            if cuda_ok {
                                "check-circle-2"
                            } else {
                                "x-circle"
                            },
                            if cuda_ok {
                                theme.signal_green
                            } else {
                                theme.signal_red
                            },
                            "CUDA 13 Driver & DLLs",
                            format!(
                                "Driver {} · {}",
                                p.cuda_driver_version.as_deref().unwrap_or("—"),
                                if p.cuda13_runtime_found {
                                    "Libs OK"
                                } else {
                                    "Libs missing"
                                }
                            ),
                            Some(p.cuda13_runtime_source.clone().unwrap_or_else(|| {
                                "Install CUDA 13 or llama.cpp CUDA 13".to_string()
                            })),
                            true,
                        ))
                        .child(prereq_tile(
                            theme,
                            if p.python_ok {
                                "check-circle-2"
                            } else {
                                "x-circle"
                            },
                            if p.python_ok {
                                theme.signal_green
                            } else {
                                theme.signal_red
                            },
                            "Python 3.12+ & .venv",
                            python_val,
                            Some(python_sub.to_string()),
                            true,
                        )),
                );
        } else if self.loading_prereqs {
            c = c.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(11.))
                    .text_color(theme.label_secondary)
                    .child(icon_svg("loader-2", px(14.), theme.label_secondary))
                    .child("Checking Python & CUDA 13 environment…"),
            );
        }

        if self.show_prereq_guide {
            let mut os_bar = segmented_bar(theme);
            for os_key in [GuideOs::Windows, GuideOs::Linux, GuideOs::Macos] {
                let active = self.guide_os == os_key;
                os_bar = os_bar.child(
                    seg_item(theme, format!("rt-guide-os-{}", os_key.label()), active)
                        .py(px(2.))
                        .px(px(10.))
                        .text_size(px(11.))
                        .child(os_key.label())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.guide_os = os_key;
                            cx.notify();
                        })),
                );
            }

            let guide_body = match self.guide_os {
                GuideOs::Windows => div()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .text_color(theme.label_secondary)
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(4.))
                            .child("1. GPU & Driver: NVIDIA Blackwell (")
                            .child(code_chip(theme, "sm_120"))
                            .child("RTX 50xx /")
                            .child(code_chip(theme, "sm_121"))
                            .child("RTX Spark ARM64) with Driver R580+ (R616+ on ARM64)."),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(4.))
                            .child("2. CUDA 13 DLLs: Install")
                            .child(code_chip(theme, "NVIDIA CUDA Toolkit 13.x"))
                            .child(", or install any")
                            .child(code_chip(theme, "llama.cpp CUDA 13"))
                            .child("runtime in the llama.cpp tab (BibuLM shares its")
                            .child(code_chip(theme, "cudart64_13.dll"))
                            .child(")."),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(4.))
                            .child("3. Python 3.12+:")
                            .child(code_chip(theme, "winget install Python.Python.3.12"))
                            .child("(BibuLM auto-creates .venv; manually:")
                            .child(code_chip(
                                theme,
                                "py -3.12 -m venv .venv && .venv\\Scripts\\pip install -r requirements.txt",
                            ))
                            .child(")."),
                    ),
                GuideOs::Linux => div()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .text_color(theme.label_secondary)
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(4.))
                            .child("1. Distro & Driver: Ubuntu 24.04+ (")
                            .child(code_chip(theme, "glibc >= 2.38"))
                            .child(", x64")
                            .child(code_chip(theme, "sm_120"))
                            .child("or DGX Spark ARM64")
                            .child(code_chip(theme, "sm_121"))
                            .child("), NVIDIA Driver")
                            .child(code_chip(theme, "580.95.05+"))
                            .child("."),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(4.))
                            .child("2. CUDA 13:")
                            .child(code_chip(theme, "sudo apt install cuda-toolkit-13-0"))
                            .child("(or llama.cpp CUDA 13 libs in BibuLM)."),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(4.))
                            .child("3. Python 3.12+:")
                            .child(code_chip(theme, "sudo apt install python3.12 python3.12-venv"))
                            .child("(manually:")
                            .child(code_chip(
                                theme,
                                "python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt",
                            ))
                            .child(")."),
                    ),
                GuideOs::Macos => div().text_color(theme.signal_amber).child(
                    "Basalt is not supported on macOS. Basalt runs exclusively on NVIDIA Blackwell (sm_120 / sm_121) with CUDA 13 on Windows and Linux. On macOS (Apple Silicon), use llama.cpp (Metal) with GGUF models instead.",
                ),
            };

            c = c.child(
                card_inset(theme)
                    .p(px(12.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .text_size(px(11.))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child("Quick Install Guide (Windows / Linux / macOS)"),
                            )
                            .child(os_bar),
                    )
                    .child(guide_body),
            );
        }

        c
    }

    fn render_releases_section(
        &self,
        theme: &BibuTheme,
        selected_peer: Option<&RemotePeer>,
        effective_installed: &[InstalledRuntimeRecord],
        target_platform_label: &str,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_remote = selected_peer.is_some();
        let selected_release = self
            .releases
            .iter()
            .find(|r| r.tag_name == self.selected_tag)
            .or_else(|| self.releases.first());

        let mut left_controls = div().flex().flex_wrap().items_start().gap(px(10.)).child(
            div()
                .h(px(30.))
                .flex()
                .items_center()
                .child(section_label(theme, "OFFICIAL GITHUB RELEASES")),
        );

        if let Some(rel) = selected_release {
            let rel_idx = self
                .releases
                .iter()
                .position(|r| r.tag_name == rel.tag_name)
                .unwrap_or(0);
            let rel_label = format!(
                "{}{} — {}",
                rel.tag_name,
                if rel_idx == 0 { " (Latest)" } else { "" },
                format_relative_date(&rel.published_at)
            );
            let mut rel_picker = div().min_w(px(240.)).flex().flex_col().gap(px(4.)).child(
                select_trigger(theme, "rt-release-select", rel_label)
                    .font_family(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.release_dropdown_open = !this.release_dropdown_open;
                        cx.notify();
                    })),
            );
            if self.release_dropdown_open {
                let mut panel = select_dropdown_panel(theme)
                    .id("rt-release-dropdown-scroll")
                    .max_h(px(260.))
                    .overflow_y_scroll();
                for (i, r) in self.releases.iter().enumerate() {
                    let tag = r.tag_name.clone();
                    let opt_label = format!(
                        "{}{} — {}",
                        r.tag_name,
                        if i == 0 { " (Latest)" } else { "" },
                        format_relative_date(&r.published_at)
                    );
                    panel = panel.child(
                        select_option_row(
                            theme,
                            format!("rt-rel-opt-{}", r.tag_name),
                            opt_label,
                            r.tag_name == rel.tag_name,
                        )
                        .font_family(mono_font())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.selected_tag = tag.clone();
                            this.release_dropdown_open = false;
                            this.show_notes = false;
                            cx.notify();
                        })),
                    );
                }
                rel_picker = rel_picker.child(panel);
            }
            left_controls = left_controls.child(rel_picker);
        }

        let compat_label = if self.compatible_only {
            match selected_peer {
                Some(p) => format!("Compatible with {}", p.device_name),
                None => "Compatible with my hardware".to_string(),
            }
        } else if is_remote {
            format!("Show all {target_platform_label} builds")
        } else {
            "Show all builds for this platform".to_string()
        };

        let compat_opt_true = match selected_peer {
            Some(p) => format!("Compatible with {}", p.device_name),
            None => "Compatible with my hardware".to_string(),
        };
        let compat_opt_false = if is_remote {
            format!("Show all {target_platform_label} builds")
        } else {
            "Show all builds for this platform".to_string()
        };

        let mut compat_picker = div().min_w(px(230.)).flex().flex_col().gap(px(4.)).child(
            select_trigger(theme, "rt-compat-select", compat_label).on_click(cx.listener(
                |this, _, _, cx| {
                    this.compat_dropdown_open = !this.compat_dropdown_open;
                    cx.notify();
                },
            )),
        );
        if self.compat_dropdown_open {
            compat_picker = compat_picker.child(
                select_dropdown_panel(theme)
                    .child(
                        select_option_row(
                            theme,
                            "rt-compat-opt-yes",
                            compat_opt_true,
                            self.compatible_only,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.compatible_only = true;
                            this.compat_dropdown_open = false;
                            cx.notify();
                        })),
                    )
                    .child(
                        select_option_row(
                            theme,
                            "rt-compat-opt-no",
                            compat_opt_false,
                            !self.compatible_only,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.compatible_only = false;
                            this.compat_dropdown_open = false;
                            cx.notify();
                        })),
                    ),
            );
        }

        let toolbar = div()
            .flex()
            .flex_wrap()
            .items_start()
            .justify_between()
            .gap(px(12.))
            .child(left_controls)
            .child(compat_picker);

        let body = if self.loading_releases {
            let prefix = if self.engine_tab == RuntimeEngine::Vllm {
                "Docker images & "
            } else {
                ""
            };
            card(theme)
                .py(px(48.))
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(8.))
                .text_size(px(12.))
                .text_color(theme.label_secondary)
                .child(icon_svg("loader-2", px(20.), theme.accent))
                .child(format!(
                    "Fetching latest {prefix}builds from {}…",
                    self.engine_tab.repo_label()
                ))
        } else if let Some(ref err) = self.release_error {
            alert_banner(
                theme.signal_red_soft,
                theme.signal_red_border,
                theme.signal_red,
                "x-circle",
                format!(
                    "Failed to query GitHub Releases: {err}. You can configure a GitHub PAT in Settings if rate-limited."
                ),
            )
        } else if let Some(rel) = selected_release {
            let visible_variants: Vec<&RuntimeBackendVariant> = rel
                .variants
                .iter()
                .filter(|v| !self.compatible_only || v.compatible)
                .collect();
            let any_busy =
                self.installing_id.is_some() || (!is_remote && self.has_active_local_runtime_job());

            let mut list_card = card(theme).overflow_hidden();
            if visible_variants.is_empty() {
                list_card = list_card.child(
                    div()
                        .py(px(28.))
                        .px(px(16.))
                        .text_center()
                        .text_size(px(12.))
                        .text_color(theme.label_secondary)
                        .child("No compatible builds for this filter. Switch to \"Show all builds\" to inspect other assets."),
                );
            } else {
                for (idx, v) in visible_variants.iter().enumerate() {
                    let already_installed = effective_installed.iter().any(|r| r.id == v.id);
                    let active_job = if is_remote {
                        None
                    } else {
                        self.matching_local_job_for(&v.id)
                    };
                    let is_busy = self.installing_id.as_deref() == Some(v.id.as_str())
                        || active_job.is_some();
                    let assets_text = v
                        .assets
                        .iter()
                        .map(|a| a.name.as_str())
                        .collect::<Vec<_>>()
                        .join(" + ");
                    let size_suffix = if v.total_size_bytes > 0 {
                        format!(" {}", format_bytes(v.total_size_bytes))
                    } else {
                        String::new()
                    };
                    let install_label = if is_busy {
                        if is_remote {
                            "Starting…".to_string()
                        } else {
                            "Installing…".to_string()
                        }
                    } else if is_remote {
                        format!("Install on Server{size_suffix}")
                    } else if v.backend.starts_with("vllm") {
                        format!("Pull Docker Image{size_suffix}")
                    } else {
                        format!("Install{size_suffix}")
                    };

                    let variant_clone = (*v).clone();
                    let notes_clone =
                        (!rel.release_notes.is_empty()).then(|| rel.release_notes.clone());

                    let action = if already_installed {
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .px(px(12.))
                            .py(px(6.))
                            .text_size(px(12.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.signal_green)
                            .child(icon_svg("check", px(16.), theme.signal_green))
                            .child("Installed")
                            .into_any_element()
                    } else {
                        icon_btn_primary(
                            theme,
                            format!("rt-install-{}", v.id),
                            if is_busy { "loader-2" } else { "download" },
                            14.,
                            install_label,
                            any_busy,
                        )
                        .px(px(14.))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if !any_busy {
                                this.handle_install(variant_clone.clone(), notes_clone.clone(), cx);
                            }
                        }))
                        .into_any_element()
                    };

                    let row_hover_bg = theme.bg_control;
                    let row = div()
                        .p(px(16.))
                        .when(idx > 0, |d| {
                            d.border_t_1().border_color(theme.border_hairline)
                        })
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .justify_between()
                        .gap(px(12.))
                        .text_size(px(12.))
                        .hover(move |s| s.bg(row_hover_bg))
                        .child(
                            div()
                                .min_w_0()
                                .flex_1()
                                .flex()
                                .flex_col()
                                .gap(px(4.))
                                .child(
                                    div()
                                        .flex()
                                        .flex_wrap()
                                        .items_center()
                                        .gap(px(8.))
                                        .child(
                                            div()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.label_primary)
                                                .child(v.display_name.clone()),
                                        )
                                        .child(
                                            badge(theme, v.tag.clone())
                                                .font_family(mono_font())
                                                .text_size(px(10.)),
                                        )
                                        .when(v.recommended, |r| {
                                            r.child(
                                                badge_accent(theme, "Recommended")
                                                    .text_size(px(10.))
                                                    .child(icon_svg(
                                                        "sparkles",
                                                        px(11.),
                                                        theme.accent_text,
                                                    )),
                                            )
                                        })
                                        .when(!v.compatible, |r| {
                                            r.child(
                                                badge_amber(theme, "Driver/GPU mismatch")
                                                    .text_size(px(10.)),
                                            )
                                        }),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .child(v.description.clone()),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .font_family(mono_font())
                                        .text_color(theme.label_tertiary)
                                        .child(format!("Assets: {assets_text}")),
                                )
                                .when_some(
                                    active_job
                                        .filter(|_| is_busy)
                                        .and_then(|j| j.current_file.clone()),
                                    |col, cur| {
                                        col.child(
                                            div()
                                                .text_size(px(11.))
                                                .font_family(mono_font())
                                                .text_color(theme.accent_text)
                                                .truncate()
                                                .child(cur),
                                        )
                                    },
                                ),
                        )
                        .child(div().flex_shrink_0().child(action));

                    list_card = list_card.child(row);
                }
            }

            if !rel.release_notes.is_empty() {
                let notes_hover_fg = theme.label_primary;
                list_card = list_card.child(
                    div()
                        .border_t_1()
                        .border_color(theme.border_hairline)
                        .px(px(16.))
                        .py(px(10.))
                        .bg(theme.bg_surface_inset)
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .child(
                            div()
                                .id("rt-toggle-notes")
                                .flex()
                                .items_center()
                                .gap(px(6.))
                                .text_size(px(12.))
                                .text_color(theme.label_secondary)
                                .cursor_pointer()
                                .hover(move |s| s.text_color(notes_hover_fg))
                                .child(icon_svg(
                                    if self.show_notes {
                                        "chevron-down"
                                    } else {
                                        "chevron-right"
                                    },
                                    px(14.),
                                    theme.label_secondary,
                                ))
                                .child(format!("{} — Release notes", rel.tag_name))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_notes = !this.show_notes;
                                    cx.notify();
                                })),
                        )
                        .when(self.show_notes, |footer| {
                            footer.child(
                                div()
                                    .id("rt-release-notes-scroll")
                                    .max_h(px(224.))
                                    .overflow_y_scroll()
                                    .font_family(mono_font())
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child(rel.release_notes.clone()),
                            )
                        }),
                );
            }

            list_card
        } else {
            card(theme)
                .py(px(40.))
                .px(px(16.))
                .flex()
                .flex_col()
                .items_center()
                .gap(px(10.))
                .text_size(px(12.))
                .text_color(theme.label_secondary)
                .child(format!(
                    "No matching {} releases found from GitHub.",
                    self.engine_tab.display_name()
                ))
                .child(
                    icon_btn_secondary(
                        theme,
                        "rt-retry-releases",
                        "refresh-cw",
                        14.,
                        "Retry",
                        false,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.load_data_for_target(cx);
                    })),
                )
        };

        div()
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(toolbar)
            .child(body)
    }
}

impl Render for RuntimeView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());

        let online_peers: Vec<RemotePeer> = self
            .link_peers
            .iter()
            .filter(|p| p.online)
            .cloned()
            .collect();
        let selected_peer = self.selected_peer_cloned();
        let is_remote = selected_peer.is_some();
        let remote_manageable = selected_peer
            .as_ref()
            .is_some_and(|p| p.allow_remote_manage);
        let (blackwell_matched, blackwell_sm) = has_blackwell_sm12x(self.hw_profile.as_ref());

        let effective_installed: &[InstalledRuntimeRecord] = if is_remote {
            self.remote_data
                .as_ref()
                .map(|d| d.installed.as_slice())
                .unwrap_or(&[])
        } else {
            &self.installed
        };
        let effective_active_id: Option<&str> = if is_remote {
            self.remote_data
                .as_ref()
                .and_then(|d| d.active_runtime_id.as_deref())
        } else {
            self.settings
                .as_ref()
                .and_then(|s| s.active_runtime_id.as_deref())
        };
        let target_platform_label = match selected_peer.as_ref() {
            Some(peer) => {
                let raw = self
                    .remote_data
                    .as_ref()
                    .map(|d| d.platform.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(peer.platform.as_str());
                format_platform_label(Some(raw))
            }
            None => "this platform".to_string(),
        };

        let mut header_actions = div().flex().items_center().gap(px(8.));
        if !is_remote {
            header_actions = header_actions.child(
                icon_btn_secondary(
                    &theme,
                    "rt-add-custom",
                    "folder-plus",
                    14.,
                    "Add Custom Binary",
                    false,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.handle_add_custom(cx);
                })),
            );
        }
        header_actions = header_actions.child(
            icon_btn_secondary(
                &theme,
                "rt-check-releases",
                "refresh-cw",
                14.,
                "Check GitHub Releases",
                self.loading_releases,
            )
            .on_click(cx.listener(|this, _, _, cx| {
                if !this.loading_releases {
                    this.load_data_for_target(cx);
                }
            })),
        );

        let mut content = div()
            .max_w(px(1024.))
            .mx_auto()
            .flex()
            .flex_col()
            .gap(px(20.));

        if !online_peers.is_empty() {
            content = content.child(self.render_target_selector(
                &theme,
                &online_peers,
                selected_peer.as_ref(),
                cx,
            ));
        }

        if let Some(ref peer) = selected_peer
            && !remote_manageable
        {
            content = content.child(
                div()
                    .rounded(px(12.))
                    .bg(theme.signal_amber_soft)
                    .border_1()
                    .border_color(theme.signal_amber_border)
                    .p(px(16.))
                    .flex()
                    .items_start()
                    .gap(px(10.))
                    .text_size(px(12.))
                    .child(
                        div()
                            .mt(px(2.))
                            .flex_shrink_0()
                            .child(icon_svg("lock", px(16.), theme.signal_amber)),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.signal_amber)
                                    .child(format!(
                                        "Remote runtime & model management is disabled on {}",
                                        peer.device_name
                                    )),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap(px(4.))
                                    .text_color(theme.label_secondary)
                                    .child("Enable Allow remote install & downloads in that device's BibuLM Link settings (or restart BibuLM-server without")
                                    .child(code_chip(&theme, "--no-remote-manage"))
                                    .child(")."),
                            ),
                    ),
            );
        } else {
            if let Some(ref peer) = selected_peer {
                let gpu_line = self
                    .remote_data
                    .as_ref()
                    .map(|d| short_gpu_summary(&d.gpu_summary))
                    .filter(|s| !s.is_empty())
                    .map(|s| format!(" — {s}"))
                    .unwrap_or_default();
                content = content.child(
                    div()
                        .rounded(px(12.))
                        .bg(theme.accent_soft)
                        .border_1()
                        .border_color(theme.accent_border)
                        .px(px(16.))
                        .py(px(12.))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .text_size(px(12.))
                        .text_color(theme.label_primary)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .min_w_0()
                                .child(icon_svg("cpu", px(16.), theme.accent_text))
                                .child(div().truncate().child(format!(
                                    "Managing {} ({target_platform_label}){gpu_line}",
                                    peer.device_name
                                ))),
                        )
                        .when(self.loading_remote, |row| {
                            row.child(icon_svg("loader-2", px(14.), theme.accent_text))
                        }),
                );
            }

            content = content.child(self.render_active_runtime_card(
                &theme,
                selected_peer.as_ref(),
                effective_installed,
                effective_active_id,
                cx,
            ));

            if let Some(ref notice) = self.remote_notice {
                content = content.child(alert_banner(
                    theme.signal_green_soft,
                    theme.signal_green_border,
                    theme.signal_green,
                    "check-circle-2",
                    notice.clone(),
                ));
            }

            if let Some(ref err) = self.install_error {
                content = content.child(alert_banner(
                    theme.signal_red_soft,
                    theme.signal_red_border,
                    theme.signal_red,
                    "x-circle",
                    err.clone(),
                ));
            }

            if !effective_installed.is_empty() {
                content = content.child(self.render_installed_section(
                    &theme,
                    is_remote,
                    effective_installed,
                    effective_active_id,
                    cx,
                ));
            }

            let mut browser =
                div()
                    .flex()
                    .flex_col()
                    .gap(px(12.))
                    .child(self.render_engine_selector(
                        &theme,
                        is_remote,
                        blackwell_matched,
                        blackwell_sm.as_deref(),
                        cx,
                    ));

            match self.engine_tab {
                RuntimeEngine::Strata => {
                    browser = browser.child(self.render_strata_prereqs(
                        &theme,
                        selected_peer.as_ref(),
                        effective_installed,
                        cx,
                    ));
                }
                RuntimeEngine::Vllm => {
                    browser =
                        browser.child(self.render_vllm_prereqs(&theme, selected_peer.as_ref(), cx));
                }
                RuntimeEngine::Basalt => {
                    browser = browser.child(self.render_basalt_prereqs(
                        &theme,
                        selected_peer.as_ref(),
                        cx,
                    ));
                    if !is_remote && !blackwell_matched {
                        browser = browser.child(alert_banner(
                            theme.signal_amber_soft,
                            theme.signal_amber_border,
                            theme.signal_amber,
                            "alert-triangle",
                            "Switch filter below to \"Show all builds\" if inspecting or pre-downloading Basalt packages manually.",
                        ));
                    }
                }
                RuntimeEngine::LlamaCpp => {}
            }

            browser = browser.child(self.render_releases_section(
                &theme,
                selected_peer.as_ref(),
                effective_installed,
                &target_platform_label,
                cx,
            ));

            content = content.child(browser);
        }

        div()
            .flex()
            .flex_col()
            .size_full()
            .overflow_hidden()
            .child(page_header(
                &theme,
                "activity",
                "Runtime Manager",
                Some("Manage llama.cpp (GGUF), jesdga95/basalt (.basalt sm120/121), or vLLM Docker images (Safetensors / HF)."),
                None,
                Some(header_actions),
            ))
            .child(
                div()
                    .id("runtime-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(24.))
                    .child(content),
            )
    }
}
