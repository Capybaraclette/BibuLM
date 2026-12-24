//! 1:1 GPUI 0.3.0 + gpui-component 1.0.0 port of `ui/src/views/LinkView.tsx`.
//!
//! Covers BibuLM Link (BYO Tailscale userspace mesh) connect/disconnect/login URL/logout,
//! instant host/routing toggles, Direct BibuLM-server add/remove connections, online/offline
//! peer cards with live VRAM/RAM telemetry bars, loaded & available model actions, remote
//! server logs drawer, Docker Compose deployment accordion, and Advanced Link settings.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use bibulm_core::{AppSettings, LinkAccessPolicy, LinkConfig, PlacementStatus};
use bibulm_link::{LinkConnectionState, LinkStatus, RemoteModelSummary, RemotePeer};
use bibulm_runtime::ServerLogEntry;
use gpui::prelude::FluentBuilder;
use gpui::{
    BoxShadow, ClipboardItem, Context, Div, ElementId, Entity, EventEmitter, FontWeight, Hsla,
    InteractiveElement, IntoElement, ParentElement, Render, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};
use gpui_component::input::{Input, InputEvent, InputState};

use crate::backend::{AppState, service_link};
use crate::components::placement_badge::placement_badge;
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_accent, badge_amber, badge_teal, btn_ghost, card,
    card_inset, icon_svg, page_header, progress_bar, section_label, status_dot, toggle_switch,
};
use crate::components::top_bar::ActiveRemoteModel;
use crate::components::widgets::{
    input_value, mono_font, new_input, select_dropdown_panel, select_option_row, select_trigger,
    set_input_value, spawn_tokio, styled_input, styled_input_mono,
};
use crate::format::{format_bytes, format_mib};
use crate::theme::{BibuTheme, c_hex, c_rgba};

const BIBULM_SERVER_COMPOSE: &str = r#"services:
  bibulm-server:
    image: capybaraclette/bibulm:latest
    container_name: bibulm-server
    restart: unless-stopped
    ports:
      - "7429:7429"
    volumes:
      - bibulm_data:/data
    environment:
      BIBULM_DEVICE_NAME: ${BIBULM_DEVICE_NAME:-bibulm-docker}
      BIBULM_ACCESS_POLICY: ${BIBULM_ACCESS_POLICY:-self_only}
    # --- NVIDIA GPU (requires nvidia-container-toolkit on the host) ---
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: all
    #           capabilities: [gpu]
    # --- AMD / Intel GPU via Vulkan ---
    # devices:
    #   - /dev/dri:/dev/dri

volumes:
  bibulm_data:"#;

const BIBULM_SERVER_ENV_DOCS: [(&str, &str); 9] = [
    (
        "BIBULM_DEVICE_NAME",
        "Display name for this BibuLM-server in BibuLM Desktop → Link (default: bibulm-docker).",
    ),
    (
        "BIBULM_ACCESS_POLICY",
        "Tailscale WhoIs policy: self_only (only your account) or same_tailnet (anyone in your tailnet).",
    ),
    (
        "BIBULM_PORT",
        "HTTP API port exposed by BibuLM-server inside the container (default: 7429).",
    ),
    (
        "TS_AUTHKEY",
        "Optional Tailscale auth key (tskey-auth-...) for unattended login. Without it, a login URL is printed in the logs.",
    ),
    (
        "BIBULM_NO_LINK",
        "Set to 1 to disable the embedded Tailscale client when using direct LAN or your host's existing Tailscale/VPN.",
    ),
    (
        "BIBULM_API_KEY",
        "Optional API key pre-registered for direct HTTP connections on port 7429 (otherwise a random token is generated on first start).",
    ),
    (
        "BIBULM_NO_AUTH",
        "Set to 1 to allow unauthenticated direct connections on your trusted LAN/tailnet.",
    ),
    (
        "HF_TOKEN",
        "Optional HuggingFace token for gated/private GGUF models and higher API rate limits.",
    ),
    (
        "GITHUB_TOKEN",
        "Optional GitHub token to avoid anonymous rate limits when fetching llama.cpp runtime releases.",
    ),
];

/// Events emitted by [`LinkView`] up to the host shell.
#[derive(Debug, Clone)]
pub enum LinkViewEvent {
    SaveSettings(AppSettings),
    RefreshSettings,
    StatusChange(LinkStatus),
    PeersChange(Vec<RemotePeer>),
    SelectRemoteModel(RemotePeer, RemoteModelSummary),
    ConfigureRemoteModel(RemotePeer, RemoteModelSummary),
    ManagePeerRuntimes(String),
    DownloadPeerModels(String),
    OpenPeerDownloads(String),
    NavigateBenchmark,
}

impl EventEmitter<LinkViewEvent> for LinkView {}

/// BibuLM Link view: Tailscale mesh setup, direct servers, remote peer cards, and deployment docs.
pub struct LinkView {
    state: Arc<AppState>,
    status: Option<LinkStatus>,
    peers: Vec<RemotePeer>,
    settings: Option<AppSettings>,
    active_remote_model: Option<ActiveRemoteModel>,
    gateway_port: u16,

    // Transient UI / async state
    busy: bool,
    refreshing_peers: bool,
    confirm_logout: bool,
    advanced_open: bool,
    deploy_open: bool,
    policy_dropdown_open: bool,
    error: Option<String>,
    copied_key: Option<String>,
    loading_remote_key: Option<String>,
    confirm_delete_model_key: Option<String>,
    expanded_library_peers: HashSet<String>,
    peer_logs_open: HashSet<String>,
    peer_logs: HashMap<String, Vec<ServerLogEntry>>,
    loading_logs_peer: Option<String>,
    adding_direct: bool,
    removing_direct_id: Option<String>,
    last_opened_auth_url: Option<String>,

    // Direct server form inputs & drafts
    direct_url_input: Entity<InputState>,
    direct_api_key_input: Entity<InputState>,
    direct_name_input: Entity<InputState>,
    direct_url_draft: String,
    direct_api_key_draft: String,
    direct_name_draft: String,

    // Advanced Link settings inputs & drafts
    device_name_input: Entity<InputState>,
    control_url_input: Entity<InputState>,
    device_name_draft: String,
    control_url_draft: String,
    advanced_save_gen: u64,

    // One-shot window-requiring input sync flags (flushed inside `render`)
    pending_settings_sync: bool,
    pending_clear_direct_inputs: bool,
    suppress_events: bool,

    _subscriptions: Vec<Subscription>,
}

impl LinkView {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let direct_url_input = new_input(window, cx, "192.168.1.50:7429 or http://100.x.x.x:7429");
        let direct_api_key_input = new_input(window, cx, "rs-... (or blank if BIBULM_NO_AUTH)");
        direct_api_key_input.update(cx, |s, cx| s.set_masked(true, window, cx));
        let direct_name_input = new_input(window, cx, "Home GPU");

        let device_name_input = new_input(window, cx, "Auto (OS hostname)");
        let control_url_input =
            new_input(window, cx, "https://controlplane.tailscale.com (default)");

        let mut subs = Vec::new();

        // Direct URL input
        subs.push(cx.subscribe_in(
            &direct_url_input,
            window,
            |this, entity, event: &InputEvent, _window, cx| match event {
                InputEvent::Change if !this.suppress_events => {
                    this.direct_url_draft = input_value(entity, cx);
                    cx.notify();
                }
                InputEvent::PressEnter { .. } if !this.suppress_events => {
                    this.handle_add_direct_server(cx);
                }
                _ => {}
            },
        ));

        // Direct API key input (masked password input with eye toggle)
        subs.push(cx.subscribe_in(
            &direct_api_key_input,
            window,
            |this, entity, event: &InputEvent, _window, cx| match event {
                InputEvent::Change if !this.suppress_events => {
                    this.direct_api_key_draft = input_value(entity, cx);
                }
                InputEvent::PressEnter { .. } if !this.suppress_events => {
                    this.handle_add_direct_server(cx);
                }
                _ => {}
            },
        ));

        // Direct label input
        subs.push(cx.subscribe_in(
            &direct_name_input,
            window,
            |this, entity, event: &InputEvent, _window, cx| match event {
                InputEvent::Change if !this.suppress_events => {
                    this.direct_name_draft = input_value(entity, cx);
                }
                InputEvent::PressEnter { .. } if !this.suppress_events => {
                    this.handle_add_direct_server(cx);
                }
                _ => {}
            },
        ));

        // Advanced: custom device name
        subs.push(cx.subscribe_in(
            &device_name_input,
            window,
            |this, entity, event: &InputEvent, _window, cx| match event {
                InputEvent::Change if !this.suppress_events => {
                    this.device_name_draft = input_value(entity, cx);
                    this.schedule_advanced_text_save(cx);
                }
                InputEvent::PressEnter { .. } | InputEvent::Blur if !this.suppress_events => {
                    this.flush_advanced_text_save(cx);
                }
                _ => {}
            },
        ));

        // Advanced: custom control URL (Headscale)
        subs.push(cx.subscribe_in(
            &control_url_input,
            window,
            |this, entity, event: &InputEvent, _window, cx| match event {
                InputEvent::Change if !this.suppress_events => {
                    this.control_url_draft = input_value(entity, cx);
                    this.schedule_advanced_text_save(cx);
                }
                InputEvent::PressEnter { .. } | InputEvent::Blur if !this.suppress_events => {
                    this.flush_advanced_text_save(cx);
                }
                _ => {}
            },
        ));

        Self {
            state,
            status: None,
            peers: Vec::new(),
            settings: None,
            active_remote_model: None,
            gateway_port: 11434,
            busy: false,
            refreshing_peers: false,
            confirm_logout: false,
            advanced_open: false,
            deploy_open: false,
            policy_dropdown_open: false,
            error: None,
            copied_key: None,
            loading_remote_key: None,
            confirm_delete_model_key: None,
            expanded_library_peers: HashSet::new(),
            peer_logs_open: HashSet::new(),
            peer_logs: HashMap::new(),
            loading_logs_peer: None,
            adding_direct: false,
            removing_direct_id: None,
            last_opened_auth_url: None,
            direct_url_input,
            direct_api_key_input,
            direct_name_input,
            direct_url_draft: String::new(),
            direct_api_key_draft: String::new(),
            direct_name_draft: String::new(),
            device_name_input,
            control_url_input,
            device_name_draft: String::new(),
            control_url_draft: String::new(),
            advanced_save_gen: 0,
            pending_settings_sync: false,
            pending_clear_direct_inputs: false,
            suppress_events: false,
            _subscriptions: subs,
        }
    }

    pub fn sync_data(
        &mut self,
        status: Option<LinkStatus>,
        peers: Vec<RemotePeer>,
        settings: Option<AppSettings>,
        active_remote_model: Option<ActiveRemoteModel>,
        gateway_port: u16,
        cx: &mut Context<Self>,
    ) {
        // Auto-open Tailscale login page in the user's browser when auth_url arrives.
        if let Some(ref st) = status {
            match st.state {
                LinkConnectionState::NeedsLogin => {
                    if let Some(ref url) = st.auth_url
                        && self.last_opened_auth_url.as_deref() != Some(url.as_str())
                    {
                        self.last_opened_auth_url = Some(url.clone());
                        let _ = open::that(url);
                    }
                }
                LinkConnectionState::Connected | LinkConnectionState::Disconnected => {
                    self.last_opened_auth_url = None;
                }
                _ => {}
            }
        }

        let settings_just_loaded = self.settings.is_none() && settings.is_some();
        let advanced_fields_changed = match (&self.settings, &settings) {
            (Some(old), Some(new)) => {
                old.link.device_name != new.link.device_name
                    || old.link.control_url != new.link.control_url
            }
            _ => false,
        };
        if (settings_just_loaded || advanced_fields_changed)
            && let Some(ref s) = settings
        {
            self.device_name_draft = s.link.device_name.clone().unwrap_or_default();
            self.control_url_draft = s.link.control_url.clone().unwrap_or_default();
            self.pending_settings_sync = true;
        }

        self.status = status;
        self.peers = peers;
        self.settings = settings;
        self.active_remote_model = active_remote_model;
        self.gateway_port = gateway_port;
        cx.notify();
    }

    fn flush_pending_input_sync(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.pending_settings_sync {
            self.pending_settings_sync = false;
            self.suppress_events = true;
            set_input_value(
                &self.device_name_input,
                self.device_name_draft.clone(),
                window,
                cx,
            );
            set_input_value(
                &self.control_url_input,
                self.control_url_draft.clone(),
                window,
                cx,
            );
            self.suppress_events = false;
        }
        if self.pending_clear_direct_inputs {
            self.pending_clear_direct_inputs = false;
            self.suppress_events = true;
            set_input_value(&self.direct_url_input, "", window, cx);
            set_input_value(&self.direct_api_key_input, "", window, cx);
            set_input_value(&self.direct_name_input, "", window, cx);
            self.suppress_events = false;
        }
    }

    fn link_cfg(&self) -> LinkConfig {
        self.settings
            .as_ref()
            .map(|s| s.link.clone())
            .unwrap_or_default()
    }

    fn update_link_cfg(&mut self, patch: impl FnOnce(&mut LinkConfig), cx: &mut Context<Self>) {
        let Some(mut next) = self.settings.clone() else {
            return;
        };
        patch(&mut next.link);
        self.settings = Some(next.clone());
        cx.emit(LinkViewEvent::SaveSettings(next));
        cx.notify();
    }

    fn schedule_advanced_text_save(&mut self, cx: &mut Context<Self>) {
        self.advanced_save_gen = self.advanced_save_gen.wrapping_add(1);
        let gen_id = self.advanced_save_gen;
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(450))
                .await;
            let _ = this.update(cx, |view, cx| {
                if view.advanced_save_gen == gen_id {
                    view.flush_advanced_text_save(cx);
                }
            });
        })
        .detach();
    }

    fn flush_advanced_text_save(&mut self, cx: &mut Context<Self>) {
        let Some(ref cur) = self.settings else {
            return;
        };
        let next_device = if self.device_name_draft.trim().is_empty() {
            None
        } else {
            Some(self.device_name_draft.clone())
        };
        let next_control = if self.control_url_draft.trim().is_empty() {
            None
        } else {
            Some(self.control_url_draft.clone())
        };
        if cur.link.device_name == next_device && cur.link.control_url == next_control {
            return;
        }
        self.update_link_cfg(
            |cfg| {
                cfg.device_name = next_device;
                cfg.control_url = next_control;
            },
            cx,
        );
    }

    fn copy_text(&mut self, key: impl Into<String>, text: String, cx: &mut Context<Self>) {
        let key = key.into();
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.copied_key = Some(key.clone());
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1600))
                .await;
            let _ = this.update(cx, |view, cx| {
                if view.copied_key.as_deref() == Some(key.as_str()) {
                    view.copied_key = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn handle_connect(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_link::link_connect(&state).await },
            |this, res, cx| {
                this.busy = false;
                match res {
                    Ok(next) => {
                        this.status = Some(next.clone());
                        cx.emit(LinkViewEvent::StatusChange(next));
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_disconnect(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.error = None;
        self.confirm_logout = false;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                let status = service_link::link_disconnect(&state).await?;
                let remaining = service_link::list_link_peers(&state)
                    .await
                    .unwrap_or_default();
                Ok::<_, String>((status, remaining))
            },
            |this, res, cx| {
                this.busy = false;
                match res {
                    Ok((next, remaining)) => {
                        this.status = Some(next.clone());
                        this.peers = remaining.clone();
                        cx.emit(LinkViewEvent::StatusChange(next));
                        cx.emit(LinkViewEvent::PeersChange(remaining));
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_logout(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.error = None;
        self.confirm_logout = false;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                let status = service_link::link_logout(&state).await?;
                let remaining = service_link::list_link_peers(&state)
                    .await
                    .unwrap_or_default();
                Ok::<_, String>((status, remaining))
            },
            |this, res, cx| {
                this.busy = false;
                match res {
                    Ok((next, remaining)) => {
                        this.status = Some(next.clone());
                        this.peers = remaining.clone();
                        cx.emit(LinkViewEvent::StatusChange(next));
                        cx.emit(LinkViewEvent::PeersChange(remaining));
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_add_direct_server(&mut self, cx: &mut Context<Self>) {
        if self.adding_direct {
            return;
        }
        let url = self.direct_url_draft.trim().to_string();
        if url.is_empty() {
            return;
        }
        let name = {
            let trimmed = self.direct_name_draft.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        };
        let api_key = {
            let trimmed = self.direct_api_key_draft.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        };

        self.adding_direct = true;
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_link::add_direct_server(&state, url, name, api_key).await?;
                service_link::list_link_peers(&state).await
            },
            |this, res, cx| {
                this.adding_direct = false;
                match res {
                    Ok(updated) => {
                        this.peers = updated.clone();
                        cx.emit(LinkViewEvent::PeersChange(updated));
                        cx.emit(LinkViewEvent::RefreshSettings);
                        this.direct_url_draft.clear();
                        this.direct_api_key_draft.clear();
                        this.direct_name_draft.clear();
                        this.pending_clear_direct_inputs = true;
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_remove_direct_server(&mut self, node_id: String, cx: &mut Context<Self>) {
        if self.removing_direct_id.is_some() {
            return;
        }
        self.removing_direct_id = Some(node_id.clone());
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_link::remove_direct_server(&state, node_id).await },
            |this, res, cx| {
                this.removing_direct_id = None;
                match res {
                    Ok(updated) => {
                        this.peers = updated.clone();
                        cx.emit(LinkViewEvent::PeersChange(updated));
                        cx.emit(LinkViewEvent::RefreshSettings);
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_refresh_peers(&mut self, cx: &mut Context<Self>) {
        if self.refreshing_peers {
            return;
        }
        self.refreshing_peers = true;
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_link::refresh_link_peers(&state).await },
            |this, res, cx| {
                this.refreshing_peers = false;
                match res {
                    Ok(list) => {
                        this.peers = list.clone();
                        cx.emit(LinkViewEvent::PeersChange(list));
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_remote_load(&mut self, peer_id: String, model_id: String, cx: &mut Context<Self>) {
        if self.loading_remote_key.is_some() {
            return;
        }
        self.loading_remote_key = Some(format!("load:{peer_id}:{model_id}"));
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_link::remote_load_model(&state, peer_id, model_id, None, None, None)
                    .await?;
                service_link::list_link_peers(&state).await
            },
            |this, res, cx| {
                this.loading_remote_key = None;
                match res {
                    Ok(updated) => {
                        this.peers = updated.clone();
                        cx.emit(LinkViewEvent::PeersChange(updated));
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_remote_unload(&mut self, peer_id: String, model_id: String, cx: &mut Context<Self>) {
        let key = format!("unload:{peer_id}:{model_id}");
        if self.loading_remote_key.as_deref() == Some(key.as_str()) {
            return;
        }
        self.loading_remote_key = Some(key);
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_link::remote_unload_model(&state, peer_id, model_id).await?;
                service_link::list_link_peers(&state).await
            },
            |this, res, cx| {
                this.loading_remote_key = None;
                match res {
                    Ok(updated) => {
                        this.peers = updated.clone();
                        cx.emit(LinkViewEvent::PeersChange(updated));
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_remote_delete_model(
        &mut self,
        peer_id: String,
        model_id: String,
        cx: &mut Context<Self>,
    ) {
        if self.loading_remote_key.is_some() {
            return;
        }
        self.loading_remote_key = Some(format!("delete:{peer_id}:{model_id}"));
        self.confirm_delete_model_key = None;
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_link::remote_delete_model(&state, peer_id, model_id).await?;
                service_link::refresh_link_peers(&state).await
            },
            |this, res, cx| {
                this.loading_remote_key = None;
                match res {
                    Ok(updated) => {
                        this.peers = updated.clone();
                        cx.emit(LinkViewEvent::PeersChange(updated));
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_refresh_peer_logs(&mut self, peer_id: String, cx: &mut Context<Self>) {
        self.loading_logs_peer = Some(peer_id.clone());
        self.error = None;
        cx.notify();
        let state = Arc::clone(&self.state);
        let target = peer_id.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_link::remote_get_logs(&state, target).await },
            move |this, res, cx| {
                this.loading_logs_peer = None;
                match res {
                    Ok(entries) => {
                        this.peer_logs.insert(peer_id, entries);
                    }
                    Err(e) => {
                        this.error = Some(e);
                    }
                }
                cx.notify();
            },
        );
    }

    fn handle_toggle_peer_logs(&mut self, peer_id: String, cx: &mut Context<Self>) {
        if self.peer_logs_open.contains(&peer_id) {
            self.peer_logs_open.remove(&peer_id);
            cx.notify();
        } else {
            self.peer_logs_open.insert(peer_id.clone());
            self.handle_refresh_peer_logs(peer_id, cx);
        }
    }

    // -- Render sections ------------------------------------------------------

    fn render_direct_server_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let can_submit = !self.adding_direct && !self.direct_url_draft.trim().is_empty();
        let connect_label = if self.adding_direct {
            "Connecting…"
        } else {
            "Connect"
        };
        let connect_icon = if self.adding_direct {
            "loader-2"
        } else {
            "server"
        };

        card(theme)
            .p(px(20.))
            .flex()
            .flex_col()
            .gap(px(14.))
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
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .text_size(px(14.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(icon_svg("globe", px(16.), theme.accent_text))
                                    .child("Direct BibuLM-server Connection"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(theme.label_secondary)
                                    .child("Already on the same LAN or running Tailscale / WireGuard on your host? Connect directly by IP or hostname without enabling embedded Tailscale."),
                            ),
                    )
                    .child(
                        badge(theme, "Default port :7429")
                            .font_family(mono_font())
                            .text_size(px(10.)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_end()
                    .gap(px(10.))
                    // URL input (~5/12)
                    .child(
                        div()
                            .flex_grow(5.0)
                            .min_w(px(220.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(field_label(theme, "Server URL or IP:Port"))
                            .child(styled_input_mono(&self.direct_url_input, theme)),
                    )
                    // API Key input (~3/12, masked with eye toggle)
                    .child(
                        div()
                            .flex_grow(3.0)
                            .min_w(px(170.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(field_label(theme, "API Key (optional)"))
                            .child(
                                div()
                                    .h(px(30.))
                                    .px(px(6.))
                                    .flex()
                                    .items_center()
                                    .rounded(px(8.))
                                    .bg(theme.bg_surface)
                                    .border_1()
                                    .border_color(theme.border_hairline)
                                    .text_size(px(12.))
                                    .font_family(mono_font())
                                    .text_color(theme.label_primary)
                                    .child(
                                        Input::new(&self.direct_api_key_input)
                                            .appearance(false)
                                            .w_full()
                                            .mask_toggle(),
                                    ),
                            ),
                    )
                    // Label input (~2/12)
                    .child(
                        div()
                            .flex_grow(2.0)
                            .min_w(px(120.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(field_label(theme, "Label (optional)"))
                            .child(styled_input(&self.direct_name_input, theme)),
                    )
                    // Connect button
                    .child(
                        btn_primary_icon(
                            theme,
                            "link-direct-connect",
                            connect_icon,
                            connect_label,
                            !can_submit,
                        )
                        .h(px(30.))
                        .px(px(14.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .when(can_submit, |b| {
                            b.on_click(cx.listener(|this, _, _, cx| {
                                this.handle_add_direct_server(cx);
                            }))
                        }),
                    ),
            )
    }

    fn render_disconnected_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let sidecar_missing = self.status.as_ref().is_some_and(|s| !s.sidecar_available);
        let disabled = self.busy || sidecar_missing;
        let icon = if self.busy { "loader-2" } else { "link-2" };

        card(theme)
            .p(px(24.))
            .flex()
            .flex_col()
            .gap(px(20.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(16.))
                    .child(
                        div()
                            .max_w(px(576.))
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .child(
                                div()
                                    .text_size(px(15.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child("Sign in with your own Tailscale account"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(theme.label_secondary)
                                    .child(format!(
                                        "Click below to authenticate this machine in your browser. Once signed in on two or more devices, BibuLM automatically discovers your GPUs, streams remote models over encrypted WireGuard tunnels, and exposes them seamlessly on http://127.0.0.1:{}/v1.",
                                        self.gateway_port
                                    )),
                            ),
                    )
                    .child(
                        btn_primary_icon(
                            theme,
                            "link-connect-tailscale",
                            icon,
                            "Connect with Tailscale",
                            disabled,
                        )
                        .h(px(40.))
                        .px(px(20.))
                        .text_size(px(13.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .flex_shrink_0()
                        .when(!disabled, |b| {
                            b.on_click(cx.listener(|this, _, _, cx| {
                                this.handle_connect(cx);
                            }))
                        }),
                    ),
            )
            .child(
                div()
                    .pt(px(12.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .grid()
                    .grid_cols(3)
                    .gap(px(12.))
                    .child(
                        card_inset(theme)
                            .p(px(14.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .text_size(px(12.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.signal_green)
                                    .child(icon_svg("shield", px(14.), theme.signal_green))
                                    .child("Non-Invasive Userspace"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("Runs completely in userspace (tsnet). No admin rights, no OS routing changes, zero conflict with existing VPNs."),
                            ),
                    )
                    .child(
                        card_inset(theme)
                            .p(px(14.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .text_size(px(12.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.accent_text)
                                    .child(icon_svg("zap", px(14.), theme.accent_text))
                                    .child("Zero Manual Keys"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("Peers authenticate cryptographically via Tailscale WhoIs. Only your own account can connect by default."),
                            ),
                    )
                    .child(
                        card_inset(theme)
                            .p(px(14.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .text_size(px(12.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.signal_purple)
                                    .child(icon_svg("server", px(14.), theme.signal_purple))
                                    .child("Works with Any Client"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child(format!(
                                        "Cursor, Claude Code, Open WebUI, or scripts call localhost:{} and route directly to your home GPU.",
                                        self.gateway_port
                                    )),
                            ),
                    ),
            )
    }

    fn render_connecting_card(
        &self,
        theme: &BibuTheme,
        state: LinkConnectionState,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_needs_login = state == LinkConnectionState::NeedsLogin;
        let heading = if is_needs_login {
            "Complete Tailscale sign-in in your browser"
        } else {
            "Connecting to your Tailnet…"
        };
        let subtitle = if is_needs_login {
            "Approve this device on your Tailscale account — BibuLM will connect automatically as soon as you finish.".to_string()
        } else {
            format!(
                "Initializing userspace node {}…",
                self.status
                    .as_ref()
                    .map(|s| s.hostname.as_str())
                    .unwrap_or("")
            )
        };
        let auth_url = self.status.as_ref().and_then(|s| s.auth_url.clone());

        let mut c = card(theme)
            .border_color(theme.accent_border)
            .p(px(24.))
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(12.))
                            .min_w_0()
                            .child(
                                div()
                                    .size(px(36.))
                                    .rounded(px(10.))
                                    .bg(theme.accent_soft)
                                    .border_1()
                                    .border_color(theme.accent_border)
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .flex_shrink_0()
                                    .child(icon_svg("loader-2", px(16.), theme.accent_text)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .text_size(px(14.))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.label_primary)
                                            .child(heading),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .text_color(theme.label_secondary)
                                            .child(subtitle),
                                    ),
                            ),
                    )
                    .child(
                        btn_secondary_icon(theme, "link-cancel-connect", None, "Cancel", self.busy)
                            .when(!self.busy, |b| {
                                b.on_click(cx.listener(|this, _, _, cx| {
                                    this.handle_disconnect(cx);
                                }))
                            }),
                    ),
            );

        if let Some(url) = auth_url {
            let copied = self.copied_key.as_deref() == Some("auth_url");
            let url_open = url.clone();
            let url_copy = url.clone();
            c = c.child(
                card_inset(theme)
                    .p(px(14.))
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(200.))
                            .text_size(px(12.))
                            .font_family(mono_font())
                            .text_color(theme.accent_text)
                            .child(url),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .flex_shrink_0()
                            .child(
                                btn_primary_icon(
                                    theme,
                                    "link-open-login-url",
                                    "external-link",
                                    "Open Login Page",
                                    false,
                                )
                                .on_click(move |_, _, _| {
                                    let _ = open::that(&url_open);
                                }),
                            )
                            .child(
                                btn_secondary_icon(
                                    theme,
                                    "link-copy-auth-url",
                                    Some((
                                        if copied { "check" } else { "copy" },
                                        if copied {
                                            theme.signal_green
                                        } else {
                                            theme.label_primary
                                        },
                                    )),
                                    if copied { "Copied" } else { "Copy" },
                                    false,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        this.copy_text("auth_url", url_copy.clone(), cx);
                                    },
                                )),
                            ),
                    ),
            );
        }

        c
    }

    fn render_connected_card(
        &self,
        theme: &BibuTheme,
        status: &LinkStatus,
        cx: &mut Context<Self>,
    ) -> Div {
        let link_cfg = self.link_cfg();
        let ip_copied = self.copied_key.as_deref() == Some("self_ip");
        let policy_label = match link_cfg.access_policy {
            LinkAccessPolicy::SelfOnly => "My Account Only",
            LinkAccessPolicy::SameTailnet => "Whole Tailnet",
        };

        let mut identity_row = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .py(px(2.))
                    .px(px(7.))
                    .rounded(px(6.))
                    .bg(theme.signal_green_soft)
                    .border_1()
                    .border_color(theme.signal_green_border)
                    .text_size(px(11.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.signal_green)
                    .child(status_dot(theme.signal_green_fill, px(6.)))
                    .child("Connected"),
            )
            .child(
                div()
                    .text_size(px(14.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(status.hostname.clone()),
            );

        if let Some(ip) = status.tailscale_ip.clone() {
            let ip_copy = ip.clone();
            let hover_bg = theme.bg_control_hover;
            identity_row = identity_row.child(
                div()
                    .id("link-copy-self-ip")
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .py(px(2.))
                    .px(px(7.))
                    .rounded(px(6.))
                    .bg(theme.bg_control)
                    .border_1()
                    .border_color(theme.border_hairline)
                    .text_size(px(11.))
                    .font_family(mono_font())
                    .text_color(theme.label_secondary)
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .child(ip)
                    .child(icon_svg(
                        if ip_copied { "check" } else { "copy" },
                        px(12.),
                        if ip_copied {
                            theme.signal_green
                        } else {
                            theme.label_tertiary
                        },
                    ))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.copy_text("self_ip", ip_copy.clone(), cx);
                    })),
            );
        }

        let mut meta_row = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(12.))
            .text_size(px(12.))
            .text_color(theme.label_secondary);
        if let Some(ref account) = status.account_login {
            meta_row = meta_row.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .child("Account:")
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child(account.clone()),
                    ),
            );
        }
        if let Some(ref tailnet) = status.tailnet_name {
            meta_row = meta_row.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .child("Tailnet:")
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child(tailnet.clone()),
                    ),
            );
        }
        meta_row = meta_row.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.))
                .child("Policy:")
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child(policy_label),
                ),
        );

        let logout_controls =
            if !self.confirm_logout {
                let red = theme.signal_red;
                let red_border = theme.signal_red_border;
                btn_secondary_icon(
                    theme,
                    "link-logout-prompt",
                    Some(("log-out", theme.label_secondary)),
                    "Logout & Unlink",
                    self.busy,
                )
                .when(!self.busy, |b| {
                    b.hover(move |s| s.text_color(red).border_color(red_border))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.confirm_logout = true;
                            cx.notify();
                        }))
                })
                .into_any_element()
            } else {
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .rounded(px(8.))
                    .px(px(10.))
                    .py(px(4.))
                    .text_size(px(12.))
                    .child(
                        div()
                            .text_color(theme.signal_red)
                            .font_weight(FontWeight::MEDIUM)
                            .child("Remove device from Tailnet?"),
                    )
                    .child(
                        btn_destructive_sm(theme, "link-logout-confirm", "Confirm", self.busy)
                            .when(!self.busy, |b| {
                                b.on_click(cx.listener(|this, _, _, cx| {
                                    this.handle_logout(cx);
                                }))
                            }),
                    )
                    .child(
                        btn_secondary_icon(theme, "link-logout-cancel", None, "Cancel", false)
                            .h(px(24.))
                            .px(px(8.))
                            .text_size(px(11.))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.confirm_logout = false;
                                cx.notify();
                            })),
                    )
                    .into_any_element()
            };

        card(theme)
            .p(px(20.))
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_start()
                    .justify_between()
                    .gap(px(16.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .child(identity_row)
                            .child(meta_row),
                    )
                    .child(logout_controls),
            )
            // Instant Host / Routing toggles (2×2 grid)
            .child(
                div()
                    .pt(px(12.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(self.render_toggle_tile(
                        theme,
                        "link-toggle-expose",
                        "Share my models",
                        "Turn off on laptops to run client-only",
                        link_cfg.expose_local_models,
                        ToggleColor::Green,
                        cx.listener(|this, _, _, cx| {
                            let next = !this.link_cfg().expose_local_models;
                            this.update_link_cfg(|c| c.expose_local_models = next, cx);
                        }),
                    ))
                    .child(self.render_toggle_tile(
                        theme,
                        "link-toggle-remote-load",
                        "Allow remote load",
                        "Let other devices load/unload models here",
                        link_cfg.allow_remote_load,
                        ToggleColor::Accent,
                        cx.listener(|this, _, _, cx| {
                            let next = !this.link_cfg().allow_remote_load;
                            this.update_link_cfg(|c| c.allow_remote_load = next, cx);
                        }),
                    ))
                    .child(self.render_toggle_tile(
                        theme,
                        "link-toggle-remote-manage",
                        "Allow remote install & downloads",
                        "Let linked devices install runtimes & download models here",
                        link_cfg.allow_remote_manage,
                        ToggleColor::Accent,
                        cx.listener(|this, _, _, cx| {
                            let next = !this.link_cfg().allow_remote_manage;
                            this.update_link_cfg(|c| c.allow_remote_manage = next, cx);
                        }),
                    ))
                    .child(self.render_toggle_tile(
                        theme,
                        "link-toggle-bridge-api",
                        "Bridge into Local API",
                        &format!("Serve remote models on localhost:{}", self.gateway_port),
                        link_cfg.expose_remote_in_openai_api,
                        ToggleColor::Accent,
                        cx.listener(|this, _, _, cx| {
                            let next = !this.link_cfg().expose_remote_in_openai_api;
                            this.update_link_cfg(|c| c.expose_remote_in_openai_api = next, cx);
                        }),
                    )),
            )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_toggle_tile(
        &self,
        theme: &BibuTheme,
        id: &'static str,
        title: &str,
        desc: &str,
        checked: bool,
        color: ToggleColor,
        on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
    ) -> Div {
        let disabled = self.settings.is_none();
        card_inset(theme)
            .px(px(14.))
            .py(px(10.))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(1.))
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.label_primary)
                            .child(title.to_string()),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child(desc.to_string()),
                    ),
            )
            .child(
                toggle_switch(theme, id, checked, color, ToggleSize::Sm, disabled)
                    .when(!disabled, |t| t.on_click(on_click)),
            )
    }

    fn render_peers_section(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let total_remote_loaded: usize = self
            .peers
            .iter()
            .map(|p| {
                if p.expose_local_models {
                    p.loaded_models.len()
                } else {
                    0
                }
            })
            .sum();

        let mut header = div().flex().items_center().gap(px(8.)).child(section_label(
            theme,
            format!("CONNECTED BIBULM DEVICES & SERVERS ({})", self.peers.len()),
        ));
        if total_remote_loaded > 0 {
            let suffix = if total_remote_loaded > 1 { "s" } else { "" };
            header = header.child(badge_accent(
                theme,
                format!("{total_remote_loaded} remote model{suffix} ready"),
            ));
        }

        let mut sec = div().flex().flex_col().gap(px(12.)).child(header);

        if self.peers.is_empty() {
            let account = self
                .status
                .as_ref()
                .and_then(|s| s.account_login.as_deref())
                .unwrap_or("the same Tailscale account");
            sec = sec.child(
                card(theme)
                    .border_dashed()
                    .p(px(32.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.))
                    .child(icon_svg("laptop", px(28.), theme.label_quaternary))
                    .child(
                        div()
                            .text_size(px(14.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.label_primary)
                            .child("Waiting for other BibuLM devices on your Tailnet"),
                    )
                    .child(
                        div()
                            .max_w(px(448.))
                            .text_size(px(12.))
                            .text_color(theme.label_secondary)
                            .child(format!(
                                "Open BibuLM on another PC or laptop and sign in with {account}, or add a BibuLM-server directly above."
                            )),
                    ),
            );
        } else {
            let mut list = div().flex().flex_col().gap(px(12.));
            for peer in &self.peers {
                if !peer.online {
                    list = list.child(self.render_offline_peer_card(theme, peer, cx));
                } else {
                    list = list.child(self.render_online_peer_card(theme, peer, cx));
                }
            }
            sec = sec.child(list);
        }

        sec
    }

    fn render_offline_peer_card(
        &self,
        theme: &BibuTheme,
        peer: &RemotePeer,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_direct = peer.direct_url.is_some();
        let removing_this = self.removing_direct_id.as_deref() == Some(peer.node_id.as_str());
        let addr = peer
            .direct_url
            .clone()
            .unwrap_or_else(|| peer.tailscale_ip.clone());
        let peer_id = peer.node_id.clone();

        let mut actions = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .flex_shrink_0()
            .child(
                btn_secondary_icon(
                    theme,
                    SharedString::from(format!("link-retry-{}", peer.node_id)),
                    Some(("refresh-cw", theme.label_primary)),
                    "Retry",
                    self.refreshing_peers,
                )
                .h(px(28.))
                .px(px(10.))
                .text_size(px(11.))
                .when(!self.refreshing_peers, |b| {
                    b.on_click(cx.listener(|this, _, _, cx| {
                        this.handle_refresh_peers(cx);
                    }))
                }),
            );

        if is_direct {
            let red = theme.signal_red;
            let red_border = theme.signal_red_border;
            let remove_id = peer_id.clone();
            actions = actions.child(
                btn_secondary_icon(
                    theme,
                    SharedString::from(format!("link-remove-offline-{}", peer.node_id)),
                    Some((
                        if removing_this { "loader-2" } else { "trash-2" },
                        theme.label_primary,
                    )),
                    "Remove",
                    removing_this,
                )
                .h(px(28.))
                .px(px(10.))
                .text_size(px(11.))
                .when(!removing_this, |b| {
                    b.hover(move |s| s.text_color(red).border_color(red_border))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.handle_remove_direct_server(remove_id.clone(), cx);
                        }))
                }),
            );
        }

        let mut c = card(theme)
            .border_color(theme.signal_amber_border)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.))
                            .min_w_0()
                            .child(status_dot(theme.signal_red, px(10.)).flex_shrink_0())
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_wrap()
                                            .items_center()
                                            .gap(px(8.))
                                            .child(
                                                div()
                                                    .text_size(px(14.))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(theme.label_primary)
                                                    .truncate()
                                                    .child(peer.device_name.clone()),
                                            )
                                            .child(badge_with_icon(
                                                "server",
                                                "BibuLM-server",
                                                theme.accent_soft,
                                                theme.accent_border,
                                                theme.accent_text,
                                            ))
                                            .child(
                                                badge_amber(theme, "Offline").text_size(px(10.)),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .font_family(mono_font())
                                            .text_color(theme.label_tertiary)
                                            .child(addr),
                                    ),
                            ),
                    )
                    .child(actions),
            );

        if let Some(ref err) = peer.last_error {
            c = c.child(
                div()
                    .rounded(px(8.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .px(px(12.))
                    .py(px(6.))
                    .text_size(px(11.))
                    .text_color(theme.signal_red)
                    .child(err.clone()),
            );
        }

        c
    }

    fn render_online_peer_card(
        &self,
        theme: &BibuTheme,
        peer: &RemotePeer,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_direct = peer.direct_url.is_some();
        let removing_this = self.removing_direct_id.as_deref() == Some(peer.node_id.as_str());
        let vram_frac = if peer.vram_total_mib > 0.0 {
            (peer.vram_used_mib / peer.vram_total_mib).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let addr = peer
            .direct_url
            .clone()
            .unwrap_or_else(|| peer.tailscale_ip.clone());

        // Badges row
        let mut badges = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.))
            .child(
                div()
                    .text_size(px(14.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .truncate()
                    .child(peer.device_name.clone()),
            )
            .child(
                badge(theme, peer.slug.clone())
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );

        if peer.is_headless {
            badges = badges.child(badge_with_icon(
                "server",
                "BibuLM-server",
                theme.accent_soft,
                theme.accent_border,
                theme.accent_text,
            ));
        }

        if !peer.platform.is_empty() {
            badges = badges.child(
                badge(theme, peer.platform.clone())
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        }

        // Connection type badge
        let is_p2p = peer.connection_type == "direct" || peer.connection_type == "direct_url";
        let mut conn_text = if peer.connection_type == "direct_url" {
            "Direct URL".to_string()
        } else if peer.connection_type == "direct" {
            "Direct P2P".to_string()
        } else if let Some(ref relay) = peer.relay {
            format!("DERP ({relay})")
        } else {
            "DERP".to_string()
        };
        if let Some(lat) = peer.latency_ms {
            conn_text.push_str(&format!(" · {lat} ms"));
        }
        badges = badges.child(if is_p2p {
            badge_with_icon(
                "wifi",
                conn_text,
                theme.signal_green_soft,
                theme.signal_green_border,
                theme.signal_green,
            )
        } else {
            badge_with_icon(
                "wifi",
                conn_text,
                theme.signal_amber_soft,
                theme.signal_amber_border,
                theme.signal_amber,
            )
        });

        // Runtime status badge
        if peer.runtimes_count > 0 {
            let rt_label = peer
                .active_runtime_tag
                .clone()
                .map(|t| format!("Runtime: {t}"))
                .unwrap_or_else(|| format!("Runtime: {} installed", peer.runtimes_count));
            badges = badges.child(
                badge_teal(theme, rt_label)
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        } else if peer.expose_local_models
            && (peer.allow_remote_manage || !peer.platform.is_empty())
        {
            badges = badges.child(badge_amber(theme, "No runtime installed").text_size(px(10.)));
        }

        // Active downloads clickable badge
        if peer.active_downloads_count > 0 {
            let peer_id_dl = peer.node_id.clone();
            badges = badges.child(
                div()
                    .id(SharedString::from(format!(
                        "link-dl-badge-{}",
                        peer.node_id
                    )))
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .py(px(2.))
                    .px(px(7.))
                    .rounded(px(6.))
                    .bg(theme.signal_green_soft)
                    .border_1()
                    .border_color(theme.signal_green_border)
                    .text_size(px(10.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.signal_green)
                    .cursor_pointer()
                    .child(icon_svg("loader-2", px(10.), theme.signal_green))
                    .child(format!("Downloading ({})", peer.active_downloads_count))
                    .on_click(cx.listener(move |_this, _, _, cx| {
                        cx.emit(LinkViewEvent::OpenPeerDownloads(peer_id_dl.clone()));
                    })),
            );
        }

        if !peer.expose_local_models {
            badges = badges.child(badge(theme, "Client only").text_size(px(10.)));
        }

        if is_direct {
            let peer_id_rm = peer.node_id.clone();
            let red = theme.signal_red;
            let red_border = theme.signal_red_border;
            badges = badges.child(
                div()
                    .id(SharedString::from(format!("link-remove-{}", peer.node_id)))
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .py(px(2.))
                    .px(px(7.))
                    .rounded(px(6.))
                    .bg(theme.bg_control)
                    .border_1()
                    .border_color(theme.border_hairline)
                    .text_size(px(10.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_secondary)
                    .cursor_pointer()
                    .when(removing_this, |b| b.opacity(0.45).cursor_not_allowed())
                    .when(!removing_this, |b| {
                        b.hover(move |s| s.text_color(red).border_color(red_border))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.handle_remove_direct_server(peer_id_rm.clone(), cx);
                            }))
                    })
                    .child(icon_svg(
                        if removing_this { "loader-2" } else { "trash-2" },
                        px(10.),
                        theme.label_secondary,
                    ))
                    .child("Remove"),
            );
        }

        // Peer header + live VRAM/RAM telemetry column
        let header = div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .min_w_0()
                    .flex_1()
                    .child(status_dot(theme.signal_green_fill, px(10.)).flex_shrink_0())
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.))
                            .min_w_0()
                            .child(badges)
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap(px(12.))
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(4.))
                                            .child(icon_svg("cpu", px(12.), theme.label_tertiary))
                                            .child(if peer.gpu_summary.is_empty() {
                                                "Unknown hardware".to_string()
                                            } else {
                                                peer.gpu_summary.clone()
                                            }),
                                    )
                                    .child(
                                        div()
                                            .font_family(mono_font())
                                            .text_color(theme.label_tertiary)
                                            .child(addr),
                                    ),
                            ),
                    ),
            )
            .child(
                div()
                    .w(px(224.))
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .flex_shrink_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(11.))
                            .font_family(mono_font())
                            .child(div().text_color(theme.label_secondary).child("VRAM"))
                            .child(
                                div()
                                    .text_color(theme.signal_green)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(format!(
                                        "{} / {}",
                                        format_mib(peer.vram_used_mib),
                                        format_mib(peer.vram_total_mib)
                                    )),
                            ),
                    )
                    .child(progress_bar(theme, vram_frac, theme.signal_green_fill))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(10.))
                            .font_family(mono_font())
                            .text_color(theme.label_tertiary)
                            .child("RAM")
                            .child(format!(
                                "{} / {}",
                                format_mib(peer.ram_used_mib),
                                format_mib(peer.ram_total_mib)
                            )),
                    ),
            );

        let mut c = card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(14.))
            .child(header);

        if peer.allow_remote_manage {
            c = c.child(self.render_peer_manage_section(theme, peer, cx));
        }

        if peer.expose_local_models {
            c = c.child(self.render_peer_models_section(theme, peer, cx));
        }

        c
    }

    fn render_peer_manage_section(
        &self,
        theme: &BibuTheme,
        peer: &RemotePeer,
        cx: &mut Context<Self>,
    ) -> Div {
        let logs_open = self.peer_logs_open.contains(&peer.node_id);
        let peer_rt = peer.node_id.clone();
        let peer_dl_models = peer.node_id.clone();
        let peer_open_dl = peer.node_id.clone();
        let peer_logs_id = peer.node_id.clone();

        let dl_label = if peer.active_downloads_count > 0 {
            format!("Downloads ({})", peer.active_downloads_count)
        } else {
            "Downloads".to_string()
        };

        let hover_bg = theme.bg_control_hover;
        let logs_btn = div()
            .id(SharedString::from(format!(
                "link-logs-btn-{}",
                peer.node_id
            )))
            .h(px(28.))
            .px(px(10.))
            .rounded(px(8.))
            .border_1()
            .text_size(px(11.))
            .font_weight(FontWeight::MEDIUM)
            .flex()
            .items_center()
            .gap(px(6.))
            .cursor_pointer()
            .bg(if logs_open {
                theme.accent
            } else {
                theme.bg_surface
            })
            .border_color(if logs_open {
                theme.accent
            } else {
                theme.border_hairline
            })
            .text_color(if logs_open {
                c_hex(0xffffff)
            } else {
                theme.label_primary
            })
            .when(!logs_open, |b| b.hover(move |s| s.bg(hover_bg)))
            .child(icon_svg(
                "scroll-text",
                px(13.),
                if logs_open {
                    c_hex(0xffffff)
                } else {
                    theme.label_primary
                },
            ))
            .child("Logs")
            .on_click(cx.listener(move |this, _, _, cx| {
                this.handle_toggle_peer_logs(peer_logs_id.clone(), cx);
            }));

        let mut sec = div()
            .pt(px(10.))
            .border_t_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        btn_secondary_icon(
                            theme,
                            SharedString::from(format!("link-rt-{}", peer.node_id)),
                            Some(("activity", theme.accent_text)),
                            format!("Runtimes ({})", peer.runtimes_count),
                            false,
                        )
                        .h(px(28.))
                        .px(px(10.))
                        .text_size(px(11.))
                        .on_click(cx.listener(move |_this, _, _, cx| {
                            cx.emit(LinkViewEvent::ManagePeerRuntimes(peer_rt.clone()));
                        })),
                    )
                    .child(
                        btn_secondary_icon(
                            theme,
                            SharedString::from(format!("link-dl-models-{}", peer.node_id)),
                            Some(("download", theme.accent_text)),
                            "Download Models",
                            false,
                        )
                        .h(px(28.))
                        .px(px(10.))
                        .text_size(px(11.))
                        .on_click(cx.listener(move |_this, _, _, cx| {
                            cx.emit(LinkViewEvent::DownloadPeerModels(peer_dl_models.clone()));
                        })),
                    )
                    .child(
                        btn_secondary_icon(
                            theme,
                            SharedString::from(format!("link-downloads-{}", peer.node_id)),
                            Some(("hard-drive", theme.signal_green)),
                            dl_label,
                            false,
                        )
                        .h(px(28.))
                        .px(px(10.))
                        .text_size(px(11.))
                        .on_click(cx.listener(move |_this, _, _, cx| {
                            cx.emit(LinkViewEvent::OpenPeerDownloads(peer_open_dl.clone()));
                        })),
                    )
                    .child(logs_btn),
            );

        if peer.runtimes_count == 0 {
            let peer_rt_cta = peer.node_id.clone();
            sec = sec.child(
                div()
                    .rounded(px(10.))
                    .bg(theme.signal_amber_soft)
                    .border_1()
                    .border_color(theme.signal_amber_border)
                    .px(px(12.))
                    .py(px(8.))
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .text_size(px(12.))
                    .text_color(theme.signal_amber)
                    .child(format!(
                        "Step 1: Install a llama.cpp runtime on {} before loading models.",
                        peer.device_name
                    ))
                    .child(
                        div()
                            .id(SharedString::from(format!(
                                "link-install-rt-{}",
                                peer.node_id
                            )))
                            .h(px(28.))
                            .px(px(10.))
                            .rounded(px(8.))
                            .bg(theme.signal_amber_fill)
                            .text_color(c_hex(0x09090b))
                            .text_size(px(11.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .flex()
                            .items_center()
                            .cursor_pointer()
                            .child("Install Runtime")
                            .on_click(cx.listener(move |_this, _, _, cx| {
                                cx.emit(LinkViewEvent::ManagePeerRuntimes(peer_rt_cta.clone()));
                            })),
                    ),
            );
        }

        if peer.loaded_models.is_empty() && peer.available_models.is_empty() {
            let peer_dl_cta = peer.node_id.clone();
            let prefix = if peer.runtimes_count == 0 {
                "Step 2: "
            } else {
                ""
            };
            sec = sec.child(
                div()
                    .rounded(px(10.))
                    .bg(theme.accent_soft)
                    .border_1()
                    .border_color(theme.accent_border)
                    .px(px(12.))
                    .py(px(8.))
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .text_size(px(12.))
                    .text_color(theme.label_primary)
                    .child(format!(
                        "{prefix}No GGUF models found on {} yet.",
                        peer.device_name
                    ))
                    .child(
                        btn_primary_icon(
                            theme,
                            SharedString::from(format!("link-dl-cta-{}", peer.node_id)),
                            "download",
                            "Download Models",
                            false,
                        )
                        .h(px(28.))
                        .text_size(px(11.))
                        .on_click(cx.listener(move |_this, _, _, cx| {
                            cx.emit(LinkViewEvent::DownloadPeerModels(peer_dl_cta.clone()));
                        })),
                    ),
            );
        }

        if logs_open {
            sec = sec.child(self.render_peer_logs_drawer(theme, peer, cx));
        }

        sec
    }

    fn render_peer_logs_drawer(
        &self,
        theme: &BibuTheme,
        peer: &RemotePeer,
        cx: &mut Context<Self>,
    ) -> Div {
        let refreshing = self.loading_logs_peer.as_deref() == Some(peer.node_id.as_str());
        let entries = self
            .peer_logs
            .get(&peer.node_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let peer_refresh_id = peer.node_id.clone();

        let mut body = div()
            .id(SharedString::from(format!(
                "link-logs-scroll-{}",
                peer.node_id
            )))
            .max_h(px(192.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(2.))
            .font_family(mono_font())
            .text_size(px(10.));

        if entries.is_empty() {
            body = body.child(
                div()
                    .text_color(c_hex(0x636366))
                    .child("No log entries yet."),
            );
        } else {
            let start = entries.len().saturating_sub(100);
            for entry in &entries[start..] {
                let level_color = match entry.level.as_str() {
                    "ERROR" => c_hex(0xff453a),
                    "WARN" => c_hex(0xff9f0a),
                    _ => c_hex(0x30d158),
                };
                body = body.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(4.))
                        .child(
                            div()
                                .text_color(c_hex(0x636366))
                                .child(entry.timestamp.clone()),
                        )
                        .child(
                            div()
                                .text_color(level_color)
                                .child(format!("[{}]", entry.level)),
                        )
                        .child(
                            div()
                                .text_color(c_hex(0x64d2ff))
                                .child(format!("[{}]", entry.source)),
                        )
                        .child(
                            div()
                                .text_color(c_hex(0xe5e5ea))
                                .child(entry.message.clone()),
                        ),
                );
            }
        }

        div()
            .rounded(px(12.))
            .bg(theme.bg_terminal)
            .border_1()
            .border_color(theme.border_hairline)
            .p(px(12.))
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(11.))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(c_hex(0xe5e5ea))
                            .child(format!("Remote Server Logs ({})", peer.device_name)),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!(
                                "link-logs-refresh-{}",
                                peer.node_id
                            )))
                            .px(px(8.))
                            .py(px(2.))
                            .rounded(px(6.))
                            .bg(c_rgba(255, 255, 255, 0.10))
                            .text_color(c_hex(0xe5e5ea))
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .cursor_pointer()
                            .when(refreshing, |b| b.opacity(0.45).cursor_not_allowed())
                            .when(!refreshing, |b| {
                                b.hover(|s| s.bg(c_rgba(255, 255, 255, 0.16))).on_click(
                                    cx.listener(move |this, _, _, cx| {
                                        this.handle_refresh_peer_logs(peer_refresh_id.clone(), cx);
                                    }),
                                )
                            })
                            .child(icon_svg(
                                if refreshing { "loader-2" } else { "refresh-cw" },
                                px(12.),
                                c_hex(0xe5e5ea),
                            ))
                            .child("Refresh"),
                    ),
            )
            .child(body)
    }

    fn render_peer_models_section(
        &self,
        theme: &BibuTheme,
        peer: &RemotePeer,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut sec = div()
            .pt(px(10.))
            .border_t_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(section_label(
                theme,
                format!("LOADED MODELS ({})", peer.loaded_models.len()),
            ));

        if peer.loaded_models.is_empty() {
            sec = sec.child(
                div()
                    .text_size(px(12.))
                    .text_color(theme.label_tertiary)
                    .child("No model currently loaded on this device."),
            );
        } else {
            let mut list = div().flex().flex_col().gap(px(6.));
            for m in &peer.loaded_models {
                list = list.child(self.render_loaded_model_row(theme, peer, m, cx));
            }
            sec = sec.child(list);
        }

        // Remote Library accordion
        if !peer.available_models.is_empty() {
            let lib_expanded = self.expanded_library_peers.contains(&peer.node_id);
            let peer_toggle = peer.node_id.clone();
            let count = peer.available_models.len();
            let suffix = if count > 1 { "s" } else { "" };

            let mut lib_wrap = div().pt(px(4.)).flex().flex_col().gap(px(8.)).child(
                div()
                    .id(SharedString::from(format!(
                        "link-lib-toggle-{}",
                        peer.node_id
                    )))
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(11.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_secondary)
                    .cursor_pointer()
                    .hover(|s| s.text_color(theme.label_primary))
                    .child(icon_svg(
                        if lib_expanded {
                            "chevron-down"
                        } else {
                            "chevron-right"
                        },
                        px(14.),
                        theme.label_secondary,
                    ))
                    .child(icon_svg("hard-drive", px(12.), theme.label_secondary))
                    .child(format!("Remote Library ({count} model{suffix})"))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.expanded_library_peers.contains(&peer_toggle) {
                            this.expanded_library_peers.remove(&peer_toggle);
                        } else {
                            this.expanded_library_peers.insert(peer_toggle.clone());
                        }
                        cx.notify();
                    })),
            );

            if lib_expanded {
                let mut avail_list = div()
                    .id(SharedString::from(format!(
                        "link-lib-scroll-{}",
                        peer.node_id
                    )))
                    .max_h(px(224.))
                    .overflow_y_scroll()
                    .pr(px(4.))
                    .flex()
                    .flex_col()
                    .gap(px(6.));
                for m in &peer.available_models {
                    avail_list =
                        avail_list.child(self.render_available_model_row(theme, peer, m, cx));
                }
                lib_wrap = lib_wrap.child(avail_list);
            }

            sec = sec.child(lib_wrap);
        }

        sec
    }

    fn render_loaded_model_row(
        &self,
        theme: &BibuTheme,
        peer: &RemotePeer,
        m: &RemoteModelSummary,
        cx: &mut Context<Self>,
    ) -> Div {
        let qualified_id = format!("{}/{}", peer.slug, m.id);
        let is_active = self
            .active_remote_model
            .as_ref()
            .is_some_and(|a| a.qualified_id() == qualified_id);
        let copied = self.copied_key.as_deref() == Some(qualified_id.as_str());
        let unload_key = format!("unload:{}:{}", peer.node_id, m.id);
        let unloading = self.loading_remote_key.as_deref() == Some(unload_key.as_str());
        let inspect_key = format!("inspect:{}:{}", peer.node_id, m.id);
        let inspecting = self.loading_remote_key.as_deref() == Some(inspect_key.as_str());
        let any_busy = self.loading_remote_key.is_some();

        let mut left = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.))
            .min_w_0()
            .child(status_dot(theme.signal_green_fill, px(8.)).flex_shrink_0())
            .child(
                div()
                    .text_size(px(12.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_primary)
                    .truncate()
                    .child(m.display_name.clone()),
            );

        if let Some(ref q) = m.quantization {
            left = left.child(
                badge(theme, q.clone())
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        }
        if let Some(ps) = m
            .placement_status
            .as_deref()
            .and_then(parse_placement_status)
            .filter(|s| *s != PlacementStatus::Unknown)
        {
            left = left.child(placement_badge(theme, ps, true));
        }
        left = left.child(
            div()
                .text_size(px(10.))
                .font_family(mono_font())
                .text_color(theme.label_tertiary)
                .child(qualified_id.clone()),
        );

        let qid_copy = qualified_id.clone();
        let peer_sel = peer.clone();
        let model_sel = m.clone();

        let mut actions = div()
            .flex()
            .items_center()
            .gap(px(6.))
            .flex_shrink_0()
            .child(
                btn_secondary_icon(
                    theme,
                    SharedString::from(format!("link-copy-qid-{}-{}", peer.node_id, m.id)),
                    Some((
                        if copied { "check" } else { "copy" },
                        if copied {
                            theme.signal_green
                        } else {
                            theme.label_primary
                        },
                    )),
                    "API ID",
                    false,
                )
                .h(px(28.))
                .px(px(8.))
                .text_size(px(11.))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.copy_text(qid_copy.clone(), qid_copy.clone(), cx);
                })),
            )
            .child(
                btn_primary_icon(
                    theme,
                    SharedString::from(format!("link-use-{}-{}", peer.node_id, m.id)),
                    "play",
                    if is_active { "Selected" } else { "Use" },
                    false,
                )
                .h(px(28.))
                .px(px(10.))
                .text_size(px(11.))
                .on_click(cx.listener(move |_this, _, _, cx| {
                    cx.emit(LinkViewEvent::SelectRemoteModel(
                        peer_sel.clone(),
                        model_sel.clone(),
                    ));
                    cx.emit(LinkViewEvent::NavigateBenchmark);
                })),
            );

        if peer.allow_remote_load {
            let peer_cfg = peer.clone();
            let model_cfg = m.clone();
            let peer_id_un = peer.node_id.clone();
            let model_id_un = m.id.clone();
            let red = theme.signal_red;
            let red_border = theme.signal_red_border;

            actions = actions
                .child(
                    btn_secondary_icon(
                        theme,
                        SharedString::from(format!("link-cfg-loaded-{}-{}", peer.node_id, m.id)),
                        Some((
                            if inspecting { "loader-2" } else { "sliders" },
                            theme.label_primary,
                        )),
                        "Config",
                        any_busy,
                    )
                    .h(px(28.))
                    .px(px(8.))
                    .text_size(px(11.))
                    .when(!any_busy, |b| {
                        b.on_click(cx.listener(move |_this, _, _, cx| {
                            cx.emit(LinkViewEvent::ConfigureRemoteModel(
                                peer_cfg.clone(),
                                model_cfg.clone(),
                            ));
                        }))
                    }),
                )
                .child(
                    btn_secondary_icon(
                        theme,
                        SharedString::from(format!("link-eject-{}-{}", peer.node_id, m.id)),
                        Some((
                            if unloading {
                                "loader-2"
                            } else {
                                "arrow-up-from-line"
                            },
                            theme.label_primary,
                        )),
                        "Eject",
                        unloading,
                    )
                    .h(px(28.))
                    .px(px(8.))
                    .text_size(px(11.))
                    .when(!unloading, |b| {
                        b.hover(move |s| s.text_color(red).border_color(red_border))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.handle_remote_unload(
                                    peer_id_un.clone(),
                                    model_id_un.clone(),
                                    cx,
                                );
                            }))
                    }),
                );
        }

        div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .px(px(12.))
            .py(px(8.))
            .rounded(px(12.))
            .border_1()
            .bg(if is_active {
                theme.accent_soft
            } else {
                theme.bg_surface_inset
            })
            .border_color(if is_active {
                theme.accent_border
            } else {
                theme.border_hairline
            })
            .child(left)
            .child(actions)
    }

    fn render_available_model_row(
        &self,
        theme: &BibuTheme,
        peer: &RemotePeer,
        m: &RemoteModelSummary,
        cx: &mut Context<Self>,
    ) -> Div {
        let load_key = format!("load:{}:{}", peer.node_id, m.id);
        let inspect_key = format!("inspect:{}:{}", peer.node_id, m.id);
        let del_key = format!("del:{}:{}", peer.node_id, m.id);
        let is_loading_this = self.loading_remote_key.as_deref() == Some(load_key.as_str());
        let is_inspecting_this = self.loading_remote_key.as_deref() == Some(inspect_key.as_str());
        let any_busy = self.loading_remote_key.is_some();
        let confirming_del = self.confirm_delete_model_key.as_deref() == Some(del_key.as_str());

        let mut left = div().flex().items_center().gap(px(8.)).min_w_0().child(
            div()
                .text_size(px(12.))
                .text_color(theme.label_primary)
                .truncate()
                .child(m.display_name.clone()),
        );

        if let Some(ref q) = m.quantization {
            left = left.child(
                badge(theme, q.clone())
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        }
        if m.size_bytes > 0 {
            left = left.child(
                div()
                    .text_size(px(10.))
                    .text_color(theme.label_tertiary)
                    .child(format_bytes(m.size_bytes)),
            );
        }

        let right = if peer.allow_remote_load {
            let peer_cfg = peer.clone();
            let model_cfg = m.clone();
            let peer_load = peer.node_id.clone();
            let model_load = m.id.clone();

            let mut actions = div()
                .flex()
                .items_center()
                .gap(px(6.))
                .flex_shrink_0()
                .child(
                    btn_primary_icon(
                        theme,
                        SharedString::from(format!("link-cfg-avail-{}-{}", peer.node_id, m.id)),
                        if is_inspecting_this {
                            "loader-2"
                        } else {
                            "sliders"
                        },
                        "Configure",
                        any_busy,
                    )
                    .h(px(24.))
                    .px(px(10.))
                    .text_size(px(11.))
                    .when(!any_busy, |b| {
                        b.on_click(cx.listener(move |_this, _, _, cx| {
                            cx.emit(LinkViewEvent::ConfigureRemoteModel(
                                peer_cfg.clone(),
                                model_cfg.clone(),
                            ));
                        }))
                    }),
                )
                .child(
                    btn_secondary_icon(
                        theme,
                        SharedString::from(format!("link-load-{}-{}", peer.node_id, m.id)),
                        Some((
                            if is_loading_this { "loader-2" } else { "play" },
                            theme.label_primary,
                        )),
                        if is_loading_this {
                            "Loading…"
                        } else {
                            "Load"
                        },
                        any_busy,
                    )
                    .h(px(24.))
                    .px(px(8.))
                    .text_size(px(11.))
                    .when(!any_busy, |b| {
                        b.on_click(cx.listener(move |this, _, _, cx| {
                            this.handle_remote_load(peer_load.clone(), model_load.clone(), cx);
                        }))
                    }),
                );

            if peer.allow_remote_manage {
                if confirming_del {
                    let peer_del = peer.node_id.clone();
                    let model_del = m.id.clone();
                    actions = actions
                        .child(
                            btn_destructive_sm(
                                theme,
                                SharedString::from(format!(
                                    "link-del-confirm-{}-{}",
                                    peer.node_id, m.id
                                )),
                                "Delete",
                                any_busy,
                            )
                            .when(!any_busy, |b| {
                                b.on_click(cx.listener(move |this, _, _, cx| {
                                    this.handle_remote_delete_model(
                                        peer_del.clone(),
                                        model_del.clone(),
                                        cx,
                                    );
                                }))
                            }),
                        )
                        .child(
                            btn_secondary_icon(
                                theme,
                                SharedString::from(format!(
                                    "link-del-cancel-{}-{}",
                                    peer.node_id, m.id
                                )),
                                None,
                                "Cancel",
                                false,
                            )
                            .h(px(24.))
                            .px(px(6.))
                            .text_size(px(10.))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.confirm_delete_model_key = None;
                                cx.notify();
                            })),
                        );
                } else {
                    let key_set = del_key.clone();
                    actions = actions.child(
                        btn_ghost(
                            theme,
                            SharedString::from(format!("link-del-ask-{}-{}", peer.node_id, m.id)),
                        )
                        .size(px(24.))
                        .min_w(px(24.))
                        .min_h(px(24.))
                        .child(icon_svg("trash-2", px(12.), theme.label_secondary))
                        .when(!any_busy, |b| {
                            b.on_click(cx.listener(move |this, _, _, cx| {
                                this.confirm_delete_model_key = Some(key_set.clone());
                                cx.notify();
                            }))
                        }),
                    );
                }
            }

            actions.into_any_element()
        } else {
            div()
                .text_size(px(10.))
                .text_color(theme.label_tertiary)
                .child("Remote load off")
                .into_any_element()
        };

        card_inset(theme)
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .px(px(12.))
            .py(px(6.))
            .child(left)
            .child(right)
    }

    fn render_deploy_accordion(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let hover_bg = theme.bg_control;
        let mut c = card(theme).overflow_hidden().child(
            div()
                .id("link-deploy-accordion")
                .w_full()
                .px(px(16.))
                .py(px(12.))
                .flex()
                .items_center()
                .justify_between()
                .text_size(px(12.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.label_primary)
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(icon_svg("terminal", px(14.), theme.accent_text))
                        .child("Deploy BibuLM-server (Docker Compose)"),
                )
                .child(icon_svg(
                    if self.deploy_open {
                        "chevron-down"
                    } else {
                        "chevron-right"
                    },
                    px(16.),
                    theme.label_tertiary,
                ))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.deploy_open = !this.deploy_open;
                    cx.notify();
                })),
        );

        if self.deploy_open {
            let copied = self.copied_key.as_deref() == Some("compose-yml");
            let mut env_grid = div().grid().grid_cols(2).gap(px(8.));
            for (name, desc) in BIBULM_SERVER_ENV_DOCS {
                env_grid = env_grid.child(
                    card_inset(theme)
                        .p(px(10.))
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_family(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.accent_text)
                                .child(name),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.label_secondary)
                                .child(desc),
                        ),
                );
            }

            c = c.child(
                div()
                    .px(px(16.))
                    .pb(px(16.))
                    .pt(px(12.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .flex_col()
                    .gap(px(14.))
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child("Run BibuLM-server on any Linux GPU server with Docker Compose. By default it starts on port 7429 and joins your BibuLM Link tailnet (or disable embedded Tailscale with BIBULM_NO_LINK=1 and connect directly using the form above)."),
                    )
                    .child(
                        div()
                            .rounded(px(12.))
                            .bg(theme.bg_terminal)
                            .border_1()
                            .border_color(theme.border_hairline)
                            .overflow_hidden()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .px(px(12.))
                                    .py(px(8.))
                                    .border_b_1()
                                    .border_color(c_rgba(255, 255, 255, 0.10))
                                    .child(
                                        div()
                                            .font_family(mono_font())
                                            .text_size(px(11.))
                                            .text_color(c_hex(0xa1a1a6))
                                            .child("docker-compose.yml"),
                                    )
                                    .child(
                                        div()
                                            .id("link-copy-compose")
                                            .px(px(8.))
                                            .py(px(4.))
                                            .rounded(px(6.))
                                            .bg(c_rgba(255, 255, 255, 0.10))
                                            .text_size(px(11.))
                                            .text_color(c_hex(0xe5e5ea))
                                            .flex()
                                            .items_center()
                                            .gap(px(6.))
                                            .cursor_pointer()
                                            .hover(|s| s.bg(c_rgba(255, 255, 255, 0.16)))
                                            .child(icon_svg(
                                                if copied { "check" } else { "copy" },
                                                px(12.),
                                                if copied {
                                                    theme.signal_green
                                                } else {
                                                    c_hex(0xe5e5ea)
                                                },
                                            ))
                                            .child(if copied { "Copied" } else { "Copy" })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.copy_text(
                                                    "compose-yml",
                                                    BIBULM_SERVER_COMPOSE.to_string(),
                                                    cx,
                                                );
                                            })),
                                    ),
                            )
                            .child(
                                div()
                                    .id("link-compose-scroll")
                                    .overflow_x_scroll()
                                    .p(px(12.))
                                    .font_family(mono_font())
                                    .text_size(px(11.))
                                    .text_color(c_hex(0xe5e5ea))
                                    .child(BIBULM_SERVER_COMPOSE),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(8.))
                            .child(section_label(theme, "ENVIRONMENT VARIABLES"))
                            .child(env_grid),
                    ),
            );
        }

        c
    }

    fn render_advanced_accordion(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let hover_bg = theme.bg_control;
        let mut c = card(theme).overflow_hidden().child(
            div()
                .id("link-advanced-accordion")
                .w_full()
                .px(px(16.))
                .py(px(12.))
                .flex()
                .items_center()
                .justify_between()
                .text_size(px(12.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.label_primary)
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(icon_svg(
                            "sliders-horizontal",
                            px(14.),
                            theme.label_tertiary,
                        ))
                        .child("Advanced Link Settings (Device Name, Policy, Headscale)"),
                )
                .child(icon_svg(
                    if self.advanced_open {
                        "chevron-down"
                    } else {
                        "chevron-right"
                    },
                    px(16.),
                    theme.label_tertiary,
                ))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.advanced_open = !this.advanced_open;
                    cx.notify();
                })),
        );

        if self.advanced_open {
            let link_cfg = self.link_cfg();
            let policy_text = match link_cfg.access_policy {
                LinkAccessPolicy::SelfOnly => "My Tailscale Account Only (Recommended)",
                LinkAccessPolicy::SameTailnet => "Anyone in My Tailnet (Tailscale ACLs)",
            };

            let mut policy_picker = div().flex().flex_col().gap(px(4.)).child(
                select_trigger(theme, "link-policy-trigger", policy_text).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.policy_dropdown_open = !this.policy_dropdown_open;
                        cx.notify();
                    },
                )),
            );
            if self.policy_dropdown_open {
                policy_picker = policy_picker.child(
                    select_dropdown_panel(theme)
                        .child(
                            select_option_row(
                                theme,
                                "link-policy-self-only",
                                "My Tailscale Account Only (Recommended)",
                                link_cfg.access_policy == LinkAccessPolicy::SelfOnly,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.policy_dropdown_open = false;
                                this.update_link_cfg(
                                    |cfg| cfg.access_policy = LinkAccessPolicy::SelfOnly,
                                    cx,
                                );
                            })),
                        )
                        .child(
                            select_option_row(
                                theme,
                                "link-policy-same-tailnet",
                                "Anyone in My Tailnet (Tailscale ACLs)",
                                link_cfg.access_policy == LinkAccessPolicy::SameTailnet,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.policy_dropdown_open = false;
                                this.update_link_cfg(
                                    |cfg| cfg.access_policy = LinkAccessPolicy::SameTailnet,
                                    cx,
                                );
                            })),
                        ),
                );
            }

            c = c.child(
                div()
                    .px(px(16.))
                    .pb(px(16.))
                    .pt(px(12.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .flex_col()
                    .gap(px(14.))
                    .text_size(px(12.))
                    // Row 1: Device Name & Access Policy
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap(px(16.))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.))
                                    .child(
                                        div()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.label_primary)
                                            .child("Custom Device Name"),
                                    )
                                    .child(styled_input(&self.device_name_input, theme))
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme.label_tertiary)
                                            .child("Registered in your Tailnet as bibulm-<name> (reconnect to apply)."),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.))
                                    .child(
                                        div()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.label_primary)
                                            .child("Access Policy"),
                                    )
                                    .child(policy_picker)
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme.label_tertiary)
                                            .child("Verified cryptographically via Tailscale WhoIs on every connection."),
                                    ),
                            ),
                    )
                    // Row 2: Headscale Control URL & Toggles (Enable Link + Auto-connect)
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap(px(16.))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.label_primary)
                                            .child(icon_svg("globe", px(14.), theme.label_tertiary))
                                            .child("Custom Control URL (Headscale, optional)"),
                                    )
                                    .child(styled_input_mono(&self.control_url_input, theme)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(8.))
                                    .child(self.render_toggle_tile(
                                        theme,
                                        "link-toggle-enabled",
                                        "Enable BibuLM Link",
                                        "Persist embedded Tailscale mesh enabled state",
                                        link_cfg.enabled,
                                        ToggleColor::Green,
                                        cx.listener(|this, _, _, cx| {
                                            let next = !this.link_cfg().enabled;
                                            this.update_link_cfg(|c| c.enabled = next, cx);
                                        }),
                                    ))
                                    .child(self.render_toggle_tile(
                                        theme,
                                        "link-toggle-auto-connect",
                                        "Auto-connect on launch",
                                        "Reconnect automatically when BibuLM starts",
                                        link_cfg.auto_connect,
                                        ToggleColor::Accent,
                                        cx.listener(|this, _, _, cx| {
                                            let next = !this.link_cfg().auto_connect;
                                            this.update_link_cfg(|c| c.auto_connect = next, cx);
                                        }),
                                    )),
                            ),
                    ),
            );
        }

        c
    }
}

impl Render for LinkView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.flush_pending_input_sync(window, cx);
        let theme = BibuTheme::for_appearance(window.appearance());
        let state = self
            .status
            .as_ref()
            .map(|s| s.state)
            .unwrap_or(LinkConnectionState::Disconnected);

        let byo_badge = badge(&theme, "BYO Tailscale")
            .font_family(mono_font())
            .text_size(px(10.));

        let header_actions = if state == LinkConnectionState::Connected || !self.peers.is_empty() {
            let mut row = div().flex().items_center().gap(px(8.)).child(
                btn_secondary_icon(
                    &theme,
                    "link-scan-peers",
                    Some((
                        if self.refreshing_peers {
                            "loader-2"
                        } else {
                            "refresh-cw"
                        },
                        theme.label_primary,
                    )),
                    "Scan Peers",
                    self.refreshing_peers,
                )
                .when(!self.refreshing_peers, |b| {
                    b.on_click(cx.listener(|this, _, _, cx| {
                        this.handle_refresh_peers(cx);
                    }))
                }),
            );
            if state == LinkConnectionState::Connected {
                row = row.child(
                    btn_secondary_icon(
                        &theme,
                        "link-header-disconnect",
                        Some(("power", theme.label_primary)),
                        "Disconnect",
                        self.busy,
                    )
                    .when(!self.busy, |b| {
                        b.on_click(cx.listener(|this, _, _, cx| {
                            this.handle_disconnect(cx);
                        }))
                    }),
                );
            }
            Some(row)
        } else {
            None
        };

        let mut content = div()
            .max_w(px(1024.))
            .mx_auto()
            .flex()
            .flex_col()
            .gap(px(20.));

        // Error alert
        let err_msg = self
            .error
            .clone()
            .or_else(|| self.status.as_ref().and_then(|s| s.error.clone()));
        if let Some(msg) = err_msg {
            content = content.child(
                div()
                    .rounded(px(12.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .px(px(16.))
                    .py(px(12.))
                    .text_size(px(12.))
                    .text_color(theme.signal_red)
                    .flex()
                    .items_start()
                    .gap(px(10.))
                    .child(icon_svg("alert-triangle", px(16.), theme.signal_red).flex_shrink_0())
                    .child(div().flex_1().min_w_0().child(msg)),
            );
        }

        // Sidecar missing hint
        if self.status.as_ref().is_some_and(|s| !s.sidecar_available) {
            content = content.child(
                div()
                    .rounded(px(12.))
                    .bg(theme.signal_amber_soft)
                    .border_1()
                    .border_color(theme.signal_amber_border)
                    .px(px(16.))
                    .py(px(12.))
                    .text_size(px(12.))
                    .text_color(theme.label_primary)
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.signal_amber)
                            .child(icon_svg("alert-triangle", px(16.), theme.signal_amber))
                            .child("bibulm-linkd sidecar binary not found"),
                    )
                    .child(
                        div()
                            .text_color(theme.label_secondary)
                            .child("In development mode, build the embedded Tailscale userspace sidecar once using Go:"),
                    )
                    .child(
                        div()
                            .px(px(12.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(theme.bg_terminal)
                            .font_family(mono_font())
                            .text_size(px(11.))
                            .text_color(c_hex(0xe5e5ea))
                            .child(r".\scripts\build-linkd.ps1"),
                    ),
            );
        }

        // Direct BibuLM-server Connection card
        content = content.child(self.render_direct_server_card(&theme, cx));

        // Connection state card
        match state {
            LinkConnectionState::Disconnected | LinkConnectionState::Error => {
                content = content.child(self.render_disconnected_card(&theme, cx));
            }
            LinkConnectionState::Starting
            | LinkConnectionState::Connecting
            | LinkConnectionState::NeedsLogin => {
                content = content.child(self.render_connecting_card(&theme, state, cx));
            }
            LinkConnectionState::Connected => {
                if let Some(ref st) = self.status {
                    content = content.child(self.render_connected_card(&theme, st, cx));
                }
            }
        }

        // Remote peers & direct servers
        if state == LinkConnectionState::Connected || !self.peers.is_empty() {
            content = content.child(self.render_peers_section(&theme, cx));
        }

        // Accordions
        content = content
            .child(self.render_deploy_accordion(&theme, cx))
            .child(self.render_advanced_accordion(&theme, cx));

        div()
            .flex()
            .flex_col()
            .size_full()
            .overflow_hidden()
            .child(page_header(
                &theme,
                "link-2",
                "BibuLM Link",
                Some("Link your devices using your own Tailscale account or connect directly to a BibuLM-server by IP / URL."),
                Some(byo_badge),
                header_actions,
            ))
            .child(
                div()
                    .id("link-view-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(px(24.))
                    .child(content),
            )
    }
}

// -- Local UI helpers mirroring `primitives.rs` with icon-first layout --------

fn field_label(theme: &BibuTheme, text: &'static str) -> Div {
    div()
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.label_secondary)
        .child(text)
}

fn badge_with_icon(
    icon_name: &str,
    label: impl Into<SharedString>,
    bg: Hsla,
    border: Hsla,
    fg: Hsla,
) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(4.))
        .py(px(2.))
        .px(px(7.))
        .rounded(px(6.))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_size(px(10.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(fg)
        .child(icon_svg(icon_name, px(10.), fg))
        .child(label.into())
}

fn btn_primary_icon(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let hover_bg = theme.accent_hover;
    let button = div()
        .id(id)
        .h(px(30.))
        .px(px(12.))
        .rounded(px(8.))
        .bg(theme.accent)
        .text_color(c_hex(0xffffff))
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.))
        .cursor_pointer()
        .shadow(vec![
            BoxShadow::new(px(0.), px(1.), c_rgba(255, 255, 255, 0.16)).inset(),
            BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.10)).blur_radius(px(2.)),
        ])
        .child(icon_svg(icon_name, px(14.), c_hex(0xffffff)))
        .child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        button.hover(move |s| s.bg(hover_bg))
    }
}

fn btn_secondary_icon(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon: Option<(&str, Hsla)>,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let hover_bg = theme.bg_control_hover;
    let hover_border = theme.border_strong;
    let mut button = div()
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
        .shadow(vec![
            BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.04)).blur_radius(px(1.)),
        ]);

    if let Some((name, color)) = icon {
        button = button.child(icon_svg(name, px(13.), color));
    }
    button = button.child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        button.hover(move |s| s.bg(hover_bg).border_color(hover_border))
    }
}

fn btn_destructive_sm(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let hover_bg = theme.signal_red_fill;
    let button = div()
        .id(id)
        .h(px(24.))
        .px(px(8.))
        .rounded(px(8.))
        .bg(theme.signal_red)
        .text_color(c_hex(0xffffff))
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        button.hover(move |s| s.bg(hover_bg))
    }
}

fn parse_placement_status(raw: &str) -> Option<PlacementStatus> {
    match raw {
        "gpu_only" => Some(PlacementStatus::GpuOnly),
        "hybrid_gpu_cpu" => Some(PlacementStatus::HybridGpuCpu),
        "gpu_spillover_warning" => Some(PlacementStatus::GpuSpilloverWarning),
        "cpu_only" => Some(PlacementStatus::CpuOnly),
        "unknown" => Some(PlacementStatus::Unknown),
        _ => None,
    }
}
