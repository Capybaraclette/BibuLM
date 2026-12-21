//! OpenAI/Anthropic-compatible Model Server view, ported 1:1 from
//! `ui/src/views/ServerView.tsx`.
//!
//! Renders the gateway start/stop controls, settings popover (bind/LAN, port,
//! auth, CORS, JIT loading, idle TTL), copyable URL + curl / Claude Code /
//! Python snippets, API token CRUD modal with reveal & copy, active Tailscale
//! Link banner, loaded models dashboard with live polled metrics & eject
//! action, model alias routing rules, supported endpoint reference, and a
//! colorized monospace server log console.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use bibulm_core::{ApiTokenRecord, AppSettings, ModelAliasRule};
use bibulm_link::{LinkConnectionState, LinkStatus, RemotePeer};
use bibulm_models::LocalModelEntry;
use bibulm_runtime::{LlamaServerMetrics, LoadedModelInfo, ServerLogEntry};
use bibulm_server::GatewayStatus;
use gpui::prelude::FluentBuilder;
use gpui::{
    BoxShadow, ClipboardItem, Context, Div, ElementId, Entity, EventEmitter, FontWeight,
    InteractiveElement, IntoElement, ParentElement, Render, ScrollHandle, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};
use gpui_component::input::{InputEvent, InputState};

use crate::backend::{AppState, service_core, service_models};
use crate::components::placement_badge::{memory_source_badge, placement_badge, placement_bar};
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_accent, badge_amber, badge_green, badge_purple,
    badge_red, badge_teal, btn_ghost, btn_primary, card, icon_svg, kbd_pill, modal_backdrop,
    page_header, popover_shadow, section_label, sheet_container, status_dot, toggle_switch,
};
use crate::components::widgets::{
    input_value, mono_font, new_input, set_input_value, spawn_tokio, styled_input, styled_input_sm,
};
use crate::format::{format_mib, placement_totals};
use crate::theme::{BibuTheme, c_hex, c_rgba};

/// Maximum number of log entries retained in the live console buffer.
const MAX_LOG_ENTRIES: usize = 1000;

/// Interval between live `/slots` + `/metrics` polls for loaded models.
const METRICS_POLL_INTERVAL: Duration = Duration::from_millis(2500);

/// Duration of copy-confirmation button flashes.
const COPY_FLASH_DURATION: Duration = Duration::from_millis(1500);

/// Log level filter pills shown in the console header.
const LOG_LEVELS: [&str; 5] = ["ALL", "INFO", "LLAMA", "WARN", "ERROR"];

/// Supported gateway endpoints displayed in the reference card.
const ENDPOINTS: [(&str, &str, &str); 7] = [
    (
        "GET",
        "/v1/models",
        "List loaded + local JIT-available models",
    ),
    (
        "POST",
        "/v1/chat/completions",
        "Chat completions (SSE stream, reasoning_content, tools, vision, JSON schema)",
    ),
    (
        "POST",
        "/v1/messages",
        "Anthropic Messages API (Claude Code compatible, x-api-key, SSE, tools, thinking)",
    ),
    (
        "POST",
        "/v1/messages/count_tokens",
        "Anthropic token estimate endpoint for Claude clients",
    ),
    ("POST", "/v1/completions", "Legacy text completions"),
    ("POST", "/v1/embeddings", "Text embeddings (--embeddings)"),
    ("POST", "/v1/responses", "OpenAI Responses API pass-through"),
];

/// Events emitted by [`ServerView`] to its host shell.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ServerViewEvent {
    ToggleServer(bool),
    SaveSettings(AppSettings),
    OpenQuickLoad,
    OpenLinkTab,
    UnloadModel(String),
}

impl EventEmitter<ServerViewEvent> for ServerView {}

/// Which snippet/URL copy button is showing a transient checkmark flash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopyFlashTarget {
    Url,
    Curl,
    ClaudeEnv,
    Python,
}

/// The `ServerView` GPUI entity.
pub struct ServerView {
    state: Arc<AppState>,
    status: Option<GatewayStatus>,
    settings: AppSettings,
    loaded_models: Vec<LoadedModelInfo>,
    local_models: Vec<LocalModelEntry>,
    link_status: Option<LinkStatus>,
    link_peers: Vec<RemotePeer>,

    // -- Live logs & console state -------------------------------------------
    logs: Vec<ServerLogEntry>,
    level_filter: String,
    log_search_input: Entity<InputState>,
    auto_scroll: bool,
    log_scroll_handle: ScrollHandle,

    // -- Live metrics per loaded model ---------------------------------------
    model_metrics: HashMap<String, LlamaServerMetrics>,

    // -- Settings popover & inputs -------------------------------------------
    settings_open: bool,
    port_input: Entity<InputState>,
    idle_ttl_input: Entity<InputState>,
    suppress_widget_events: bool,

    // -- Alias routing inputs ------------------------------------------------
    alias_pattern_input: Entity<InputState>,
    alias_target_input: Entity<InputState>,

    // -- API tokens modal state ----------------------------------------------
    tokens_modal_open: bool,
    tokens: Vec<ApiTokenRecord>,
    new_token_name_input: Entity<InputState>,
    newly_created_token: Option<ApiTokenRecord>,
    revealed_token_ids: HashSet<String>,
    copied_token_id: Option<String>,
    token_error: Option<String>,

    // -- Copy flash flags ----------------------------------------------------
    copied_url: bool,
    copied_curl: bool,
    copied_claude_env: bool,
    copied_python: bool,

    _subscriptions: Vec<Subscription>,
}

impl ServerView {
    /// Creates a new [`ServerView`], loads persisted tokens & initial logs,
    /// and starts the periodic live-metrics poller for loaded models.
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let settings = state
            .settings
            .try_read()
            .map(|s| s.clone())
            .unwrap_or_default();
        let tokens = service_core::list_api_tokens(&state).unwrap_or_default();

        let port_input = new_input(window, cx, "1234");
        set_input_value(&port_input, settings.server.port.to_string(), window, cx);

        let idle_ttl_input = new_input(window, cx, "60");
        set_input_value(
            &idle_ttl_input,
            settings.server.max_idle_ttl_minutes.to_string(),
            window,
            cx,
        );

        let alias_pattern_input =
            new_input(window, cx, "Client model pattern (e.g. claude-* or gpt-4o)");
        let alias_target_input = new_input(window, cx, "Target model ID");
        let log_search_input = new_input(window, cx, "Filter logs…");
        let new_token_name_input = new_input(
            window,
            cx,
            "New token label (e.g. VS Code / Cursor / Claude Code)…",
        );

        let mut view = Self {
            state: state.clone(),
            status: None,
            settings,
            loaded_models: Vec::new(),
            local_models: Vec::new(),
            link_status: None,
            link_peers: Vec::new(),
            logs: Vec::new(),
            level_filter: "ALL".to_string(),
            log_search_input,
            auto_scroll: true,
            log_scroll_handle: ScrollHandle::new(),
            model_metrics: HashMap::new(),
            settings_open: false,
            port_input,
            idle_ttl_input,
            suppress_widget_events: false,
            alias_pattern_input,
            alias_target_input,
            tokens_modal_open: false,
            tokens,
            new_token_name_input,
            newly_created_token: None,
            revealed_token_ids: HashSet::new(),
            copied_token_id: None,
            token_error: None,
            copied_url: false,
            copied_curl: false,
            copied_claude_env: false,
            copied_python: false,
            _subscriptions: Vec::new(),
        };

        view.observe_widgets(window, cx);
        view.fetch_initial_logs(cx);
        view.start_metrics_poller(cx);
        view
    }

    /// Synchronizes gateway status, settings, loaded/local models, and Link
    /// state pushed from the host shell.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_data(
        &mut self,
        status: Option<GatewayStatus>,
        settings: Option<AppSettings>,
        loaded_models: Vec<LoadedModelInfo>,
        local_models: Vec<LocalModelEntry>,
        link_status: Option<LinkStatus>,
        link_peers: Vec<RemotePeer>,
        cx: &mut Context<Self>,
    ) {
        self.status = status;
        if let Some(next_settings) = settings {
            self.settings = next_settings;
        }
        let active_ids: HashSet<&str> = loaded_models.iter().map(|m| m.model_id.as_str()).collect();
        self.model_metrics
            .retain(|id, _| active_ids.contains(id.as_str()));
        self.loaded_models = loaded_models;
        self.local_models = local_models;
        self.link_status = link_status;
        self.link_peers = link_peers;
        cx.notify();
    }

    /// Appends one live server log line to the console ring buffer (capped at
    /// [`MAX_LOG_ENTRIES`]) and auto-scrolls when enabled.
    pub fn push_log(&mut self, entry: ServerLogEntry, cx: &mut Context<Self>) {
        self.logs.push(entry);
        if self.logs.len() > MAX_LOG_ENTRIES {
            let overflow = self.logs.len() - MAX_LOG_ENTRIES;
            self.logs.drain(0..overflow);
        }
        if self.auto_scroll {
            self.log_scroll_handle.scroll_to_bottom();
        }
        cx.notify();
    }

    // -- Internal subscriptions & background tasks ---------------------------

    fn observe_widgets(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self._subscriptions.push(cx.subscribe_in(
            &self.port_input,
            window,
            |this, _entity, event, window, cx| {
                if this.suppress_widget_events {
                    return;
                }
                match event {
                    InputEvent::Change => {
                        let raw = input_value(&this.port_input, cx);
                        if let Ok(port) = raw.trim().parse::<u16>()
                            && (1024..=65535).contains(&port)
                            && port != this.settings.server.port
                        {
                            this.update_server_cfg(|s| s.port = port, cx);
                        }
                    }
                    InputEvent::PressEnter { .. } => {
                        let raw = input_value(&this.port_input, cx);
                        let port = raw.trim().parse::<u16>().unwrap_or(1234).max(1024);
                        this.suppress_widget_events = true;
                        set_input_value(&this.port_input, port.to_string(), window, cx);
                        this.suppress_widget_events = false;
                        if port != this.settings.server.port {
                            this.update_server_cfg(|s| s.port = port, cx);
                        }
                    }
                    _ => {}
                }
            },
        ));

        self._subscriptions.push(cx.subscribe_in(
            &self.idle_ttl_input,
            window,
            |this, _entity, event, window, cx| {
                if this.suppress_widget_events {
                    return;
                }
                match event {
                    InputEvent::Change => {
                        let raw = input_value(&this.idle_ttl_input, cx);
                        if let Ok(ttl) = raw.trim().parse::<u32>()
                            && (1..=1440).contains(&ttl)
                            && ttl != this.settings.server.max_idle_ttl_minutes
                        {
                            this.update_server_cfg(|s| s.max_idle_ttl_minutes = ttl, cx);
                        }
                    }
                    InputEvent::PressEnter { .. } => {
                        let raw = input_value(&this.idle_ttl_input, cx);
                        let ttl = raw.trim().parse::<u32>().unwrap_or(60).clamp(1, 1440);
                        this.suppress_widget_events = true;
                        set_input_value(&this.idle_ttl_input, ttl.to_string(), window, cx);
                        this.suppress_widget_events = false;
                        if ttl != this.settings.server.max_idle_ttl_minutes {
                            this.update_server_cfg(|s| s.max_idle_ttl_minutes = ttl, cx);
                        }
                    }
                    _ => {}
                }
            },
        ));

        self._subscriptions.push(cx.subscribe_in(
            &self.alias_pattern_input,
            window,
            |this, _entity, event, window, cx| match event {
                InputEvent::Change => cx.notify(),
                InputEvent::PressEnter { .. } => this.add_alias_rule(window, cx),
                _ => {}
            },
        ));

        self._subscriptions.push(cx.subscribe_in(
            &self.alias_target_input,
            window,
            |this, _entity, event, window, cx| match event {
                InputEvent::Change => cx.notify(),
                InputEvent::PressEnter { .. } => this.add_alias_rule(window, cx),
                _ => {}
            },
        ));

        self._subscriptions.push(cx.subscribe_in(
            &self.log_search_input,
            window,
            |_this, _entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    cx.notify();
                }
            },
        ));

        self._subscriptions.push(cx.subscribe_in(
            &self.new_token_name_input,
            window,
            |this, _entity, event, window, cx| match event {
                InputEvent::Change => cx.notify(),
                InputEvent::PressEnter { .. } => this.create_token(window, cx),
                _ => {}
            },
        ));
    }

    fn fetch_initial_logs(&self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        spawn_tokio(
            &self.state,
            cx,
            async move { service_models::get_server_logs(&state).await },
            |view, result, cx| {
                if let Ok(mut initial) = result {
                    if initial.len() > MAX_LOG_ENTRIES {
                        let overflow = initial.len() - MAX_LOG_ENTRIES;
                        initial.drain(0..overflow);
                    }
                    view.logs = initial;
                    if view.auto_scroll {
                        view.log_scroll_handle.scroll_to_bottom();
                    }
                    cx.notify();
                }
            },
        );
    }

    fn start_metrics_poller(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(METRICS_POLL_INTERVAL).await;
                let (state, model_ids) = match this.update(cx, |view, _cx| {
                    if view.loaded_models.is_empty() {
                        return None;
                    }
                    let ids: Vec<String> = view
                        .loaded_models
                        .iter()
                        .map(|m| m.model_id.clone())
                        .collect();
                    Some((view.state.clone(), ids))
                }) {
                    Ok(Some(pair)) => pair,
                    Ok(None) => continue,
                    // View dropped or update failed; stop polling.
                    Err(_) => break,
                };

                let (tx, rx) = tokio::sync::oneshot::channel();
                let rt = state.rt_handle.clone();
                rt.spawn(async move {
                    let mut next = HashMap::new();
                    for id in model_ids {
                        if let Ok(metrics) =
                            service_models::get_loaded_model_metrics(&state, id.clone()).await
                        {
                            next.insert(id, metrics);
                        }
                    }
                    let _ = tx.send(next);
                });

                if let Ok(metrics) = rx.await {
                    let updated = this.update(cx, |view, cx| {
                        view.model_metrics = metrics;
                        cx.notify();
                    });
                    if updated.is_err() {
                        break;
                    }
                }
            }
        })
        .detach();
    }

    // -- Settings & aliases --------------------------------------------------

    fn sync_settings_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.suppress_widget_events = true;
        set_input_value(
            &self.port_input,
            self.settings.server.port.to_string(),
            window,
            cx,
        );
        set_input_value(
            &self.idle_ttl_input,
            self.settings.server.max_idle_ttl_minutes.to_string(),
            window,
            cx,
        );
        self.suppress_widget_events = false;
    }

    fn update_server_cfg(
        &mut self,
        patch: impl FnOnce(&mut bibulm_core::ServerConfig),
        cx: &mut Context<Self>,
    ) {
        patch(&mut self.settings.server);
        cx.emit(ServerViewEvent::SaveSettings(self.settings.clone()));
        cx.notify();
    }

    fn add_alias_rule(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let pattern = input_value(&self.alias_pattern_input, cx)
            .trim()
            .to_string();
        let target = input_value(&self.alias_target_input, cx).trim().to_string();
        if pattern.is_empty() || target.is_empty() {
            return;
        }
        let mut next: Vec<ModelAliasRule> = self
            .settings
            .server
            .model_aliases
            .iter()
            .filter(|a| a.pattern != pattern)
            .cloned()
            .collect();
        next.push(ModelAliasRule {
            pattern,
            target,
            enabled: true,
        });
        self.update_server_cfg(|s| s.model_aliases = next, cx);
        set_input_value(&self.alias_pattern_input, "", window, cx);
        set_input_value(&self.alias_target_input, "", window, cx);
    }

    fn toggle_alias_rule(&mut self, pattern: &str, cx: &mut Context<Self>) {
        let pattern = pattern.to_string();
        self.update_server_cfg(
            |s| {
                for rule in &mut s.model_aliases {
                    if rule.pattern == pattern {
                        rule.enabled = !rule.enabled;
                    }
                }
            },
            cx,
        );
    }

    fn remove_alias_rule(&mut self, pattern: &str, cx: &mut Context<Self>) {
        let pattern = pattern.to_string();
        self.update_server_cfg(|s| s.model_aliases.retain(|a| a.pattern != pattern), cx);
    }

    // -- Clipboard helpers ---------------------------------------------------

    fn reachable_url(&self) -> String {
        self.status
            .as_ref()
            .map(|s| s.reachable_url.clone())
            .unwrap_or_else(|| format!("http://127.0.0.1:{}", self.settings.server.port))
    }

    fn copy_with_flash(&mut self, text: String, target: CopyFlashTarget, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        match target {
            CopyFlashTarget::Url => self.copied_url = true,
            CopyFlashTarget::Curl => self.copied_curl = true,
            CopyFlashTarget::ClaudeEnv => self.copied_claude_env = true,
            CopyFlashTarget::Python => self.copied_python = true,
        }
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(COPY_FLASH_DURATION).await;
            let _ = this.update(cx, |view, cx| {
                match target {
                    CopyFlashTarget::Url => view.copied_url = false,
                    CopyFlashTarget::Curl => view.copied_curl = false,
                    CopyFlashTarget::ClaudeEnv => view.copied_claude_env = false,
                    CopyFlashTarget::Python => view.copied_python = false,
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn copy_curl_example(&mut self, cx: &mut Context<Self>) {
        let url = self.reachable_url();
        let sample_model = self
            .loaded_models
            .first()
            .map(|m| m.model_id.as_str())
            .unwrap_or("your-model-id");
        let cmd = format!(
            "curl {url}/v1/chat/completions -H \"Content-Type: application/json\" -d '{{\"model\":\"{sample_model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}],\"stream\":true}}'"
        );
        self.copy_with_flash(cmd, CopyFlashTarget::Curl, cx);
    }

    fn copy_claude_env(&mut self, cx: &mut Context<Self>) {
        let url = self.reachable_url();
        let sample_model = self
            .loaded_models
            .first()
            .map(|m| m.model_id.as_str())
            .or_else(|| {
                self.settings
                    .server
                    .model_aliases
                    .first()
                    .map(|a| a.pattern.as_str())
            })
            .unwrap_or("claude-sonnet-4-5");
        let snippet = format!(
            "ANTHROPIC_BASE_URL={url} ANTHROPIC_API_KEY=bibulm claude --model {sample_model}"
        );
        self.copy_with_flash(snippet, CopyFlashTarget::ClaudeEnv, cx);
    }

    fn copy_python_snippet(&mut self, cx: &mut Context<Self>) {
        let url = self.reachable_url();
        let sample_model = self
            .loaded_models
            .first()
            .map(|m| m.model_id.as_str())
            .unwrap_or("your-model-id");
        let snippet = format!(
            "from openai import OpenAI\n\nclient = OpenAI(base_url=\"{url}/v1\", api_key=\"bibulm\")\nresp = client.chat.completions.create(\n    model=\"{sample_model}\",\n    messages=[{{\"role\": \"user\", \"content\": \"Hello!\"}}],\n)\nprint(resp.choices[0].message.content)"
        );
        self.copy_with_flash(snippet, CopyFlashTarget::Python, cx);
    }

    // -- Log console actions -------------------------------------------------

    fn filtered_logs(&self, cx: &gpui::App) -> Vec<&ServerLogEntry> {
        let query = input_value(&self.log_search_input, cx)
            .trim()
            .to_lowercase();
        self.logs
            .iter()
            .filter(|entry| {
                if self.level_filter != "ALL" && entry.level != self.level_filter {
                    return false;
                }
                if !query.is_empty()
                    && !entry.message.to_lowercase().contains(&query)
                    && !entry.source.to_lowercase().contains(&query)
                {
                    return false;
                }
                true
            })
            .collect()
    }

    fn clear_logs(&mut self, cx: &mut Context<Self>) {
        self.logs.clear();
        cx.notify();
        let state = self.state.clone();
        spawn_tokio(
            &self.state,
            cx,
            async move { service_models::clear_server_logs(&state).await },
            |_view, _result, _cx| {},
        );
    }

    // -- API tokens CRUD -----------------------------------------------------

    fn reload_tokens(&mut self) {
        self.tokens = service_core::list_api_tokens(&self.state).unwrap_or_default();
    }

    fn create_token(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let name = input_value(&self.new_token_name_input, cx)
            .trim()
            .to_string();
        if name.is_empty() {
            return;
        }
        match service_core::create_api_token(&self.state, name) {
            Ok(created) => {
                self.token_error = None;
                self.newly_created_token = Some(created);
                set_input_value(&self.new_token_name_input, "", window, cx);
                self.reload_tokens();
            }
            Err(err) => {
                self.token_error = Some(err);
            }
        }
        cx.notify();
    }

    fn toggle_token_enabled(&mut self, id: &str, enabled: bool, cx: &mut Context<Self>) {
        if let Err(err) = service_core::set_api_token_enabled(&self.state, id.to_string(), enabled)
        {
            self.token_error = Some(err);
        } else {
            self.token_error = None;
            self.reload_tokens();
        }
        cx.notify();
    }

    fn delete_token(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Err(err) = service_core::delete_api_token(&self.state, id.to_string()) {
            self.token_error = Some(err);
        } else {
            self.token_error = None;
            self.revealed_token_ids.remove(id);
            if self
                .newly_created_token
                .as_ref()
                .is_some_and(|t| t.id == id)
            {
                self.newly_created_token = None;
            }
            self.reload_tokens();
        }
        cx.notify();
    }

    fn copy_token(&mut self, id: String, token: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(token));
        self.copied_token_id = Some(id.clone());
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(COPY_FLASH_DURATION).await;
            let _ = this.update(cx, |view, cx| {
                if view.copied_token_id.as_deref() == Some(id.as_str()) {
                    view.copied_token_id = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    // -- Rendering helpers ---------------------------------------------------

    fn render_header(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let running = self.status.as_ref().is_some_and(|s| s.running);
        let reachable_url = self.reachable_url();
        let settings_open = self.settings_open;

        let toggle_handle = this.clone();
        let settings_handle = this.clone();
        let copy_url_handle = this.clone();
        let load_handle = this.clone();

        let actions = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.))
            // Status + Start/Stop toggle pill
            .child(
                div()
                    .h(px(32.))
                    .px(px(12.))
                    .rounded(px(8.))
                    .bg(theme.bg_surface)
                    .border_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .text_size(px(12.))
                    .child(
                        div()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if running {
                                theme.signal_green
                            } else {
                                theme.label_tertiary
                            })
                            .child(if running { "Running" } else { "Stopped" }),
                    )
                    .child(
                        toggle_switch(
                            theme,
                            "server-running-toggle",
                            running,
                            ToggleColor::Green,
                            ToggleSize::Sm,
                            false,
                        )
                        .on_click(move |_, _window, cx| {
                            toggle_handle.update(cx, |_view, cx| {
                                cx.emit(ServerViewEvent::ToggleServer(!running));
                            });
                        }),
                    ),
            )
            // Settings popover toggle button
            .child(
                div()
                    .id("server-settings-btn")
                    .h(px(32.))
                    .px(px(12.))
                    .rounded(px(8.))
                    .border_1()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .font_weight(FontWeight::MEDIUM)
                    .cursor_pointer()
                    .bg(if settings_open {
                        theme.accent_soft
                    } else {
                        theme.bg_surface
                    })
                    .border_color(if settings_open {
                        theme.accent_border
                    } else {
                        theme.border_hairline
                    })
                    .text_color(if settings_open {
                        theme.accent_text
                    } else {
                        theme.label_primary
                    })
                    .when(!settings_open, |b| {
                        let hover_bg = theme.bg_control_hover;
                        b.hover(move |s| s.bg(hover_bg))
                    })
                    .child(icon_svg(
                        "settings-2",
                        px(14.),
                        if settings_open {
                            theme.accent_text
                        } else {
                            theme.label_primary
                        },
                    ))
                    .child("Settings")
                    .on_click(move |_, window, cx| {
                        settings_handle.update(cx, |view, cx| {
                            view.settings_open = !view.settings_open;
                            if view.settings_open {
                                view.sync_settings_inputs(window, cx);
                            }
                            cx.notify();
                        });
                    }),
            )
            // Copyable reachable URL pill + icon button
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .child(
                        div()
                            .h(px(32.))
                            .px(px(10.))
                            .rounded(px(8.))
                            .bg(theme.bg_surface)
                            .border_1()
                            .border_color(theme.border_hairline)
                            .text_color(theme.label_primary)
                            .font_family(mono_font())
                            .flex()
                            .items_center()
                            .child(SharedString::from(reachable_url.clone())),
                    )
                    .child(
                        icon_only_btn(
                            theme,
                            "server-copy-url",
                            if self.copied_url { "check" } else { "copy" },
                            if self.copied_url {
                                theme.signal_green
                            } else {
                                theme.label_primary
                            },
                            px(32.),
                        )
                        .on_click(move |_, _window, cx| {
                            copy_url_handle.update(cx, |view, cx| {
                                view.copy_with_flash(
                                    reachable_url.clone(),
                                    CopyFlashTarget::Url,
                                    cx,
                                );
                            });
                        }),
                    ),
            )
            // Load Model primary button
            .child(
                icon_btn_primary(theme, "server-load-model", "plus", "Load Model", false)
                    .h(px(32.))
                    .on_click(move |_, _window, cx| {
                        load_handle.update(cx, |_view, cx| {
                            cx.emit(ServerViewEvent::OpenQuickLoad);
                        });
                    }),
            );

        page_header(
            theme,
            "server",
            "Model Server",
            Some(
                "OpenAI-compatible local gateway with SSE streaming, JIT model loading, and live console.",
            ),
            None,
            Some(actions),
        )
    }

    fn render_settings_popover(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let active_key_count = self.tokens.iter().filter(|t| t.enabled).count();
        let bind_display = self
            .status
            .as_ref()
            .map(|s| s.bind_address.clone())
            .unwrap_or_else(|| {
                let host = if self.settings.server.serve_on_lan {
                    "0.0.0.0"
                } else {
                    "127.0.0.1"
                };
                format!("{host}:{}", self.settings.server.port)
            });

        let close_handle = this.clone();
        let auth_handle = this.clone();
        let manage_keys_handle = this.clone();
        let lan_handle = this.clone();
        let cors_handle = this.clone();
        let jit_handle = this.clone();
        let auto_unload_handle = this.clone();
        let keep_last_handle = this.clone();

        div()
            .absolute()
            .top(px(64.))
            .right(px(24.))
            .w(px(360.))
            .rounded(px(16.))
            .occlude()
            .bg(theme.bg_surface_elevated)
            .border_1()
            .border_color(theme.border_strong)
            .shadow(popover_shadow(theme))
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .text_size(px(12.))
            // Header
            .child(
                div()
                    .pb(px(10.))
                    .border_b_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("Server Settings"),
                    )
                    .child(
                        btn_ghost(theme, "server-settings-close")
                            .size(px(28.))
                            .p(px(0.))
                            .child(icon_svg("x", px(15.), theme.label_secondary))
                            .on_click(move |_, _window, cx| {
                                close_handle.update(cx, |view, cx| {
                                    view.settings_open = false;
                                    cx.notify();
                                });
                            }),
                    ),
            )
            // Bind host readout + Server Port
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(div().text_color(theme.label_primary).child("Server Port"))
                            .child(
                                styled_input_sm(&self.port_input, theme)
                                    .w(px(96.))
                                    .font_family(mono_font()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(11.))
                            .text_color(theme.label_tertiary)
                            .child("Bind Address")
                            .child(
                                div()
                                    .font_family(mono_font())
                                    .text_color(theme.label_secondary)
                                    .child(SharedString::from(bind_display)),
                            ),
                    ),
            )
            // Require auth + API keys count + Manage Tokens
            .child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(settings_toggle_row(
                        theme,
                        "server-cfg-auth",
                        "Require Authentication",
                        self.settings.server.require_auth,
                        move |cx| {
                            auth_handle.update(cx, |view, cx| {
                                view.update_server_cfg(|s| s.require_auth = !s.require_auth, cx);
                            });
                        },
                    ))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_color(theme.label_secondary)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child("Active API Keys:")
                                    .child(
                                        badge(theme, active_key_count.to_string())
                                            .font_family(mono_font())
                                            .font_weight(FontWeight::SEMIBOLD),
                                    ),
                            )
                            .child(
                                icon_btn_secondary(
                                    theme,
                                    "server-manage-tokens-btn",
                                    "key",
                                    "Manage Tokens",
                                    false,
                                )
                                .h(px(28.))
                                .px(px(10.))
                                .text_size(px(11.))
                                .on_click(move |_, _window, cx| {
                                    manage_keys_handle.update(cx, |view, cx| {
                                        view.reload_tokens();
                                        view.token_error = None;
                                        view.tokens_modal_open = true;
                                        view.settings_open = false;
                                        cx.notify();
                                    });
                                }),
                            ),
                    ),
            )
            // LAN bind
            .child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .child(settings_toggle_row(
                        theme,
                        "server-cfg-lan",
                        "Serve on Local Network (0.0.0.0)",
                        self.settings.server.serve_on_lan,
                        move |cx| {
                            lan_handle.update(cx, |view, cx| {
                                view.update_server_cfg(|s| s.serve_on_lan = !s.serve_on_lan, cx);
                            });
                        },
                    )),
            )
            // CORS
            .child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .child(settings_toggle_row(
                        theme,
                        "server-cfg-cors",
                        "Enable CORS",
                        self.settings.server.enable_cors,
                        move |cx| {
                            cors_handle.update(cx, |view, cx| {
                                view.update_server_cfg(|s| s.enable_cors = !s.enable_cors, cx);
                            });
                        },
                    )),
            )
            // JIT loading
            .child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .child(settings_toggle_row(
                        theme,
                        "server-cfg-jit",
                        "Just-in-Time Model Loading",
                        self.settings.server.jit_loading,
                        move |cx| {
                            jit_handle.update(cx, |view, cx| {
                                view.update_server_cfg(|s| s.jit_loading = !s.jit_loading, cx);
                            });
                        },
                    )),
            )
            // Auto unload idle + TTL
            .child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(settings_toggle_row(
                        theme,
                        "server-cfg-auto-unload",
                        "Auto unload unused JIT models",
                        self.settings.server.auto_unload_idle,
                        move |cx| {
                            auto_unload_handle.update(cx, |view, cx| {
                                view.update_server_cfg(
                                    |s| s.auto_unload_idle = !s.auto_unload_idle,
                                    cx,
                                );
                            });
                        },
                    ))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_color(theme.label_secondary)
                            .child("Max idle TTL")
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(
                                        styled_input_sm(&self.idle_ttl_input, theme)
                                            .w(px(64.))
                                            .font_family(mono_font()),
                                    )
                                    .child("minutes"),
                            ),
                    ),
            )
            // Only keep last JIT model
            .child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .child(settings_toggle_row(
                        theme,
                        "server-cfg-keep-last",
                        "Only Keep Last JIT Loaded Model",
                        self.settings.server.only_keep_last_jit_model,
                        move |cx| {
                            keep_last_handle.update(cx, |view, cx| {
                                view.update_server_cfg(
                                    |s| s.only_keep_last_jit_model = !s.only_keep_last_jit_model,
                                    cx,
                                );
                            });
                        },
                    )),
            )
    }

    fn render_link_banner(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Option<Div> {
        let link = self.link_status.as_ref()?;
        if link.state != LinkConnectionState::Connected
            || !self.settings.link.expose_remote_in_openai_api
        {
            return None;
        }
        let host = link
            .tailscale_ip
            .as_deref()
            .unwrap_or(link.hostname.as_str());
        let peer_count = self
            .link_peers
            .iter()
            .filter(|p| p.online && p.expose_local_models)
            .count();
        let reachable_url = self.reachable_url();
        let handle = cx.entity();

        Some(
            div()
                .rounded(px(12.))
                .bg(theme.accent_soft)
                .border_1()
                .border_color(theme.accent_border)
                .px(px(16.))
                .py(px(10.))
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .text_size(px(12.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .text_color(theme.label_primary)
                        .min_w_0()
                        .child(icon_svg("link-2", px(16.), theme.accent_text).flex_shrink_0())
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .items_center()
                                .gap(px(4.))
                                .min_w_0()
                                .child(
                                    div()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child("Tailscale Link active"),
                                )
                                .child(SharedString::from(format!(
                                    "({host}) — {peer_count} peer(s) bridged into"
                                )))
                                .child(
                                    div()
                                        .font_family(mono_font())
                                        .text_color(theme.accent_text)
                                        .child(SharedString::from(format!("{reachable_url}/v1"))),
                                ),
                        ),
                )
                .child(
                    btn_primary(theme, "server-manage-link", "Manage Link", false)
                        .h(px(28.))
                        .text_size(px(11.))
                        .flex_shrink_0()
                        .on_click(move |_, _window, cx| {
                            handle.update(cx, |_view, cx| {
                                cx.emit(ServerViewEvent::OpenLinkTab);
                            });
                        }),
                ),
        )
    }

    fn render_loaded_models(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let mut section = div().flex().flex_col().gap(px(10.)).child(section_label(
            theme,
            format!("LOADED MODELS ({})", self.loaded_models.len()),
        ));

        if self.loaded_models.is_empty() {
            section = section.child(
                card(theme)
                    .py(px(40.))
                    .px(px(16.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        div()
                            .text_size(px(13.))
                            .text_color(theme.label_secondary)
                            .child(
                                "Use BibuLM from IDEs, Python SDKs, or curl via the OpenAI-compatible API.",
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .text_size(px(11.))
                            .text_color(theme.label_tertiary)
                            .child("Press")
                            .child(kbd_pill(theme, if cfg!(target_os = "macos") { "⌃L" } else { "Ctrl+L" }))
                            .child("to load a model or let JIT loading boot models on demand."),
                    ),
            );
            return section;
        }

        let mut list = div().flex().flex_col().gap(px(12.));
        for (idx, m) in self.loaded_models.iter().enumerate() {
            let pt = placement_totals(&m.placement, Some(&m.breakdown));
            let live = self.model_metrics.get(&m.model_id);
            let kv_pct = live
                .and_then(|lm| lm.kv_cache_usage_ratio)
                .map(|r| (r * 100.0).round() as i64);

            let mut badges_row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(8.))
                .child(status_dot(theme.signal_green_fill, px(8.)))
                .child(
                    div()
                        .text_size(px(13.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child(SharedString::from(m.display_name.clone())),
                )
                .child(placement_badge(theme, m.placement_status, true))
                .when_some(
                    memory_source_badge(theme, Some(m.breakdown.source.as_str())),
                    |row, b| row.child(b),
                );

            if !m.engine.is_empty() {
                badges_row = badges_row.child(
                    badge(theme, m.engine.clone())
                        .font_family(mono_font())
                        .text_size(px(10.)),
                );
            }
            if m.is_jit {
                badges_row = badges_row.child(badge_accent(theme, "JIT").text_size(px(10.)));
            }

            if let Some(lm) = live {
                let mut metrics_row = div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(6.))
                    .font_family(mono_font())
                    .text_size(px(10.));
                metrics_row = metrics_row.child(
                    badge(
                        theme,
                        format!("Slots {}/{}", lm.slots_processing, lm.slots_total),
                    )
                    .text_size(px(10.)),
                );
                if let Some(kv) = kv_pct {
                    let b = if kv >= 85 {
                        badge_red(theme, format!("KV {kv}%"))
                    } else {
                        badge_teal(theme, format!("KV {kv}%"))
                    };
                    metrics_row = metrics_row.child(b.text_size(px(10.)));
                }
                if let Some(deferred) = lm.requests_deferred
                    && deferred > 0
                {
                    metrics_row = metrics_row
                        .child(badge_amber(theme, format!("Queue {deferred}")).text_size(px(10.)));
                }
                if let Some(tps) = lm.predicted_tok_s
                    && tps > 0.0
                {
                    metrics_row = metrics_row
                        .child(badge_green(theme, format!("{tps:.1} tok/s")).text_size(px(10.)));
                }
                if let Some(hit) = lm.expert_cache_hit_rate {
                    let pct = if hit <= 1.0 { hit * 100.0 } else { hit };
                    metrics_row = metrics_row.child(
                        badge_teal(theme, format!("Expert Hit {pct:.0}%")).text_size(px(10.)),
                    );
                }
                if let Some(mtp) = lm.drafts_accepted_rate {
                    let pct = if mtp <= 1.0 { mtp * 100.0 } else { mtp };
                    metrics_row = metrics_row.child(
                        badge_purple(theme, format!("MTP Accept {pct:.0}%")).text_size(px(10.)),
                    );
                }
                badges_row = badges_row.child(metrics_row);
            }

            let meta_row = div()
                .flex()
                .flex_wrap()
                .gap(px(12.))
                .text_size(px(11.))
                .font_family(mono_font())
                .text_color(theme.label_secondary)
                .child(SharedString::from(format!(
                    "id: {}",
                    m.alias.as_deref().unwrap_or(&m.model_id)
                )))
                .child(SharedString::from(format!(
                    "backend: {}:{}",
                    m.upstream_host, m.port
                )))
                .child(SharedString::from(format!("runtime: {}", m.runtime_tag)))
                .child(
                    div()
                        .text_color(theme.signal_green)
                        .child(SharedString::from(format!(
                            "VRAM {}",
                            format_mib(pt.total_gpu)
                        ))),
                )
                .child(
                    div()
                        .text_color(theme.signal_amber)
                        .child(SharedString::from(format!(
                            "RAM {}",
                            format_mib(pt.total_cpu)
                        ))),
                )
                .child(SharedString::from(format!("reqs: {}", m.active_requests)));

            let eject_handle = cx.entity();
            let model_id = m.model_id.clone();
            let red_text = theme.signal_red;
            let red_border = theme.signal_red_border;

            let model_card = card(theme)
                .p(px(16.))
                .flex()
                .flex_col()
                .gap(px(12.))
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
                                .flex_col()
                                .gap(px(4.))
                                .min_w_0()
                                .child(badges_row)
                                .child(meta_row),
                        )
                        .child(
                            icon_btn_secondary(
                                theme,
                                ("server-eject", idx),
                                "arrow-up-from-line",
                                "Eject",
                                false,
                            )
                            .hover(move |s| s.text_color(red_text).border_color(red_border))
                            .on_click(move |_, _window, cx| {
                                eject_handle.update(cx, |_view, cx| {
                                    cx.emit(ServerViewEvent::UnloadModel(model_id.clone()));
                                });
                            }),
                        ),
                )
                .child(placement_bar(theme, &m.placement, Some(&m.breakdown)));

            list = list.child(model_card);
        }

        section.child(list)
    }

    fn render_aliases_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let fallback_handle = this.clone();
        let add_handle = this.clone();

        let pattern_empty = input_value(&self.alias_pattern_input, cx).trim().is_empty();
        let target_empty = input_value(&self.alias_target_input, cx).trim().is_empty();
        let add_disabled = pattern_empty || target_empty;

        let mut container = card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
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
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child("Model Aliases & Routing"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child(
                                        "Map external client names (e.g. claude-*, gpt-4o) to a local model ID.",
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child("Fallback to first loaded if unknown")
                            .child(
                                toggle_switch(
                                    theme,
                                    "server-fallback-first",
                                    self.settings.server.fallback_to_first_loaded,
                                    ToggleColor::Green,
                                    ToggleSize::Sm,
                                    false,
                                )
                                .on_click(move |_, _window, cx| {
                                    fallback_handle.update(cx, |view, cx| {
                                        view.update_server_cfg(
                                            |s| {
                                                s.fallback_to_first_loaded =
                                                    !s.fallback_to_first_loaded
                                            },
                                            cx,
                                        );
                                    });
                                }),
                            ),
                    ),
            )
            // Add alias form row
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.))
                    .text_size(px(12.))
                    .child(
                        styled_input(&self.alias_pattern_input, theme)
                            .flex_1()
                            .min_w(px(180.))
                            .font_family(mono_font())
                            .text_size(px(11.)),
                    )
                    .child(
                        styled_input(&self.alias_target_input, theme)
                            .flex_1()
                            .min_w(px(180.))
                            .font_family(mono_font())
                            .text_size(px(11.)),
                    )
                    .child(
                        icon_btn_primary(
                            theme,
                            "server-add-alias",
                            "plus",
                            "Add Alias",
                            add_disabled,
                        )
                        .text_size(px(11.))
                        .when(!add_disabled, |b| {
                            b.on_click(move |_, window, cx| {
                                add_handle.update(cx, |view, cx| {
                                    view.add_alias_rule(window, cx);
                                });
                            })
                        }),
                    ),
            );

        // Quick-pick target chips from loaded/local models (stand-in for HTML <datalist>)
        let mut quick_targets: Vec<String> = Vec::new();
        for m in &self.loaded_models {
            if !quick_targets.contains(&m.model_id) {
                quick_targets.push(m.model_id.clone());
            }
        }
        for m in &self.local_models {
            if quick_targets.len() >= 6 {
                break;
            }
            if !quick_targets.contains(&m.id) {
                quick_targets.push(m.id.clone());
            }
        }
        if !quick_targets.is_empty() {
            let mut chips = div().flex().flex_wrap().items_center().gap(px(6.)).child(
                div()
                    .text_size(px(10.))
                    .text_color(theme.label_tertiary)
                    .child("Targets:"),
            );
            for (idx, target_id) in quick_targets.into_iter().enumerate() {
                let chip_handle = this.clone();
                let hover_bg = theme.bg_control_hover;
                let value = target_id.clone();
                chips = chips.child(
                    div()
                        .id(("server-alias-chip", idx))
                        .px(px(7.))
                        .py(px(2.))
                        .rounded(px(6.))
                        .bg(theme.bg_control)
                        .border_1()
                        .border_color(theme.border_hairline)
                        .font_family(mono_font())
                        .text_size(px(10.))
                        .text_color(theme.label_secondary)
                        .cursor_pointer()
                        .hover(move |s| s.bg(hover_bg))
                        .child(SharedString::from(target_id))
                        .on_click(move |_, window, cx| {
                            chip_handle.update(cx, |view, cx| {
                                set_input_value(
                                    &view.alias_target_input,
                                    value.clone(),
                                    window,
                                    cx,
                                );
                                cx.notify();
                            });
                        }),
                );
            }
            container = container.child(chips);
        }

        if !self.settings.server.model_aliases.is_empty() {
            let mut rows = div()
                .rounded(px(12.))
                .border_1()
                .border_color(theme.border_hairline)
                .bg(theme.bg_surface_inset)
                .flex()
                .flex_col()
                .overflow_hidden();

            for (idx, rule) in self.settings.server.model_aliases.iter().enumerate() {
                let toggle_handle = this.clone();
                let remove_handle = this.clone();
                let pat_toggle = rule.pattern.clone();
                let pat_remove = rule.pattern.clone();

                let row = div()
                    .px(px(12.))
                    .py(px(8.))
                    .when(idx > 0, |r| {
                        r.border_t_1().border_color(theme.border_hairline)
                    })
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .text_size(px(11.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .font_family(mono_font())
                            .min_w_0()
                            .child(
                                div()
                                    .text_color(theme.accent_text)
                                    .font_weight(FontWeight::MEDIUM)
                                    .child(SharedString::from(rule.pattern.clone())),
                            )
                            .child(div().text_color(theme.label_tertiary).child("->"))
                            .child(
                                div()
                                    .text_color(theme.label_primary)
                                    .truncate()
                                    .child(SharedString::from(rule.target.clone())),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .flex_shrink_0()
                            .child(
                                toggle_switch(
                                    theme,
                                    ("server-alias-toggle", idx),
                                    rule.enabled,
                                    ToggleColor::Green,
                                    ToggleSize::Sm,
                                    false,
                                )
                                .on_click(move |_, _window, cx| {
                                    toggle_handle.update(cx, |view, cx| {
                                        view.toggle_alias_rule(&pat_toggle, cx);
                                    });
                                }),
                            )
                            .child(
                                btn_ghost(theme, ("server-alias-delete", idx))
                                    .size(px(28.))
                                    .p(px(0.))
                                    .child(icon_svg("trash-2", px(13.), theme.label_secondary))
                                    .on_click(move |_, _window, cx| {
                                        remove_handle.update(cx, |view, cx| {
                                            view.remove_alias_rule(&pat_remove, cx);
                                        });
                                    }),
                            ),
                    );
                rows = rows.child(row);
            }
            container = container.child(rows);
        }

        container
    }

    fn render_endpoints_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let claude_handle = this.clone();
        let python_handle = this.clone();
        let curl_handle = this.clone();

        let mut list = div().flex().flex_col();
        for (idx, (method, path, desc)) in ENDPOINTS.iter().enumerate() {
            let method_badge = if *method == "GET" {
                badge_green(theme, *method)
            } else {
                badge_accent(theme, *method)
            }
            .font_family(mono_font())
            .text_size(px(10.))
            .font_weight(FontWeight::BOLD);

            list = list.child(
                div()
                    .py(px(8.))
                    .when(idx > 0, |r| {
                        r.border_t_1().border_color(theme.border_hairline)
                    })
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(16.))
                    .text_size(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.))
                            .font_family(mono_font())
                            .flex_shrink_0()
                            .child(method_badge)
                            .child(div().text_color(theme.label_primary).child(*path)),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .truncate()
                            .child(*desc),
                    ),
            );
        }

        card(theme)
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
                    .gap(px(8.))
                    .child(
                        div()
                            .text_size(px(13.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("Supported OpenAI & Anthropic Endpoints"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(8.))
                            .child(
                                snippet_copy_btn(
                                    theme,
                                    "server-copy-claude",
                                    self.copied_claude_env,
                                    "Copied Claude env",
                                    "Copy Claude Code env",
                                )
                                .on_click(move |_, _window, cx| {
                                    claude_handle.update(cx, |view, cx| {
                                        view.copy_claude_env(cx);
                                    });
                                }),
                            )
                            .child(
                                snippet_copy_btn(
                                    theme,
                                    "server-copy-python",
                                    self.copied_python,
                                    "Copied Python",
                                    "Copy Python snippet",
                                )
                                .on_click(move |_, _window, cx| {
                                    python_handle.update(cx, |view, cx| {
                                        view.copy_python_snippet(cx);
                                    });
                                }),
                            )
                            .child(
                                snippet_copy_btn(
                                    theme,
                                    "server-copy-curl",
                                    self.copied_curl,
                                    "Copied curl",
                                    "Copy curl example",
                                )
                                .on_click(move |_, _window, cx| {
                                    curl_handle.update(cx, |view, cx| {
                                        view.copy_curl_example(cx);
                                    });
                                }),
                            ),
                    ),
            )
            .child(list)
    }

    fn render_logs_console(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let filtered = self.filtered_logs(cx);

        let mut level_pills = div().flex().items_center().gap(px(4.)).ml(px(8.));
        for (idx, lvl) in LOG_LEVELS.iter().enumerate() {
            let active = self.level_filter == *lvl;
            let lvl_handle = this.clone();
            let lvl_str = (*lvl).to_string();
            level_pills = level_pills.child(
                div()
                    .id(("server-log-lvl", idx))
                    .px(px(8.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .font_family(mono_font())
                    .text_size(px(10.))
                    .cursor_pointer()
                    .bg(if active {
                        c_rgba(255, 255, 255, 0.15)
                    } else {
                        gpui::transparent_black()
                    })
                    .text_color(if active {
                        c_hex(0xffffff)
                    } else {
                        c_hex(0x8e8e93)
                    })
                    .when(!active, |p| p.hover(|s| s.text_color(c_hex(0xe5e5ea))))
                    .child(*lvl)
                    .on_click(move |_, _window, cx| {
                        lvl_handle.update(cx, |view, cx| {
                            view.level_filter = lvl_str.clone();
                            cx.notify();
                        });
                    }),
            );
        }

        let scroll_handle_btn = this.clone();
        let copy_logs_handle = this.clone();
        let clear_logs_handle = this.clone();

        let copy_payload = filtered
            .iter()
            .map(|l| format!("{} [{}] [{}] {}", l.timestamp, l.level, l.source, l.message))
            .collect::<Vec<_>>()
            .join("\n");

        let mut body = div()
            .id("server-logs-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.log_scroll_handle)
            .px(px(16.))
            .py(px(8.))
            .font_family(mono_font())
            .text_size(px(11.))
            .line_height(px(17.))
            .flex()
            .flex_col()
            .gap(px(2.));

        if filtered.is_empty() {
            body = body.child(
                div()
                    .py(px(16.))
                    .flex()
                    .justify_center()
                    .text_color(c_hex(0x636366))
                    .child("No log messages yet."),
            );
        } else {
            for entry in filtered {
                let lvl_color = match entry.level.as_str() {
                    "ERROR" => c_hex(0xff453a),
                    "WARN" => c_hex(0xff9f0a),
                    "LLAMA" => c_hex(0x64d2ff),
                    _ => c_hex(0x30d158),
                };
                body = body.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(6.))
                        .child(
                            div()
                                .text_color(c_hex(0x636366))
                                .flex_shrink_0()
                                .child(SharedString::from(entry.timestamp.clone())),
                        )
                        .child(
                            div()
                                .text_color(lvl_color)
                                .flex_shrink_0()
                                .child(SharedString::from(format!("[{}]", entry.level))),
                        )
                        .child(
                            div()
                                .text_color(c_hex(0x8e8e93))
                                .flex_shrink_0()
                                .child(SharedString::from(format!("[{}]", entry.source))),
                        )
                        .child(
                            div()
                                .text_color(c_hex(0xe5e5ea))
                                .min_w_0()
                                .child(SharedString::from(entry.message.clone())),
                        ),
                );
            }
        }

        div()
            .h(px(260.))
            .flex_shrink_0()
            .border_t_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_terminal)
            .flex()
            .flex_col()
            .overflow_hidden()
            // Console toolbar
            .child(
                div()
                    .px(px(16.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(c_rgba(255, 255, 255, 0.10))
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
                            .text_size(px(12.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(c_hex(0xe5e5ea))
                            .child(icon_svg("terminal", px(14.), c_hex(0x30d158)))
                            .child("Server Logs")
                            .child(level_pills),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            // Search box on dark terminal chrome
                            .child(
                                div()
                                    .h(px(24.))
                                    .w(px(168.))
                                    .px(px(6.))
                                    .rounded(px(6.))
                                    .bg(c_rgba(255, 255, 255, 0.08))
                                    .border_1()
                                    .border_color(c_rgba(255, 255, 255, 0.12))
                                    .flex()
                                    .items_center()
                                    .gap(px(4.))
                                    .text_size(px(11.))
                                    .text_color(c_hex(0xf5f5f7))
                                    .child(
                                        icon_svg("search", px(12.), c_hex(0x8e8e93))
                                            .flex_shrink_0(),
                                    )
                                    .child(
                                        gpui_component::input::Input::new(&self.log_search_input)
                                            .appearance(false)
                                            .w_full(),
                                    ),
                            )
                            // Auto-scroll toggle
                            .child(
                                div()
                                    .id("server-log-autoscroll")
                                    .p(px(6.))
                                    .rounded(px(6.))
                                    .cursor_pointer()
                                    .bg(if self.auto_scroll {
                                        c_rgba(48, 209, 88, 0.15)
                                    } else {
                                        gpui::transparent_black()
                                    })
                                    .child(icon_svg(
                                        if self.auto_scroll { "pause" } else { "play" },
                                        px(13.),
                                        if self.auto_scroll {
                                            c_hex(0x30d158)
                                        } else {
                                            c_hex(0x8e8e93)
                                        },
                                    ))
                                    .on_click(move |_, _window, cx| {
                                        scroll_handle_btn.update(cx, |view, cx| {
                                            view.auto_scroll = !view.auto_scroll;
                                            if view.auto_scroll {
                                                view.log_scroll_handle.scroll_to_bottom();
                                            }
                                            cx.notify();
                                        });
                                    }),
                            )
                            // Copy visible logs
                            .child(
                                div()
                                    .id("server-log-copy")
                                    .p(px(6.))
                                    .rounded(px(6.))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(c_rgba(255, 255, 255, 0.08)))
                                    .child(icon_svg("copy", px(13.), c_hex(0xa1a1a6)))
                                    .on_click(move |_, _window, cx| {
                                        copy_logs_handle.update(cx, |_view, cx| {
                                            cx.write_to_clipboard(ClipboardItem::new_string(
                                                copy_payload.clone(),
                                            ));
                                        });
                                    }),
                            )
                            // Clear logs
                            .child(
                                div()
                                    .id("server-log-clear")
                                    .p(px(6.))
                                    .rounded(px(6.))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(c_rgba(255, 69, 58, 0.15)))
                                    .child(icon_svg("trash-2", px(13.), c_hex(0xa1a1a6)))
                                    .on_click(move |_, _window, cx| {
                                        clear_logs_handle.update(cx, |view, cx| {
                                            view.clear_logs(cx);
                                        });
                                    }),
                            ),
                    ),
            )
            .child(body)
    }

    fn render_tokens_modal(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let close_handle = this.clone();
        let create_handle = this.clone();
        let name_empty = input_value(&self.new_token_name_input, cx)
            .trim()
            .is_empty();

        let mut modal_body = div()
            .p(px(16.))
            .bg(theme.bg_surface)
            .flex()
            .flex_col()
            .gap(px(12.));

        // Newly created key notice
        if let Some(created) = &self.newly_created_token {
            let dismiss_handle = this.clone();
            let copy_new_handle = this.clone();
            let raw_key = created.token.clone();
            let key_name = created.name.clone();

            modal_body = modal_body.child(
                div()
                    .p(px(12.))
                    .rounded(px(12.))
                    .bg(theme.signal_green_soft)
                    .border_1()
                    .border_color(theme.signal_green_border)
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_color(theme.signal_green)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(SharedString::from(format!(
                                        "Key created for \"{key_name}\" — copy it now!"
                                    ))),
                            )
                            .child(
                                btn_ghost(theme, "server-token-dismiss-new")
                                    .size(px(24.))
                                    .p(px(0.))
                                    .child(icon_svg("x", px(13.), theme.label_secondary))
                                    .on_click(move |_, _window, cx| {
                                        dismiss_handle.update(cx, |view, cx| {
                                            view.newly_created_token = None;
                                            cx.notify();
                                        });
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child(
                                "For security, BibuLM stores only a SHA-256 hash in SQLite. You won't be able to reveal this raw key again.",
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .px(px(10.))
                                    .py(px(6.))
                                    .rounded(px(8.))
                                    .bg(theme.bg_terminal)
                                    .border_1()
                                    .border_color(theme.signal_green_border)
                                    .font_family(mono_font())
                                    .text_size(px(11.))
                                    .text_color(c_hex(0x30d158))
                                    .child(SharedString::from(raw_key.clone())),
                            )
                            .child(
                                icon_btn_primary(
                                    theme,
                                    "server-token-copy-new",
                                    "copy",
                                    "Copy",
                                    false,
                                )
                                .h(px(28.))
                                .px(px(10.))
                                .flex_shrink_0()
                                .on_click(move |_, _window, cx| {
                                    copy_new_handle.update(cx, |_view, cx| {
                                        cx.write_to_clipboard(ClipboardItem::new_string(
                                            raw_key.clone(),
                                        ));
                                    });
                                }),
                            ),
                    ),
            );
        }

        if let Some(err) = &self.token_error {
            modal_body = modal_body.child(
                div()
                    .px(px(10.))
                    .py(px(8.))
                    .rounded(px(8.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .text_size(px(11.))
                    .text_color(theme.signal_red)
                    .child(SharedString::from(err.clone())),
            );
        }

        // Create key input row
        modal_body = modal_body.child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(styled_input(&self.new_token_name_input, theme).flex_1())
                .child(
                    btn_primary(theme, "server-token-create", "Create Key", name_empty)
                        .flex_shrink_0()
                        .when(!name_empty, |b| {
                            b.on_click(move |_, window, cx| {
                                create_handle.update(cx, |view, cx| {
                                    view.create_token(window, cx);
                                });
                            })
                        }),
                ),
        );

        // Tokens list
        let mut tokens_list = div()
            .id("server-tokens-list")
            .max_h(px(256.))
            .overflow_y_scroll()
            .rounded(px(12.))
            .border_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_surface_inset)
            .flex()
            .flex_col();

        if self.tokens.is_empty() {
            tokens_list = tokens_list.child(
                div()
                    .py(px(24.))
                    .flex()
                    .justify_center()
                    .text_color(theme.label_tertiary)
                    .child("No API keys created yet."),
            );
        } else {
            for (idx, t) in self.tokens.iter().enumerate() {
                let revealed = self.revealed_token_ids.contains(&t.id);
                let copied = self.copied_token_id.as_deref() == Some(t.id.as_str());
                let displayed_token = if revealed {
                    t.token.clone()
                } else {
                    mask_token(&t.token)
                };

                let reveal_handle = this.clone();
                let copy_handle = this.clone();
                let toggle_handle = this.clone();
                let delete_handle = this.clone();
                let id_reveal = t.id.clone();
                let id_copy = t.id.clone();
                let val_copy = t.token.clone();
                let id_toggle = t.id.clone();
                let next_enabled = !t.enabled;
                let id_delete = t.id.clone();

                tokens_list = tokens_list.child(
                    div()
                        .p(px(10.))
                        .when(idx > 0, |r| {
                            r.border_t_1().border_color(theme.border_hairline)
                        })
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .child(
                            div()
                                .min_w_0()
                                .flex_1()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.label_primary)
                                        .truncate()
                                        .child(SharedString::from(t.name.clone())),
                                )
                                .child(
                                    div()
                                        .font_family(mono_font())
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .truncate()
                                        .child(SharedString::from(displayed_token)),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.))
                                .flex_shrink_0()
                                // Reveal/mask toggle
                                .child(
                                    btn_ghost(theme, ("server-token-reveal", idx))
                                        .size(px(28.))
                                        .p(px(0.))
                                        .child(icon_svg(
                                            if revealed { "eye-off" } else { "eye" },
                                            px(13.),
                                            theme.label_secondary,
                                        ))
                                        .on_click(move |_, _window, cx| {
                                            reveal_handle.update(cx, |view, cx| {
                                                if !view.revealed_token_ids.remove(&id_reveal) {
                                                    view.revealed_token_ids
                                                        .insert(id_reveal.clone());
                                                }
                                                cx.notify();
                                            });
                                        }),
                                )
                                // Copy button
                                .child(
                                    btn_ghost(theme, ("server-token-copy", idx))
                                        .size(px(28.))
                                        .p(px(0.))
                                        .child(icon_svg(
                                            if copied { "check" } else { "copy" },
                                            px(13.),
                                            if copied {
                                                theme.signal_green
                                            } else {
                                                theme.label_secondary
                                            },
                                        ))
                                        .on_click(move |_, _window, cx| {
                                            copy_handle.update(cx, |view, cx| {
                                                view.copy_token(
                                                    id_copy.clone(),
                                                    val_copy.clone(),
                                                    cx,
                                                );
                                            });
                                        }),
                                )
                                // Enable toggle
                                .child(
                                    div().px(px(4.)).child(
                                        toggle_switch(
                                            theme,
                                            ("server-token-toggle", idx),
                                            t.enabled,
                                            ToggleColor::Green,
                                            ToggleSize::Sm,
                                            false,
                                        )
                                        .on_click(
                                            move |_, _window, cx| {
                                                toggle_handle.update(cx, |view, cx| {
                                                    view.toggle_token_enabled(
                                                        &id_toggle,
                                                        next_enabled,
                                                        cx,
                                                    );
                                                });
                                            },
                                        ),
                                    ),
                                )
                                // Delete button
                                .child(
                                    btn_ghost(theme, ("server-token-delete", idx))
                                        .size(px(28.))
                                        .p(px(0.))
                                        .child(icon_svg("trash-2", px(13.), theme.label_secondary))
                                        .on_click(move |_, _window, cx| {
                                            delete_handle.update(cx, |view, cx| {
                                                view.delete_token(&id_delete, cx);
                                            });
                                        }),
                                ),
                        ),
                );
            }
        }

        modal_body = modal_body.child(tokens_list);

        modal_backdrop().child(
            sheet_container(theme)
                .w(px(520.))
                .max_w_full()
                .text_size(px(12.))
                .child(
                    div()
                        .px(px(16.))
                        .py(px(12.))
                        .bg(theme.bg_surface_inset)
                        .border_b_1()
                        .border_color(theme.border_hairline)
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.label_primary)
                                .child(icon_svg("key", px(16.), theme.accent_text))
                                .child("Bearer API Keys"),
                        )
                        .child(
                            btn_ghost(theme, "server-tokens-close")
                                .size(px(28.))
                                .p(px(0.))
                                .child(icon_svg("x", px(15.), theme.label_secondary))
                                .on_click(move |_, _window, cx| {
                                    close_handle.update(cx, |view, cx| {
                                        view.tokens_modal_open = false;
                                        view.newly_created_token = None;
                                        view.token_error = None;
                                        cx.notify();
                                    });
                                }),
                        ),
                )
                .child(modal_body),
        )
    }
}

impl Render for ServerView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());

        let scroll_content = div()
            .id("server-main-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(px(24.))
            .flex()
            .flex_col()
            .gap(px(20.))
            .when_some(self.render_link_banner(&theme, cx), |c, banner| {
                c.child(banner)
            })
            .child(self.render_loaded_models(&theme, cx))
            .child(self.render_aliases_card(&theme, cx))
            .child(self.render_endpoints_card(&theme, cx));

        let mut root = div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.bg_canvas)
            .child(self.render_header(&theme, cx))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .child(scroll_content)
                    .child(self.render_logs_console(&theme, cx)),
            );

        // Overlays painted last because GPUI 0.3 has no z-index.
        if self.settings_open {
            root = root.child(self.render_settings_popover(&theme, cx));
        }
        if self.tokens_modal_open {
            root = root.child(self.render_tokens_modal(&theme, cx));
        }

        root
    }
}

/// Mask a stored API token preview while keeping a recognizable prefix/suffix.
fn mask_token(token: &str) -> String {
    let chars: Vec<char> = token.chars().collect();
    if chars.len() <= 8 {
        return "••••••••".to_string();
    }
    let prefix: String = chars[..4].iter().collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}••••••••{suffix}")
}

/// Row inside the Server Settings popover: label left, green small toggle right.
fn settings_toggle_row(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    checked: bool,
    on_toggle: impl Fn(&mut gpui::App) + 'static,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.))
        .child(div().text_color(theme.label_primary).child(label.into()))
        .child(
            toggle_switch(
                theme,
                id,
                checked,
                ToggleColor::Green,
                ToggleSize::Sm,
                false,
            )
            .on_click(move |_, _window, cx| on_toggle(cx)),
        )
}

/// Secondary button showing a copy/check flash for endpoint snippets.
fn snippet_copy_btn(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    copied: bool,
    copied_label: &'static str,
    idle_label: &'static str,
) -> Stateful<Div> {
    let (icon, icon_color, label) = if copied {
        ("check", theme.signal_green, copied_label)
    } else {
        ("copy", theme.label_primary, idle_label)
    };
    let hover_bg = theme.bg_control_hover;
    let hover_border = theme.border_strong;

    div()
        .id(id)
        .h(px(28.))
        .px(px(10.))
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_color(theme.label_primary)
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg).border_color(hover_border))
        .child(icon_svg(icon, px(12.), icon_color))
        .child(label)
}

/// Square secondary icon-only button (matches `.bibulm-btn-secondary h-8 w-8 px-0`).
fn icon_only_btn(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    icon_color: gpui::Hsla,
    size: gpui::Pixels,
) -> Stateful<Div> {
    let hover_bg = theme.bg_control_hover;
    let hover_border = theme.border_strong;
    div()
        .id(id)
        .size(size)
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg).border_color(hover_border))
        .child(icon_svg(icon_name, px(14.), icon_color))
}

/// Primary button with a leading SVG icon (avoids the empty-gap from `btn_primary` + `.child`).
fn icon_btn_primary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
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
        button.hover(|s| s.bg(theme.accent_hover))
    }
}

/// Secondary button with a leading SVG icon.
fn icon_btn_secondary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let button = div()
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
        ])
        .child(icon_svg(icon_name, px(14.), theme.label_primary))
        .child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        let hover_bg = theme.bg_control_hover;
        let hover_border = theme.border_strong;
        button.hover(move |s| s.bg(hover_bg).border_color(hover_border))
    }
}
