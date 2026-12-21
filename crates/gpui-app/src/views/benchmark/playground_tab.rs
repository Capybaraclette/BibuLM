//! Interactive API Playground tab, ported 1:1 from `ui/src/components/bench/PlaygroundTab.tsx`
//! with rich Markdown rendering (`gpui-component` `TextView`), collapsible thinking blocks, live
//! TTFT / throughput metrics, Stop abort support, and per-message Copy.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use bibulm_bench::{
    PlaygroundMessage, PlaygroundStreamChunk, PlaygroundTurnRequest, PlaygroundTurnResult,
};
use bibulm_core::{ReasoningEffort, SamplingParams};
use bibulm_runtime::LoadedModelInfo;
use gpui::{
    BoxShadow, ClipboardItem, Context, Div, ElementId, Entity, EventEmitter, FontWeight,
    InteractiveElement, IntoElement, ParentElement, Render, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};
use gpui_component::input::{InputEvent, InputState, TextareaState};
use serde_json::{Value, json};
use tokio::task::AbortHandle;
use uuid::Uuid;

use crate::backend::AppState;
use crate::backend::service_core;
use crate::components::primitives::{
    badge, badge_accent, badge_green, badge_red, badge_teal, btn_ghost, card, icon_svg,
};
use crate::components::top_bar::ActiveRemoteModel;
use crate::components::widgets::{
    input_value, markdown_view, mono_font, new_input, new_textarea, set_input_value,
    set_textarea_value, spawn_tokio, styled_input_mono, styled_textarea, styled_textarea_mono,
    textarea_value,
};
use crate::theme::{BibuTheme, c_hex, c_rgba};

/// Events emitted by [`PlaygroundTab`] to its host [`super::BenchmarkView`].
#[derive(Debug, Clone)]
pub enum PlaygroundTabEvent {
    /// User clicked "Quick Load Model" when no model is currently loaded.
    OpenQuickLoad,
}

impl EventEmitter<PlaygroundTabEvent> for PlaygroundTab {}

#[derive(Debug, Clone)]
struct AttachedImage {
    name: String,
    data_url: String,
    byte_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryRole {
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone)]
struct PlaygroundEntry {
    id: String,
    role: EntryRole,
    text: String,
    images: Vec<AttachedImage>,
    reasoning: Option<String>,
    tool_calls: Vec<Value>,
    tool_call_id: Option<String>,
    metrics: Option<PlaygroundTurnResult>,
    json_valid: Option<bool>,
}

struct ToolsValidation {
    valid: bool,
    parsed: Option<String>,
    err: Option<String>,
}

const SAMPLE_TOOLS_JSON: &str = r#"[
  {
    "type": "function",
    "function": {
      "name": "get_system_metric",
      "description": "Inspect a hardware or runtime metric on the rig",
      "parameters": {
        "type": "object",
        "properties": {
          "metric": {
            "type": "string",
            "enum": ["gpu_temp", "vram_used", "ram_used", "active_slots"]
          }
        },
        "required": ["metric"]
      }
    }
  }
]"#;

/// Multi-turn OpenAI `/v1/chat/completions` playground with streaming metrics, reasoning blocks,
/// tool-calling replay, image attachments, and JSON schema verification.
pub struct PlaygroundTab {
    state: Arc<AppState>,
    active_model: Option<LoadedModelInfo>,
    active_remote: Option<ActiveRemoteModel>,
    sampling: SamplingParams,
    reasoning_effort: ReasoningEffort,

    entries: Vec<PlaygroundEntry>,
    attached_images: Vec<AttachedImage>,
    tools_open: bool,
    tools_json_input: Entity<TextareaState>,
    prompt_input: Entity<TextareaState>,
    tool_reply_input: Entity<InputState>,
    tool_reply_id: Option<String>,

    running: bool,
    active_abort: Option<AbortHandle>,
    stream_reasoning: String,
    stream_output: String,
    stream_tokens: u32,
    stream_elapsed_ms: f64,
    stream_ttft_ms: Option<f64>,
    stream_thinking_expanded: bool,
    expanded_thinking_ids: HashSet<String>,
    copied_entry_id: Option<String>,
    error: Option<String>,

    _subscriptions: Vec<Subscription>,
}

impl PlaygroundTab {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let tools_json_input = new_textarea(
            window,
            cx,
            5,
            r#"[{"type": "function", "function": {"name": "...", "parameters": {...}}}]"#,
        );
        let prompt_input =
            new_textarea(window, cx, 2, "Type a prompt (Shift+Enter or click Send)…");
        let tool_reply_input = new_input(window, cx, r#"{"value": "ok"}"#);
        set_input_value(&tool_reply_input, r#"{"value": "ok"}"#, window, cx);

        let mut subs = Vec::new();
        subs.push(cx.subscribe_in(
            &tools_json_input,
            window,
            |_this, _entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    cx.notify();
                }
            },
        ));
        subs.push(cx.subscribe_in(
            &prompt_input,
            window,
            |_this, _entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    cx.notify();
                }
            },
        ));
        subs.push(cx.subscribe_in(
            &tool_reply_input,
            window,
            |this, _entity, event, window, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    this.send_tool_result(window, cx);
                }
            },
        ));

        Self {
            state,
            active_model: None,
            active_remote: None,
            sampling: SamplingParams::default(),
            reasoning_effort: ReasoningEffort::Default,
            entries: Vec::new(),
            attached_images: Vec::new(),
            tools_open: false,
            tools_json_input,
            prompt_input,
            tool_reply_input,
            tool_reply_id: None,
            running: false,
            active_abort: None,
            stream_reasoning: String::new(),
            stream_output: String::new(),
            stream_tokens: 0,
            stream_elapsed_ms: 0.0,
            stream_ttft_ms: None,
            stream_thinking_expanded: true,
            expanded_thinking_ids: HashSet::new(),
            copied_entry_id: None,
            error: None,
            _subscriptions: subs,
        }
    }

    /// Push updated shell context (active model, remote peer, sampling, reasoning effort).
    pub fn sync_context(
        &mut self,
        active_model: Option<LoadedModelInfo>,
        active_remote: Option<ActiveRemoteModel>,
        sampling: SamplingParams,
        reasoning_effort: ReasoningEffort,
        cx: &mut Context<Self>,
    ) {
        self.active_model = active_model;
        self.active_remote = active_remote;
        self.sampling = sampling;
        self.reasoning_effort = reasoning_effort;
        cx.notify();
    }

    /// Apply a live streaming chunk emitted by the backend while a playground turn is running.
    pub fn handle_stream_chunk(&mut self, chunk: &PlaygroundStreamChunk, cx: &mut Context<Self>) {
        if !self.running {
            return;
        }
        if !chunk.reasoning_delta.is_empty() {
            self.stream_reasoning.push_str(&chunk.reasoning_delta);
        }
        if !chunk.content_delta.is_empty() {
            self.stream_output.push_str(&chunk.content_delta);
        }
        if self.stream_ttft_ms.is_none()
            && (!chunk.reasoning_delta.is_empty() || !chunk.content_delta.is_empty())
        {
            self.stream_ttft_ms = Some(chunk.elapsed_ms);
        }
        self.stream_tokens = chunk.approx_tokens;
        self.stream_elapsed_ms = chunk.elapsed_ms;
        cx.notify();
    }

    fn target_model_id(&self) -> Option<String> {
        self.active_model
            .as_ref()
            .map(|m| m.model_id.clone())
            .or_else(|| self.active_remote.as_ref().map(|r| r.qualified_id()))
    }

    fn validate_tools_json(&self, cx: &Context<Self>) -> ToolsValidation {
        let raw = textarea_value(&self.tools_json_input, cx);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return ToolsValidation {
                valid: true,
                parsed: None,
                err: None,
            };
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(Value::Array(arr)) => ToolsValidation {
                valid: true,
                parsed: serde_json::to_string(&arr).ok(),
                err: None,
            },
            Ok(_) => ToolsValidation {
                valid: false,
                parsed: None,
                err: Some("Tools schema must be a JSON array".to_string()),
            },
            Err(err) => ToolsValidation {
                valid: false,
                parsed: None,
                err: Some(err.to_string()),
            },
        }
    }

    fn build_api_messages(&self) -> Vec<PlaygroundMessage> {
        let mut msgs = Vec::new();
        let sys = self.sampling.system_prompt.trim();
        if !sys.is_empty() {
            msgs.push(PlaygroundMessage {
                role: "system".to_string(),
                content: json!(sys),
                tool_call_id: None,
                tool_calls: None,
            });
        }
        for entry in &self.entries {
            match entry.role {
                EntryRole::User => {
                    if !entry.images.is_empty() {
                        let mut parts = Vec::new();
                        if !entry.text.trim().is_empty() {
                            parts.push(json!({ "type": "text", "text": entry.text }));
                        }
                        for img in &entry.images {
                            parts.push(json!({
                                "type": "image_url",
                                "image_url": { "url": img.data_url }
                            }));
                        }
                        msgs.push(PlaygroundMessage {
                            role: "user".to_string(),
                            content: Value::Array(parts),
                            tool_call_id: None,
                            tool_calls: None,
                        });
                    } else {
                        msgs.push(PlaygroundMessage {
                            role: "user".to_string(),
                            content: json!(entry.text),
                            tool_call_id: None,
                            tool_calls: None,
                        });
                    }
                }
                EntryRole::Assistant => {
                    let tool_calls = if entry.tool_calls.is_empty() {
                        None
                    } else {
                        Some(entry.tool_calls.clone())
                    };
                    msgs.push(PlaygroundMessage {
                        role: "assistant".to_string(),
                        content: json!(entry.text),
                        tool_call_id: None,
                        tool_calls,
                    });
                }
                EntryRole::Tool => {
                    msgs.push(PlaygroundMessage {
                        role: "tool".to_string(),
                        content: json!(entry.text),
                        tool_call_id: Some(
                            entry
                                .tool_call_id
                                .clone()
                                .unwrap_or_else(|| "call_0".to_string()),
                        ),
                        tool_calls: None,
                    });
                }
            }
        }
        msgs
    }

    fn send_current_entries(&mut self, cx: &mut Context<Self>) {
        let Some(target_model_id) = self.target_model_id() else {
            return;
        };
        if self.running {
            return;
        }
        let tools_val = self.validate_tools_json(cx);
        if !tools_val.valid {
            self.error = tools_val
                .err
                .or_else(|| Some("Invalid tools JSON".to_string()));
            cx.notify();
            return;
        }

        let max_tokens = self.sampling.max_tokens.unwrap_or(1024).max(16);
        let reasoning_effort = match self.reasoning_effort {
            ReasoningEffort::Default => None,
            other => Some(other.as_cli_str().to_string()),
        };

        let request = PlaygroundTurnRequest {
            messages: self.build_api_messages(),
            max_tokens,
            reasoning_effort,
            sampling: Some(self.sampling.clone()),
            tools_json: tools_val.parsed,
            is_basalt: false,
            is_strata: false,
        };

        self.running = true;
        self.error = None;
        self.stream_reasoning.clear();
        self.stream_output.clear();
        self.stream_tokens = 0;
        self.stream_elapsed_ms = 0.0;
        self.stream_ttft_ms = None;
        self.stream_thinking_expanded = true;
        cx.notify();

        let state = self.state.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let rt = state.rt_handle.clone();
        let handle = rt.spawn(async move {
            let res = service_core::run_playground_turn_cmd(&state, target_model_id, request).await;
            let _ = tx.send(res);
        });
        self.active_abort = Some(handle.abort_handle());

        cx.spawn(async move |this, cx| {
            let Ok(result) = rx.await else {
                // Aborted by Stop button; state already finalized.
                return;
            };
            let _ = this.update(cx, |tab, cx| {
                tab.running = false;
                tab.active_abort = None;
                match result {
                    Ok(res) => {
                        let json_valid = if tab.sampling.structured_output_enabled
                            && tab
                                .sampling
                                .json_schema
                                .as_deref()
                                .is_some_and(|s| !s.trim().is_empty())
                        {
                            Some(serde_json::from_str::<Value>(&res.output_text).is_ok())
                        } else {
                            None
                        };
                        let id = if res.turn_id.is_empty() {
                            format!("turn-{}", Uuid::new_v4())
                        } else {
                            res.turn_id.clone()
                        };
                        let reasoning =
                            (!res.reasoning_text.is_empty()).then(|| res.reasoning_text.clone());
                        if reasoning.is_some() {
                            // Keep thinking collapsed on completed turns to keep transcript scannable.
                            tab.expanded_thinking_ids.remove(&id);
                        }
                        tab.entries.push(PlaygroundEntry {
                            id,
                            role: EntryRole::Assistant,
                            text: res.output_text.clone(),
                            images: Vec::new(),
                            reasoning,
                            tool_calls: res.tool_calls.clone(),
                            tool_call_id: None,
                            metrics: Some(res),
                            json_valid,
                        });
                        tab.stream_reasoning.clear();
                        tab.stream_output.clear();
                    }
                    Err(err) => {
                        tab.error = Some(err);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn stop_streaming(&mut self, cx: &mut Context<Self>) {
        if let Some(abort) = self.active_abort.take() {
            abort.abort();
        }
        if self.running {
            self.running = false;
            if !self.stream_output.is_empty() || !self.stream_reasoning.is_empty() {
                let id = format!("turn-stopped-{}", Uuid::new_v4());
                let reasoning = (!self.stream_reasoning.is_empty())
                    .then(|| std::mem::take(&mut self.stream_reasoning));
                let text = std::mem::take(&mut self.stream_output);
                self.entries.push(PlaygroundEntry {
                    id,
                    role: EntryRole::Assistant,
                    text,
                    images: Vec::new(),
                    reasoning,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    metrics: None,
                    json_valid: None,
                });
            }
            cx.notify();
        }
    }

    fn send_user_turn(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.running || self.target_model_id().is_none() {
            return;
        }
        let text = textarea_value(&self.prompt_input, cx).trim().to_string();
        if text.is_empty() && self.attached_images.is_empty() {
            return;
        }
        let images = std::mem::take(&mut self.attached_images);
        self.entries.push(PlaygroundEntry {
            id: format!("user-{}", Uuid::new_v4()),
            role: EntryRole::User,
            text,
            images,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            metrics: None,
            json_valid: None,
        });
        set_textarea_value(&self.prompt_input, "", window, cx);
        self.send_current_entries(cx);
    }

    fn send_tool_result(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(call_id) = self.tool_reply_id.clone() else {
            return;
        };
        if self.running || self.target_model_id().is_none() {
            return;
        }
        let content = input_value(&self.tool_reply_input, cx);
        self.entries.push(PlaygroundEntry {
            id: format!("tool-{}", Uuid::new_v4()),
            role: EntryRole::Tool,
            text: content,
            images: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id),
            metrics: None,
            json_valid: None,
        });
        self.tool_reply_id = None;
        self.send_current_entries(cx);
    }

    fn clear_chat(&mut self, cx: &mut Context<Self>) {
        self.stop_streaming(cx);
        self.entries.clear();
        self.stream_reasoning.clear();
        self.stream_output.clear();
        self.stream_tokens = 0;
        self.stream_elapsed_ms = 0.0;
        self.stream_ttft_ms = None;
        self.expanded_thinking_ids.clear();
        self.tool_reply_id = None;
        self.error = None;
        cx.notify();
    }

    fn pick_images(&mut self, cx: &mut Context<Self>) {
        if self.running || self.target_model_id().is_none() {
            return;
        }
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(move || {
                    let paths = rfd::FileDialog::new()
                        .set_title("Attach Images for Vision Model")
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "gif", "bmp"])
                        .pick_files()?;
                    let mut out = Vec::new();
                    for path in paths {
                        if let Ok(bytes) = std::fs::read(&path) {
                            let mime = mime_for_image(&path);
                            let name = path
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "image".to_string());
                            let data_url = format!("data:{mime};base64,{}", encode_base64(&bytes));
                            out.push(AttachedImage {
                                name,
                                data_url,
                                byte_len: bytes.len(),
                            });
                        }
                    }
                    Some(out)
                })
                .await
                .ok()
                .flatten()
                .unwrap_or_default()
            },
            |tab, loaded, cx| {
                if !loaded.is_empty() {
                    tab.attached_images.extend(loaded);
                    cx.notify();
                }
            },
        );
    }

    fn copy_entry(&mut self, id: String, text: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.copied_entry_id = Some(id.clone());
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1500))
                .await;
            let _ = this.update(cx, |tab, cx| {
                if tab.copied_entry_id.as_deref() == Some(id.as_str()) {
                    tab.copied_entry_id = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn render_toolbar(
        &self,
        theme: &BibuTheme,
        tools_val: &ToolsValidation,
        cx: &mut Context<Self>,
    ) -> Div {
        let this = cx.entity();
        let has_sys = !self.sampling.system_prompt.trim().is_empty();
        let has_schema = self.sampling.structured_output_enabled
            && self
                .sampling
                .json_schema
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
        let vision_ready = self
            .active_model
            .as_ref()
            .is_some_and(|m| m.load_config.enable_vision);
        let has_parsed_tools = tools_val.parsed.is_some();

        let toggle_handle = this.clone();
        let tools_btn = div()
            .id("pg-toggle-tools")
            .h(px(28.))
            .px(px(10.))
            .rounded(px(8.))
            .border_1()
            .text_size(px(11.))
            .font_weight(FontWeight::MEDIUM)
            .flex()
            .items_center()
            .gap(px(4.))
            .cursor_pointer()
            .bg(if has_parsed_tools {
                theme.signal_amber_soft
            } else {
                theme.bg_surface
            })
            .border_color(if has_parsed_tools {
                theme.signal_amber_border
            } else {
                theme.border_hairline
            })
            .text_color(if has_parsed_tools {
                theme.signal_amber
            } else {
                theme.label_primary
            })
            .hover(|s| s.bg(theme.bg_control_hover))
            .child(icon_svg(
                "wrench",
                px(12.),
                if has_parsed_tools {
                    theme.signal_amber
                } else {
                    theme.label_primary
                },
            ))
            .child("Tools JSON")
            .child(icon_svg(
                if self.tools_open {
                    "chevron-down"
                } else {
                    "chevron-right"
                },
                px(12.),
                if has_parsed_tools {
                    theme.signal_amber
                } else {
                    theme.label_secondary
                },
            ))
            .on_click(move |_, _window, cx| {
                toggle_handle.update(cx, |tab, cx| {
                    tab.tools_open = !tab.tools_open;
                    cx.notify();
                });
            });

        let mut right = div().flex().items_center().gap(px(8.)).child(tools_btn);
        if !self.entries.is_empty() {
            let clear_handle = this.clone();
            right = right.child(
                icon_btn_secondary(theme, "pg-clear-chat", "trash-2", "Clear Chat", false)
                    .h(px(28.))
                    .px(px(10.))
                    .text_size(px(11.))
                    .on_click(move |_, _window, cx| {
                        clear_handle.update(cx, |tab, cx| tab.clear_chat(cx));
                    }),
            );
        }

        let mut left = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.))
            .text_size(px(12.))
            .text_color(theme.label_primary)
            .child(icon_svg("sparkles", px(14.), theme.accent_text))
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("API Playground"),
            );
        if has_sys {
            left = left.child(badge_accent(theme, "System prompt active").text_size(px(10.)));
        }
        if has_schema {
            left = left.child(
                badge_green(theme, "JSON Schema Active")
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        }
        if vision_ready {
            left = left.child(badge_teal(theme, "Vision Ready").text_size(px(10.)));
        }

        let mut bar = card(theme).p(px(14.)).flex().flex_col().gap(px(10.)).child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(left)
                .child(right),
        );

        if self.tools_open {
            let sample_handle = this.clone();
            let clear_tools_handle = this.clone();
            let has_tools_text = !textarea_value(&self.tools_json_input, cx).is_empty();

            let mut tools_actions = div().flex().items_center().gap(px(8.));
            if let Some(err) = &tools_val.err {
                tools_actions = tools_actions.child(
                    div()
                        .text_size(px(10.))
                        .font_family(mono_font())
                        .text_color(theme.signal_red)
                        .truncate()
                        .child(SharedString::from(err.clone())),
                );
            }
            tools_actions = tools_actions.child(
                div()
                    .id("pg-insert-sample-tool")
                    .h(px(24.))
                    .px(px(8.))
                    .rounded(px(6.))
                    .bg(theme.bg_surface)
                    .border_1()
                    .border_color(theme.border_hairline)
                    .text_size(px(10.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_primary)
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .hover(|s| s.bg(theme.bg_control_hover))
                    .child("Insert Sample Tool")
                    .on_click(move |_, window, cx| {
                        sample_handle.update(cx, |tab, cx| {
                            set_textarea_value(
                                &tab.tools_json_input,
                                SAMPLE_TOOLS_JSON,
                                window,
                                cx,
                            );
                            cx.notify();
                        });
                    }),
            );
            if has_tools_text {
                tools_actions = tools_actions.child(
                    div()
                        .id("pg-clear-tools")
                        .h(px(24.))
                        .px(px(8.))
                        .rounded(px(6.))
                        .bg(theme.bg_surface)
                        .border_1()
                        .border_color(theme.border_hairline)
                        .text_size(px(10.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.label_primary)
                        .flex()
                        .items_center()
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.bg_control_hover))
                        .child("Clear")
                        .on_click(move |_, window, cx| {
                            clear_tools_handle.update(cx, |tab, cx| {
                                set_textarea_value(&tab.tools_json_input, "", window, cx);
                                cx.notify();
                            });
                        }),
                );
            }

            bar = bar.child(
                div()
                    .pt(px(10.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .text_size(px(11.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.))
                                    .text_color(theme.label_secondary)
                                    .child("OpenAI")
                                    .child(
                                        div()
                                            .font_family(mono_font())
                                            .text_color(theme.label_primary)
                                            .child("tools"),
                                    )
                                    .child("array sent with every turn:"),
                            )
                            .child(tools_actions),
                    )
                    .child(
                        styled_textarea_mono(&self.tools_json_input, theme)
                            .bg(theme.bg_terminal)
                            .text_color(c_hex(0xe5e5ea)),
                    ),
            );
        }

        bar
    }

    fn render_entry(
        &self,
        theme: &BibuTheme,
        entry: &PlaygroundEntry,
        cx: &mut Context<Self>,
    ) -> Div {
        let this = cx.entity();
        match entry.role {
            EntryRole::User => {
                let mut bubble = div()
                    .max_w(px(680.))
                    .rounded(px(16.))
                    .rounded_br(px(4.))
                    .bg(theme.accent)
                    .px(px(16.))
                    .py(px(10.))
                    .text_size(px(13.))
                    .text_color(c_hex(0xffffff))
                    .flex()
                    .flex_col()
                    .gap(px(8.));

                if !entry.images.is_empty() {
                    let mut imgs_row = div().flex().flex_wrap().gap(px(6.));
                    for img in &entry.images {
                        imgs_row = imgs_row.child(
                            div()
                                .px(px(8.))
                                .py(px(4.))
                                .rounded(px(6.))
                                .bg(c_rgba(255, 255, 255, 0.16))
                                .text_size(px(11.))
                                .font_family(mono_font())
                                .flex()
                                .items_center()
                                .gap(px(5.))
                                .child(icon_svg("image-plus", px(12.), c_hex(0xffffff)))
                                .child(SharedString::from(format!(
                                    "{} ({})",
                                    img.name,
                                    crate::format::format_bytes(img.byte_len as u64)
                                ))),
                        );
                    }
                    bubble = bubble.child(imgs_row);
                }

                if !entry.text.is_empty() {
                    bubble = bubble.child(SharedString::from(entry.text.clone()));
                }

                div().flex().justify_end().child(bubble)
            }
            EntryRole::Tool => {
                let call_label = format!(
                    "tool result ({})",
                    entry.tool_call_id.as_deref().unwrap_or("call_0")
                );
                div().flex().justify_end().child(
                    div()
                        .max_w(px(680.))
                        .rounded(px(12.))
                        .bg(theme.signal_amber_soft)
                        .border_1()
                        .border_color(theme.signal_amber_border)
                        .px(px(12.))
                        .py(px(8.))
                        .text_size(px(11.))
                        .font_family(mono_font())
                        .text_color(theme.label_primary)
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .text_size(px(10.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.signal_amber)
                                .child(SharedString::from(call_label)),
                        )
                        .child(SharedString::from(entry.text.clone())),
                )
            }
            EntryRole::Assistant => {
                let mut container = card(theme)
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .text_size(px(13.));

                if let Some(reasoning) = &entry.reasoning {
                    let expanded = self.expanded_thinking_ids.contains(&entry.id);
                    let toggle_id = entry.id.clone();
                    let toggle_handle = this.clone();
                    let mut think_box = div()
                        .rounded(px(8.))
                        .bg(theme.signal_purple_soft)
                        .border_1()
                        .border_color(theme.signal_purple_border)
                        .overflow_hidden()
                        .child(
                            div()
                                .id(SharedString::from(format!("pg-think-toggle-{}", entry.id)))
                                .px(px(12.))
                                .py(px(8.))
                                .flex()
                                .items_center()
                                .justify_between()
                                .text_size(px(11.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.signal_purple)
                                .cursor_pointer()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(6.))
                                        .child(icon_svg("brain", px(13.), theme.signal_purple))
                                        .child("Reasoning / Thinking"),
                                )
                                .child(icon_svg(
                                    if expanded {
                                        "chevron-down"
                                    } else {
                                        "chevron-right"
                                    },
                                    px(13.),
                                    theme.signal_purple,
                                ))
                                .on_click(move |_, _window, cx| {
                                    let id = toggle_id.clone();
                                    toggle_handle.update(cx, |tab, cx| {
                                        if !tab.expanded_thinking_ids.remove(&id) {
                                            tab.expanded_thinking_ids.insert(id);
                                        }
                                        cx.notify();
                                    });
                                }),
                        );
                    if expanded {
                        think_box = think_box.child(
                            div()
                                .id(SharedString::from(format!("pg-think-body-{}", entry.id)))
                                .px(px(12.))
                                .pb(px(10.))
                                .max_h(px(200.))
                                .overflow_y_scroll()
                                .text_size(px(11.))
                                .font_family(mono_font())
                                .text_color(theme.label_secondary)
                                .child(SharedString::from(reasoning.clone())),
                        );
                    }
                    container = container.child(think_box);
                }

                if !entry.text.is_empty() {
                    container = container.child(div().w_full().min_w(px(0.)).child(markdown_view(
                        SharedString::from(format!("pg-md-{}", entry.id)),
                        entry.text.clone(),
                    )));
                }

                if !entry.tool_calls.is_empty() {
                    let first_call_id = entry
                        .tool_calls
                        .first()
                        .and_then(|v| v.get("id"))
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let pretty = serde_json::to_string_pretty(&entry.tool_calls)
                        .unwrap_or_else(|_| "[]".to_string());

                    let mut tc_header = div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.))
                                .text_size(px(11.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.signal_amber)
                                .child(icon_svg("wrench", px(12.), theme.signal_amber))
                                .child(SharedString::from(format!(
                                    "Tool Calls ({})",
                                    entry.tool_calls.len()
                                ))),
                        );

                    if let Some(call_id) = first_call_id {
                        let reply_handle = this.clone();
                        tc_header = tc_header.child(
                            div()
                                .id(SharedString::from(format!("pg-tc-reply-{}", entry.id)))
                                .h(px(24.))
                                .px(px(8.))
                                .rounded(px(6.))
                                .bg(theme.bg_surface)
                                .border_1()
                                .border_color(theme.border_hairline)
                                .text_size(px(10.))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.label_primary)
                                .flex()
                                .items_center()
                                .cursor_pointer()
                                .hover(|s| s.bg(theme.bg_control_hover))
                                .child("Reply with tool output")
                                .on_click(move |_, _window, cx| {
                                    let cid = call_id.clone();
                                    reply_handle.update(cx, |tab, cx| {
                                        tab.tool_reply_id = Some(cid);
                                        cx.notify();
                                    });
                                }),
                        );
                    }

                    container = container.child(
                        div()
                            .rounded(px(8.))
                            .bg(theme.signal_amber_soft)
                            .border_1()
                            .border_color(theme.signal_amber_border)
                            .p(px(12.))
                            .flex()
                            .flex_col()
                            .gap(px(8.))
                            .child(tc_header)
                            .child(
                                div()
                                    .id(SharedString::from(format!("pg-tc-json-{}", entry.id)))
                                    .overflow_x_scroll()
                                    .text_size(px(11.))
                                    .font_family(mono_font())
                                    .text_color(theme.label_primary)
                                    .child(SharedString::from(pretty)),
                            ),
                    );
                }

                // Footer with metrics badges + Copy button.
                let is_copied = self.copied_entry_id.as_deref() == Some(entry.id.as_str());
                let copy_handle = this.clone();
                let copy_id = entry.id.clone();
                let copy_text = entry.text.clone();
                let mut footer_left = div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(6.))
                    .font_family(mono_font())
                    .text_size(px(10.));

                if let Some(m) = &entry.metrics {
                    let cache_pct = if m.prompt_tokens > 0 {
                        ((m.cached_tokens as f64 / m.prompt_tokens as f64) * 100.0).round() as u32
                    } else {
                        0
                    };
                    footer_left = footer_left
                        .child(
                            badge_teal(theme, format!("TTFT {:.0} ms", m.ttft_ms))
                                .text_size(px(10.)),
                        )
                        .child(
                            badge_accent(theme, format!("pp {:.1} tok/s", m.prompt_eval_tok_s))
                                .text_size(px(10.)),
                        )
                        .child(
                            badge_green(theme, format!("tg {:.1} tok/s", m.generation_tok_s))
                                .text_size(px(10.)),
                        )
                        .child(
                            badge(
                                theme,
                                format!("Prompt {} · Gen {}", m.prompt_tokens, m.completion_tokens),
                            )
                            .text_size(px(10.)),
                        )
                        .child(if m.cached_tokens > 0 {
                            badge_green(
                                theme,
                                format!("KV Cache hit {} ({}%)", m.cached_tokens, cache_pct),
                            )
                            .text_size(px(10.))
                        } else {
                            badge(
                                theme,
                                format!("KV Cache hit {} ({}%)", m.cached_tokens, cache_pct),
                            )
                            .text_size(px(10.))
                        });
                }

                if entry.json_valid == Some(true) {
                    footer_left = footer_left.child(
                        badge_green(theme, "Valid JSON")
                            .text_size(px(10.))
                            .child(icon_svg("check-circle-2", px(11.), theme.signal_green)),
                    );
                } else if entry.json_valid == Some(false) {
                    footer_left = footer_left.child(
                        badge_red(theme, "Invalid JSON")
                            .text_size(px(10.))
                            .child(icon_svg("x-circle", px(11.), theme.signal_red)),
                    );
                }

                let copy_btn =
                    btn_ghost(theme, SharedString::from(format!("pg-copy-{}", entry.id)))
                        .h(px(24.))
                        .min_h(px(24.))
                        .px(px(7.))
                        .text_size(px(10.))
                        .child(icon_svg(
                            if is_copied { "check" } else { "copy" },
                            px(11.),
                            if is_copied {
                                theme.signal_green
                            } else {
                                theme.label_secondary
                            },
                        ))
                        .child(if is_copied { "Copied" } else { "Copy" })
                        .on_click(move |_, _window, cx| {
                            let cid = copy_id.clone();
                            let txt = copy_text.clone();
                            copy_handle.update(cx, |tab, cx| tab.copy_entry(cid, txt, cx));
                        });

                container = container.child(
                    div()
                        .pt(px(10.))
                        .border_t_1()
                        .border_color(theme.border_hairline)
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .child(footer_left)
                        .child(copy_btn),
                );

                container
            }
        }
    }

    fn render_streaming_preview(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let stop_handle = this.clone();
        let live_tps = if self.stream_elapsed_ms > 100.0 && self.stream_tokens > 0 {
            self.stream_tokens as f64 / (self.stream_elapsed_ms / 1000.0)
        } else {
            0.0
        };

        let mut stats = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .font_family(mono_font())
            .text_size(px(11.));
        if let Some(ttft) = self.stream_ttft_ms {
            stats = stats.child(badge_teal(theme, format!("TTFT {ttft:.0} ms")).text_size(px(10.)));
        }
        if live_tps > 0.0 {
            stats =
                stats.child(badge_green(theme, format!("{live_tps:.1} tok/s")).text_size(px(10.)));
        }
        stats = stats.child(
            div()
                .text_color(theme.accent_text)
                .child(SharedString::from(format!("{} tokens", self.stream_tokens))),
        );
        stats = stats.child(
            icon_btn_secondary(theme, "pg-stream-stop", "pause", "Stop", false)
                .h(px(24.))
                .px(px(8.))
                .text_size(px(10.))
                .on_click(move |_, _window, cx| {
                    stop_handle.update(cx, |tab, cx| tab.stop_streaming(cx));
                }),
        );

        let mut box_div = card(theme)
            .p(px(16.))
            .border_color(theme.accent_border)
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
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .text_size(px(11.))
                            .font_family(mono_font())
                            .text_color(theme.accent_text)
                            .child(icon_svg("loader-2", px(13.), theme.accent_text))
                            .child("Streaming turn…"),
                    )
                    .child(stats),
            );

        if !self.stream_reasoning.is_empty() {
            let toggle_handle = this.clone();
            let expanded = self.stream_thinking_expanded;
            let mut think = div()
                .rounded(px(8.))
                .bg(theme.signal_purple_soft)
                .border_1()
                .border_color(theme.signal_purple_border)
                .overflow_hidden()
                .child(
                    div()
                        .id("pg-stream-think-toggle")
                        .px(px(10.))
                        .py(px(6.))
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(11.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.signal_purple)
                        .cursor_pointer()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.))
                                .child(icon_svg("brain", px(12.), theme.signal_purple))
                                .child("Thinking stream"),
                        )
                        .child(icon_svg(
                            if expanded {
                                "chevron-down"
                            } else {
                                "chevron-right"
                            },
                            px(12.),
                            theme.signal_purple,
                        ))
                        .on_click(move |_, _window, cx| {
                            toggle_handle.update(cx, |tab, cx| {
                                tab.stream_thinking_expanded = !tab.stream_thinking_expanded;
                                cx.notify();
                            });
                        }),
                );
            if expanded {
                think = think.child(
                    div()
                        .id("pg-stream-think-body")
                        .px(px(10.))
                        .pb(px(8.))
                        .max_h(px(160.))
                        .overflow_y_scroll()
                        .text_size(px(11.))
                        .font_family(mono_font())
                        .text_color(theme.signal_purple)
                        .child(SharedString::from(self.stream_reasoning.clone())),
                );
            }
            box_div = box_div.child(think);
        }

        if !self.stream_output.is_empty() {
            box_div = box_div.child(
                div()
                    .w_full()
                    .min_w(px(0.))
                    .child(markdown_view("pg-stream-md", self.stream_output.clone())),
            );
        }

        box_div
    }
}

impl Render for PlaygroundTab {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());
        let this = cx.entity();
        let target_id = self.target_model_id();
        let tools_val = self.validate_tools_json(cx);

        let mut root = div().flex().flex_col().gap(px(16.));
        root = root.child(self.render_toolbar(&theme, &tools_val, cx));

        if target_id.is_none() {
            let open_handle = this.clone();
            root = root.child(
                card(&theme)
                    .p(px(24.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(10.))
                    .child(
                        div()
                            .text_size(px(13.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.label_primary)
                            .child("Load a local model or select a remote peer model to start testing turns."),
                    )
                    .child(
                        icon_btn_primary(&theme, "pg-quick-load", "zap", "Quick Load Model", false)
                            .on_click(move |_, _window, cx| {
                                open_handle.update(cx, |_, cx| {
                                    cx.emit(PlaygroundTabEvent::OpenQuickLoad);
                                });
                            }),
                    ),
            );
        }

        if !self.entries.is_empty() {
            let mut transcript = div().flex().flex_col().gap(px(12.));
            for entry in &self.entries {
                transcript = transcript.child(self.render_entry(&theme, entry, cx));
            }
            root = root.child(transcript);
        }

        if self.running {
            root = root.child(self.render_streaming_preview(&theme, cx));
        }

        if let Some(err) = &self.error {
            root = root.child(
                div()
                    .p(px(12.))
                    .rounded(px(12.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .text_size(px(12.))
                    .font_family(mono_font())
                    .text_color(theme.signal_red)
                    .child(SharedString::from(err.clone())),
            );
        }

        if let Some(call_id) = &self.tool_reply_id {
            let cancel_handle = this.clone();
            let send_tool_handle = this.clone();
            root = root.child(
                card(&theme)
                    .p(px(14.))
                    .border_color(theme.signal_amber_border)
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(12.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.signal_amber)
                            .child(SharedString::from(format!(
                                "Submit tool output for call ID: {call_id}"
                            )))
                            .child(
                                btn_ghost(&theme, "pg-cancel-tool-reply")
                                    .size(px(24.))
                                    .min_w(px(24.))
                                    .min_h(px(24.))
                                    .child(icon_svg("x", px(13.), theme.label_secondary))
                                    .on_click(move |_, _window, cx| {
                                        cancel_handle.update(cx, |tab, cx| {
                                            tab.tool_reply_id = None;
                                            cx.notify();
                                        });
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(styled_input_mono(&self.tool_reply_input, &theme).flex_1())
                            .child(
                                icon_btn_primary(
                                    &theme,
                                    "pg-send-tool-output",
                                    "send",
                                    "Send Tool Output",
                                    self.running,
                                )
                                .on_click(move |_, window, cx| {
                                    send_tool_handle.update(cx, |tab, cx| {
                                        tab.send_tool_result(window, cx);
                                    });
                                }),
                            ),
                    ),
            );
        }

        // Prompt composer card
        let mut composer = card(&theme).p(px(12.)).flex().flex_col().gap(px(8.));

        if !self.attached_images.is_empty() {
            let mut img_row = div().flex().flex_wrap().gap(px(8.));
            for (idx, img) in self.attached_images.iter().enumerate() {
                let remove_handle = this.clone();
                img_row = img_row.child(
                    div()
                        .px(px(8.))
                        .py(px(5.))
                        .rounded(px(8.))
                        .bg(theme.bg_surface_inset)
                        .border_1()
                        .border_color(theme.border_hairline)
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .text_size(px(11.))
                        .font_family(mono_font())
                        .text_color(theme.label_primary)
                        .child(icon_svg("image-plus", px(13.), theme.accent_text))
                        .child(SharedString::from(format!(
                            "{} ({})",
                            img.name,
                            crate::format::format_bytes(img.byte_len as u64)
                        )))
                        .child(
                            div()
                                .id(SharedString::from(format!("pg-rm-img-{idx}")))
                                .cursor_pointer()
                                .child(icon_svg("x", px(12.), theme.label_secondary))
                                .on_click(move |_, _window, cx| {
                                    remove_handle.update(cx, |tab, cx| {
                                        if idx < tab.attached_images.len() {
                                            tab.attached_images.remove(idx);
                                            cx.notify();
                                        }
                                    });
                                }),
                        ),
                );
            }
            composer = composer.child(img_row);

            if self
                .active_model
                .as_ref()
                .is_some_and(|m| !m.load_config.enable_vision)
            {
                composer = composer.child(
                    div()
                        .text_size(px(11.))
                        .text_color(theme.signal_amber)
                        .child("Note: this model was loaded without enable_vision / mmproj. Reload with Vision enabled if the backend rejects image parts."),
                );
            }
        }

        let prompt_non_empty = !textarea_value(&self.prompt_input, cx).trim().is_empty();
        let can_send = target_id.is_some()
            && !self.running
            && (prompt_non_empty || !self.attached_images.is_empty());
        let attach_handle = this.clone();
        let send_handle = this.clone();
        let stop_handle = this.clone();

        let action_btn = if self.running {
            icon_btn_secondary(&theme, "pg-stop-btn", "pause", "Stop", false)
                .h(px(36.))
                .px(px(14.))
                .on_click(move |_, _window, cx| {
                    stop_handle.update(cx, |tab, cx| tab.stop_streaming(cx));
                })
        } else {
            icon_btn_primary(&theme, "pg-send-btn", "send", "Send", !can_send)
                .h(px(36.))
                .px(px(14.))
                .font_weight(FontWeight::SEMIBOLD)
                .on_click(move |_, window, cx| {
                    send_handle.update(cx, |tab, cx| tab.send_user_turn(window, cx));
                })
        };

        composer = composer.child(
            div()
                .flex()
                .items_end()
                .gap(px(8.))
                .child(
                    icon_btn_secondary(
                        &theme,
                        "pg-attach-image",
                        "image-plus",
                        "",
                        target_id.is_none() || self.running,
                    )
                    .h(px(36.))
                    .px(px(10.))
                    .on_click(move |_, _window, cx| {
                        attach_handle.update(cx, |tab, cx| tab.pick_images(cx));
                    }),
                )
                .child(
                    styled_textarea(&self.prompt_input, &theme)
                        .flex_1()
                        .bg(theme.bg_surface_inset),
                )
                .child(action_btn),
        );

        root.child(composer)
    }
}

fn icon_btn_primary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let mut btn = div()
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
        .child(icon_svg(icon_name, px(14.), c_hex(0xffffff)));

    let label = label.into();
    if !label.is_empty() {
        btn = btn.child(label);
    }

    if disabled {
        btn.opacity(0.45).cursor_not_allowed()
    } else {
        btn.hover(|s| s.bg(theme.accent_hover))
    }
}

fn icon_btn_secondary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let mut btn = div()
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
        .child(icon_svg(icon_name, px(14.), theme.label_primary));

    let label = label.into();
    if !label.is_empty() {
        btn = btn.child(label);
    }

    if disabled {
        btn.opacity(0.45).cursor_not_allowed()
    } else {
        btn.hover(|s| {
            s.bg(theme.bg_control_hover)
                .border_color(theme.border_strong)
        })
    }
}

fn mime_for_image(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        _ => "image/png",
    }
}

/// Minimal RFC 4648 base64 encoder so image attachments work without extra crate deps.
fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}
