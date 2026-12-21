//! Benchmark & Placement workspace view, ported 1:1 from `ui/src/views/BenchmarkView.tsx`.
//!
//! Combines the pinned live VRAM/RAM placement inspector, Quick Speed Test streaming runner,
//! API Playground tab ([`PlaygroundTab`]), Matrix Bench tab ([`MatrixBenchTab`]), and persistent
//! benchmark History & Compare table with CSV/JSON export.

pub mod matrix_bench_tab;
pub mod playground_tab;

use std::sync::Arc;
use std::time::Duration;

use bibulm_bench::{QuickTestRequest, QuickTestResult, QuickTestStreamChunk};
use bibulm_core::{
    AppSettings, BenchmarkRunRecord, InstalledRuntimeRecord, PlacementStatus, ReasoningEffort,
    SamplingParams, utc_now_rfc3339,
};
use bibulm_hardware::TelemetrySnapshot;
use bibulm_models::LocalModelEntry;
use bibulm_runtime::{LlamaServerMetrics, LoadedModelInfo};
use gpui::{
    AppContext, BoxShadow, Context, DefiniteLength, Div, ElementId, Entity, EventEmitter,
    FontWeight, Hsla, InteractiveElement, IntoElement, Length, ParentElement, Render, SharedString,
    Stateful, StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};
use gpui_component::input::{InputState, TextareaState};

use crate::backend::{AppEvent, AppState, service_core, service_models};
use crate::components::placement_badge::{memory_source_badge, placement_badge, placement_bar};
use crate::components::primitives::{
    badge, badge_accent, badge_amber, badge_teal, btn_ghost, btn_primary, card, icon_svg,
    page_header, segmented_bar, segmented_item,
};
use crate::components::top_bar::ActiveRemoteModel;
use crate::components::widgets::{
    input_value, markdown_view, mono_font, new_input, new_textarea, set_input_value, spawn_tokio,
    styled_input_mono, styled_textarea, textarea_value,
};
use crate::format::{format_bytes, format_mib, placement_totals};
use crate::theme::{BibuTheme, c_hex, c_rgba};

pub use matrix_bench_tab::{MatrixBenchTab, MatrixBenchTabEvent};
pub use playground_tab::{PlaygroundTab, PlaygroundTabEvent};

/// Events emitted by [`BenchmarkView`] to the host shell (`BibuApp`).
#[derive(Debug, Clone)]
pub enum BenchmarkViewEvent {
    /// Request the host to open the quick-load model popover / modal.
    OpenQuickLoad,
}

impl EventEmitter<BenchmarkViewEvent> for BenchmarkView {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubTab {
    Quick,
    Playground,
    Matrix,
    History,
}

const PROMPT_PRESETS: [&str; 6] = [
    "Short QA",
    "Code Gen",
    "Long Prefill (4K)",
    "Long Prefill (8K)",
    "Reasoning Test",
    "Custom",
];

/// Top-level Benchmark & Placement view (`BenchmarkView.tsx`).
pub struct BenchmarkView {
    state: Arc<AppState>,
    active_model: Option<LoadedModelInfo>,
    active_remote: Option<ActiveRemoteModel>,
    local_models: Vec<LocalModelEntry>,
    runtimes: Vec<InstalledRuntimeRecord>,
    settings: Option<AppSettings>,
    sampling: SamplingParams,
    reasoning_effort: ReasoningEffort,
    telemetry: Option<TelemetrySnapshot>,
    live_metrics: Option<LlamaServerMetrics>,

    sub_tab: SubTab,
    playground_tab: Entity<PlaygroundTab>,
    matrix_tab: Entity<MatrixBenchTab>,

    // Quick speed test state
    prompt_preset: String,
    custom_prompt_input: Entity<TextareaState>,
    max_tokens_input: Entity<InputState>,
    running_quick: bool,
    stream_reasoning: String,
    stream_output: String,
    stream_tokens: u32,
    quick_result: Option<QuickTestResult>,
    quick_error: Option<String>,
    show_thinking: bool,

    // History state
    history: Vec<BenchmarkRunRecord>,
    history_error: Option<String>,

    polled_model_id: Option<String>,
    _subscriptions: Vec<Subscription>,
}

impl BenchmarkView {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let custom_prompt_input = new_textarea(window, cx, 3, "Enter custom benchmark prompt…");
        let max_tokens_input = new_input(window, cx, "512");
        set_input_value(&max_tokens_input, "512", window, cx);

        let playground_state = state.clone();
        let playground_tab = cx.new(|cx| PlaygroundTab::new(playground_state, window, cx));
        let matrix_state = state.clone();
        let matrix_tab = cx.new(|cx| MatrixBenchTab::new(matrix_state, window, cx));

        let mut subs = Vec::new();
        subs.push(cx.subscribe(&playground_tab, |_this, _entity, event, cx| {
            let PlaygroundTabEvent::OpenQuickLoad = event;
            cx.emit(BenchmarkViewEvent::OpenQuickLoad);
        }));
        subs.push(cx.subscribe(&matrix_tab, |_this, _entity, event, cx| {
            let MatrixBenchTabEvent::OpenQuickLoad = event;
            cx.emit(BenchmarkViewEvent::OpenQuickLoad);
        }));

        let history = service_core::list_benchmark_history(&state, Some(60)).unwrap_or_default();

        Self {
            state,
            active_model: None,
            active_remote: None,
            local_models: Vec::new(),
            runtimes: Vec::new(),
            settings: None,
            sampling: SamplingParams::default(),
            reasoning_effort: ReasoningEffort::Default,
            telemetry: None,
            live_metrics: None,
            sub_tab: SubTab::Quick,
            playground_tab,
            matrix_tab,
            prompt_preset: "Code Gen".to_string(),
            custom_prompt_input,
            max_tokens_input,
            running_quick: false,
            stream_reasoning: String::new(),
            stream_output: String::new(),
            stream_tokens: 0,
            quick_result: None,
            quick_error: None,
            show_thinking: true,
            history,
            history_error: None,
            polled_model_id: None,
            _subscriptions: subs,
        }
    }

    /// Synchronize shell state into the benchmark view and both child tabs.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_context(
        &mut self,
        active_model: Option<LoadedModelInfo>,
        active_remote: Option<ActiveRemoteModel>,
        local_models: Vec<LocalModelEntry>,
        runtimes: Vec<InstalledRuntimeRecord>,
        settings: Option<AppSettings>,
        sampling: SamplingParams,
        reasoning_effort: ReasoningEffort,
        cx: &mut Context<Self>,
    ) {
        let next_model_id = active_model.as_ref().map(|m| m.model_id.clone());
        let model_changed = next_model_id != self.polled_model_id;

        self.active_model = active_model.clone();
        self.active_remote = active_remote.clone();
        self.local_models = local_models.clone();
        self.runtimes = runtimes.clone();
        self.settings = settings.clone();
        self.sampling = sampling.clone();
        self.reasoning_effort = reasoning_effort;

        self.playground_tab.update(cx, |tab, cx| {
            tab.sync_context(
                active_model.clone(),
                active_remote,
                sampling,
                reasoning_effort,
                cx,
            );
        });
        self.matrix_tab.update(cx, |tab, cx| {
            tab.sync_context(active_model, local_models, runtimes, settings, cx);
        });

        if model_changed {
            self.polled_model_id = next_model_id.clone();
            if let Some(mid) = next_model_id {
                self.start_metrics_poll(mid, cx);
            } else {
                self.live_metrics = None;
            }
        }

        cx.notify();
    }

    /// Forward backend [`AppEvent`] messages (streaming chunks & live telemetry) into this view.
    pub fn handle_event(&mut self, event: &AppEvent, cx: &mut Context<Self>) {
        match event {
            AppEvent::BenchStreamChunk(chunk) => self.handle_bench_chunk(chunk, cx),
            AppEvent::PlaygroundStreamChunk(chunk) => {
                self.playground_tab.update(cx, |tab, cx| {
                    tab.handle_stream_chunk(chunk, cx);
                });
            }
            AppEvent::TelemetryUpdate(snap) => {
                self.telemetry = Some(snap.clone());
                cx.notify();
            }
            _ => {}
        }
    }

    fn handle_bench_chunk(&mut self, chunk: &QuickTestStreamChunk, cx: &mut Context<Self>) {
        if !self.running_quick {
            return;
        }
        if !chunk.reasoning_delta.is_empty() {
            self.stream_reasoning.push_str(&chunk.reasoning_delta);
        }
        if !chunk.content_delta.is_empty() {
            self.stream_output.push_str(&chunk.content_delta);
        }
        self.stream_tokens = chunk.approx_tokens;
        cx.notify();
    }

    fn start_metrics_poll(&mut self, model_id: String, cx: &mut Context<Self>) {
        let state = self.state.clone();
        cx.spawn(async move |this, cx| {
            loop {
                let state_call = state.clone();
                let mid = model_id.clone();
                let (tx, rx) = tokio::sync::oneshot::channel();
                state.rt_handle.spawn(async move {
                    let res = service_models::get_loaded_model_metrics(&state_call, mid).await;
                    let _ = tx.send(res);
                });
                let metrics = rx.await.ok().and_then(Result::ok);

                let still_active = this
                    .update(cx, |view, cx| {
                        if view.polled_model_id.as_deref() != Some(model_id.as_str()) {
                            return false;
                        }
                        if let Some(m) = metrics {
                            view.live_metrics = Some(m);
                            cx.notify();
                        }
                        true
                    })
                    .unwrap_or(false);

                if !still_active {
                    break;
                }
                cx.background_executor()
                    .timer(Duration::from_millis(2500))
                    .await;
            }
        })
        .detach();
    }

    fn target_model_id(&self) -> Option<String> {
        self.active_remote
            .as_ref()
            .map(|r| r.qualified_id())
            .or_else(|| self.active_model.as_ref().map(|m| m.model_id.clone()))
    }

    fn reload_history(&mut self, cx: &mut Context<Self>) {
        self.history =
            service_core::list_benchmark_history(&self.state, Some(60)).unwrap_or_default();
        cx.notify();
    }

    fn run_quick_benchmark(&mut self, cx: &mut Context<Self>) {
        let Some(target_model_id) = self.target_model_id() else {
            return;
        };
        if self.running_quick {
            return;
        }
        let max_tokens = input_value(&self.max_tokens_input, cx)
            .trim()
            .parse::<u32>()
            .unwrap_or(512)
            .clamp(32, 16384);
        let custom_prompt = if self.prompt_preset == "Custom" {
            Some(textarea_value(&self.custom_prompt_input, cx))
        } else {
            None
        };
        let reasoning_effort = match self.reasoning_effort {
            ReasoningEffort::Default => None,
            other => Some(other.as_cli_str().to_string()),
        };

        let request = QuickTestRequest {
            prompt_preset: self.prompt_preset.clone(),
            custom_prompt,
            max_tokens,
            reasoning_effort,
            sampling: Some(self.sampling.clone()),
            is_basalt: false,
            is_strata: false,
        };

        self.running_quick = true;
        self.quick_error = None;
        self.quick_result = None;
        self.stream_reasoning.clear();
        self.stream_output.clear();
        self.stream_tokens = 0;
        self.show_thinking = true;
        cx.notify();

        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_core::run_quick_benchmark(&state, target_model_id, request).await },
            |view, res, cx| {
                view.running_quick = false;
                match res {
                    Ok(result) => {
                        view.stream_reasoning = result.reasoning_text.clone();
                        view.stream_output = result.output_text.clone();
                        view.quick_result = Some(result);
                        view.reload_history(cx);
                    }
                    Err(err) => {
                        view.quick_error = Some(err);
                    }
                }
                cx.notify();
            },
        );
    }

    fn export_csv(&mut self, cx: &mut Context<Self>) {
        let csv = match service_core::export_benchmarks_csv(&self.state) {
            Ok(data) => data,
            Err(err) => {
                self.history_error = Some(err);
                cx.notify();
                return;
            }
        };
        let date = utc_now_rfc3339();
        let default_name = format!(
            "bibulm-benchmarks-{}.csv",
            date.get(..10).unwrap_or("export")
        );
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(move || -> Result<(), String> {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title("Export Benchmark History (CSV)")
                        .set_file_name(default_name.as_str())
                        .add_filter("CSV", &["csv"])
                        .save_file()
                    {
                        std::fs::write(&path, csv).map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })
                .await
                .map_err(|e| e.to_string())?
            },
            |view, res, cx| {
                view.history_error = res.err();
                cx.notify();
            },
        );
    }

    fn export_json(&mut self, cx: &mut Context<Self>) {
        let json = match serde_json::to_string_pretty(&self.history) {
            Ok(data) => data,
            Err(err) => {
                self.history_error = Some(err.to_string());
                cx.notify();
                return;
            }
        };
        let date = utc_now_rfc3339();
        let default_name = format!(
            "bibulm-benchmarks-{}.json",
            date.get(..10).unwrap_or("export")
        );
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(move || -> Result<(), String> {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title("Export Benchmark History (JSON)")
                        .set_file_name(default_name.as_str())
                        .add_filter("JSON", &["json"])
                        .save_file()
                    {
                        std::fs::write(&path, json).map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })
                .await
                .map_err(|e| e.to_string())?
            },
            |view, res, cx| {
                view.history_error = res.err();
                cx.notify();
            },
        );
    }

    fn delete_history_run(&mut self, id: String, cx: &mut Context<Self>) {
        match service_core::delete_benchmark_run(&self.state, id) {
            Ok(()) => {
                self.history_error = None;
                self.reload_history(cx);
            }
            Err(err) => {
                self.history_error = Some(err);
                cx.notify();
            }
        }
    }

    fn render_placement_banner(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        if let Some(remote) = &self.active_remote {
            let mut title_row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(8.))
                .min_w(px(0.))
                .child(icon_svg("link-2", px(16.), theme.accent_text))
                .child(
                    div()
                        .text_size(px(14.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .truncate()
                        .child(SharedString::from(remote.model.display_name.clone())),
                )
                .child(badge_accent(
                    theme,
                    format!("Remote · {}", remote.peer.device_name),
                ));
            if let Some(quant) = &remote.model.quantization {
                title_row = title_row.child(badge(theme, quant.clone()).font_family(mono_font()));
            }
            title_row = title_row.child(
                div()
                    .text_size(px(11.))
                    .font_family(mono_font())
                    .text_color(theme.label_tertiary)
                    .child(SharedString::from(remote.qualified_id())),
            );

            return card(theme)
                .border_color(theme.accent_border)
                .p(px(16.))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .child(title_row)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(12.))
                                .text_size(px(12.))
                                .font_family(mono_font())
                                .child(
                                    div()
                                        .text_color(theme.signal_green)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child(SharedString::from(format!(
                                            "Remote VRAM {}/{}",
                                            format_mib(remote.peer.vram_used_mib),
                                            format_mib(remote.peer.vram_total_mib)
                                        ))),
                                )
                                .child(
                                    div()
                                        .text_color(theme.label_secondary)
                                        .child(SharedString::from(remote.peer.gpu_summary.clone())),
                                ),
                        ),
                );
        }

        if let Some(active) = &self.active_model {
            let pt = placement_totals(&active.placement, Some(&active.breakdown));
            let live_status = if pt.total_gpu > 0.0
                && active.placement.wddm_shared_spillover_detected
                && active.placement_status == PlacementStatus::GpuOnly
            {
                PlacementStatus::GpuSpilloverWarning
            } else {
                active.placement_status
            };

            let mut cfg_summary = format!(
                "ctx {} · fa={}",
                active.load_config.ctx_size,
                active.load_config.flash_attention.as_cli_str()
            );
            if let Some(kv_k) = active.load_config.cache_type_k {
                cfg_summary.push_str(&format!(" · kv={}", kv_k.as_cli_str()));
            }
            if active.load_config.mtp_enabled {
                let st = active
                    .load_config
                    .mtp_spec_type
                    .as_deref()
                    .unwrap_or("draft-mtp");
                cfg_summary.push_str(&format!(" · spec={st}"));
            } else if active.load_config.draft_model_path.is_some() {
                let draft_label = match active.load_config.mtp_spec_type.as_deref() {
                    Some(st) if st != "draft-mtp" && st != "mtp" => st,
                    _ => "auto",
                };
                cfg_summary.push_str(&format!(" · draft={draft_label}"));
            }
            if active.load_config.mmproj_path.is_some() {
                cfg_summary.push_str(&format!(
                    " · vision={}",
                    if active.load_config.enable_vision {
                        "on"
                    } else {
                        "off"
                    }
                ));
            }

            let mut left = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(8.))
                .min_w(px(0.))
                .child(icon_svg("gauge", px(16.), theme.accent_text))
                .child(
                    div()
                        .text_size(px(14.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .truncate()
                        .child(SharedString::from(active.display_name.clone())),
                )
                .child(placement_badge(theme, live_status, false));
            if let Some(src_badge) = memory_source_badge(theme, Some(&active.breakdown.source)) {
                left = left.child(src_badge);
            }
            left = left
                .child(badge(theme, active.runtime_tag.clone()).font_family(mono_font()))
                .child(
                    div()
                        .text_size(px(11.))
                        .font_family(mono_font())
                        .text_color(theme.label_tertiary)
                        .child(SharedString::from(cfg_summary)),
                );

            let mut right = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(10.))
                .text_size(px(12.))
                .font_family(mono_font())
                .child(
                    div()
                        .text_color(theme.signal_green)
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(format!(
                            "VRAM {}",
                            format_mib(pt.total_gpu)
                        ))),
                )
                .child(
                    div()
                        .text_color(theme.signal_amber)
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(format!(
                            "RAM {}",
                            format_mib(pt.total_cpu)
                        ))),
                );
            if let Some(offloaded) = active.placement.offloaded_layers {
                let total = active
                    .placement
                    .total_layers
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "?".to_string());
                right = right.child(
                    div()
                        .text_color(theme.label_secondary)
                        .child(SharedString::from(format!("Layers {offloaded}/{total}"))),
                );
            }
            if let Some(moe_cpu) = active.placement.cpu_moe_layers {
                right = right.child(
                    div()
                        .text_color(theme.signal_purple)
                        .child(SharedString::from(format!("MoE CPU: {moe_cpu}L"))),
                );
            }
            if let Some(lm) = &self.live_metrics {
                right = right.child(
                    badge(
                        theme,
                        format!("Slots {}/{}", lm.slots_processing, lm.slots_total),
                    )
                    .text_size(px(11.)),
                );
                if let Some(kv_ratio) = lm.kv_cache_usage_ratio {
                    right = right.child(
                        badge_teal(theme, format!("KV {}%", (kv_ratio * 100.0).round() as u32))
                            .text_size(px(11.)),
                    );
                }
                if let Some(deferred) = lm.requests_deferred
                    && deferred > 0
                {
                    right = right
                        .child(badge_amber(theme, format!("Queue {deferred}")).text_size(px(11.)));
                }
            }

            let mut inspector = card(theme)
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
                        .child(left)
                        .child(right),
                )
                .child(placement_bar(
                    theme,
                    &active.placement,
                    Some(&active.breakdown),
                ));

            let live_spillover = pt.total_gpu > 0.0
                && (active.placement.wddm_shared_spillover_detected
                    || self
                        .telemetry
                        .as_ref()
                        .is_some_and(|t| t.wddm_spillover_warning));
            if live_spillover {
                let shared_bytes = self
                    .telemetry
                    .as_ref()
                    .map(|t| t.shared_gpu_mem_used_bytes)
                    .unwrap_or(0);
                inspector = inspector.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .rounded(px(8.))
                        .bg(theme.signal_red_soft)
                        .border_1()
                        .border_color(theme.signal_red_border)
                        .px(px(12.))
                        .py(px(8.))
                        .text_size(px(12.))
                        .text_color(theme.signal_red)
                        .child(icon_svg("alert-triangle", px(15.), theme.signal_red))
                        .child(SharedString::from(format!(
                            "Windows WDDM Shared Memory Spillover Detected ({} shared GPU memory in use). Reduce context length, quantize KV cache (Q8_0/Q4_0), disable Vision if unused, or offload MoE experts explicitly via --n-cpu-moe.",
                            format_bytes(shared_bytes)
                        ))),
                );
            }

            return inspector;
        }

        let open_handle = cx.entity();
        card(theme)
            .p(px(20.))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(16.))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(14.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("No Model Loaded — Memory Placement & Speed Inspector Ready"),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(theme.label_secondary)
                            .child("Load any GGUF or Basalt model to inspect exact GPU VRAM vs System RAM component breakdown and measure TTFT, prompt eval (pp), and generation (tg) speeds."),
                    ),
            )
            .child(
                btn_primary(theme, "bench-quick-load", "Load a Model (⌃L)", false)
                    .flex_shrink_0()
                    .on_click(move |_, _window, cx| {
                        open_handle.update(cx, |_, cx| {
                            cx.emit(BenchmarkViewEvent::OpenQuickLoad);
                        });
                    }),
            )
    }

    fn render_quick_tab(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let target_id = self.target_model_id();

        let mut preset_pills = div().flex().flex_wrap().gap(px(6.));
        for preset in PROMPT_PRESETS {
            let active = self.prompt_preset == preset;
            let pick_handle = this.clone();
            preset_pills = preset_pills.child(
                div()
                    .id(SharedString::from(format!("bench-preset-{preset}")))
                    .h(px(28.))
                    .px(px(10.))
                    .rounded(px(8.))
                    .border_1()
                    .text_size(px(12.))
                    .font_weight(if active {
                        FontWeight::MEDIUM
                    } else {
                        FontWeight::NORMAL
                    })
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .bg(if active {
                        theme.accent_soft
                    } else {
                        theme.bg_control
                    })
                    .border_color(if active {
                        theme.accent_border
                    } else {
                        theme.border_hairline
                    })
                    .text_color(if active {
                        theme.accent_text
                    } else {
                        theme.label_secondary
                    })
                    .hover(|s| s.text_color(theme.label_primary))
                    .child(preset)
                    .on_click(move |_, _window, cx| {
                        pick_handle.update(cx, |view, cx| {
                            view.prompt_preset = preset.to_string();
                            cx.notify();
                        });
                    }),
            );
        }

        let run_label = if self.running_quick {
            format!("Running ({} tok)…", self.stream_tokens)
        } else {
            "Run Speed Test".to_string()
        };
        let run_handle = this.clone();
        let controls_right = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .text_color(theme.label_secondary)
                    .child("Max tokens")
                    .child(styled_input_mono(&self.max_tokens_input, theme).w(px(80.))),
            )
            .child(
                primary_icon_btn(
                    theme,
                    "bench-run-quick",
                    if self.running_quick {
                        "loader-2"
                    } else {
                        "play"
                    },
                    run_label,
                    target_id.is_none() || self.running_quick,
                )
                .px(px(16.))
                .on_click(move |_, _window, cx| {
                    run_handle.update(cx, |view, cx| view.run_quick_benchmark(cx));
                }),
            );

        let mut controls_card = card(theme).p(px(16.)).flex().flex_col().gap(px(12.)).child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(preset_pills)
                .child(controls_right),
        );

        if self.prompt_preset == "Custom" {
            controls_card = controls_card.child(
                styled_textarea(&self.custom_prompt_input, theme).bg(theme.bg_surface_inset),
            );
        }
        if let Some(err) = &self.quick_error {
            controls_card = controls_card.child(
                div()
                    .rounded(px(8.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .px(px(12.))
                    .py(px(8.))
                    .text_size(px(12.))
                    .text_color(theme.signal_red)
                    .child(SharedString::from(err.clone())),
            );
        }

        let mut tab = div().flex().flex_col().gap(px(16.)).child(controls_card);

        if let Some(res) = &self.quick_result {
            tab = tab.child(
                div()
                    .grid()
                    .grid_cols(5)
                    .gap(px(12.))
                    .child(kpi_card(
                        theme,
                        "Generation (tg)",
                        format!("{:.1}", res.record.generation_tok_s),
                        "tok/s",
                        theme.signal_green,
                    ))
                    .child(kpi_card(
                        theme,
                        "Prompt Eval (pp)",
                        format!("{:.1}", res.record.prompt_eval_tok_s),
                        "tok/s",
                        theme.signal_teal,
                    ))
                    .child(kpi_card(
                        theme,
                        "Time to First Token",
                        format!("{:.0}", res.record.ttft_ms),
                        "ms",
                        theme.accent_text,
                    ))
                    .child(kpi_card(
                        theme,
                        "Tokens (Reason / Out)",
                        format!(
                            "{} / {}",
                            res.record.reasoning_tokens, res.record.output_tokens
                        ),
                        format!("pp {}", res.record.prompt_tokens),
                        theme.signal_purple,
                    ))
                    .child(kpi_card(
                        theme,
                        "Peak VRAM / RAM",
                        format_mib(res.record.peak_vram_mib),
                        format!("RAM {}", format_mib(res.record.peak_ram_mib)),
                        theme.signal_amber,
                    )),
            );
        }

        if !self.stream_reasoning.is_empty() || !self.stream_output.is_empty() || self.running_quick
        {
            let mut preview_stack = div().flex().flex_col().gap(px(12.));

            if !self.stream_reasoning.is_empty() {
                let think_handle = this.clone();
                let mut think_box = div()
                    .rounded(px(12.))
                    .bg(theme.signal_purple_soft)
                    .border_1()
                    .border_color(theme.signal_purple_border)
                    .overflow_hidden()
                    .child(
                        div()
                            .id("bench-toggle-thinking")
                            .px(px(16.))
                            .py(px(10.))
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(12.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.signal_purple)
                            .cursor_pointer()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(icon_svg("brain", px(14.), theme.signal_purple))
                                    .child("Reasoning / Thinking Stream"),
                            )
                            .child(icon_svg(
                                if self.show_thinking {
                                    "chevron-down"
                                } else {
                                    "chevron-right"
                                },
                                px(15.),
                                theme.signal_purple,
                            ))
                            .on_click(move |_, _window, cx| {
                                think_handle.update(cx, |view, cx| {
                                    view.show_thinking = !view.show_thinking;
                                    cx.notify();
                                });
                            }),
                    );
                if self.show_thinking {
                    think_box = think_box.child(
                        div()
                            .id("bench-thinking-body")
                            .px(px(16.))
                            .pb(px(12.))
                            .max_h(px(256.))
                            .overflow_y_scroll()
                            .text_size(px(12.))
                            .font_family(mono_font())
                            .text_color(theme.label_primary)
                            .child(SharedString::from(self.stream_reasoning.clone())),
                    );
                }
                preview_stack = preview_stack.child(think_box);
            }

            let mut out_header = div()
                .flex()
                .items_center()
                .justify_between()
                .text_size(px(12.))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child("Model Output Preview");
            if let Some(res) = &self.quick_result {
                out_header = out_header.child(
                    div()
                        .text_size(px(11.))
                        .font_family(mono_font())
                        .text_color(theme.label_tertiary)
                        .child(SharedString::from(format!(
                            "Total {:.2}s",
                            res.total_duration_ms / 1000.0
                        ))),
                );
            }

            let output_body = if !self.stream_output.is_empty() {
                div().w_full().min_w(px(0.)).child(markdown_view(
                    "bench-quick-output-md",
                    self.stream_output.clone(),
                ))
            } else {
                div()
                    .text_size(px(13.))
                    .text_color(theme.label_tertiary)
                    .child(if self.running_quick {
                        "Waiting for first token…"
                    } else {
                        ""
                    })
            };

            preview_stack = preview_stack.child(
                card(theme)
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(out_header)
                    .child(
                        div()
                            .id("bench-output-scroll")
                            .max_h(px(340.))
                            .overflow_y_scroll()
                            .child(output_body),
                    ),
            );

            tab = tab.child(preview_stack);
        }

        tab
    }

    fn render_history_tab(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let mut container = div().flex().flex_col().gap(px(12.));
        if let Some(err) = &self.history_error {
            container = container.child(
                div()
                    .rounded(px(8.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .px(px(12.))
                    .py(px(8.))
                    .text_size(px(12.))
                    .text_color(theme.signal_red)
                    .child(SharedString::from(err.clone())),
            );
        }

        if self.history.is_empty() {
            return container.child(
                card(theme)
                    .py(px(56.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.))
                    .text_size(px(12.))
                    .text_color(theme.label_tertiary)
                    .child(icon_svg("activity", px(30.), theme.label_quaternary))
                    .child("No saved benchmark runs yet. Run a Quick Speed Test to build your comparison history."),
            );
        }

        let max_tg = self
            .history
            .iter()
            .map(|h| h.generation_tok_s)
            .fold(1.0_f64, f64::max);

        let header = div()
            .flex()
            .items_center()
            .gap(px(10.))
            .px(px(14.))
            .py(px(10.))
            .bg(theme.bg_surface_inset)
            .border_b_1()
            .border_color(theme.border_hairline)
            .text_size(px(11.))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(theme.label_secondary)
            .child(div().flex_1().min_w(px(180.)).child("Model / Preset"))
            .child(div().w(px(110.)).flex_shrink_0().child("Runtime"))
            .child(div().w(px(120.)).flex_shrink_0().child("Placement"))
            .child(div().w(px(68.)).flex_shrink_0().text_right().child("TTFT"))
            .child(
                div()
                    .w(px(68.))
                    .flex_shrink_0()
                    .text_right()
                    .child("pp tok/s"),
            )
            .child(div().w(px(164.)).flex_shrink_0().child("tg tok/s"))
            .child(
                div()
                    .w(px(128.))
                    .flex_shrink_0()
                    .text_right()
                    .child("VRAM / RAM"),
            )
            .child(div().w(px(32.)).flex_shrink_0());

        let this = cx.entity();
        let mut body = div().flex().flex_col();
        for (idx, run) in self.history.iter().enumerate() {
            let status = history_row_placement_status(run);
            let frac = (run.generation_tok_s / max_tg).clamp(0.0, 1.0) as f32;
            let del_id = run.id.clone();
            let del_handle = this.clone();

            let mut row = div()
                .flex()
                .items_center()
                .gap(px(10.))
                .px(px(14.))
                .py(px(10.))
                .text_size(px(12.))
                .hover(|s| s.bg(theme.bg_control))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(180.))
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.label_primary)
                                .truncate()
                                .child(SharedString::from(run.model_id.clone())),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.label_tertiary)
                                .truncate()
                                .child(SharedString::from(format!(
                                    "{} · {}",
                                    run.prompt_preset,
                                    format_timestamp(&run.created_at)
                                ))),
                        ),
                )
                .child(
                    div()
                        .w(px(110.))
                        .flex_shrink_0()
                        .font_family(mono_font())
                        .text_color(theme.label_secondary)
                        .truncate()
                        .child(SharedString::from(run.runtime_tag.clone())),
                )
                .child(
                    div()
                        .w(px(120.))
                        .flex_shrink_0()
                        .flex()
                        .child(placement_badge(theme, status, true)),
                )
                .child(
                    div()
                        .w(px(68.))
                        .flex_shrink_0()
                        .text_right()
                        .font_family(mono_font())
                        .text_color(theme.label_primary)
                        .child(SharedString::from(format!("{:.0} ms", run.ttft_ms))),
                )
                .child(
                    div()
                        .w(px(68.))
                        .flex_shrink_0()
                        .text_right()
                        .font_family(mono_font())
                        .text_color(theme.signal_teal)
                        .child(SharedString::from(format!("{:.1}", run.prompt_eval_tok_s))),
                )
                .child(
                    div()
                        .w(px(164.))
                        .flex_shrink_0()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(
                            div()
                                .flex_1()
                                .h(px(8.))
                                .rounded_full()
                                .bg(theme.bg_control)
                                .overflow_hidden()
                                .child(
                                    div()
                                        .h_full()
                                        .w(Length::Definite(DefiniteLength::Fraction(frac)))
                                        .rounded_full()
                                        .bg(theme.signal_green_fill),
                                ),
                        )
                        .child(
                            div()
                                .w(px(52.))
                                .text_right()
                                .font_family(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.signal_green)
                                .child(SharedString::from(format!("{:.1}", run.generation_tok_s))),
                        ),
                )
                .child(
                    div()
                        .w(px(128.))
                        .flex_shrink_0()
                        .text_right()
                        .font_family(mono_font())
                        .text_size(px(11.))
                        .text_color(theme.label_secondary)
                        .child(SharedString::from(format!(
                            "{} / {}",
                            format_mib(run.peak_vram_mib),
                            format_mib(run.peak_ram_mib)
                        ))),
                )
                .child(
                    div().w(px(32.)).flex_shrink_0().flex().justify_end().child(
                        btn_ghost(
                            theme,
                            SharedString::from(format!("bench-del-run-{}", run.id)),
                        )
                        .size(px(28.))
                        .child(icon_svg("trash-2", px(14.), theme.label_secondary))
                        .on_click(move |_, _window, cx| {
                            let id = del_id.clone();
                            del_handle.update(cx, |view, cx| view.delete_history_run(id, cx));
                        }),
                    ),
                );

            if idx > 0 {
                row = row.border_t_1().border_color(theme.border_hairline);
            }
            body = body.child(row);
        }

        container.child(
            card(theme).overflow_hidden().child(
                div()
                    .id("bench-history-scroll")
                    .overflow_x_scroll()
                    .child(div().min_w(px(900.)).child(header).child(body)),
            ),
        )
    }
}

impl Render for BenchmarkView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());
        let this = cx.entity();

        let actions = if self.sub_tab == SubTab::History && !self.history.is_empty() {
            let csv_handle = this.clone();
            let json_handle = this.clone();
            Some(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        secondary_icon_btn(&theme, "bench-export-csv", "download", "CSV").on_click(
                            move |_, _window, cx| {
                                csv_handle.update(cx, |view, cx| view.export_csv(cx));
                            },
                        ),
                    )
                    .child(
                        secondary_icon_btn(&theme, "bench-export-json", "download", "JSON")
                            .on_click(move |_, _window, cx| {
                                json_handle.update(cx, |view, cx| view.export_json(cx));
                            }),
                    ),
            )
        } else {
            None
        };

        let header = page_header(
            &theme,
            "gauge",
            "Benchmark & Placement",
            Some(
                "Inspect VRAM vs. RAM allocation and measure TTFT, prompt eval (pp), and generation (tg) throughput.",
            ),
            None,
            actions,
        );

        let placement_strip = div()
            .px(px(24.))
            .py(px(16.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_canvas)
            .flex_shrink_0()
            .child(self.render_placement_banner(&theme, cx));

        let tabs = [
            (SubTab::Quick, "bench-tab-quick", "Quick Speed Test", "zap"),
            (
                SubTab::Playground,
                "bench-tab-playground",
                "API Playground",
                "message-square-code",
            ),
            (
                SubTab::Matrix,
                "bench-tab-matrix",
                "Matrix (llama / basalt / strata)",
                "bar-chart-3",
            ),
            (SubTab::History, "bench-tab-history", "History", "history"),
        ];
        let mut seg = segmented_bar(&theme);
        for (tab_kind, id, label, icon_name) in tabs {
            let active = self.sub_tab == tab_kind;
            let text_label = if tab_kind == SubTab::History {
                format!("History & Compare ({})", self.history.len())
            } else {
                label.to_string()
            };
            let icon_color = if active {
                theme.label_primary
            } else {
                theme.label_secondary
            };
            let click_handle = this.clone();
            seg = seg.child(
                segmented_item(&theme, id, text_label, active)
                    .child(icon_svg(icon_name, px(13.), icon_color))
                    .on_click(move |_, _window, cx| {
                        click_handle.update(cx, |view, cx| {
                            view.sub_tab = tab_kind;
                            if tab_kind == SubTab::History {
                                view.reload_history(cx);
                            }
                            cx.notify();
                        });
                    }),
            );
        }

        let sub_tab_bar = div()
            .px(px(24.))
            .py(px(10.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_canvas)
            .flex()
            .items_center()
            .justify_between()
            .flex_shrink_0()
            .child(seg);

        let body_content = match self.sub_tab {
            SubTab::Quick => self.render_quick_tab(&theme, cx),
            SubTab::Playground => div().child(self.playground_tab.clone()),
            SubTab::Matrix => div().child(self.matrix_tab.clone()),
            SubTab::History => self.render_history_tab(&theme, cx),
        };

        div()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.bg_canvas)
            .child(header)
            .child(placement_strip)
            .child(sub_tab_bar)
            .child(
                div()
                    .id("bench-body-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(24.))
                    .child(body_content),
            )
    }
}

fn kpi_card(
    theme: &BibuTheme,
    label: &str,
    value: impl Into<SharedString>,
    unit: impl Into<SharedString>,
    accent: Hsla,
) -> Div {
    card(theme)
        .p(px(14.))
        .flex()
        .flex_col()
        .gap(px(3.))
        .child(
            div()
                .text_size(px(11.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.label_secondary)
                .child(SharedString::from(label.to_string())),
        )
        .child(
            div()
                .text_size(px(22.))
                .font_weight(FontWeight::BOLD)
                .font_family(mono_font())
                .text_color(accent)
                .child(value.into()),
        )
        .child(
            div()
                .text_size(px(11.))
                .font_family(mono_font())
                .text_color(theme.label_tertiary)
                .child(unit.into()),
        )
}

fn history_row_placement_status(run: &BenchmarkRunRecord) -> PlacementStatus {
    let t = placement_totals(&run.placement, None);
    if t.total_gpu == 0.0 && t.total_cpu == 0.0 {
        PlacementStatus::Unknown
    } else if t.total_gpu == 0.0 {
        PlacementStatus::CpuOnly
    } else if t.cpu_model > 1.0 || t.cpu_kv > 1.0 {
        PlacementStatus::HybridGpuCpu
    } else if run.placement.wddm_shared_spillover_detected {
        PlacementStatus::GpuSpilloverWarning
    } else {
        PlacementStatus::GpuOnly
    }
}

fn format_timestamp(rfc3339: &str) -> String {
    rfc3339.replace('T', " ").trim_end_matches('Z').to_string()
}

fn primary_icon_btn(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let btn = div()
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
        btn.opacity(0.45).cursor_not_allowed()
    } else {
        btn.hover(|s| s.bg(theme.accent_hover))
    }
}

fn secondary_icon_btn(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
) -> Stateful<Div> {
    div()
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
        .child(icon_svg(icon_name, px(13.), theme.label_primary))
        .child(label.into())
        .hover(|s| {
            s.bg(theme.bg_control_hover)
                .border_color(theme.border_strong)
        })
}
