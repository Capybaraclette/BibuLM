//! The right-hand inspector panel, ported 1:1 from `ui/src/components/InspectorPanel.tsx`.
//!
//! All controls are built from the shared [`crate::components::widgets`] helpers and
//! [`crate::components::primitives`], styled through [`BibuTheme`]. Widget state lives in
//! `gpui-component` entities; every mutation emits an [`InspectorEvent`] for the host view.

use std::sync::Arc;
use std::time::Duration;

use gpui::{
    Context, Div, Entity, EventEmitter, FontWeight, InteractiveElement, IntoElement, ParentElement,
    Render, SharedString, StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};
use gpui_component::input::{InputEvent, InputState, TextareaState};
use gpui_component::slider::{SliderEvent, SliderState};

use bibulm_core::{NamedPresetRecord, ReasoningEffort, SamplingParams};

use crate::backend::AppState;
use crate::backend::service_core;
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, btn_ghost, btn_primary, btn_secondary, icon_svg, toggle_switch,
};
use crate::components::widgets::{
    input_value, mono_font, new_input, new_slider, new_textarea, select_dropdown_panel,
    select_option_row, select_trigger, set_input_value, set_slider_value, set_textarea_value,
    styled_input_sm, styled_slider, styled_textarea, styled_textarea_mono, textarea_value,
};
use crate::theme::BibuTheme;

/// Events emitted by [`InspectorPanel`] to its host view.
#[derive(Debug, Clone)]
pub enum InspectorEvent {
    /// Sampling parameters were edited in the panel.
    Changed(SamplingParams),
    /// The user clicked *Save Defaults* and wants `sampling` persisted as defaults.
    PersistDefaults(SamplingParams),
    /// The reasoning-effort segmented control changed.
    ReasoningEffortChanged(ReasoningEffort),
}

impl EventEmitter<InspectorEvent> for InspectorPanel {}

/// The TSX `reasoningEffort` option list, in display order (TSX lines 201).
const REASONING_LEVELS: [ReasoningEffort; 8] = [
    ReasoningEffort::Default,
    ReasoningEffort::Off,
    ReasoningEffort::Minimal,
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
    ReasoningEffort::Max,
];

/// Display labels for the reasoning-effort grid (`capitalize` in CSS; gpui 0.3 has no
/// `text-transform`, so labels are pre-capitalized).
fn reasoning_label(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Default => "Default",
        ReasoningEffort::Off => "Off",
        ReasoningEffort::Minimal => "Minimal",
        ReasoningEffort::Low => "Low",
        ReasoningEffort::Medium => "Medium",
        ReasoningEffort::High => "High",
        ReasoningEffort::XHigh => "XHigh",
        ReasoningEffort::Max => "Max",
    }
}

/// The `InspectorPanel` component (TSX lines 27-412): preset management, system prompt,
/// reasoning effort, generation settings, sampling controls, and structured output.
pub struct InspectorPanel {
    state: Arc<AppState>,
    /// Working copy of the TSX `sampling` prop; mutated in place and emitted on change.
    sampling: SamplingParams,
    /// Current `reasoningEffort` prop value (drives the active-button highlight).
    reasoning_effort: ReasoningEffort,

    // -- Preset section state -------------------------------------------------
    presets: Vec<NamedPresetRecord>,
    /// `selectedPresetId` — empty string means "Custom / Active Parameters".
    selected_preset_id: String,
    /// `showSaveInput` — toggles the inline "Save Preset As…" row.
    show_save_input: bool,
    /// Inline preset-name field (`savingName`).
    preset_name_input: Entity<InputState>,

    // -- Prompt / schema textareas --------------------------------------------
    system_prompt: Entity<TextareaState>,
    json_schema: Entity<TextareaState>,

    // -- Generation widgets ----------------------------------------------------
    max_tokens_input: Entity<InputState>,
    stop_draft_input: Entity<InputState>,

    // -- Sampling widgets (slider + numeric input pairs) ----------------------
    temperature_slider: Entity<SliderState>,
    temperature_input: Entity<InputState>,
    top_p_slider: Entity<SliderState>,
    top_p_input: Entity<InputState>,
    min_p_slider: Entity<SliderState>,
    min_p_input: Entity<InputState>,
    repeat_penalty_slider: Entity<SliderState>,
    repeat_penalty_input: Entity<InputState>,
    presence_penalty_slider: Entity<SliderState>,
    presence_penalty_input: Entity<InputState>,
    frequency_penalty_slider: Entity<SliderState>,
    frequency_penalty_input: Entity<InputState>,
    dry_multiplier_slider: Entity<SliderState>,
    dry_multiplier_input: Entity<InputState>,
    xtc_probability_slider: Entity<SliderState>,
    xtc_probability_input: Entity<InputState>,
    top_k_input: Entity<InputState>,

    // -- UI toggles -------------------------------------------------------------
    /// `showAdvancedSamplers`
    show_advanced_samplers: bool,
    /// `savedFlash` — "Saved" confirmation that reverts after 1.5 s.
    saved_flash: bool,
    /// Preset dropdown open state (the TSX uses a native `<select>`; gpui 0.3 has no
    /// native select, so the trigger + floating panel pair stands in for it).
    preset_dropdown_open: bool,
    /// Guards widget syncs against re-emitting change events while values are being
    /// written programmatically (preset load / slider ↔ numeric-input mirroring).
    suppress_widget_events: bool,

    _subscriptions: Vec<Subscription>,
}

impl InspectorPanel {
    /// Builds the panel from the TSX props (`sampling`, `reasoningEffort`) and loads the
    /// saved `sampling` presets (TSX `useEffect(loadPresets, [])`).
    pub fn new(
        state: Arc<AppState>,
        sampling: SamplingParams,
        reasoning_effort: ReasoningEffort,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        // Mirrors `loadPresets()` on mount; errors are ignored like the TSX catch.
        let presets = service_core::list_named_presets(&state, Some("sampling".to_string()))
            .unwrap_or_default();

        let system_prompt = new_textarea(
            window,
            cx,
            3,
            "Optional benchmark or default system prompt…",
        );
        set_textarea_value(&system_prompt, sampling.system_prompt.clone(), window, cx);

        let json_schema = new_textarea(window, cx, 4, "{\"type\":\"object\",\"properties\":{...}}");
        if let Some(schema) = &sampling.json_schema {
            set_textarea_value(&json_schema, schema.clone(), window, cx);
        }

        let preset_name_input = new_input(window, cx, "Preset name…");
        let stop_draft_input = new_input(window, cx, "Enter a string and press Enter");

        let max_tokens_input = new_input(window, cx, "");
        set_input_value(
            &max_tokens_input,
            (sampling.max_tokens.unwrap_or(1024)).to_string(),
            window,
            cx,
        );
        let top_k_input = new_input(window, cx, "");
        set_input_value(
            &top_k_input,
            (sampling.top_k.unwrap_or(40)).to_string(),
            window,
            cx,
        );

        // SliderRow widgets: TSX defaults — temperature ?? 0.7, top_p ?? 0.95,
        // min_p ?? 0.05, repeat_penalty ?? 1.05, penalties ?? 0, dry ?? 0, xtc ?? 0.
        let temperature_slider =
            new_slider(cx, 0.0, 2.0, 0.05, sampling.temperature.unwrap_or(0.7));
        let temperature_input = new_input(window, cx, "");
        set_input_value(
            &temperature_input,
            fmt_number(sampling.temperature.unwrap_or(0.7)),
            window,
            cx,
        );
        let top_p_slider = new_slider(cx, 0.0, 1.0, 0.01, sampling.top_p.unwrap_or(0.95));
        let top_p_input = new_input(window, cx, "");
        set_input_value(
            &top_p_input,
            fmt_number(sampling.top_p.unwrap_or(0.95)),
            window,
            cx,
        );
        let min_p_slider = new_slider(cx, 0.0, 1.0, 0.01, sampling.min_p.unwrap_or(0.05));
        let min_p_input = new_input(window, cx, "");
        set_input_value(
            &min_p_input,
            fmt_number(sampling.min_p.unwrap_or(0.05)),
            window,
            cx,
        );
        let repeat_penalty_slider =
            new_slider(cx, 1.0, 2.0, 0.01, sampling.repeat_penalty.unwrap_or(1.05));
        let repeat_penalty_input = new_input(window, cx, "");
        set_input_value(
            &repeat_penalty_input,
            fmt_number(sampling.repeat_penalty.unwrap_or(1.05)),
            window,
            cx,
        );
        let presence_penalty_slider = new_slider(
            cx,
            -2.0,
            2.0,
            0.05,
            sampling.presence_penalty.unwrap_or(0.0),
        );
        let presence_penalty_input = new_input(window, cx, "");
        set_input_value(
            &presence_penalty_input,
            fmt_number(sampling.presence_penalty.unwrap_or(0.0)),
            window,
            cx,
        );
        let frequency_penalty_slider = new_slider(
            cx,
            -2.0,
            2.0,
            0.05,
            sampling.frequency_penalty.unwrap_or(0.0),
        );
        let frequency_penalty_input = new_input(window, cx, "");
        set_input_value(
            &frequency_penalty_input,
            fmt_number(sampling.frequency_penalty.unwrap_or(0.0)),
            window,
            cx,
        );
        let dry_multiplier_slider =
            new_slider(cx, 0.0, 2.0, 0.05, sampling.dry_multiplier.unwrap_or(0.0));
        let dry_multiplier_input = new_input(window, cx, "");
        set_input_value(
            &dry_multiplier_input,
            fmt_number(sampling.dry_multiplier.unwrap_or(0.0)),
            window,
            cx,
        );
        let xtc_probability_slider =
            new_slider(cx, 0.0, 1.0, 0.05, sampling.xtc_probability.unwrap_or(0.0));
        let xtc_probability_input = new_input(window, cx, "");
        set_input_value(
            &xtc_probability_input,
            fmt_number(sampling.xtc_probability.unwrap_or(0.0)),
            window,
            cx,
        );

        let mut panel = Self {
            state,
            sampling,
            reasoning_effort,
            presets,
            selected_preset_id: String::new(),
            show_save_input: false,
            preset_name_input,
            system_prompt,
            json_schema,
            max_tokens_input,
            stop_draft_input,
            temperature_slider,
            temperature_input,
            top_p_slider,
            top_p_input,
            min_p_slider,
            min_p_input,
            repeat_penalty_slider,
            repeat_penalty_input,
            presence_penalty_slider,
            presence_penalty_input,
            frequency_penalty_slider,
            frequency_penalty_input,
            dry_multiplier_slider,
            dry_multiplier_input,
            xtc_probability_slider,
            xtc_probability_input,
            top_k_input,
            show_advanced_samplers: false,
            saved_flash: false,
            preset_dropdown_open: false,
            suppress_widget_events: false,
            _subscriptions: Vec::new(),
        };
        panel.observe_widgets(window, cx);
        panel
    }
}

impl InspectorPanel {
    /// TSX `update(patch)`: mutate the working copy, refresh the panel, and notify the host.
    fn update(&mut self, patch: impl FnOnce(&mut SamplingParams), cx: &mut Context<Self>) {
        patch(&mut self.sampling);
        self.emit_changed(cx);
        cx.notify();
    }

    /// Emit [`InspectorEvent::Changed`] with the current working copy.
    fn emit_changed(&self, cx: &mut Context<Self>) {
        cx.emit(InspectorEvent::Changed(self.sampling.clone()));
    }

    // -- Preset management (TSX lines 42-87) ----------------------------------

    /// `loadPresets()` — re-read the saved `sampling` presets; errors are ignored.
    fn reload_presets(&mut self) {
        self.presets = service_core::list_named_presets(&self.state, Some("sampling".to_string()))
            .unwrap_or_default();
    }

    /// `handleSaveNamedPreset()` — persist the working copy under a new name.
    fn save_preset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let name = input_value(&self.preset_name_input, cx).trim().to_string();
        if name.is_empty() {
            return;
        }
        let payload = serde_json::to_string(&self.sampling).unwrap_or_default();
        if let Ok(saved) = service_core::save_named_preset(
            &self.state,
            None,
            name,
            "sampling".to_string(),
            payload,
        ) {
            set_input_value(&self.preset_name_input, "", window, cx);
            self.show_save_input = false;
            self.selected_preset_id = saved.id;
            self.reload_presets();
            cx.notify();
        }
    }

    /// `handleSelectPreset()` — apply a preset's parsed payload over the working copy.
    fn select_preset(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.selected_preset_id = id.to_string();
        if let Some(found) = self.presets.iter().find(|p| p.id == id) {
            // The TSX merges `{...sampling, ...parsed}`; payloads are full serializations of
            // `SamplingParams` (which carries `#[serde(default)]`), so replacing is equivalent.
            if let Ok(parsed) = serde_json::from_str::<SamplingParams>(&found.payload_json) {
                self.sampling = parsed;
                self.sync_widgets_from_sampling(window, cx);
                self.emit_changed(cx);
            }
        }
        cx.notify();
    }

    /// `handleDeletePreset()` — remove the selected preset (no-op without a selection).
    fn delete_preset(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_preset_id.is_empty() {
            return;
        }
        let _ = service_core::delete_named_preset(&self.state, self.selected_preset_id.clone());
        self.selected_preset_id = String::new();
        self.reload_presets();
        cx.notify();
    }

    /// `handleSaveDefaults()` — persist defaults and flash the "Saved" confirmation for 1.5 s.
    fn save_defaults(&mut self, cx: &mut Context<Self>) {
        cx.emit(InspectorEvent::PersistDefaults(self.sampling.clone()));
        self.saved_flash = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1500))
                .await;
            let _ = this.update(cx, |panel, cx| {
                panel.saved_flash = false;
                cx.notify();
            });
        })
        .detach();
    }

    // -- Widget mirroring ------------------------------------------------------

    /// Push the working copy into every widget (preset load / programmatic changes), with
    /// event suppression so mirrored writes don't re-emit [`InspectorEvent::Changed`].
    fn sync_widgets_from_sampling(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.suppress_widget_events = true;
        set_textarea_value(
            &self.system_prompt,
            self.sampling.system_prompt.clone(),
            window,
            cx,
        );
        set_textarea_value(
            &self.json_schema,
            self.sampling.json_schema.clone().unwrap_or_default(),
            window,
            cx,
        );
        set_input_value(
            &self.max_tokens_input,
            self.sampling.max_tokens.unwrap_or(1024).to_string(),
            window,
            cx,
        );
        set_input_value(&self.stop_draft_input, "", window, cx);
        set_input_value(
            &self.top_k_input,
            self.sampling.top_k.unwrap_or(40).to_string(),
            window,
            cx,
        );

        for (slider, input, value) in [
            (
                &self.temperature_slider,
                &self.temperature_input,
                self.sampling.temperature.unwrap_or(0.7),
            ),
            (
                &self.top_p_slider,
                &self.top_p_input,
                self.sampling.top_p.unwrap_or(0.95),
            ),
            (
                &self.min_p_slider,
                &self.min_p_input,
                self.sampling.min_p.unwrap_or(0.05),
            ),
            (
                &self.repeat_penalty_slider,
                &self.repeat_penalty_input,
                self.sampling.repeat_penalty.unwrap_or(1.05),
            ),
            (
                &self.presence_penalty_slider,
                &self.presence_penalty_input,
                self.sampling.presence_penalty.unwrap_or(0.0),
            ),
            (
                &self.frequency_penalty_slider,
                &self.frequency_penalty_input,
                self.sampling.frequency_penalty.unwrap_or(0.0),
            ),
            (
                &self.dry_multiplier_slider,
                &self.dry_multiplier_input,
                self.sampling.dry_multiplier.unwrap_or(0.0),
            ),
            (
                &self.xtc_probability_slider,
                &self.xtc_probability_input,
                self.sampling.xtc_probability.unwrap_or(0.0),
            ),
        ] {
            set_slider_value(slider, value, window, cx);
            set_input_value(input, fmt_number(value), window, cx);
        }
        self.suppress_widget_events = false;
    }

    /// Mirror a slider change into its paired numeric input (TSX `SliderRow` shows both).
    fn sync_input_from_slider(
        &mut self,
        input: &Entity<InputState>,
        value: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.suppress_widget_events = true;
        set_input_value(input, fmt_number(value), window, cx);
        self.suppress_widget_events = false;
    }

    /// Mirror a numeric-input change into its paired slider.
    fn sync_slider_from_input(
        &mut self,
        slider: &Entity<SliderState>,
        value: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.suppress_widget_events = true;
        set_slider_value(slider, value, window, cx);
        self.suppress_widget_events = false;
    }

    /// Subscribe every widget so user edits mutate the working copy and emit events.
    fn observe_widgets(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // System prompt textarea → `sampling.system_prompt` (TSX line 188).
        self._subscriptions.push(cx.subscribe_in(
            &self.system_prompt,
            window,
            |this, _entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    if this.suppress_widget_events {
                        return;
                    }
                    let value = textarea_value(&this.system_prompt, cx);
                    this.sampling.system_prompt = value;
                    this.emit_changed(cx);
                }
            },
        ));

        // JSON schema textarea → `sampling.json_schema` (TSX line 403).
        self._subscriptions.push(cx.subscribe_in(
            &self.json_schema,
            window,
            |this, _entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    if this.suppress_widget_events {
                        return;
                    }
                    let value = textarea_value(&this.json_schema, cx);
                    this.sampling.json_schema = Some(value);
                    this.emit_changed(cx);
                }
            },
        ));

        // Max Tokens numeric input (TSX lines 238-247): clamp to >= 16, default 1024.
        self._subscriptions.push(cx.subscribe_in(
            &self.max_tokens_input,
            window,
            |this, _entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    if this.suppress_widget_events {
                        return;
                    }
                    let text = input_value(&this.max_tokens_input, cx);
                    let parsed: u32 = text.parse().unwrap_or(1024);
                    this.update(|s| s.max_tokens = Some(parsed.max(16)), cx);
                }
            },
        ));

        // Top K numeric input (TSX lines 300-305): default 40.
        self._subscriptions.push(cx.subscribe_in(
            &self.top_k_input,
            window,
            |this, _entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    if this.suppress_widget_events {
                        return;
                    }
                    let text = input_value(&this.top_k_input, cx);
                    let parsed: i32 = text.parse().unwrap_or(40);
                    this.update(|s| s.top_k = Some(parsed), cx);
                }
            },
        ));

        // Stop strings draft (TSX lines 252-263): Enter appends the draft and clears it.
        self._subscriptions.push(cx.subscribe_in(
            &self.stop_draft_input,
            window,
            |this, _entity, event, _window, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    if this.suppress_widget_events {
                        return;
                    }
                    let draft = input_value(&this.stop_draft_input, cx);
                    if !draft.trim().is_empty() {
                        this.update(|s| s.stop_strings.push(draft), cx);
                        set_input_value(&this.stop_draft_input, "", _window, cx);
                    }
                }
            },
        ));

        // SliderRow pairs: slider → sampling + numeric input mirror; input → sampling + slider.
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.temperature_slider,
            &self.temperature_input,
            |s, v| s.temperature = Some(v),
        );
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.top_p_slider,
            &self.top_p_input,
            |s, v| s.top_p = Some(v),
        );
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.repeat_penalty_slider,
            &self.repeat_penalty_input,
            |s, v| s.repeat_penalty = Some(v),
        );
        // Advanced samplers map 0 → None (TSX lines 356-380).
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.presence_penalty_slider,
            &self.presence_penalty_input,
            |s, v| s.presence_penalty = if v == 0.0 { None } else { Some(v) },
        );
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.frequency_penalty_slider,
            &self.frequency_penalty_input,
            |s, v| s.frequency_penalty = if v == 0.0 { None } else { Some(v) },
        );
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.dry_multiplier_slider,
            &self.dry_multiplier_input,
            |s, v| s.dry_multiplier = if v == 0.0 { None } else { Some(v) },
        );
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.xtc_probability_slider,
            &self.xtc_probability_input,
            |s, v| s.xtc_probability = if v == 0.0 { None } else { Some(v) },
        );
        // Min P is a plain slider row (no zero-mapping).
        subscribe_slider_row(
            &mut self._subscriptions,
            cx,
            window,
            &self.min_p_slider,
            &self.min_p_input,
            |s, v| s.min_p = Some(v),
        );

        // Preset name input: Enter saves (TSX line 146).
        self._subscriptions.push(cx.subscribe_in(
            &self.preset_name_input,
            window,
            |this, _entity, event, window, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    if this.suppress_widget_events {
                        return;
                    }
                    this.save_preset(window, cx);
                }
            },
        ));
    }
}

/// Shared sampling mutation for slider rows; an `Arc<dyn Fn>` so it can be cloned into
/// both the slider and input subscription closures (a generic `Fn` cannot be cloned).
type ParamPatch = Arc<dyn Fn(&mut SamplingParams, f32)>;

/// Wire one TSX `SliderRow`: slider ↔ numeric input mirroring plus a sampling mutation.
fn subscribe_slider_row(
    subs: &mut Vec<Subscription>,
    cx: &mut Context<InspectorPanel>,
    window: &mut Window,
    slider: &Entity<SliderState>,
    input: &Entity<InputState>,
    patch: impl Fn(&mut SamplingParams, f32) + 'static,
) {
    // Both closures must be `'static` and each needs its own owned handles; share `patch`
    // through the `ParamPatch` alias.
    let patch: ParamPatch = Arc::new(patch);

    // Slider → sampling + mirror into the paired numeric input.
    let s1 = slider.clone();
    let i1 = input.clone();
    let p1 = Arc::clone(&patch);
    subs.push(
        cx.subscribe_in(&s1, window, move |this, _entity, event, window, cx| {
            if let SliderEvent::Change(val) = event {
                if this.suppress_widget_events {
                    return;
                }
                let value = val.end();
                this.update(|s| p1(s, value), cx);
                this.sync_input_from_slider(&i1, value, window, cx);
            }
        }),
    );

    // Numeric input → sampling + mirror into the paired slider. The subscribed entity's
    // handle arrives as the `entity` argument, so only the paired slider is captured.
    let s2 = slider.clone();
    let input_target = input.clone();
    subs.push(cx.subscribe_in(
        &input_target,
        window,
        move |this, entity, event, window, cx| {
            if let InputEvent::Change = event {
                if this.suppress_widget_events {
                    return;
                }
                let text = input_value(entity, cx);
                let value: f32 = text.parse().unwrap_or(0.0);
                this.update(|s| patch(s, value), cx);
                this.sync_slider_from_input(&s2, value, window, cx);
            }
        },
    ));
}

/// Format a float for the paired numeric input: round to 2 decimals, trim trailing zeros.
fn fmt_number(value: f32) -> String {
    let rounded = (value * 100.0).round() / 100.0;
    let mut text = format!("{rounded}");
    if text.contains('.') {
        text = text.trim_end_matches('0').trim_end_matches('.').to_string();
        if text.is_empty() || text == "-" {
            text = "0".to_string();
        }
    }
    text
}

impl Render for InspectorPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());
        // Self handle so click handlers can mutate the view (TSX owns this state locally).
        let this = cx.entity();

        // -- Header (TSX lines 97-109) ----------------------------------------
        let save_label = if self.saved_flash {
            "Saved"
        } else {
            "Save Defaults"
        };
        let save_handle = this.clone();
        let header = div()
            .px(px(16.))
            .py(px(12.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .child(
                div()
                    .text_size(px(13.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child("Inference Parameters"),
            )
            .child(
                div()
                    .id("inspector-save-defaults")
                    .h(px(28.))
                    .px(px(10.))
                    .rounded(px(8.))
                    .bg(theme.accent_soft)
                    .border_1()
                    .border_color(theme.accent_border)
                    .text_size(px(11.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.accent_text)
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .cursor_pointer()
                    .hover(move |s| s.bg(theme.accent_border))
                    .child(icon_svg("save", px(12.), theme.accent_text)) // w-3 h-3
                    .child(save_label)
                    .on_click(move |_, _window, cx| {
                        save_handle.update(cx, |panel, cx| panel.save_defaults(cx));
                    }),
            );

        // -- Preset section (TSX lines 112-177) --------------------------------
        let preset_label = if self.selected_preset_id.is_empty() {
            "Custom / Active Parameters".to_string()
        } else {
            self.presets
                .iter()
                .find(|p| p.id == self.selected_preset_id)
                .map(|p| p.name.clone())
                .unwrap_or_else(|| "Custom / Active Parameters".to_string())
        };

        let mut preset_section = div()
            .p(px(14.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(8.));

        // Row: "Preset" label + delete button (only when a preset is selected).
        let mut preset_header_row = div().flex().items_center().justify_between().child(
            div()
                .text_size(px(12.))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child("Preset"),
        );
        if !self.selected_preset_id.is_empty() {
            let delete_handle = this.clone();
            preset_header_row = preset_header_row.child(
                btn_ghost(&theme, "inspector-preset-delete")
                    .w(px(28.))
                    .h(px(28.))
                    .child(icon_svg("trash-2", px(14.), theme.label_tertiary)) // w-3.5
                    .hover(move |s| s.text_color(theme.signal_red))
                    .on_click(move |_, _window, cx| {
                        delete_handle.update(cx, |panel, cx| panel.delete_preset(_window, cx));
                    }),
            );
        }
        preset_section = preset_section.child(preset_header_row);

        // Preset selector: trigger + toggleable dropdown panel (TSX native <select>).
        let trigger_handle = this.clone();
        preset_section = preset_section.child(
            select_trigger(&theme, "inspector-preset-select", preset_label).on_click(
                move |_, _window, cx| {
                    trigger_handle.update(cx, |panel, _cx| {
                        panel.preset_dropdown_open = !panel.preset_dropdown_open;
                        _cx.notify();
                    });
                },
            ),
        );
        if self.preset_dropdown_open {
            let mut panel_div = select_dropdown_panel(&theme);
            let custom_handle = this.clone();
            panel_div = panel_div.child(
                select_option_row(
                    &theme,
                    "inspector-preset-option-custom",
                    "Custom / Active Parameters",
                    self.selected_preset_id.is_empty(),
                )
                .on_click(move |_, _window, cx| {
                    custom_handle.update(cx, |panel, cx| panel.select_preset("", _window, cx));
                    custom_handle.update(cx, |panel, _cx| {
                        panel.preset_dropdown_open = false;
                        _cx.notify();
                    });
                }),
            );
            for preset in self.presets.iter() {
                let option_handle = this.clone();
                let preset_id = preset.id.clone();
                panel_div = panel_div.child(
                    select_option_row(
                        &theme,
                        format!("inspector-preset-option-{}", preset.id),
                        preset.name.clone(),
                        preset.id == self.selected_preset_id,
                    )
                    .on_click(move |_, _window, cx| {
                        option_handle.update(cx, |panel, cx| {
                            panel.select_preset(&preset_id, _window, cx);
                            panel.preset_dropdown_open = false;
                            cx.notify();
                        });
                    }),
                );
            }
            preset_section = preset_section.child(panel_div);
        }

        // "Save Preset As…" inline row or trigger button (TSX lines 141-176).
        if self.show_save_input {
            let save_handle = this.clone();
            let cancel_handle = this.clone();
            preset_section = preset_section.child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(styled_input_sm(&self.preset_name_input, &theme).flex_1())
                    .child(
                        btn_primary(&theme, "inspector-preset-save", "Save", false)
                            .h(px(28.))
                            .px(px(10.))
                            .text_size(px(11.))
                            .on_click(move |_, _window, cx| {
                                save_handle.update(cx, |panel, cx| panel.save_preset(_window, cx));
                            }),
                    )
                    .child(
                        btn_ghost(&theme, "inspector-preset-cancel")
                            .w(px(28.))
                            .h(px(28.))
                            .child(icon_svg("x", px(14.), theme.label_tertiary)) // w-3.5
                            .on_click(move |_, _window, cx| {
                                cancel_handle.update(cx, |panel, _cx| {
                                    panel.show_save_input = false;
                                    _cx.notify();
                                });
                            }),
                    ),
            );
        } else {
            let show_handle = this.clone();
            preset_section = preset_section.child(
                btn_secondary(&theme, "inspector-preset-show-save", "", false)
                    .w_full()
                    .h(px(28.))
                    .text_size(px(11.))
                    .child(icon_svg("plus", px(14.), theme.label_primary)) // w-3.5
                    .child("Save Preset As…")
                    .on_click(move |_, _window, cx| {
                        show_handle.update(cx, |panel, _cx| {
                            panel.show_save_input = true;
                            _cx.notify();
                        });
                    }),
            );
        }

        // -- System Prompt section (TSX lines 179-192) --------------------------
        let system_prompt_section = div()
            .p(px(14.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(icon_svg("message-square", px(14.), theme.label_tertiary)) // w-3.5
                    .child("System Prompt"),
            )
            .child(styled_textarea(&self.system_prompt, &theme));

        // -- Reasoning Effort section (TSX lines 194-218) -----------------------
        let mut reasoning_grid = div()
            .grid()
            .grid_cols(4)
            .gap(px(4.))
            .p(px(4.))
            .rounded(px(8.))
            .bg(theme.bg_control)
            .border_1()
            .border_color(theme.border_hairline);

        for effort in REASONING_LEVELS {
            let button_handle = this.clone();
            let active = self.reasoning_effort == effort;
            let mut cell = div()
                .id(format!("inspector-reasoning-{}", effort.as_cli_str()))
                .py(px(6.))
                .rounded(px(6.))
                .text_size(px(11.))
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer();
            if active {
                cell = cell
                    .bg(theme.bg_surface)
                    .text_color(theme.accent_text)
                    .font_weight(FontWeight::SEMIBOLD);
            } else {
                cell = cell
                    .text_color(theme.label_secondary)
                    .hover(move |s| s.text_color(theme.label_primary));
            }
            reasoning_grid = reasoning_grid.child(cell.child(reasoning_label(effort)).on_click(
                move |_, _window, cx| {
                    button_handle.update(cx, |panel, cx| {
                        panel.reasoning_effort = effort;
                        cx.emit(InspectorEvent::ReasoningEffortChanged(effort));
                        cx.notify();
                    });
                },
            ));
        }

        let reasoning_section = div()
            .p(px(14.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(icon_svg("brain", px(14.), theme.signal_purple)) // w-3.5
                    .child("Reasoning Effort"),
            )
            .child(reasoning_grid);

        // -- Generation section (TSX lines 220-289) ----------------------------
        let mut generation_section = div()
            .p(px(14.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(icon_svg("wrench", px(14.), theme.label_tertiary)) // w-3.5
                    .child("Generation"),
            );

        // Temperature SliderRow (TSX lines 227-234).
        generation_section = generation_section.child(slider_row(
            &theme,
            "Temperature",
            &self.temperature_slider,
            &self.temperature_input,
        ));

        // Max Tokens row (TSX lines 236-248): w-24 numeric field.
        generation_section = generation_section.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(div().text_color(theme.label_secondary).child("Max Tokens"))
                .child(styled_input_sm(&self.max_tokens_input, &theme).w(px(96.))), // w-24
        );

        // Stop Strings (TSX lines 250-288): draft input + removable chips.
        let mut stop_group = div()
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(
                div()
                    .text_color(theme.label_secondary)
                    .child("Stop Strings"),
            )
            .child(styled_input_sm(&self.stop_draft_input, &theme).w_full());
        if !self.sampling.stop_strings.is_empty() {
            let mut chips = div().flex().flex_wrap().gap(px(4.));
            for (idx, stop) in self.sampling.stop_strings.iter().enumerate() {
                let remove_handle = this.clone();
                chips = chips.child(
                    badge(&theme, stop.clone())
                        .font_family(mono_font())
                        .text_size(px(10.))
                        .py(px(2.)) // py-0.5
                        .px(px(6.)) // px-1.5
                        .child(
                            div()
                                .id(format!("inspector-stop-remove-{idx}"))
                                .cursor_pointer()
                                .child(icon_svg("x", px(10.), theme.label_tertiary)) // w-2.5
                                .on_click(move |_, _window, cx| {
                                    remove_handle.update(cx, |panel, cx| {
                                        panel.update(
                                            |s| {
                                                s.stop_strings.remove(idx);
                                            },
                                            cx,
                                        );
                                    });
                                }),
                        ),
                );
            }
            stop_group = stop_group.child(chips);
        }
        generation_section = generation_section.child(stop_group);

        // -- Sampling section (TSX lines 291-384) ------------------------------
        let mut sampling_section = div()
            .p(px(14.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(icon_svg(
                        "sliders-horizontal",
                        px(14.),
                        theme.label_tertiary,
                    )) // w-3.5
                    .child("Sampling"),
            );

        // Top K row (TSX lines 298-306): w-20 numeric field.
        sampling_section = sampling_section.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .text_color(theme.label_secondary)
                        .child("Top K Sampling"),
                )
                .child(styled_input_sm(&self.top_k_input, &theme).w(px(80.))), // w-20
        );

        // Top P / Min P / Repeat Penalty SliderRows (TSX lines 308-333).
        sampling_section = sampling_section
            .child(slider_row(
                &theme,
                "Top P Sampling",
                &self.top_p_slider,
                &self.top_p_input,
            ))
            .child(slider_row(
                &theme,
                "Min P Sampling",
                &self.min_p_slider,
                &self.min_p_input,
            ))
            .child(slider_row(
                &theme,
                "Repeat Penalty",
                &self.repeat_penalty_slider,
                &self.repeat_penalty_input,
            ));

        // Advanced samplers disclosure (TSX lines 335-346). gpui 0.3 has no
        // `text-decoration`, so the hover underline is approximated by a brighter label.
        let advanced_handle = this.clone();
        sampling_section = sampling_section.child(
            div()
                .id("inspector-advanced-toggle")
                .flex()
                .items_center()
                .gap(px(4.))
                .text_size(px(11.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.accent_text)
                .cursor_pointer()
                .hover(move |s| s.text_color(theme.label_primary))
                .child(icon_svg(
                    if self.show_advanced_samplers {
                        "chevron-down"
                    } else {
                        "chevron-right"
                    },
                    px(14.),
                    theme.accent_text,
                )) // w-3.5
                .child("Advanced Samplers (DRY, XTC, Penalties)")
                .on_click(move |_, _window, cx| {
                    advanced_handle.update(cx, |panel, _cx| {
                        panel.show_advanced_samplers = !panel.show_advanced_samplers;
                        _cx.notify();
                    });
                }),
        );

        // Advanced group (TSX lines 348-383): border-l hairline, indented stack.
        if self.show_advanced_samplers {
            let advanced_group = div()
                .flex()
                .flex_col()
                .gap(px(10.))
                .pt(px(4.)) // pt-1
                .pl(px(10.)) // pl-2.5
                .border_l_2()
                .border_color(theme.border_hairline)
                .child(slider_row(
                    &theme,
                    "Presence Penalty",
                    &self.presence_penalty_slider,
                    &self.presence_penalty_input,
                ))
                .child(slider_row(
                    &theme,
                    "Frequency Penalty",
                    &self.frequency_penalty_slider,
                    &self.frequency_penalty_input,
                ))
                .child(slider_row(
                    &theme,
                    "DRY Multiplier",
                    &self.dry_multiplier_slider,
                    &self.dry_multiplier_input,
                ))
                .child(slider_row(
                    &theme,
                    "XTC Probability",
                    &self.xtc_probability_slider,
                    &self.xtc_probability_input,
                ));
            sampling_section = sampling_section.child(advanced_group);
        }

        // -- Structured Output section (TSX lines 386-408) ----------------------
        let mut structured_section = div().p(px(14.)).flex().flex_col().gap(px(8.));

        let toggle_handle = this.clone();
        structured_section = structured_section.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .text_size(px(12.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child(icon_svg("file-json", px(14.), theme.label_tertiary)) // w-3.5
                        .child("Structured Output"),
                )
                .child(
                    toggle_switch(
                        &theme,
                        "inspector-structured-toggle",
                        self.sampling.structured_output_enabled,
                        ToggleColor::Accent,
                        ToggleSize::Sm,
                        false,
                    )
                    .on_click(move |_, _window, cx| {
                        toggle_handle.update(cx, |panel, cx| {
                            panel.update(
                                |s| s.structured_output_enabled = !s.structured_output_enabled,
                                cx,
                            );
                        });
                    }),
                ),
        );
        if self.sampling.structured_output_enabled {
            structured_section =
                structured_section.child(styled_textarea_mono(&self.json_schema, &theme));
        }

        div()
            .w(px(300.))
            .bg(theme.bg_sidebar)
            .border_l_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(header)
            .child(
                div()
                    .id("inspector-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .text_size(px(12.))
                    .flex()
                    .flex_col()
                    .child(preset_section)
                    .child(system_prompt_section)
                    .child(reasoning_section)
                    .child(generation_section)
                    .child(sampling_section)
                    .child(structured_section),
            )
    }
}

/// One TSX `SliderRow` (lines 414-445): label + compact numeric input on the top row,
/// full-width slider beneath. Both controls are bound to the same sampling field via the
/// subscriptions in [`InspectorPanel::observe_widgets`].
fn slider_row(
    theme: &BibuTheme,
    label: impl Into<SharedString>,
    slider: &Entity<SliderState>,
    input: &Entity<InputState>,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(6.)) // space-y-1.5
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(div().text_color(theme.label_secondary).child(label.into()))
                .child(styled_input_sm(input, theme).w(px(64.))), // w-16
        )
        .child(styled_slider(slider).w_full())
}
