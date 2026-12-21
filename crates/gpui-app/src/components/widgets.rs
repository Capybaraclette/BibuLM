//! Shared, compile-verified wrappers around `gpui-component` widgets and Tokio bridging.
//!
//! Exists so every view and modal can build styled inputs, textareas, sliders, selects,
//! Markdown views, and async backend calls using identical, zero-guesswork helpers.

use crate::backend::AppState;
use crate::components::primitives::icon_svg;
use crate::theme::BibuTheme;
use gpui::{
    App, AppContext, Context, Div, ElementId, Entity, InteractiveElement, ParentElement,
    SharedString, Stateful, Styled, Window, div, px,
};
use gpui_component::input::{Input, InputState, Textarea, TextareaState};
use gpui_component::slider::{Slider, SliderState};
use gpui_component::text::TextView;
use std::future::Future;
use std::sync::Arc;

/// Read the current text of a single-line `InputState`.
pub fn input_value(state: &Entity<InputState>, cx: &App) -> String {
    state.read(cx).value().to_string()
}

/// Set the text of a single-line `InputState`.
pub fn set_input_value(
    state: &Entity<InputState>,
    value: impl Into<SharedString>,
    window: &mut Window,
    cx: &mut App,
) {
    let value = value.into();
    state.update(cx, |s, cx| s.set_value(value, window, cx));
}

/// Read the current text of a multi-line `TextareaState`.
pub fn textarea_value(state: &Entity<TextareaState>, cx: &App) -> String {
    state.read(cx).value().to_string()
}

/// Set the text of a multi-line `TextareaState`.
pub fn set_textarea_value(
    state: &Entity<TextareaState>,
    value: impl Into<SharedString>,
    window: &mut Window,
    cx: &mut App,
) {
    let value = value.into();
    state.update(cx, |s, cx| s.set_value(value, window, cx));
}

/// Read the current value of a single-thumb `SliderState`.
#[allow(dead_code)]
pub fn slider_value(state: &Entity<SliderState>, cx: &App) -> f32 {
    state.read(cx).value().end()
}

/// Set the current value of a single-thumb `SliderState`.
pub fn set_slider_value(
    state: &Entity<SliderState>,
    value: f32,
    window: &mut Window,
    cx: &mut App,
) {
    state.update(cx, |s, cx| s.set_value(value, window, cx));
}

/// Monospace font family matching `index.css` (`Consolas` on Windows, `SF Mono` elsewhere).
pub fn mono_font() -> SharedString {
    if cfg!(windows) {
        SharedString::from("Consolas")
    } else {
        SharedString::from("SF Mono")
    }
}

/// Create a new single-line `InputState` entity with a placeholder.
pub fn new_input(window: &mut Window, cx: &mut App, placeholder: &str) -> Entity<InputState> {
    let placeholder = placeholder.to_string();
    cx.new(|cx| InputState::new(window, cx).placeholder(placeholder))
}

/// Create a new multi-line `TextareaState` entity with fixed visible rows and placeholder.
pub fn new_textarea(
    window: &mut Window,
    cx: &mut App,
    rows: usize,
    placeholder: &str,
) -> Entity<TextareaState> {
    let placeholder = placeholder.to_string();
    cx.new(|cx| {
        TextareaState::new(window, cx)
            .rows(rows)
            .placeholder(placeholder)
    })
}

/// Create a new `SliderState` entity configured for a single f32 value.
pub fn new_slider(
    cx: &mut App,
    min: f32,
    max: f32,
    step: f32,
    default_value: f32,
) -> Entity<SliderState> {
    cx.new(|_| {
        SliderState::new()
            .min(min)
            .max(max)
            .step(step)
            .default_value(default_value)
    })
}

/// `.bibulm-input` wrapper around a single-line `Input` (`h: 30px`, `rounded: 8px`).
pub fn styled_input(state: &Entity<InputState>, theme: &BibuTheme) -> Div {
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
        .text_color(theme.label_primary)
        .child(Input::new(state).appearance(false).w_full())
}

/// Compact `.bibulm-input` wrapper (`h: 26px`, `rounded: 7px`) for inspector/numeric fields.
pub fn styled_input_sm(state: &Entity<InputState>, theme: &BibuTheme) -> Div {
    div()
        .h(px(26.))
        .px(px(5.))
        .flex()
        .items_center()
        .rounded(px(7.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(11.))
        .text_color(theme.label_primary)
        .child(Input::new(state).appearance(false).w_full())
}

/// Monospace compact input wrapper (e.g. port numbers, tokens, flags).
pub fn styled_input_mono(state: &Entity<InputState>, theme: &BibuTheme) -> Div {
    styled_input(state, theme).font_family(mono_font())
}

/// Bordered multi-line `Textarea` wrapper matching `InspectorPanel.tsx` / `index.css`.
pub fn styled_textarea(state: &Entity<TextareaState>, theme: &BibuTheme) -> Div {
    div()
        .w_full()
        .p(px(6.))
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(12.))
        .text_color(theme.label_primary)
        .child(Textarea::new(state).appearance(false).w_full())
}

/// Monospace bordered `Textarea` wrapper (e.g. JSON Schema, system prompt code).
pub fn styled_textarea_mono(state: &Entity<TextareaState>, theme: &BibuTheme) -> Div {
    styled_textarea(state, theme)
        .font_family(mono_font())
        .text_size(px(11.))
}

/// Styled range slider bound to a `SliderState` entity.
pub fn styled_slider(state: &Entity<SliderState>) -> Slider {
    Slider::new(state)
}

/// Selectable Markdown rich-text view rendered natively via `gpui-component`.
pub fn markdown_view(id: impl Into<ElementId>, markdown: impl Into<SharedString>) -> TextView {
    TextView::markdown(id, markdown).selectable(true)
}

/// `.apple-select` trigger button showing the current value and a trailing chevron.
pub fn select_trigger(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
) -> Stateful<Div> {
    let hover_bg = theme.bg_control_hover;
    let hover_border = theme.border_strong;
    div()
        .id(id)
        .h(px(30.))
        .px(px(10.))
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .text_size(px(12.))
        .text_color(theme.label_primary)
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg).border_color(hover_border))
        .child(div().min_w_0().truncate().child(label.into()))
        .child(icon_svg("chevron-down", px(13.), theme.label_tertiary))
}

/// Floating dropdown panel container paired with [`select_trigger`].
pub fn select_dropdown_panel(theme: &BibuTheme) -> Div {
    div()
        .w_full()
        .p(px(4.))
        .rounded(px(10.))
        .bg(theme.bg_surface_elevated)
        .border_1()
        .border_color(theme.border_strong)
        .flex()
        .flex_col()
        .gap(px(2.))
}

/// Single option row inside [`select_dropdown_panel`].
pub fn select_option_row(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
) -> Stateful<Div> {
    let hover_bg = theme.bg_control_hover;
    div()
        .id(id)
        .w_full()
        .px(px(8.))
        .py(px(5.))
        .rounded(px(6.))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .text_size(px(12.))
        .cursor_pointer()
        .bg(if selected {
            theme.accent_soft
        } else {
            gpui::transparent_black()
        })
        .text_color(if selected {
            theme.accent_text
        } else {
            theme.label_primary
        })
        .hover(move |s| s.bg(hover_bg))
        .child(div().min_w_0().truncate().child(label.into()))
        .when_selected_check(selected, theme.accent_text)
}

trait SelectedCheckExt: ParentElement + Sized {
    fn when_selected_check(self, selected: bool, color: gpui::Hsla) -> Self {
        if selected {
            self.child(icon_svg("check", px(12.), color))
        } else {
            self
        }
    }
}

impl<T: ParentElement> SelectedCheckExt for T {}

/// Run an async backend future on the Tokio runtime inside `state.rt_handle` and deliver
/// its result back onto the GPUI foreground thread via `on_done`.
///
/// Reactor-independent: awaits a `tokio::sync::oneshot::Receiver` inside `cx.spawn`, so
/// Tokio I/O and timers never panic with "there is no reactor running".
pub fn spawn_tokio<V, T, Fut, F>(state: &Arc<AppState>, cx: &mut Context<V>, fut: Fut, on_done: F)
where
    V: 'static,
    T: Send + 'static,
    Fut: Future<Output = T> + Send + 'static,
    F: FnOnce(&mut V, T, &mut Context<V>) + 'static,
{
    let (tx, rx) = tokio::sync::oneshot::channel();
    state.rt_handle.spawn(async move {
        let out = fut.await;
        let _ = tx.send(out);
    });
    cx.spawn(async move |this, cx| {
        if let Ok(value) = rx.await {
            let _ = this.update(cx, |view, cx| {
                on_done(view, value, cx);
            });
        }
    })
    .detach();
}
