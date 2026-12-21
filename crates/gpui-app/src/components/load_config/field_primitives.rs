//! 1:1 port of the shared helpers from `ui/src/components/load-config/FieldPrimitives.tsx`,
//! plus the small cross-section widgets the other `load_config` ports need (native-select
//! replacement, checkbox, compact secondary button). Styled through [`BibuTheme`] and the
//! wrappers in [`crate::components::widgets`] / [`crate::components::primitives`].
//!
//! gpui 0.3 gaps (consistent with [`crate::components::primitives`] conventions):
//! - `<input type="number">` spinners/step semantics have no gpui equivalent: numeric fields
//!   render as plain single-line [`InputState`] inputs; parsing (`parseInt` / `parseFloat`,
//!   empty → `null`) and clamping are wired by the host view observing each input entity.
//! - Native `<select>` dropdowns float over content; [`apple_select`] renders the open panel
//!   inline (pushing layout), same approach as
//!   [`crate::components::llama_flags_catalog_panel`].
//! - `tabular-nums` is unavailable in gpui text styling.

use crate::components::primitives::icon_svg;
use crate::components::widgets::{
    mono_font, select_dropdown_panel, select_option_row, select_trigger,
};
use crate::theme::{BibuTheme, c_hex};
use gpui::prelude::FluentBuilder;
use gpui::{
    App, Div, ElementId, Entity, FontWeight, InteractiveElement, ParentElement, Pixels,
    SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px, transparent_black,
};
use gpui_component::input::{Input, InputState};
use std::path::Path;
use std::sync::Arc;

/// `KV_QUANT_OPTIONS` — KV-cache quantization choices in TSX order. First entry is the
/// "Default (F16)" sentinel (`value: ''` → `None` in Rust).
pub const KV_QUANT_OPTIONS: &[(&str, &str)] = &[
    ("", "Default (F16)"),
    ("f16", "F16"),
    ("bf16", "BF16"),
    ("f8_e4m3", "F8_E4M3 (FP8)"),
    ("q8_0", "Q8_0 (Recommended)"),
    ("q5_1", "Q5_1"),
    ("q5_0", "Q5_0"),
    ("q4_1", "Q4_1"),
    ("q4_0", "Q4_0 (Low VRAM)"),
    ("iq4_nl", "IQ4_NL"),
    ("f32", "F32"),
];

/// `fileNameOnly` — last path segment of a path, falling back to the whole string when the
/// trailing segment is empty (TSX `parts[parts.length - 1] || path`). Accepts both `/` and
/// `\` separators on Windows via [`Path::file_name`].
pub fn file_name_only(path: Option<&Path>) -> String {
    match path.and_then(|p| p.file_name()) {
        Some(name) => name.to_string_lossy().into_owned(),
        None => path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
    }
}

/// `NumberField` / `FloatField` row: secondary truncated label + right-aligned monospace
/// numeric input (`w-24 h-7 bibulm-input text-right font-mono`). The TSX components differ
/// only in parsing (`parseInt` vs `parseFloat`, `step="any"`), which the host performs when
/// observing [`input`]; rendering is identical, so both map to this builder.
///
/// The host keeps the parsed value (`Option<i64>` / `Option<f32>`) and seeds [`input`] from
/// it (`""` when `None`); empty input patches to `None`.
pub fn number_field(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    input: &Entity<InputState>,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .child(
            div()
                .min_w(px(0.))
                .truncate()
                .text_color(theme.label_secondary)
                .child(label.into()),
        )
        .child(numeric_input_fixed(theme, id, px(96.), input)) // w-24
}

/// `FloatField` — identical rendering to [`number_field`] (see its docs for the parsing gap).
pub fn float_field(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    input: &Entity<InputState>,
) -> Div {
    number_field(theme, id, label, input)
}

/// `bibulm-input h-7 text-right font-mono` wrapper around a single-line input at a fixed
/// width (e.g. `NumberField`'s `w-24`, the reasoning budget's `w-36`).
pub fn numeric_input_fixed(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    width: Pixels,
    input: &Entity<InputState>,
) -> Stateful<Div> {
    div()
        .id(id)
        .w(width)
        .h(px(28.)) // h-7
        .px(px(6.))
        .flex()
        .items_center()
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(12.))
        .text_color(theme.label_primary)
        .text_right() // best-effort: gpui paints Input text from the surrounding style
        .font_family(mono_font())
        .child(Input::new(input).appearance(false).w_full())
}

/// Full-width right-aligned monospace numeric input (`bibulm-input h-7 text-right font-mono`),
/// used by the speculative-decoding grid cells.
pub fn numeric_input_full(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    input: &Entity<InputState>,
) -> Stateful<Div> {
    div()
        .id(id)
        .w_full()
        .h(px(28.)) // h-7
        .px(px(6.))
        .flex()
        .items_center()
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(12.))
        .text_color(theme.label_primary)
        .text_right()
        .font_family(mono_font())
        .child(Input::new(input).appearance(false).w_full())
}

/// Full-width plain `bibulm-input h-7` text input (no monospace), e.g. the reasoning budget
/// cutoff message.
pub fn text_input_h7(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    input: &Entity<InputState>,
) -> Stateful<Div> {
    div()
        .id(id)
        .w_full()
        .h(px(28.)) // h-7
        .px(px(6.))
        .flex()
        .items_center()
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(12.))
        .text_color(theme.label_primary)
        .child(Input::new(input).appearance(false).w_full())
}

/// `bibulm-input h-8` full-width input (32px tall), used by the chat-template override field.
pub fn input_h8(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    input: &Entity<InputState>,
) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(32.)) // h-8
        .px(px(8.))
        .flex()
        .items_center()
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(12.))
        .text_color(theme.label_primary)
        .child(Input::new(input).appearance(false).w_full())
}

/// Callback taking only the gpui context pair — e.g. flipping a dropdown's open state in the
/// host's `open_select`. Not `Send`: gpui's `Window`/`App` are single-threaded types.
pub type WindowAction = Arc<dyn Fn(&mut Window, &mut App)>;

/// Callback carrying a clicked option's index (see [`apple_select`]).
pub type OptionPickAction = Arc<dyn Fn(usize, &mut Window, &mut App)>;

/// `.apple-select h-7` replacement: trigger button ([`select_trigger`] sized to 28px) plus,
/// when `open`, an inline [`select_dropdown_panel`] with one row per option. The host owns
/// the open/closed state (a single `Option<String>` of open select ids across the modal) and
/// flips it via [`on_toggle`]; [`on_pick`] receives the clicked option index.
///
/// gpui gap: the native dropdown floats; this panel renders inline below the trigger.
#[allow(clippy::too_many_arguments)]
pub fn apple_select(
    theme: &BibuTheme,
    id: String,
    label: impl Into<SharedString>,
    options: &[String],
    selected_idx: Option<usize>,
    open: bool,
    on_toggle: WindowAction,
    on_pick: OptionPickAction,
) -> Div {
    let mut column = div().flex().flex_col().gap(px(4.));

    let trigger_handle = on_toggle;
    let mut trigger = select_trigger(theme, format!("{id}-trigger"), label)
        .h(px(28.)) // h-7
        .w_full() // fill the caller's wrapper width
        .on_click(move |_, window, cx| trigger_handle(window, cx));
    if open {
        trigger = trigger.border_color(theme.accent_border);
    }
    column = column.child(trigger);

    if open {
        let mut panel = select_dropdown_panel(theme);
        for (idx, option) in options.iter().enumerate() {
            let pick_handle = on_pick.clone();
            panel = panel.child(
                select_option_row(
                    theme,
                    format!("{id}-option-{idx}"),
                    option.clone(),
                    selected_idx == Some(idx),
                )
                .on_click(move |_, window, cx| pick_handle(idx, window, cx)),
            );
        }
        column = column.child(panel);
    }

    column
}

/// Native checkbox replacement for the guardrail force-override row: a 14px rounded box that
/// fills with `--signal-red` and shows a white check when active. The TSX row is a `<label>`
/// (whole row clickable); wire [`on_toggle`] on the surrounding row instead of the box itself
/// so both surfaces toggle.
pub fn checkbox(theme: &BibuTheme, id: impl Into<ElementId>, checked: bool) -> Stateful<Div> {
    checkbox_colored(theme, id, checked, theme.signal_red)
}

/// Accent-blue checkbox variant matching `accent-[var(--accent)]` (e.g. `Remember settings for`).
pub fn checkbox_accent(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    checked: bool,
) -> Stateful<Div> {
    checkbox_colored(theme, id, checked, theme.accent)
}

fn checkbox_colored(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    checked: bool,
    active_color: gpui::Hsla,
) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(14.))
        .h(px(14.))
        .flex_shrink_0()
        .rounded(px(4.))
        .border_1()
        .border_color(if checked {
            active_color
        } else {
            theme.border_strong
        })
        .bg(if checked {
            active_color
        } else {
            transparent_black()
        })
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .when(checked, |d| {
            d.child(icon_svg("check", px(10.), c_hex(0xffffff)))
        })
}

/// `bibulm-btn-secondary h-6 px-2 text-[10px]` compact secondary button (24px tall) used by
/// the memory preview Reset/Refresh and chat-template Preview/Hide controls. Wire clicks on
/// the returned [`Stateful<Div>`]; icons are added with `.child(icon_svg(...))` and keep
/// their own color (same caveat as [`crate::components::primitives::btn_ghost`]).
pub fn btn_secondary_sm(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let button = div()
        .id(id)
        .h(px(24.)) // h-6
        .px(px(8.)) // px-2
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(10.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.label_primary)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .cursor_pointer()
        .child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        button.hover(|s| {
            s.bg(theme.bg_control_hover)
                .border_color(theme.border_strong)
        })
    }
}

/// `bibulm-btn-secondary h-8` secondary button (32px tall) with icon support, used by the
/// chat-template Load/Inspect controls. Wire clicks on the returned [`Stateful<Div>`].
pub fn btn_secondary_md(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let button = div()
        .id(id)
        .h(px(32.)) // h-8
        .px(px(12.))
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.label_primary)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.))
        .cursor_pointer()
        .child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        button.hover(|s| {
            s.bg(theme.bg_control_hover)
                .border_color(theme.border_strong)
        })
    }
}

/// `apple-btn-ghost w-6 h-6` icon button (24×24) used by the chat-template clear control.
/// The TSX hover recolors to `--signal-red`; gpui paints SVG icons independently of the
/// surrounding text color, so the icon keeps its own [`icon_svg`] color (documented gap).
pub fn btn_icon_sm(theme: &BibuTheme, id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .size(px(24.)) // w-6 h-6
        .rounded(px(7.))
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .hover(|s| s.bg(theme.bg_control_hover))
}
