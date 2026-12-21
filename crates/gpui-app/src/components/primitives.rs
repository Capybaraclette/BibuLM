//! 1:1 ports of the CSS component classes in `ui/src/index.css` and the small
//! shared components in `ui/src/components/`, styled through [`BibuTheme`].
//!
//! Every helper mirrors the web markup's geometry, colors, borders, and
//! shadows. Where gpui 0.3 has no equivalent (CSS transforms, `letter-spacing`,
//! `text-transform`, backdrop blur, `z-index`, `position: fixed`) the gap is
//! noted in the doc comment.

use gpui::prelude::FluentBuilder;
use gpui::{
    BoxShadow, DefiniteLength, Div, ElementId, FontWeight, Hsla, InteractiveElement, IntoElement,
    Length, ObjectFit, ParentElement, Pixels, SharedString, Stateful, Styled, StyledImage, Svg,
    div, img, px, svg,
};

use crate::theme::{BibuTheme, c_hex, c_rgba};

/// Renders the SVG icon `assets/icons/<name>.svg` at `size`, painted `color`.
///
/// gpui paints SVGs with their own `text_color` (no inheritance from
/// surrounding text), so the color must be passed explicitly. Icon names are
/// file stems in `crates/gpui-app/assets/icons/` (e.g. `"cpu"`, `"brain"`).
pub fn icon_svg(name: &str, size: Pixels, color: Hsla) -> Svg {
    svg()
        .path(format!("icons/{name}.svg"))
        .size(size)
        .text_color(color)
}

/// The BibuLM logo mark (`assets/bibulm-logo.png`), rounded per
/// `BibuLMLogo.tsx`: rounded-md (6px), object-contain, shrink-0. gpui's `Img`
/// does not clip corners, so it is wrapped in a rounded overflow-hidden box.
pub fn bibulm_logo(size: Pixels) -> impl IntoElement {
    div()
        .size(size)
        .rounded(px(6.))
        .overflow_hidden()
        .flex_shrink_0()
        .child(
            img("bibulm-logo.png")
                .object_fit(ObjectFit::Contain)
                .size_full(),
        )
}

/// `.bibulm-card` — elevated surface card (rounded-12, hairline border,
/// `--shadow-card`).
pub fn card(theme: &BibuTheme) -> Div {
    div()
        .rounded(px(12.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .shadow(card_shadow(theme))
}

/// `.apple-card-inset` — recessed surface (rounded-10, bg-surface-inset).
pub fn card_inset(theme: &BibuTheme) -> Div {
    div()
        .rounded(px(10.))
        .bg(theme.bg_surface_inset)
        .border_1()
        .border_color(theme.border_hairline)
}

/// `--shadow-card`: light adds a 0.5px ring, dark is a single soft drop
/// (no Windows override for the card shadow).
fn card_shadow(theme: &BibuTheme) -> Vec<BoxShadow> {
    if theme.is_dark {
        vec![BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.22)).blur_radius(px(2.))]
    } else {
        vec![
            BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.04)).blur_radius(px(2.)),
            BoxShadow::new(px(0.), px(0.), c_rgba(0, 0, 0, 0.05)).spread_radius(px(0.5)),
        ]
    }
}

/// `.bibulm-btn-primary` — accent-filled action button (30px tall). Wire
/// clicks on the returned `Stateful<Div>` with `.on_click(...)`; extra
/// children (icons, spinners) can be appended with `.child(...)`.
///
/// The CSS `:active` press effect (`scale(0.98)`) has no gpui 0.3 equivalent
/// (no transforms) and is skipped.
pub fn btn_primary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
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
        .child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        button.hover(|s| s.bg(theme.accent_hover))
    }
}

/// `.bibulm-btn-secondary` — surface-filled action button (30px tall,
/// hairline border). Same wiring and `scale(0.98)` caveat as [`btn_primary`].
pub fn btn_secondary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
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

/// `.apple-btn-destructive` — signal-red action button (30px tall). The CSS
/// hover `filter: brightness(1.08)` is approximated with the brighter red
/// fill (`signal_red_fill`) since gpui 0.3 has no filter support. Same wiring
/// and `scale(0.98)` caveat as [`btn_primary`].
pub fn btn_destructive(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let button = div()
        .id(id)
        .h(px(30.))
        .px(px(12.))
        .rounded(px(8.))
        .bg(theme.signal_red)
        .text_color(c_hex(0xffffff))
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.))
        .cursor_pointer()
        .child(label.into());

    if disabled {
        button.opacity(0.45).cursor_not_allowed()
    } else {
        button.hover(|s| s.bg(theme.signal_red_fill))
    }
}

/// `.apple-btn-ghost` — quiet icon-sized button (28×28 minimum). Add an icon
/// with `.child(icon_svg(...))`.
///
/// The CSS defines no `:disabled` styling for ghost buttons (hover is merely
/// suppressed), so there is no `disabled` parameter; callers simply skip
/// wiring `.on_click(...)` when the button is inert.
///
/// Text children inherit the hover color change, but SVG icons keep their own
/// `text_color` (gpui paints SVGs independently of surrounding text), so an
/// icon will not recolor on hover unless the caller wires `.group()`/
/// `.group_hover()` with a unique group name themselves.
pub fn btn_ghost(theme: &BibuTheme, id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .min_w(px(28.))
        .min_h(px(28.))
        .py(px(4.))
        .px(px(6.))
        .rounded(px(7.))
        .text_color(theme.label_secondary)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .cursor_pointer()
        .hover(|s| s.bg(theme.bg_control_hover).text_color(theme.label_primary))
}

/// `.apple-btn-ghost` with a text label (same CSS class as [`btn_ghost`]).
#[allow(dead_code)]
pub fn btn_ghost_labeled(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
) -> Stateful<Div> {
    btn_ghost(theme, id).child(label.into())
}

/// `.apple-segmented` — segmented-control track; children are
/// [`segmented_item`]s.
pub fn segmented_bar(theme: &BibuTheme) -> Div {
    div()
        .flex()
        .items_center()
        .p(px(2.))
        .rounded(px(9.))
        .bg(theme.bg_control)
        .border_1()
        .border_color(theme.border_hairline)
        .gap(px(2.))
}

/// `.apple-segmented-item` (+ `-active` when selected). Wire clicks on the
/// returned `Stateful<Div>` with `.on_click(...)`; extra children (icons) can
/// be appended with `.child(...)`.
pub fn segmented_item(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
) -> Stateful<Div> {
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
        .cursor_pointer()
        .child(label.into());

    if active {
        item.bg(theme.bg_segmented_active)
            .text_color(theme.label_primary)
            .shadow(vec![
                BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.14)).blur_radius(px(2.)),
                BoxShadow::new(px(0.), px(0.), theme.border_strong).spread_radius(px(0.5)),
            ])
    } else {
        item.text_color(theme.label_secondary)
            .hover(|s| s.text_color(theme.label_primary))
    }
}

/// `.apple-badge` — neutral pill badge (bg-control, hairline border,
/// secondary label). Geometry and base colors shared by all color variants.
pub fn badge_base(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(4.))
        .py(px(2.))
        .px(px(7.))
        .rounded(px(6.))
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .bg(theme.bg_control)
        .border_1()
        .border_color(theme.border_hairline)
        .text_color(theme.label_secondary)
        .child(label.into())
}

/// `.apple-badge` (neutral variant).
pub fn badge(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge_base(theme, label)
}

/// `.apple-badge-accent`.
pub fn badge_accent(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge_base(theme, label)
        .bg(theme.accent_soft)
        .border_color(theme.accent_border)
        .text_color(theme.accent_text)
}

/// `.apple-badge-green`.
pub fn badge_green(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge_base(theme, label)
        .bg(theme.signal_green_soft)
        .border_color(theme.signal_green_border)
        .text_color(theme.signal_green)
}

/// `.apple-badge-amber`.
pub fn badge_amber(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge_base(theme, label)
        .bg(theme.signal_amber_soft)
        .border_color(theme.signal_amber_border)
        .text_color(theme.signal_amber)
}

/// `.apple-badge-red`.
pub fn badge_red(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge_base(theme, label)
        .bg(theme.signal_red_soft)
        .border_color(theme.signal_red_border)
        .text_color(theme.signal_red)
}

/// `.apple-badge-purple`.
pub fn badge_purple(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge_base(theme, label)
        .bg(theme.signal_purple_soft)
        .border_color(theme.signal_purple_border)
        .text_color(theme.signal_purple)
}

/// `.apple-badge-teal`.
pub fn badge_teal(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge_base(theme, label)
        .bg(theme.signal_teal_soft)
        .border_color(theme.signal_teal_border)
        .text_color(theme.signal_teal)
}

/// `.apple-kbd` — keyboard-shortcut pill with a monospace font. The CSS stack
/// `"SF Mono", ui-monospace, Menlo, Consolas` collapses to the first family
/// available on each platform (Consolas on Windows, SF Mono elsewhere).
pub fn kbd_pill(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    div()
        .py(px(1.))
        .px(px(6.))
        .rounded(px(5.))
        .bg(theme.bg_control)
        .border_1()
        .border_color(theme.border_hairline)
        .font_family(kbd_font())
        .text_size(px(10.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.label_secondary)
        .child(label.into())
}

#[cfg(windows)]
fn kbd_font() -> SharedString {
    SharedString::from("Consolas")
}

#[cfg(not(windows))]
fn kbd_font() -> SharedString {
    SharedString::from("SF Mono")
}

/// The shared view header from `ui/src/components/PageHeader.tsx`: canvas
/// background with a hairline bottom border, an accent-tinted icon chip
/// (16px icon in a 32×32 rounded-9 box), title with optional badge beside it,
/// optional subtitle, and an actions slot. Append further content (the TSX
/// `children` slot) with `.child(...)` on the result.
pub fn page_header(
    theme: &BibuTheme,
    icon_name: &str,
    title: impl Into<SharedString>,
    subtitle: Option<&str>,
    badge: Option<Div>,
    actions: Option<Div>,
) -> Div {
    div()
        .px(px(24.))
        .py(px(16.))
        .border_b_1()
        .border_color(theme.border_hairline)
        .bg(theme.bg_canvas)
        .flex_shrink_0()
        .relative()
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
                        .gap(px(12.))
                        .min_w(px(0.))
                        .child(
                            div()
                                .size(px(32.))
                                .rounded(px(9.))
                                .bg(theme.accent_soft)
                                .border_1()
                                .border_color(theme.accent_border)
                                .text_color(theme.accent_text)
                                .flex()
                                .items_center()
                                .justify_center()
                                .flex_shrink_0()
                                .child(icon_svg(icon_name, px(16.), theme.accent_text)),
                        )
                        .child(
                            div()
                                .min_w(px(0.))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(8.))
                                        .child(
                                            div()
                                                .text_size(px(18.))
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.label_primary)
                                                .truncate()
                                                // CSS `leading-tight` and
                                                // `tracking-[-0.02em]` have no gpui 0.3
                                                // equivalent — skipped.
                                                .child(title.into()),
                                        )
                                        .when_some(badge, |row, b| row.child(b)),
                                )
                                .when_some(subtitle, |block, sub| {
                                    block.child(
                                        div()
                                            .mt(px(2.))
                                            .text_size(px(12.))
                                            .text_color(theme.label_secondary)
                                            .truncate()
                                            .child(SharedString::from(sub)),
                                    )
                                }),
                        ),
                )
                .when_some(actions, |row, actions| row.child(actions)),
        )
}

/// `.apple-modal-backdrop` — full-window dim layer for modals. gpui 0.3 has no
/// `position: fixed`, no backdrop blur, and no z-index; the `.absolute()` +
/// `.inset(px(0.))` fills the nearest positioned ancestor (the window root).
/// Alpha follows the Windows override (0.56) on Windows builds, 0.42 elsewhere.
pub fn modal_backdrop() -> Div {
    let alpha = if cfg!(windows) { 0.56 } else { 0.42 };
    div()
        .absolute()
        .inset(px(0.))
        .occlude()
        .bg(c_rgba(0, 0, 0, alpha))
        .flex()
        .items_center()
        .justify_center()
        .p(px(16.))
}

/// `.apple-sheet` — modal sheet surface (rounded-16, border-strong,
/// `--shadow-popover`, overflow hidden) with the platform-specific popover
/// shadow (`:root.platform-windows` overrides on Windows builds).
pub fn sheet_container(theme: &BibuTheme) -> Div {
    div()
        .rounded(px(16.))
        .occlude()
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_strong)
        .shadow(popover_shadow(theme))
        .overflow_hidden()
}

/// `--shadow-popover` per platform/mode (index.css lines 27, 92, 179, 188).
pub(crate) fn popover_shadow(theme: &BibuTheme) -> Vec<BoxShadow> {
    if cfg!(windows) {
        if theme.is_dark {
            // Windows dark: 0 10px 24px rgba(0,0,0,0.45), 0 0 0 1px rgba(255,255,255,0.08)
            vec![
                BoxShadow::new(px(0.), px(10.), c_rgba(0, 0, 0, 0.45)).blur_radius(px(24.)),
                BoxShadow::new(px(0.), px(0.), c_rgba(255, 255, 255, 0.08)).spread_radius(px(1.)),
            ]
        } else {
            // Windows light: 0 8px 20px rgba(0,0,0,0.16), 0 1px 4px rgba(0,0,0,0.08)
            vec![
                BoxShadow::new(px(0.), px(8.), c_rgba(0, 0, 0, 0.16)).blur_radius(px(20.)),
                BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.08)).blur_radius(px(4.)),
            ]
        }
    } else if theme.is_dark {
        // Dark: 0 20px 50px rgba(0,0,0,0.55), 0 0 0 0.5px rgba(255,255,255,0.08)
        vec![
            BoxShadow::new(px(0.), px(20.), c_rgba(0, 0, 0, 0.55)).blur_radius(px(50.)),
            BoxShadow::new(px(0.), px(0.), c_rgba(255, 255, 255, 0.08)).spread_radius(px(0.5)),
        ]
    } else {
        // Light: 0 16px 40px rgba(0,0,0,0.14), 0 2px 8px rgba(0,0,0,0.06)
        vec![
            BoxShadow::new(px(0.), px(16.), c_rgba(0, 0, 0, 0.14)).blur_radius(px(40.)),
            BoxShadow::new(px(0.), px(2.), c_rgba(0, 0, 0, 0.06)).blur_radius(px(8.)),
        ]
    }
}

/// Section label (`text-[11px] font-semibold uppercase tracking-wider
/// text-label-tertiary` in the web UI). CSS `text-transform: uppercase` and
/// `letter-spacing` have no gpui 0.3 equivalent and are skipped — pass
/// already-uppercase text to match the web look.
pub fn section_label(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(11.))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme.label_tertiary)
        .child(label.into())
}

/// Rounded status dot (`rounded-full`); the web UI uses 8px (`w-2`) or 6px
/// (`w-1.5`).
pub fn status_dot(color: Hsla, size: Pixels) -> Div {
    div().size(size).rounded_full().bg(color)
}

/// Progress bar: `h-1.5` (6px) rounded-full track on bg-control with a
/// rounded-full fill at `fraction` of the track width, painted `color`.
pub fn progress_bar(theme: &BibuTheme, fraction: f32, color: Hsla) -> Div {
    div()
        .h(px(6.))
        .w_full()
        .rounded_full()
        .bg(theme.bg_control)
        .overflow_hidden()
        .child(
            div()
                .h_full()
                .w(Length::Definite(DefiniteLength::Fraction(
                    fraction.clamp(0.0, 1.0),
                )))
                .rounded_full()
                .bg(color),
        )
}

/// Toggle track color, mirroring the web `color` prop (`indigo` and `blue`
/// both map to the accent palette).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToggleColor {
    /// `--accent` (web `indigo`/`blue`).
    #[default]
    Accent,
    /// `--signal-green-fill` (web `green`).
    Green,
}

/// Toggle size, mirroring the web `size` prop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToggleSize {
    /// 34×19 track with a 15px knob.
    Sm,
    /// 42×23 track with a 19px knob (web default).
    #[default]
    Md,
}

/// The `Toggle` component from `ui/src/components/Toggle.tsx`. Wire clicks on
/// the returned `Stateful<Div>` with `.on_click(...)`; gpui has no transforms,
/// so the knob moves via `justify_end` instead of `translate-x` (the geometry
/// matches exactly: a 15px/19px shift inside the 2px-padded track).
pub fn toggle_switch(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    checked: bool,
    color: ToggleColor,
    size: ToggleSize,
    disabled: bool,
) -> Stateful<Div> {
    let (track_w, track_h, knob_size) = match size {
        ToggleSize::Sm => (px(34.), px(19.), px(15.)),
        ToggleSize::Md => (px(42.), px(23.), px(19.)),
    };
    let active_bg = match color {
        ToggleColor::Accent => theme.accent,
        ToggleColor::Green => theme.signal_green_fill,
    };

    let track = div()
        .id(id)
        .w(track_w)
        .h(track_h)
        .rounded_full()
        .p(px(2.))
        .flex()
        .items_center()
        .when(checked, |d| d.justify_end())
        .flex_shrink_0()
        .cursor_pointer()
        .bg(if checked {
            active_bg
        } else {
            theme.border_strong
        })
        .child(
            div()
                .size(knob_size)
                .rounded_full()
                .bg(c_hex(0xffffff))
                .shadow(knob_shadow()),
        );

    if disabled {
        track.opacity(0.40).cursor_not_allowed()
    } else {
        track
    }
}

/// Tailwind v4 `shadow-sm`: `0 1px 3px rgba(0,0,0,0.1), 0 1px 2px -1px
/// rgba(0,0,0,0.1)` (gpui's shadow renderer clamps negative spread).
fn knob_shadow() -> Vec<BoxShadow> {
    vec![
        BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.1)).blur_radius(px(3.)),
        BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.1))
            .blur_radius(px(2.))
            .spread_radius(px(-1.)),
    ]
}
