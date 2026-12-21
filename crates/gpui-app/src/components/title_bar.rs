//! 1:1 port of the `WindowControls` component from `ui/src/components/TitleBar.tsx`.
//!
//! Unobtrusive desktop window controls (minimize / maximize-restore / close)
//! integrated into the unified toolbar, styled through [`BibuTheme`]. The TSX
//! tracks focus and maximized state itself via Tauri events; this port takes
//! both as parameters plus action callbacks, so the caller owns the state.
//!
//! gpui 0.3 gaps (consistent with [`crate::components::primitives`] conventions):
//! - The TSX draws inline SVGs stroked with `currentColor`; this port uses the
//!   `window-minimize` / `window-maximize` / `window-restore` / `window-close`
//!   assets instead. gpui paints SVGs with their own fixed `text_color`, so the
//!   icons do not recolor on hover — Close keeps its secondary-colored glyph
//!   over the red hover fill (the web UI turns it white).
//! - `transition-opacity duration-150` is unavailable; the unfocused 0.6
//!   opacity applies instantly.
//! - The CSS `:active` press color (`#c50f1f` on Close) has no gpui 0.3
//!   equivalent and is skipped.
//! - `title` / `aria-label` tooltips have no `Div` equivalent and are skipped.
//! - The TSX stops mousedown/doubleclick propagation so the toolbar's drag
//!   region ignores the controls; gpui 0.3 has no stopPropagation — callers
//!   place these inside a [`gpui::WindowControlArea::Drag`] bar and rely on
//!   gpui dispatching clicks to interactive children before window dragging.

use std::sync::Arc;

use gpui::{
    App, Div, ElementId, InteractiveElement, ParentElement, Stateful, StatefulInteractiveElement,
    Styled, Window, div, px,
};

use crate::components::primitives::icon_svg;
use crate::theme::{BibuTheme, c_hex};

/// Window action callback (minimize / maximize toggle / close), matching the
/// argument shape gpui hands to `.on_click(...)` handlers.
pub type WindowAction = Arc<dyn Fn(&mut Window, &mut App)>;

/// The `WindowControls` row from TitleBar.tsx: three 32×28 rounded-md buttons
/// with 2px gaps, dimmed to 0.6 opacity while the window is unfocused.
pub fn window_controls(
    theme: &BibuTheme,
    focused: bool,
    maximized: bool,
    on_minimize: WindowAction,
    on_toggle_maximize: WindowAction,
    on_close: WindowAction,
) -> Div {
    let mut row = div().flex().items_center().gap(px(2.));
    if !focused {
        row = row.opacity(0.6);
    }

    row = row.child(control_button(
        theme,
        "titlebar-minimize",
        "window-minimize",
        on_minimize,
        false,
    ));
    row = row.child(control_button(
        theme,
        "titlebar-maximize",
        if maximized {
            "window-restore"
        } else {
            "window-maximize"
        },
        on_toggle_maximize,
        false,
    ));
    row = row.child(control_button(
        theme,
        "titlebar-close",
        "window-close",
        on_close,
        true,
    ));

    row
}

/// One 32×28 control button (`w-8 h-7 rounded-md`): secondary glyph, hover
/// fill. Close uses the Windows red hover (`#e81123`); minimize/maximize use
/// `--bg-control-hover` with a primary text recolor (text only — the SVG keeps
/// its own color, see module docs).
fn control_button(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &'static str,
    action: WindowAction,
    close: bool,
) -> Stateful<Div> {
    let mut button = div()
        .id(id)
        .w(px(32.))
        .h(px(28.))
        .rounded(px(6.))
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .child(icon_svg(icon_name, px(10.), theme.label_secondary));

    if close {
        button = button.hover(|s| s.bg(c_hex(0xe81123)));
    } else {
        button = button.hover(|s| s.bg(theme.bg_control_hover).text_color(theme.label_primary));
    }

    button.on_click(move |_, window, cx| action(window, cx))
}
