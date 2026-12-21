//! 1:1 port of `ui/src/components/load-config/ReasoningSection.tsx`, styled through
//! [`BibuTheme`] and the primitives in [`crate::components::primitives`] /
//! [`crate::components::widgets`].
//!
//! Pure, callback-driven view builder. The host view owns all state: the config snapshot, the
//! three input entities (template override, budget, budget message — seeded from config and
//! observed for changes), the async template-file preview (`readTextFilePreview` in TSX), and
//! which select dropdown is open. Backend calls happen inside the host callbacks:
//! - `on_browse_template` runs the native file dialog (TSX `@tauri-apps/plugin-dialog` `open`
//!   with `.jinja/.j2/.tmpl/.txt/.json` filters) and patches
//!   `{ chat_template_file, chat_template_override: None, jinja: true }`.
//! - `on_clear_template` patches `{ chat_template_file: None }` and closes the preview.
//! - `on_toggle_preview` flips `templatePreviewOpen` (the host re-runs the file preview).
//!
//! gpui 0.3 gaps:
//! - Native `<select>` dropdowns float over content; [`apple_select`] renders the open panel
//!   inline (pushing layout). The host tracks one open select id across the modal and gives
//!   each select a fixed-width wrapper (native selects are auto-width).
//! - `<code>` inline styling renders as plain text.
//! - The preview `<pre>` uses `whitespace-pre-wrap break-all`; gpui text wrapping approximates
//!   with default wrapping inside a max-height scroll box (`max-h-36` → 144px).

// gpui callbacks are single-threaded by design (`Window`/`App` are `!Send`), so the
// `Arc<dyn Fn(...)>` callback props are intentionally non-`Send`.
#![allow(clippy::arc_with_non_send_sync)]

use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_green, badge_teal, card_inset, icon_svg, toggle_switch,
};
use crate::components::widgets::mono_font;
use crate::theme::{BibuTheme, c_hex};
use bibulm_core::{LoadConfig, ReasoningEffort, ReasoningFormat};
use bibulm_models::library::LocalModelEntry;
use gpui::{
    App, Div, Entity, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use gpui_component::input::InputState;
use std::sync::Arc;

use super::field_primitives::{
    OptionPickAction, WindowAction, apple_select, btn_icon_sm, btn_secondary_md, btn_secondary_sm,
    file_name_only, input_h8, numeric_input_fixed, text_input_h7,
};

/// `onPatch` — receives the mutated full-config clone (see module docs).
pub type ReasoningPatchAction = Arc<dyn Fn(LoadConfig, &mut Window, &mut App)>;

/// `onBrowseChatTemplateFile` — native file dialog + patch (host-side).
pub type BrowseTemplateAction = Arc<dyn Fn(&mut Window, &mut App)>;

/// `onTogglePreview` / `onClearTemplate` — preview toggle and template-file clear.
pub type TogglePreviewAction = Arc<dyn Fn(&mut Window, &mut App)>;
pub type ClearTemplateAction = Arc<dyn Fn(&mut Window, &mut App)>;

/// `onSetOpenSelect` — sets the open dropdown select id (`None` closes all).
pub type SetOpenSelectAction = Arc<dyn Fn(Option<String>, &mut Window, &mut App)>;

pub struct ReasoningSectionProps<'a> {
    pub model: &'a LocalModelEntry,
    pub config: &'a LoadConfig,
    pub is_remote: bool,
    /// `templatePreviewOpen` — host-owned preview visibility.
    pub template_preview_open: bool,
    /// Async `readTextFilePreview` result for `chat_template_file` (`None` → "Loading file…").
    pub template_file_preview: Option<&'a str>,
    /// Async `readTextFilePreview` error text (TSX `templatePreviewError`).
    pub template_preview_error: Option<&'a str>,
    /// Input entity for `chat_template_override` (placeholder: "Optional built-in name (e.g.
    /// chatml, llama3) or leave empty for GGUF template"); host patches
    /// `{ chat_template_override: value || None }` on change.
    pub template_override_input: &'a Entity<InputState>,
    /// Input entity for `reasoning.budget` (placeholder "-1 unlimited / 0 off"); host parses
    /// `Option<i32>` (empty → `None`) on change.
    pub budget_input: &'a Entity<InputState>,
    /// Input entity for `reasoning.budget_message` (placeholder "Optional message injected when
    /// reasoning budget is reached…"); host patches empty → `None`.
    pub budget_message_input: &'a Entity<InputState>,
    /// Id of the currently open dropdown select (one across the modal), or `None`.
    pub open_select: Option<&'a str>,
    pub on_patch: ReasoningPatchAction,
    pub on_browse_template: BrowseTemplateAction,
    pub on_toggle_preview: TogglePreviewAction,
    pub on_clear_template: ClearTemplateAction,
    pub on_set_open_select: SetOpenSelectAction,
}

/// Effort option labels in TSX `<option>` order (values map 1:1 to [`ReasoningEffort`]).
const EFFORT_OPTIONS: [&str; 8] = [
    "Model Default",
    "Off (none)",
    "Minimal",
    "Low",
    "Medium",
    "High",
    "XHigh",
    "Max",
];

/// Format option labels in TSX `<option>` order (values map 1:1 to [`ReasoningFormat`]).
const FORMAT_OPTIONS: [&str; 4] = [
    "Auto",
    "DeepSeek (<think>)",
    "DeepSeek Legacy",
    "None (Raw)",
];

/// Thinking-toggle labels in TSX `<option>` order (`auto` / `true` / `false`).
const THINKING_OPTIONS: [&str; 3] = [
    "Template Default",
    "Force Thinking ON",
    "Force Thinking OFF",
];

/// Renders the Chat Template card and the Thinking / Reasoning Controls card. TSX returns a
/// fragment of both siblings; gpui needs one element, so they are wrapped in a flex column
/// with the same 12px rhythm the parent modal uses between cards.
pub fn render_reasoning_section(theme: &BibuTheme, props: &ReasoningSectionProps<'_>) -> Div {
    let mut root = div().flex().flex_col().gap(px(12.)); // space-y-3 rhythm
    root = root.child(chat_template_card(theme, props));
    root = root.child(reasoning_controls_card(theme, props));
    root
}

/// Chat Template card (`apple-card-inset p-4 space-y-3`).
fn chat_template_card(theme: &BibuTheme, p: &ReasoningSectionProps<'_>) -> Div {
    let mut card = card_inset(theme).p(px(16.)).flex().flex_col().gap(px(12.));

    // Header row: icon + title + state badge … Jinja toggle.
    let badge_label = if p.config.chat_template_file.is_some() {
        "Custom File"
    } else if p
        .config
        .chat_template_override
        .as_deref()
        .is_some_and(|s| !s.is_empty())
    {
        "Built-in Override"
    } else if p.model.has_chat_template {
        "GGUF Embedded"
    } else {
        "Default"
    };

    let patch_handle = p.on_patch.clone();
    let config_snapshot = p.config.clone();
    let jinja_toggle = toggle_switch(
        theme,
        "chat-template-jinja",
        p.config.jinja,
        ToggleColor::Accent,
        ToggleSize::Sm,
        false,
    )
    .on_click(move |_, window, cx| {
        let mut next = config_snapshot.clone();
        next.jinja = !next.jinja;
        patch_handle(next, window, cx);
    });

    let header = div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(icon_svg("file-code-2", px(16.), theme.accent_text))
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child("Chat Template"),
                )
                .child(badge(theme, badge_label).text_size(px(10.))),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(
                    div()
                        .text_color(theme.label_secondary)
                        .child("Jinja (--jinja)"),
                )
                .child(jinja_toggle),
        );
    card = card.child(header);

    // Action row: browse button + file chip or override input (flex flex-wrap gap-2).
    let mut actions = div().flex().flex_wrap().items_center().gap(px(8.));

    if !p.is_remote {
        let browse_handle = p.on_browse_template.clone();
        actions = actions.child(
            btn_secondary_md(theme, "chat-template-browse", "Load Template File…", false)
                .child(icon_svg("folder-open", px(14.), theme.label_primary))
                .on_click(move |_, window, cx| browse_handle(window, cx)),
        );
    }

    if p.config.chat_template_file.is_some() {
        let file_name = file_name_only(p.config.chat_template_file.as_deref());

        let mut chip_actions = div().flex().items_center().gap(px(4.)).flex_shrink_0();

        if !p.is_remote {
            let toggle_handle = p.on_toggle_preview.clone();
            chip_actions = chip_actions.child(
                btn_secondary_sm(
                    theme,
                    "chat-template-preview",
                    if p.template_preview_open {
                        "Hide"
                    } else {
                        "Preview"
                    },
                    false,
                )
                .on_click(move |_, window, cx| toggle_handle(window, cx)),
            );
        }

        let clear_handle = p.on_clear_template.clone();
        chip_actions = chip_actions.child(
            btn_icon_sm(theme, "chat-template-clear")
                .child(icon_svg("x", px(14.), theme.label_secondary))
                .on_click(move |_, window, cx| clear_handle(window, cx)),
        );

        // TSX title tooltip (full path) has no gpui equivalent; skipped.
        actions = actions.child(
            div()
                .flex_1()
                .min_w(px(0.))
                .h(px(32.)) // h-8
                .px(px(10.)) // px-2.5
                .rounded(px(8.)) // rounded-lg
                .bg(theme.bg_surface)
                .border_1()
                .border_color(theme.accent_border)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .min_w(px(0.))
                        .truncate()
                        .font_family(mono_font())
                        .text_size(px(11.))
                        .text_color(theme.accent_text)
                        .child(file_name),
                )
                .child(chip_actions),
        );
    } else {
        let mut override_row = div()
            .flex_1()
            .min_w(px(200.))
            .flex()
            .items_center()
            .gap(px(8.));
        override_row = override_row
            .child(input_h8(theme, "chat-template-override", p.template_override_input).flex_1());

        if p.model.chat_template_preview.is_some() {
            let toggle_handle = p.on_toggle_preview.clone();
            override_row = override_row.child(
                btn_secondary_md(
                    theme,
                    "chat-template-inspect",
                    if p.template_preview_open {
                        "Hide"
                    } else {
                        "Inspect GGUF"
                    },
                    false,
                )
                .flex_shrink_0()
                .on_click(move |_, window, cx| toggle_handle(window, cx)),
            );
        }
        actions = actions.child(override_row);
    }

    card = card.child(actions);

    // Preview box (rounded-lg bg-terminal border hairline p-2.5).
    if p.template_preview_open {
        let body: gpui::AnyElement = if let Some(error) = p.template_preview_error {
            div()
                .text_size(px(11.))
                .text_color(c_hex(0xff6961))
                .child(error.to_string())
                .into_any_element()
        } else {
            let text = if p.config.chat_template_file.is_some() {
                p.template_file_preview
                    .unwrap_or("Loading file…")
                    .to_string()
            } else {
                p.model
                    .chat_template_preview
                    .as_deref()
                    .unwrap_or("No embedded template found.")
                    .to_string()
            };
            div()
                .id("reasoning-template-preview")
                .max_h(px(144.)) // max-h-36
                .overflow_y_scroll()
                .font_family(mono_font())
                .text_size(px(10.))
                .text_color(c_hex(0xe5e5ea))
                .child(text)
                .into_any_element()
        };

        card = card.child(
            div()
                .rounded(px(8.)) // rounded-lg
                .bg(theme.bg_terminal)
                .border_1()
                .border_color(theme.border_hairline)
                .p(px(10.)) // p-2.5
                .child(body),
        );
    }

    card
}

/// Thinking / Reasoning Controls card (`apple-card-inset p-4 space-y-3`).
fn reasoning_controls_card(theme: &BibuTheme, p: &ReasoningSectionProps<'_>) -> Div {
    let mut card = card_inset(theme).p(px(16.)).flex().flex_col().gap(px(12.));

    // Header row with detection badges.
    let mut badges = div().flex().gap(px(6.)); // gap-1.5
    if p.model.supports_reasoning_effort {
        badges = badges.child(badge_green(theme, "reasoning_effort detected").text_size(px(10.)));
    }
    if p.model.supports_enable_thinking {
        badges = badges.child(badge_teal(theme, "enable_thinking detected").text_size(px(10.)));
    }

    let header = div()
        .flex()
        .items_center()
        .justify_between()
        .flex_wrap()
        .gap(px(8.))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(icon_svg("brain", px(16.), theme.signal_green))
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child("Thinking / Reasoning Controls"),
                ),
        )
        .child(badges);
    card = card.child(header);

    // 2-column grid of controls (grid-cols-2 gap-3).
    let effort_options: Vec<String> = EFFORT_OPTIONS.iter().map(|s| s.to_string()).collect();
    let format_options: Vec<String> = FORMAT_OPTIONS.iter().map(|s| s.to_string()).collect();
    let thinking_options: Vec<String> = THINKING_OPTIONS.iter().map(|s| s.to_string()).collect();

    let effort_idx = match p.config.reasoning.effort {
        ReasoningEffort::Default => 0,
        ReasoningEffort::Off => 1,
        ReasoningEffort::Minimal => 2,
        ReasoningEffort::Low => 3,
        ReasoningEffort::Medium => 4,
        ReasoningEffort::High => 5,
        ReasoningEffort::XHigh => 6,
        ReasoningEffort::Max => 7,
    };
    let format_idx = match p.config.reasoning.format {
        ReasoningFormat::Auto => 0,
        ReasoningFormat::Deepseek => 1,
        ReasoningFormat::DeepseekLegacy => 2,
        ReasoningFormat::None => 3,
    };
    let thinking_idx = match p.config.reasoning.enable_thinking {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };

    let open_snapshot = p.open_select.map(|s| s.to_string());

    // Reasoning Effort select.
    let effort_toggle = select_toggle(
        "reasoning-effort",
        &open_snapshot,
        p.on_set_open_select.clone(),
    );
    let pick_effort = {
        let config_snapshot = p.config.clone();
        let patch_handle = p.on_patch.clone();
        let close_handle = p.on_set_open_select.clone();
        Arc::new(move |idx: usize, window: &mut Window, cx: &mut App| {
            close_handle(None::<String>, window, cx);
            let effort = match idx {
                0 => ReasoningEffort::Default,
                1 => ReasoningEffort::Off,
                2 => ReasoningEffort::Minimal,
                3 => ReasoningEffort::Low,
                4 => ReasoningEffort::Medium,
                5 => ReasoningEffort::High,
                6 => ReasoningEffort::XHigh,
                _ => ReasoningEffort::Max,
            };
            let mut next = config_snapshot.clone();
            next.reasoning.effort = effort;
            patch_handle(next, window, cx);
        }) as OptionPickAction
    };

    // Reasoning Format select.
    let format_toggle = select_toggle(
        "reasoning-format",
        &open_snapshot,
        p.on_set_open_select.clone(),
    );
    let pick_format = {
        let config_snapshot = p.config.clone();
        let patch_handle = p.on_patch.clone();
        let close_handle = p.on_set_open_select.clone();
        Arc::new(move |idx: usize, window: &mut Window, cx: &mut App| {
            close_handle(None::<String>, window, cx);
            let format = match idx {
                0 => ReasoningFormat::Auto,
                1 => ReasoningFormat::Deepseek,
                2 => ReasoningFormat::DeepseekLegacy,
                _ => ReasoningFormat::None,
            };
            let mut next = config_snapshot.clone();
            next.reasoning.format = format;
            patch_handle(next, window, cx);
        }) as OptionPickAction
    };

    // Thinking Toggle (Qwen3) select.
    let thinking_toggle = select_toggle(
        "reasoning-thinking",
        &open_snapshot,
        p.on_set_open_select.clone(),
    );
    let pick_thinking = {
        let config_snapshot = p.config.clone();
        let patch_handle = p.on_patch.clone();
        let close_handle = p.on_set_open_select.clone();
        Arc::new(move |idx: usize, window: &mut Window, cx: &mut App| {
            close_handle(None::<String>, window, cx);
            let thinking = match idx {
                0 => None,
                1 => Some(true),
                _ => Some(false),
            };
            let mut next = config_snapshot.clone();
            next.reasoning.enable_thinking = thinking;
            patch_handle(next, window, cx);
        }) as OptionPickAction
    };

    let grid = div()
        .grid()
        .grid_cols(2)
        .gap(px(12.)) // gap-3
        .child(select_cell(
            theme,
            "Reasoning Effort",
            "reasoning-effort",
            &effort_options,
            Some(effort_idx),
            p.open_select == Some("reasoning-effort"),
            effort_toggle,
            pick_effort,
        ))
        .child(select_cell(
            theme,
            "Reasoning Format",
            "reasoning-format",
            &format_options,
            Some(format_idx),
            p.open_select == Some("reasoning-format"),
            format_toggle,
            pick_format,
        ))
        .child(select_cell(
            theme,
            "Thinking Toggle (Qwen3)",
            "reasoning-thinking",
            &thinking_options,
            Some(thinking_idx),
            p.open_select == Some("reasoning-thinking"),
            thinking_toggle,
            pick_thinking,
        ))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .text_color(theme.label_secondary)
                        .child("Reasoning Budget"),
                )
                .child(numeric_input_fixed(
                    theme,
                    "reasoning-budget",
                    px(144.),
                    p.budget_input,
                )), // w-36
        );
    card = card.child(grid);

    // Budget cutoff message (space-y-1).
    let mut message_row = div().flex().flex_col().gap(px(4.));
    message_row = message_row.child(
        div()
            .text_color(theme.label_secondary)
            .child("Reasoning Budget Cutoff Message"),
    );
    message_row = message_row.child(text_input_h7(
        theme,
        "reasoning-budget-message",
        p.budget_message_input,
    ));
    card = card.child(message_row);

    card
}

/// Builds the toggle callback for one select: flips its id in the host's `open_select`.
fn select_toggle(
    id: &str,
    open_snapshot: &Option<String>,
    handle: SetOpenSelectAction,
) -> WindowAction {
    let select_id = id.to_string();
    let snapshot = open_snapshot.clone();
    Arc::new(move |window: &mut Window, cx: &mut App| {
        let next = if snapshot.as_deref() == Some(select_id.as_str()) {
            None
        } else {
            Some(select_id.clone())
        };
        handle(next, window, cx);
    })
}

/// One grid cell: secondary label + right-aligned [`apple_select`] in a fixed-width wrapper
/// (native selects are auto-width; gpui needs an explicit width for the inline panel). The
/// trigger shows the selected option's label.
#[allow(clippy::too_many_arguments)]
fn select_cell(
    theme: &BibuTheme,
    label: &str,
    id: &str,
    options: &[String],
    selected_idx: Option<usize>,
    open: bool,
    on_toggle: WindowAction,
    on_pick: OptionPickAction,
) -> Div {
    let trigger_label = options
        .get(selected_idx.unwrap_or(0))
        .cloned()
        .unwrap_or_default();
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .child(
            div()
                .text_color(theme.label_secondary)
                .truncate()
                .child(SharedString::from(label)),
        )
        .child(div().w(px(176.)).child(apple_select(
            theme,
            id.to_string(),
            trigger_label,
            options,
            selected_idx,
            open,
            on_toggle,
            on_pick,
        )))
}
