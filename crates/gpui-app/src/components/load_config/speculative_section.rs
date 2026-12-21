//! 1:1 port of `ui/src/components/load-config/SpeculativeSection.tsx`, styled through
//! [`BibuTheme`] and the primitives in [`crate::components::primitives`] /
//! [`crate::components::widgets`].
//!
//! Pure, callback-driven view builder. The host view owns all state: the config snapshot, the
//! four numeric input entities (draft max/min/p-min/gpu-layers — seeded from config and
//! observed for changes), the async draft-compatibility report (`checkDraftModelCompatibility`
//! in TSX), and which select dropdown is open. All `onPatch` side effects are reproduced here:
//! the MTP toggle seeds `draft_max` to 3 when enabling, and each select pick patches a full
//! config clone via [`SpeculativePatchAction`].
//!
//! gpui 0.3 gaps:
//! - `sm:grid-cols-4` / `sm:grid-cols-3` breakpoints have no gpui equivalent; the wide layout
//!   (4/3 columns) is used unconditionally.
//! - Native `<select>` dropdowns float over content; [`apple_select`] renders the open panel
//!   inline (pushing layout). The host tracks one open select id across the modal.
//! - `<code>` inline styling renders as plain text.

// gpui callbacks are single-threaded by design (`Window`/`App` are `!Send`), so the
// `Arc<dyn Fn(...)>` callback props are intentionally non-`Send`.
#![allow(clippy::arc_with_non_send_sync)]

use crate::components::primitives::{
    ToggleColor, ToggleSize, badge_purple, card_inset, icon_svg, toggle_switch,
};
use crate::components::widgets::mono_font;
use crate::format::format_bytes;
use crate::theme::BibuTheme;
use bibulm_core::{DraftCompatibilityLevel, DraftCompatibilityReport, LoadConfig};
use bibulm_link::RemoteDraftCandidate;
use bibulm_models::library::LocalModelEntry;
use gpui::{
    App, Div, Entity, FontWeight, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use gpui_component::input::InputState;
use std::sync::Arc;

use super::field_primitives::{OptionPickAction, WindowAction, apple_select, numeric_input_full};

/// `onPatch` — receives the mutated full-config clone (see module docs).
pub type SpeculativePatchAction = Arc<dyn Fn(LoadConfig, &mut Window, &mut App)>;

/// `onSetOpenSelect` — sets the open dropdown select id (`None` closes all).
pub type SetOpenSelectAction = Arc<dyn Fn(Option<String>, &mut Window, &mut App)>;

pub struct SpeculativeSectionProps<'a> {
    pub model: &'a LocalModelEntry,
    pub config: &'a LoadConfig,
    /// `draftModels` — remote draft candidates for the External Draft Model picker.
    pub draft_models: &'a [RemoteDraftCandidate],
    #[allow(dead_code)]
    pub is_remote: bool,
    /// Async `checkDraftModelCompatibility` result (TSX `compatReport`; `None` → no box).
    pub compat_report: Option<&'a DraftCompatibilityReport>,
    /// Input entity for `draft_max` (placeholder "3" / "Auto"); host parses `Option<u32>`.
    pub draft_max_input: &'a Entity<InputState>,
    /// Input entity for `draft_min`; host parses `Option<u32>`.
    pub draft_min_input: &'a Entity<InputState>,
    /// Input entity for `draft_p_min` (float, step 0.05 / any); host parses `Option<f32>`.
    pub draft_p_min_input: &'a Entity<InputState>,
    /// Input entity for `draft_gpu_layers`; host parses `Option<u32>`.
    pub draft_gpu_layers_input: &'a Entity<InputState>,
    /// Id of the currently open dropdown select (one across the modal), or `None`.
    pub open_select: Option<&'a str>,
    pub on_patch: SpeculativePatchAction,
    pub on_set_open_select: SetOpenSelectAction,
}

/// `specTypeUsesExternalDraft` — true when any comma-separated token starts with `draft-`
/// and is not `draft-mtp`. Exported for parity with the TSX export.
pub fn spec_type_uses_external_draft(spec_type: Option<&str>) -> bool {
    let Some(spec_type) = spec_type else {
        return false;
    };
    spec_type.split(',').any(|tok| {
        let t = tok.trim().to_lowercase();
        t.starts_with("draft-") && t != "draft-mtp"
    })
}

/// MTP Flag select option values (TSX `<option>` order).
const SPEC_TYPE_OPTIONS: [&str; 14] = [
    "draft-mtp",
    "mtp",
    "draft-simple",
    "draft-eagle3",
    "draft-dflash",
    "draft-dspark",
    "draft-dflash2",
    "draft-lilicorr",
    "ngram-simple",
    "ngram-map-k",
    "ngram-map-k4v",
    "ngram-mod",
    "ngram-cache",
    "none",
];

/// External-branch Spec Type select option values (`""` = Auto first).
const EXTERNAL_SPEC_TYPE_OPTIONS: [&str; 7] = [
    "",
    "draft-dspark",
    "draft-dflash",
    "draft-dflash2",
    "draft-lilicorr",
    "draft-eagle3",
    "draft-simple",
];

/// External-branch Spec Type select option labels.
const EXTERNAL_SPEC_TYPE_LABELS: [&str; 7] = [
    "Auto (llama.cpp detect)",
    "draft-dspark",
    "draft-dflash",
    "draft-dflash2",
    "draft-lilicorr",
    "draft-eagle3",
    "draft-simple",
];

/// Renders the MTP & Speculative Decoding card.
pub fn render_speculative_section(
    theme: &BibuTheme,
    props: &SpeculativeSectionProps<'_>,
) -> impl IntoElement {
    let p = props;
    let active_spec_type = p.config.mtp_spec_type.as_deref().unwrap_or("draft-mtp");

    // Card shell: purple when MTP is on or the model has MTP heads, else apple-card-inset.
    let mut card = if p.config.mtp_enabled || p.model.has_mtp {
        div()
            .rounded(px(12.)) // rounded-xl
            .border_1()
            .border_color(theme.signal_purple_border)
            .bg(theme.signal_purple_soft)
            .p(px(16.)) // p-4
            .flex()
            .flex_col()
            .gap(px(12.)) // space-y-3
    } else {
        card_inset(theme).p(px(16.)).flex().flex_col().gap(px(12.))
    };

    // Header row: Zap icon + title (+ MTP heads badge) … MTP toggle.
    let mut title_row = div()
        .flex()
        .items_center()
        .flex_wrap()
        .gap(px(8.)) // gap-2
        .child(
            div()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child("Multi-Token Prediction (MTP) & Speculative Decoding"),
        );
    if p.model.has_mtp {
        let layers = if p.model.mtp_layer_count == 0 {
            1
        } else {
            p.model.mtp_layer_count
        };
        let size_suffix = if p.model.mtp_bytes > 0 {
            format!(" · {}", format_bytes(p.model.mtp_bytes))
        } else {
            String::new()
        };
        title_row = title_row.child(
            badge_purple(
                theme,
                format!("MTP Heads Detected ({layers}L{size_suffix})"),
            )
            .font_family(mono_font())
            .text_size(px(10.)),
        );
    }

    let patch_handle = p.on_patch.clone();
    let config_snapshot = p.config.clone();
    let mtp_toggle = toggle_switch(
        theme,
        "spec-mtp-enabled",
        p.config.mtp_enabled,
        ToggleColor::Accent,
        ToggleSize::Md,
        false,
    )
    .on_click(move |_, window, cx| {
        let mut next = config_snapshot.clone();
        let enabled = !next.mtp_enabled;
        next.mtp_enabled = enabled;
        // TSX: draft_max: v ? (config.draft_max ?? 3) : config.draft_max
        if enabled && next.draft_max.is_none() {
            next.draft_max = Some(3);
        }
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
                .min_w(px(0.))
                .child(div().flex_shrink_0().child(icon_svg("zap", px(16.), theme.signal_purple)))
                .child(
                    div()
                        .min_w(px(0.))
                        .child(title_row)
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.label_secondary)
                                .child("Use native GGUF MTP heads (--spec-type draft-mtp) or an external draft model to accelerate token generation."),
                        ),
                ),
        )
        .child(mtp_toggle);
    card = card.child(header);

    let open_snapshot = p.open_select.map(|s| s.to_string());

    if p.config.mtp_enabled {
        // Enabled branch: space-y-2.5 pt-2 border-t hairline.
        let mut body = div()
            .flex()
            .flex_col()
            .gap(px(10.)) // space-y-2.5
            .pt(px(8.)) // pt-2
            .border_t_1()
            .border_color(theme.border_hairline);

        // grid-cols-2 sm:grid-cols-4 gap-2.5 (breakpoint gap: always 4 columns).
        let mtp_flag_open = p.open_select == Some("spec-mtp-flag");
        let mtp_flag_toggle = select_toggle(
            "spec-mtp-flag",
            &open_snapshot,
            p.on_set_open_select.clone(),
        );
        let pick_mtp_flag = {
            let patch_handle = p.on_patch.clone();
            let config_snapshot = p.config.clone();
            let close_handle = p.on_set_open_select.clone();
            Arc::new(move |idx: usize, window: &mut Window, cx: &mut App| {
                close_handle(None::<String>, window, cx);
                let mut next = config_snapshot.clone();
                // TSX patches mtp_spec_type unconditionally (never null in this select).
                next.mtp_spec_type =
                    Some(SPEC_TYPE_OPTIONS[idx.min(SPEC_TYPE_OPTIONS.len() - 1)].to_string());
                patch_handle(next, window, cx);
            }) as OptionPickAction
        };

        let spec_type_options: Vec<String> =
            SPEC_TYPE_OPTIONS.iter().map(|s| s.to_string()).collect();
        let selected_idx = p
            .config
            .mtp_spec_type
            .as_deref()
            .and_then(|v| spec_type_options.iter().position(|o| o == v));

        body = body.child(
            div()
                .grid()
                .grid_cols(4)
                .gap(px(10.)) // gap-2.5
                .child(grid_cell(
                    theme,
                    "MTP Flag (--spec-type)",
                    div().font_family(mono_font()).child(apple_select(
                        theme,
                        "spec-mtp-flag".to_string(),
                        active_spec_type.to_string(),
                        &spec_type_options,
                        selected_idx,
                        mtp_flag_open,
                        mtp_flag_toggle,
                        pick_mtp_flag,
                    )),
                ))
                .child(grid_cell(
                    theme,
                    "Draft Max (--spec-draft-n-max)",
                    numeric_input_full(theme, "spec-draft-max", p.draft_max_input),
                ))
                .child(grid_cell(
                    theme,
                    "Draft Min",
                    numeric_input_full(theme, "spec-draft-min", p.draft_min_input),
                ))
                .child(grid_cell(
                    theme,
                    "Draft P-Min",
                    numeric_input_full(theme, "spec-draft-p-min", p.draft_p_min_input),
                )),
        );

        if spec_type_uses_external_draft(Some(active_spec_type)) {
            // External-draft sub-block: space-y-2 pt-2 border-t hairline.
            let mut sub = div()
                .flex()
                .flex_col()
                .gap(px(8.)) // space-y-2
                .pt(px(8.)) // pt-2
                .border_t_1()
                .border_color(theme.border_hairline);

            if p.config.draft_model_path.is_none() {
                sub = sub.child(amber_warning_box(theme, active_spec_type));
            }

            sub = sub.child(external_draft_picker(theme, p, &open_snapshot));

            if p.config.draft_model_path.is_some() {
                // grid-cols-2 sm:grid-cols-3 gap-2.5 with the single GPU-layers cell.
                sub = sub.child(
                    div()
                        .grid()
                        .grid_cols(3)
                        .gap(px(10.)) // gap-2.5
                        .child(grid_cell(
                            theme,
                            "Draft GPU Layers (-ngld)",
                            numeric_input_full(
                                theme,
                                "spec-draft-gpu-layers",
                                p.draft_gpu_layers_input,
                            ),
                        )),
                );
            }

            body = body.child(sub);
        }

        card = card.child(body);
    } else {
        // Disabled branch: space-y-2 pt-2 border-t hairline.
        let mut body = div()
            .flex()
            .flex_col()
            .gap(px(8.)) // space-y-2
            .pt(px(8.)) // pt-2
            .border_t_1()
            .border_color(theme.border_hairline);

        body = body.child(external_draft_picker(theme, p, &open_snapshot));

        if p.config.draft_model_path.is_some() {
            // grid-cols-2 sm:grid-cols-3 gap-2.5 (breakpoint gap: always 3 columns).
            let spec_type_value =
                if spec_type_uses_external_draft(p.config.mtp_spec_type.as_deref()) {
                    p.config.mtp_spec_type.clone().unwrap_or_default()
                } else {
                    String::new()
                };
            let selected_idx = EXTERNAL_SPEC_TYPE_OPTIONS
                .iter()
                .position(|o| *o == spec_type_value);

            let spec_type_open = p.open_select == Some("spec-spec-type");
            let spec_type_toggle = select_toggle(
                "spec-spec-type",
                &open_snapshot,
                p.on_set_open_select.clone(),
            );
            let pick_spec_type = {
                let patch_handle = p.on_patch.clone();
                let config_snapshot = p.config.clone();
                let close_handle = p.on_set_open_select.clone();
                Arc::new(move |idx: usize, window: &mut Window, cx: &mut App| {
                    close_handle(None::<String>, window, cx);
                    let mut next = config_snapshot.clone();
                    // TSX: mtp_spec_type: e.target.value || null
                    let value =
                        EXTERNAL_SPEC_TYPE_OPTIONS[idx.min(EXTERNAL_SPEC_TYPE_OPTIONS.len() - 1)];
                    next.mtp_spec_type = if value.is_empty() {
                        None
                    } else {
                        Some(value.to_string())
                    };
                    patch_handle(next, window, cx);
                }) as OptionPickAction
            };

            let spec_type_labels: Vec<String> = EXTERNAL_SPEC_TYPE_LABELS
                .iter()
                .map(|s| s.to_string())
                .collect();

            body = body.child(
                div()
                    .grid()
                    .grid_cols(3)
                    .gap(px(10.)) // gap-2.5
                    .child(grid_cell(
                        theme,
                        "Spec Type (--spec-type)",
                        div().font_family(mono_font()).child(apple_select(
                            theme,
                            "spec-spec-type".to_string(),
                            spec_type_labels
                                .get(selected_idx.unwrap_or(0))
                                .cloned()
                                .unwrap_or_default(),
                            &spec_type_labels,
                            selected_idx,
                            spec_type_open,
                            spec_type_toggle,
                            pick_spec_type,
                        )),
                    ))
                    .child(grid_cell(
                        theme,
                        "Draft GPU Layers (-ngld)",
                        numeric_input_full(
                            theme,
                            "spec-draft-gpu-layers-ext",
                            p.draft_gpu_layers_input,
                        ),
                    ))
                    .child(grid_cell(
                        theme,
                        "Draft Max (--spec-draft-n-max)",
                        numeric_input_full(theme, "spec-draft-max-ext", p.draft_max_input),
                    ))
                    .child(grid_cell(
                        theme,
                        "Draft Min (--spec-draft-n-min)",
                        numeric_input_full(theme, "spec-draft-min-ext", p.draft_min_input),
                    ))
                    .child(grid_cell(
                        theme,
                        "Draft P-Min (--spec-draft-p-min)",
                        numeric_input_full(theme, "spec-draft-p-min-ext", p.draft_p_min_input),
                    )),
            );
        }

        card = card.child(body);
    }

    card
}

/// `externalDraftPicker` — label row with the `w-72` draft-model select plus the optional
/// compatibility-report box (`space-y-2`).
fn external_draft_picker(
    theme: &BibuTheme,
    p: &SpeculativeSectionProps<'_>,
    open_snapshot: &Option<String>,
) -> Div {
    let mut options = vec!["None (Disabled)".to_string()];
    for candidate in p.draft_models {
        options.push(format!(
            "{} ({})",
            candidate.display_name,
            candidate.quantization.as_deref().unwrap_or("GGUF")
        ));
    }

    // Selected index: 0 = None; otherwise the position of `draft_model_path` in the path list.
    let selected_idx = match p.config.draft_model_path.as_deref() {
        None => Some(0),
        Some(path) => {
            let lossy = path.to_string_lossy();
            p.draft_models
                .iter()
                .position(|m| m.path == lossy.as_ref())
                .map(|idx| idx + 1)
        }
    };

    let trigger_label = options
        .get(selected_idx.unwrap_or(0))
        .cloned()
        .unwrap_or_else(|| "None (Disabled)".to_string());

    let picker_open = p.open_select == Some("spec-draft-picker");
    let picker_toggle = select_toggle(
        "spec-draft-picker",
        open_snapshot,
        p.on_set_open_select.clone(),
    );
    let pick_draft = {
        let patch_handle = p.on_patch.clone();
        let config_snapshot = p.config.clone();
        let close_handle = p.on_set_open_select.clone();
        let paths: Vec<String> = p.draft_models.iter().map(|m| m.path.clone()).collect();
        Arc::new(move |idx: usize, window: &mut Window, cx: &mut App| {
            close_handle(None::<String>, window, cx);
            let mut next = config_snapshot.clone();
            // TSX: draft_model_path: e.target.value || null
            match idx.checked_sub(1).and_then(|i| paths.get(i)) {
                Some(path) => next.draft_model_path = Some(std::path::PathBuf::from(path)),
                None => next.draft_model_path = None,
            }
            patch_handle(next, window, cx);
        }) as OptionPickAction
    };

    let mut column = div().flex().flex_col().gap(px(8.)); // space-y-2

    let row = div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .child(
            div()
                .text_color(theme.label_secondary)
                .flex_shrink_0()
                .child("External Draft Model (-md)"),
        )
        .child(
            div()
                .w(px(288.)) // w-72 (TSX max-w-full has no gpui equivalent; the modal is wider)
                .child(apple_select(
                    theme,
                    "spec-draft-picker".to_string(),
                    trigger_label,
                    &options,
                    selected_idx,
                    picker_open,
                    picker_toggle,
                    pick_draft,
                )),
        );
    column = column.child(row);

    if let Some(report) = p.compat_report {
        column = column.child(compat_report_box(theme, report));
    }

    column
}

/// Compatibility-report box colored by [`DraftCompatibilityLevel`] with icon, title and the
/// indented reason lines (`pl-5 opacity-90`).
fn compat_report_box(theme: &BibuTheme, report: &DraftCompatibilityReport) -> Div {
    let (bg, border, fg, icon_name, title) = match report.level {
        DraftCompatibilityLevel::Compatible => (
            theme.signal_green_soft,
            theme.signal_green_border,
            theme.signal_green,
            "check-circle-2",
            "Draft Tokenizer Verified Compatible",
        ),
        DraftCompatibilityLevel::Warning => (
            theme.signal_amber_soft,
            theme.signal_amber_border,
            theme.signal_amber,
            "alert-triangle",
            "Draft Compatibility Warning",
        ),
        DraftCompatibilityLevel::Incompatible => (
            theme.signal_red_soft,
            theme.signal_red_border,
            theme.signal_red,
            "x-circle",
            "Incompatible Draft Tokenizer",
        ),
    };

    let mut report_box = div()
        .rounded(px(8.)) // rounded-lg
        .border_1()
        .border_color(border)
        .bg(bg)
        .px(px(12.)) // px-3
        .py(px(8.)) // py-2
        .text_size(px(11.))
        .text_color(fg)
        .flex()
        .flex_col()
        .gap(px(2.)); // space-y-0.5

    let mut header = div()
        .flex()
        .items_center()
        .gap(px(6.))
        .font_weight(FontWeight::SEMIBOLD);
    header = header.child(
        div()
            .flex_shrink_0()
            .child(icon_svg(icon_name, px(14.), fg)),
    );
    header = header.child(title);
    report_box = report_box.child(header);

    for reason in &report.reasons {
        report_box = report_box.child(div().pl(px(20.)).opacity(0.9).child(reason.clone()));
    }

    report_box
}

/// Amber warning shown when an external spec type is active but no draft model is selected.
fn amber_warning_box(theme: &BibuTheme, active_spec_type: &str) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(8.)) // gap-2
        .rounded(px(8.)) // rounded-lg
        .border_1()
        .border_color(theme.signal_amber_border)
        .bg(theme.signal_amber_soft)
        .px(px(12.)) // px-3
        .py(px(8.)) // py-2
        .text_size(px(11.))
        .text_color(theme.signal_amber)
        .child(div().flex_shrink_0().child(icon_svg("alert-triangle", px(14.), theme.signal_amber)))
        .child(format!(
            "Spec type {active_spec_type} requires selecting an External Draft Model (-md) below to be active."
        ))
}

/// One grid cell: 11px secondary label above the control (`flex flex-col gap-1`).
fn grid_cell(theme: &BibuTheme, label: &str, control: impl IntoElement) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(4.)) // gap-1
        .child(
            div()
                .text_size(px(11.))
                .text_color(theme.label_secondary)
                .child(SharedString::from(label)),
        )
        .child(control)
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
