//! 1:1 port of `ui/src/components/load-config/MemoryPreviewCard.tsx`, styled through
//! [`BibuTheme`] and reusing [`crate::components::placement_badge`] (`FitVerdictBadge`,
//! `ComponentBreakdownView`) plus the primitives in [`crate::components::primitives`].
//!
//! Pure, callback-driven view builder: the host view owns all state (the estimate, config,
//! `forceOverride`, `resettingVramAvg`) and supplies it through [`MemoryPreviewCardProps`];
//! backend calls (VRAM average reset/refresh) happen inside the host callbacks.
//!
//! gpui 0.3 gaps:
//! - The Reset/Refresh button's `title` tooltip and `animate-spin` icon animation have no
//!   gpui equivalent and are skipped.
//! - `tabular-nums` is unavailable; monospace font is used instead (as elsewhere).

use crate::components::placement_badge::{component_breakdown_view, fit_verdict_badge};
use crate::components::primitives::{badge_accent, badge_amber, badge_green, icon_svg};
use crate::components::widgets::mono_font;
use crate::format::format_mib;
use crate::theme::BibuTheme;
use bibulm_core::{GuardrailLevel, LoadConfig, MemoryEstimate};
use gpui::{
    AnyElement, App, Div, FontWeight, InteractiveElement, IntoElement, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use std::sync::Arc;

use super::field_primitives::checkbox;

/// `onForceOverrideChange` — toggles the guardrail force-load override.
pub type ForceOverrideAction = Arc<dyn Fn(bool, &mut Window, &mut App)>;

/// `onResetVramAvg` — resets (local) or refreshes (remote) live VRAM telemetry.
pub type ResetVramAvgAction = Arc<dyn Fn(&mut Window, &mut App)>;

pub struct MemoryPreviewCardProps<'a> {
    /// `estimate` — `None` renders the "Calculating…" placeholder.
    pub estimate: Option<&'a MemoryEstimate>,
    /// `config` — only `enable_vision`, `mtp_enabled`, and `mtp_spec_type` are read (breakdown
    /// savings badges, mirroring the TSX props).
    pub config: &'a LoadConfig,
    pub is_basalt: bool,
    pub is_vllm: bool,
    pub is_strata: bool,
    pub guardrail_level: GuardrailLevel,
    pub limit_dedicated_vram: bool,
    pub force_override: bool,
    pub resetting_vram_avg: bool,
    pub is_remote: bool,
    pub on_force_override_change: ForceOverrideAction,
    pub on_reset_vram_avg: ResetVramAvgAction,
}

/// Renders the memory preview strip (`px-5 py-3.5 bg-surface-inset border-b hairline`).
pub fn render_memory_preview_card(
    theme: &BibuTheme,
    props: &MemoryPreviewCardProps<'_>,
) -> impl IntoElement {
    let p = props;

    // vramExceedsAvail (TSX lines 36-42).
    let vram_exceeds_avail = p.limit_dedicated_vram
        && matches!(
            p.guardrail_level,
            GuardrailLevel::Balanced | GuardrailLevel::Strict
        )
        && p.estimate.is_some_and(|e| {
            e.available_vram_mib > 0.0 && e.total_vram_mib > e.available_vram_mib * 1.02
        });

    // guardrailBlocks (TSX lines 43-47).
    let guardrail_blocks = !p.is_remote
        && p.estimate.is_some_and(|e| {
            (matches!(p.guardrail_level, GuardrailLevel::Strict) && e.guardrail_warning.is_some())
                || vram_exceeds_avail
        });

    let mut card = div()
        .px(px(20.)) // px-5
        .py(px(14.)) // py-3.5
        .bg(theme.bg_surface_inset)
        .border_b_1()
        .border_color(theme.border_hairline)
        .flex()
        .flex_col()
        .gap(px(10.)); // space-y-2.5

    card = card.child(header_row(theme, p));

    if let Some(estimate) = p.estimate {
        if estimate.hardware_vram_total_mib > 0.0 {
            card = card.child(hardware_vram_row(theme, p, estimate));
        }

        // visionDisabledSavedMib / mtpDisabledAvailableMib (TSX lines 145-157).
        let vision_disabled_saved = if !p.config.enable_vision {
            estimate.vision_available_mib
        } else {
            0.0
        };
        let native_mtp_in_use = p.config.mtp_enabled
            && matches!(
                p.config.mtp_spec_type.as_deref(),
                None | Some("draft-mtp") | Some("mtp")
            );
        let mtp_disabled_available = if !p.is_basalt && !p.is_vllm && !native_mtp_in_use {
            estimate.mtp_available_mib
        } else {
            0.0
        };
        card = card.child(component_breakdown_view(
            theme,
            &estimate.breakdown,
            true, // compact
            vision_disabled_saved,
            mtp_disabled_available,
        ));
    }

    let guardrail_warning = p.estimate.and_then(|e| e.guardrail_warning.clone());
    if guardrail_warning.is_some() || guardrail_blocks {
        card = card.child(guardrail_box(
            theme,
            p,
            guardrail_warning.as_deref(),
            guardrail_blocks,
        ));
    }

    card
}

/// Header row: title + verdict/engine badges on the left, VRAM/RAM totals on the right.
fn header_row(theme: &BibuTheme, p: &MemoryPreviewCardProps<'_>) -> Div {
    let mut left = div().flex().items_center().gap(px(8.));

    left = left.child(
        div()
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(theme.label_primary)
            .child("Estimated Memory Breakdown"),
    );
    if let Some(estimate) = p.estimate {
        left = left.child(fit_verdict_badge(theme, estimate.fit_verdict));
    }
    if p.is_vllm {
        left = left.child(
            badge_accent(theme, "vLLM · PagedAttention")
                .font_family(mono_font())
                .text_size(px(10.)),
        );
    }
    if p.is_strata {
        left = left.child(
            badge_green(theme, "Strata · 3-Tier MoE")
                .font_family(mono_font())
                .text_size(px(10.)),
        );
    }

    let right: AnyElement = match p.estimate {
        Some(estimate) => {
            let mut row = div()
                .flex()
                .items_center()
                .gap(px(12.)) // gap-3
                .font_family(mono_font())
                .text_size(px(12.));

            let mut vram = div()
                .flex()
                .items_center()
                .text_color(theme.label_secondary);
            vram = vram.child("VRAM ").child(
                badge_green(theme, format_mib(estimate.total_vram_mib))
                    .font_weight(FontWeight::SEMIBOLD),
            );
            if estimate.available_vram_mib > 0.0 {
                vram = vram.child(
                    div()
                        .ml(px(6.)) // ml-1.5
                        .text_color(theme.label_tertiary)
                        .child(format!(
                            "/ {} free",
                            format_mib(estimate.available_vram_mib)
                        )),
                );
            }
            row = row.child(vram);

            let ram = div()
                .flex()
                .items_center()
                .text_color(theme.label_secondary);
            row = row.child(
                ram.child("RAM ").child(
                    badge_amber(theme, format_mib(estimate.total_ram_mib))
                        .font_weight(FontWeight::SEMIBOLD),
                ),
            );

            row.into_any_element()
        }
        None => div()
            .text_size(px(12.))
            .text_color(theme.label_tertiary)
            .child("Calculating…")
            .into_any_element(),
    };

    div()
        .flex()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .text_size(px(12.))
        .child(left)
        .child(right)
}

/// Hardware-VRAM telemetry row with the Reset Avg / Refresh VRAM button.
fn hardware_vram_row(
    theme: &BibuTheme,
    p: &MemoryPreviewCardProps<'_>,
    estimate: &MemoryEstimate,
) -> Div {
    let mut facts = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap_x(px(8.))
        .gap_y(px(2.))
        .min_w_0()
        .text_size(px(11.))
        .font_family(mono_font())
        .text_color(theme.label_secondary);

    facts = facts.child(
        div()
            .flex()
            .items_center()
            .whitespace_nowrap()
            .child("Real free VRAM: ")
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.accent_text)
                    .child(format_mib(estimate.available_vram_mib)),
            )
            .child(div().text_color(theme.label_tertiary).child(format!(
                " / {}",
                format_mib(estimate.hardware_vram_total_mib)
            ))),
    );

    facts = facts.child(div().text_color(theme.border_strong).child("•"));

    let in_use_label = if estimate.vram_sample_count > 0 {
        format!("In use (avg · {} samples): ", estimate.vram_sample_count)
    } else {
        "In use (avg): ".to_string()
    };
    facts = facts.child(
        div()
            .flex()
            .items_center()
            .whitespace_nowrap()
            .child(in_use_label)
            .child(
                div()
                    .text_color(theme.label_primary)
                    .child(format_mib(estimate.current_vram_used_mib)),
            ),
    );

    facts = facts.child(div().text_color(theme.border_strong).child("•"));

    if estimate.available_vram_mib >= estimate.total_vram_mib {
        facts = facts.child(
            div()
                .whitespace_nowrap()
                .text_color(theme.signal_green)
                .font_weight(FontWeight::MEDIUM)
                .child(format!(
                    "Headroom: +{}",
                    format_mib(estimate.available_vram_mib - estimate.total_vram_mib)
                )),
        );
    } else {
        facts = facts.child(
            div()
                .whitespace_nowrap()
                .text_color(theme.signal_red)
                .font_weight(FontWeight::SEMIBOLD)
                .child(format!(
                    "Short by {}",
                    format_mib(estimate.total_vram_mib - estimate.available_vram_mib)
                )),
        );
    }

    let reset_handle = p.on_reset_vram_avg.clone();
    let button_label = if p.is_remote {
        "Refresh VRAM"
    } else {
        "Reset Avg"
    };
    let mut button = div()
        .id("memory-reset-vram")
        .h(px(24.))
        .px(px(8.))
        .flex_shrink_0()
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
        .child(icon_svg("rotate-ccw", px(12.), theme.label_primary))
        .child(button_label)
        .on_click(move |_, window, cx| reset_handle(window, cx));
    if p.resetting_vram_avg {
        button = button.opacity(0.45).cursor_not_allowed();
    } else {
        let hover_bg = theme.bg_control_hover;
        let hover_border = theme.border_strong;
        button = button.hover(move |s| s.bg(hover_bg).border_color(hover_border));
    }

    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.))
        .rounded(px(8.)) // rounded-lg
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .px(px(12.))
        .py(px(6.))
        .child(facts)
        .child(button)
}

/// Guardrail warning box with the force-override checkbox (TSX lines 161-182). The whole row
/// is clickable (TSX wraps input+label in a `<label>`), toggling via [`ForceOverrideAction`].
fn guardrail_box(
    theme: &BibuTheme,
    p: &MemoryPreviewCardProps<'_>,
    warning: Option<&str>,
    blocks: bool,
) -> Div {
    let message = match warning {
        Some(text) => text.to_string(),
        None => {
            let total = p.estimate.map_or(0.0, |e| e.total_vram_mib);
            let available = p.estimate.map_or(0.0, |e| e.available_vram_mib);
            format!(
                "Estimated VRAM ({}) exceeds available dedicated VRAM ({}).",
                format_mib(total),
                format_mib(available)
            )
        }
    };

    let mut warn_box = div()
        .flex()
        .flex_col()
        .gap(px(6.)) // gap-1.5
        .rounded(px(12.)) // rounded-xl
        .bg(theme.signal_red_soft)
        .border_1()
        .border_color(theme.signal_red_border)
        .px(px(12.))
        .py(px(8.))
        .text_size(px(11.))
        .text_color(theme.signal_red);

    warn_box = warn_box.child(
        div()
            .flex()
            .items_start()
            .gap(px(8.))
            .child(div().flex_shrink_0().mt(px(2.)).child(icon_svg(
                "alert-triangle",
                px(16.),
                theme.signal_red,
            )))
            .child(div().min_w(px(0.)).child(message)),
    );

    if blocks {
        let level = match p.guardrail_level {
            GuardrailLevel::Strict => "strict",
            _ => "balanced",
        };
        let toggle_handle = p.on_force_override_change.clone();
        let next = !p.force_override;
        warn_box = warn_box.child(
            div()
                .id("guardrail-force-override")
                .flex()
                .items_center()
                .gap(px(8.))
                .pl(px(24.)) // pl-6
                .text_size(px(11.))
                .text_color(theme.label_primary)
                .cursor_pointer()
                .child(checkbox(
                    theme,
                    "guardrail-force-override-box",
                    p.force_override,
                ))
                .child(format!("Override {level} guardrail & force load anyway"))
                .on_click(move |_, window, cx| toggle_handle(next, window, cx)),
        );
    }

    warn_box
}
