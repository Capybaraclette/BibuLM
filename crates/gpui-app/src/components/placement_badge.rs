//! 1:1 ports of the components in `ui/src/components/PlacementBadge.tsx`,
//! styled through [`BibuTheme`].
//!
//! gpui 0.3 gaps (consistent with [`crate::components::primitives`] conventions):
//! - `title` tooltips have no `Div` equivalent and are skipped.
//! - Responsive breakpoints (`sm:`/`lg:`) don't exist; the desktop grid is
//!   always 6 columns.
//! - CSS width transitions (`transition-[width]`) and `tabular-nums` are
//!   unavailable and skipped.

use bibulm_core::{FitVerdict, MemoryComponentBreakdown, MemoryPlacementReport, PlacementStatus};
use gpui::{
    DefiniteLength, Div, FontWeight, Hsla, Length, ParentElement, SharedString, Styled, div, px,
};

use crate::components::primitives::{
    badge, badge_amber, badge_green, badge_purple, badge_red, badge_teal, card_inset, icon_svg,
    status_dot,
};
use crate::format::{breakdown_totals, format_mib, placement_totals};
use crate::theme::{BibuTheme, c_hex};

/// The `.apple-badge` color variants used by this module. Each variant pairs
/// the background/border/text colors it overrides on the base badge with the
/// text color that lucide icons inherit from (`currentColor`).
#[derive(Clone, Copy)]
enum BadgeVariant {
    Neutral,
    Green,
    Amber,
    Red,
    #[allow(dead_code)]
    Purple,
    #[allow(dead_code)]
    Teal,
}

impl BadgeVariant {
    fn paint(self, theme: &BibuTheme, badge: Div) -> Div {
        match self {
            Self::Neutral => badge,
            Self::Green => badge
                .bg(theme.signal_green_soft)
                .border_color(theme.signal_green_border)
                .text_color(theme.signal_green),
            Self::Amber => badge
                .bg(theme.signal_amber_soft)
                .border_color(theme.signal_amber_border)
                .text_color(theme.signal_amber),
            Self::Red => badge
                .bg(theme.signal_red_soft)
                .border_color(theme.signal_red_border)
                .text_color(theme.signal_red),
            Self::Purple => badge
                .bg(theme.signal_purple_soft)
                .border_color(theme.signal_purple_border)
                .text_color(theme.signal_purple),
            Self::Teal => badge
                .bg(theme.signal_teal_soft)
                .border_color(theme.signal_teal_border)
                .text_color(theme.signal_teal),
        }
    }

    fn text_color(self, theme: &BibuTheme) -> Hsla {
        match self {
            Self::Neutral => theme.label_secondary,
            Self::Green => theme.signal_green,
            Self::Amber => theme.signal_amber,
            Self::Red => theme.signal_red,
            Self::Purple => theme.signal_purple,
            Self::Teal => theme.signal_teal,
        }
    }
}

/// `.apple-badge` geometry (mirrors `badge_base`) with an icon child placed
/// before the label, matching the TSX `<icon/><label>` order. [`badge_base`]
/// appends the label as its only child, so the geometry is duplicated here.
fn badge_with_icon(
    theme: &BibuTheme,
    label: impl Into<SharedString>,
    icon_name: &str,
    variant: BadgeVariant,
) -> Div {
    let badge = div()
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
        // `w-3 h-3` = 12px; SVGs paint with their own text color, which in the
        // web UI is inherited from the badge's variant text color.
        .child(icon_svg(icon_name, px(12.), variant.text_color(theme)))
        .child(label.into());
    variant.paint(theme, badge)
}

/// `PlacementBadge` — where model weights/KV cache actually reside. The TSX
/// falls back to the `unknown` entry for unrecognized statuses; the Rust match
/// is exhaustive, so no fallback is needed. gpui has no `title` tooltips.
pub fn placement_badge(theme: &BibuTheme, status: PlacementStatus, compact: bool) -> Div {
    let (label, short, variant, icon): (&str, &str, BadgeVariant, &str) = match status {
        PlacementStatus::GpuOnly => ("100% GPU (VRAM)", "100% GPU", BadgeVariant::Green, "zap"),
        PlacementStatus::HybridGpuCpu => (
            "Hybrid (VRAM + RAM/CPU)",
            "Hybrid GPU+CPU",
            BadgeVariant::Amber,
            "layers",
        ),
        PlacementStatus::GpuSpilloverWarning => (
            "WDDM Shared Memory Spillover",
            "WDDM Spillover",
            BadgeVariant::Red,
            "alert-triangle",
        ),
        PlacementStatus::CpuOnly => (
            "CPU Only (System RAM)",
            "CPU Only",
            BadgeVariant::Neutral,
            "cpu",
        ),
        PlacementStatus::Unknown => (
            "Placement Pending",
            "Pending",
            BadgeVariant::Neutral,
            "help-circle",
        ),
    };
    badge_with_icon(theme, if compact { short } else { label }, icon, variant)
}

/// `FitVerdictBadge` — pre-load memory fit verdict.
pub fn fit_verdict_badge(theme: &BibuTheme, verdict: FitVerdict) -> Div {
    match verdict {
        FitVerdict::FullGpu => badge_green(theme, "Full GPU Fit"),
        FitVerdict::MoeHybrid => badge_teal(theme, "MoE Hybrid (VRAM+RAM)"),
        FitVerdict::PartialOffload => badge_amber(theme, "Partial GPU Offload"),
        FitVerdict::CpuOnly => badge(theme, "CPU / RAM Only"),
        FitVerdict::TooLarge => badge_red(theme, "Exceeds Memory"),
    }
}

/// `MemorySourceBadge` — provenance of the memory totals. Returns `None` for
/// absent or unrecognized sources, as the TSX does. The TSX `title` tooltips
/// have no gpui 0.3 equivalent and are skipped.
pub fn memory_source_badge(theme: &BibuTheme, source: Option<&str>) -> Option<Div> {
    let badge = match source? {
        "verified_logs" => badge_green(theme, "Verified (logs)"),
        "telemetry_reconciled" => badge_teal(theme, "Live OS + GGUF"),
        "estimated_gguf" => badge(theme, "Estimated (GGUF)"),
        "estimated_basalt" => badge(theme, "Estimated (Basalt)"),
        "estimated_vllm" => badge_purple(theme, "Estimated (vLLM)"),
        "estimated_strata" => badge_green(theme, "Estimated (Strata)"),
        _ => return None,
    };
    // `text-[10px]` overrides the base badge's 11px text size.
    Some(badge.text_size(px(10.)))
}

/// One row of the component breakdown (bar segment source + grid tile).
struct BreakdownItem {
    label: &'static str,
    vram: f64,
    ram: f64,
    color: Hsla,
    muted_note: Option<String>,
}

/// The `h-2.5 w-full rounded-full bg-control overflow-hidden flex border
/// border-hairline gap-px` track shared by both segmented bars.
fn segmented_bar(theme: &BibuTheme) -> Div {
    div()
        .h(px(10.))
        .w_full()
        .rounded_full()
        .bg(theme.bg_control)
        .overflow_hidden()
        .flex()
        .border_1()
        .border_color(theme.border_hairline)
        .gap(px(1.))
}

/// One bar segment: full height, `value / grand_total` of the track width. The
/// TSX `transition-[width]` animation has no gpui 0.3 equivalent and is
/// skipped, as are the segments' `title` tooltips.
fn bar_segment(grand_total: f64, value: f64, color: Hsla) -> Div {
    div()
        .h_full()
        .w(Length::Definite(DefiniteLength::Fraction(
            (value / grand_total) as f32,
        )))
        .bg(color)
}

/// Monospace family for `font-mono` text (mirrors `kbd_pill`: the web stack
/// collapses to the first family available per platform). `tabular-nums` has
/// no gpui 0.3 equivalent and is skipped.
fn mono_font() -> SharedString {
    if cfg!(windows) {
        SharedString::from("Consolas")
    } else {
        SharedString::from("SF Mono")
    }
}

/// The per-component VRAM & RAM breakdown grid. The web UI's responsive
/// classes are identical for both `compact` values and gpui has no
/// breakpoints, so the desktop layout is always 6 columns (`gap-1.5` = 6px).
fn breakdown_grid(theme: &BibuTheme, items: &[BreakdownItem]) -> Div {
    let mut grid = div().grid().grid_cols(6).gap(px(6.));

    for item in items {
        let active = item.vram > 0.5 || item.ram > 0.5;

        // `apple-card-inset px-2.5 py-1.5 text-[11px]`, dimmed when inactive.
        let mut tile = card_inset(theme).px(px(10.)).py(px(6.)).text_size(px(11.));
        if !active {
            tile = tile.opacity(0.65);
        }

        tile = tile.child(
            div()
                .flex()
                .items_center()
                .gap(px(6.))
                .text_color(theme.label_primary)
                .font_weight(FontWeight::MEDIUM)
                .truncate()
                .child(status_dot(item.color, px(8.)).flex_shrink_0())
                .child(div().truncate().child(item.label)),
        );

        match &item.muted_note {
            Some(note) => {
                tile = tile.child(
                    div()
                        .mt(px(2.))
                        .text_size(px(10.))
                        .font_family(mono_font())
                        .text_color(theme.label_tertiary)
                        .truncate()
                        .child(SharedString::from(note.as_str())),
                )
            }
            None => {
                // `gap-x-2 gap-y-0.5`: gpui has a single gap, so the
                // horizontal spacing wins.
                let mut values = div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.))
                    .mt(px(2.))
                    .font_family(mono_font())
                    .text_size(px(10.));
                if item.vram > 0.5 {
                    values = values.child(
                        div()
                            .text_color(theme.signal_green)
                            .font_weight(FontWeight::MEDIUM)
                            .child(SharedString::from(format!("V {}", format_mib(item.vram)))),
                    );
                }
                if item.ram > 0.5 {
                    values = values.child(
                        div()
                            .text_color(theme.signal_amber)
                            .font_weight(FontWeight::MEDIUM)
                            .child(SharedString::from(format!("R {}", format_mib(item.ram)))),
                    );
                }
                if !active {
                    values = values.child(div().text_color(theme.label_tertiary).child("0 MiB"));
                }
                tile = tile.child(values);
            }
        }

        grid = grid.child(tile);
    }

    grid
}

/// `ComponentBreakdownView` — macOS Storage-style segmented bar plus a grid of
/// per-component VRAM/RAM tiles.
///
/// gpui 0.3 gaps: segment `title` tooltips and the `transition-[width]`
/// animation are skipped; `tabular-nums` is unavailable. The web UI selects
/// identical responsive column classes for both `compact` values, so the
/// desktop grid is always 6 columns and `compact` has no visual effect.
pub fn component_breakdown_view(
    theme: &BibuTheme,
    breakdown: &MemoryComponentBreakdown,
    compact: bool,
    vision_disabled_saved_mib: f64,
    mtp_disabled_available_mib: f64,
) -> Div {
    let _ = compact; // Identical in both TSX branches; see module docs.

    let totals = breakdown_totals(breakdown);
    let grand_total = (totals.total_gpu + totals.total_cpu).max(1.0);

    let mut items = vec![BreakdownItem {
        label: "Dense / Core",
        vram: breakdown.dense_vram_mib,
        ram: breakdown.dense_ram_mib,
        color: theme.signal_green_fill,
        muted_note: None,
    }];

    if breakdown.moe_experts_vram_mib > 0.5 || breakdown.moe_experts_ram_mib > 0.5 {
        items.push(BreakdownItem {
            label: "MoE Experts",
            vram: breakdown.moe_experts_vram_mib,
            ram: breakdown.moe_experts_ram_mib,
            color: theme.signal_purple_fill,
            muted_note: None,
        });
    }

    if breakdown.mtp_vram_mib > 0.5
        || breakdown.mtp_ram_mib > 0.5
        || mtp_disabled_available_mib > 0.5
    {
        let muted_note = (breakdown.mtp_vram_mib <= 0.5
            && breakdown.mtp_ram_mib <= 0.5
            && mtp_disabled_available_mib > 0.5)
            .then(|| format!("Off ({} in GGUF)", format_mib(mtp_disabled_available_mib)));
        items.push(BreakdownItem {
            label: "MTP Heads",
            vram: breakdown.mtp_vram_mib,
            ram: breakdown.mtp_ram_mib,
            color: c_hex(0xd946ef),
            muted_note,
        });
    }

    if breakdown.ple_vram_mib > 0.5 || breakdown.ple_ram_mib > 0.5 || breakdown.ple_disk_mib > 0.5 {
        let muted_note = (breakdown.ple_vram_mib <= 0.5
            && breakdown.ple_ram_mib <= 0.5
            && breakdown.ple_disk_mib > 0.5)
            .then(|| format!("Lazy disk ({})", format_mib(breakdown.ple_disk_mib)));
        items.push(BreakdownItem {
            label: "Engram / PLE",
            vram: breakdown.ple_vram_mib,
            ram: breakdown.ple_ram_mib,
            color: c_hex(0xf97316),
            muted_note,
        });
    }

    if breakdown.vision_vram_mib > 0.5
        || breakdown.vision_ram_mib > 0.5
        || vision_disabled_saved_mib > 0.5
    {
        let muted_note = (breakdown.vision_vram_mib <= 0.5
            && breakdown.vision_ram_mib <= 0.5
            && vision_disabled_saved_mib > 0.5)
            .then(|| format!("Off (saves {})", format_mib(vision_disabled_saved_mib)));
        items.push(BreakdownItem {
            label: "Vision (mmproj)",
            vram: breakdown.vision_vram_mib,
            ram: breakdown.vision_ram_mib,
            color: theme.signal_amber_fill,
            muted_note,
        });
    }

    items.push(BreakdownItem {
        label: "KV Cache",
        vram: breakdown.kv_cache_vram_mib,
        ram: breakdown.kv_cache_ram_mib,
        color: c_hex(0x06b6d4),
        muted_note: None,
    });
    items.push(BreakdownItem {
        label: "Compute",
        vram: breakdown.compute_vram_mib,
        ram: breakdown.compute_ram_mib,
        color: theme.accent,
        muted_note: None,
    });

    // Stacked bar: VRAM segments first, then RAM at 50% opacity.
    let mut bar = segmented_bar(theme);
    for item in &items {
        if item.vram > 0.5 {
            bar = bar.child(bar_segment(grand_total, item.vram, item.color));
        }
    }
    for item in &items {
        if item.ram > 0.5 {
            let faded = Hsla {
                a: item.color.a * 0.5,
                ..item.color
            };
            bar = bar.child(bar_segment(grand_total, item.ram, faded));
        }
    }

    div()
        .flex_col()
        .gap(px(8.))
        .child(bar)
        .child(breakdown_grid(theme, &items))
}

/// `PlacementBar` — segmented memory bar. Renders the component breakdown when
/// one is available (non-compact, zero disabled-savings); otherwise falls back
/// to legacy per-buffer totals for saved benchmark rows without a breakdown.
pub fn placement_bar(
    theme: &BibuTheme,
    placement: &MemoryPlacementReport,
    breakdown: Option<&MemoryComponentBreakdown>,
) -> Div {
    let effective = breakdown.or(placement.estimated_breakdown.as_ref());
    if let Some(b) = effective {
        let bt = breakdown_totals(b);
        if bt.total_gpu > 0.0 || bt.total_cpu > 0.0 {
            return component_breakdown_view(theme, b, false, 0.0, 0.0);
        }
    }

    // Fallback for legacy saved benchmark rows without component breakdown.
    let t = placement_totals(placement, breakdown);
    let grand_total = (t.total_gpu + t.total_cpu).max(1.0);

    let segments: [(&str, f64, Hsla); 5] = [
        ("VRAM Weights", t.gpu_model, theme.signal_green_fill),
        ("VRAM KV", t.gpu_kv, c_hex(0x06b6d4)),
        ("VRAM Compute", t.gpu_compute, theme.accent),
        ("RAM Weights", t.cpu_model, theme.signal_amber_fill),
        ("RAM KV/Comp", t.cpu_kv + t.cpu_compute, c_hex(0xfb923c)),
    ];

    let mut bar = segmented_bar(theme);
    // `gap-x-4 gap-y-1`: gpui has a single gap, so the horizontal spacing wins.
    let mut legend = div()
        .flex()
        .flex_wrap()
        .gap(px(16.))
        .text_size(px(11.))
        .text_color(theme.label_secondary);

    for (label, value, color) in segments.iter().filter(|(_, v, _)| *v > 0.5) {
        bar = bar.child(bar_segment(grand_total, *value, *color));
        legend = legend.child(
            div()
                .flex()
                .items_center()
                .gap(px(6.))
                .child(status_dot(*color, px(8.)))
                .child(SharedString::from(format!("{label}:")))
                .child(
                    div()
                        .text_color(theme.label_primary)
                        .font_family(mono_font())
                        .font_weight(FontWeight::MEDIUM)
                        .child(SharedString::from(format_mib(*value))),
                ),
        );
    }

    div().flex_col().gap(px(8.)).child(bar).child(legend)
}
