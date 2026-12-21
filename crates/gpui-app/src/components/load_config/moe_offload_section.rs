//! 1:1 port of `ui/src/components/load-config/MoeOffloadSection.tsx` (including the exported
//! `TensorOverridesEditor`), styled through [`BibuTheme`] and the primitives in
//! [`crate::components::primitives`] / [`crate::components::widgets`].
//!
//! Pure, callback-driven view builder. The host view owns all state (config, the expert-count
//! input/slider entities, per-rule override inputs) and supplies it through
//! [`MoeOffloadSectionProps`]. All TSX `onPatch` side effects — `gpu_layers: 999` when leaving
//! Full GPU, the `recommendedNcpuMoe ?? floor(maxMoeLayers / 2)` init for Smart Hybrid, and the
//! default custom rule seed — are reproduced here in [`apply_moe_mode`] and passed to the host
//! as a mutated full-config clone via [`MoePatchAction`]; the host applies it as a patch
//! (typically by replacing its own config).
//!
//! gpui 0.3 gaps:
//! - `<input type="range">` maps to `gpui-component`'s [`SliderState`] entity (host-owned);
//!   clamping (`0..=maxMoeLayers`) happens in the host's change handler, mirroring TSX.
//! - `<code>` inline styling for `--n-cpu-moe` / override placeholders renders as plain text.
//! - The Auto-Fit button's `hover:brightness-110` is approximated with the brighter purple fill
//!   (`signal_purple_fill`), same convention as [`crate::components::primitives::btn_primary`].
//! - Ghost-button hover recolor to `--signal-red` does not apply to SVG icons (gpui paints them
//!   independently of text color).

use crate::components::primitives::{btn_ghost, icon_svg, segmented_bar, segmented_item};
use crate::components::widgets::{mono_font, styled_slider};
use crate::theme::{BibuTheme, c_hex, c_rgba};
use bibulm_core::{LoadConfig, MoeOffloadMode, TensorOverride};
use gpui::{
    App, BoxShadow, Div, ElementId, Entity, FontWeight, InteractiveElement, IntoElement,
    ParentElement, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
};
use gpui_component::input::{Input, InputState};
use gpui_component::slider::SliderState;
use std::sync::Arc;

/// `onPatch` — receives the mutated full-config clone (see module docs).
pub type MoePatchAction = Arc<dyn Fn(LoadConfig, &mut Window, &mut App)>;

/// `onAutoFitMoe` — runs the Auto-Fit MoE backend call in the host.
pub type AutoFitMoeAction = Arc<dyn Fn(&mut Window, &mut App)>;

/// `onRemoveOverride` / `onAddOverride` — tensor override rule list mutations.
pub type RemoveOverrideAction = Arc<dyn Fn(usize, &mut Window, &mut App)>;
pub type AddOverrideAction = Arc<dyn Fn(&mut Window, &mut App)>;

pub struct MoeOffloadSectionProps<'a> {
    pub config: &'a LoadConfig,
    /// `maxLayers` — carried for parity with the TSX props (unused in its body).
    #[allow(dead_code)]
    pub max_layers: u32,
    pub max_moe_layers: u32,
    pub recommended_n_cpu_moe: Option<u32>,
    /// Host-owned input entity for the expert-count number field (`w-16 h-7`); the host parses
    /// and clamps to `0..=max_moe_layers` on change (TSX `onChange`), then patches.
    pub expert_count_input: &'a Entity<InputState>,
    /// Host-owned slider entity for the expert-count range (`w-full`); seed with
    /// [`crate::components::widgets::set_slider_value`] from `config.moe_offload.value`.
    pub expert_slider: &'a Entity<SliderState>,
    /// Parallel input entities for each custom override rule's pattern field; must stay
    /// aligned with `config.moe_offload.value` (TSX edits rule `idx` in place).
    pub override_pattern_inputs: &'a [Entity<InputState>],
    /// Parallel input entities for each custom override rule's buffer field.
    pub override_buffer_inputs: &'a [Entity<InputState>],
    pub on_auto_fit_moe: AutoFitMoeAction,
    pub on_remove_override: RemoveOverrideAction,
    pub on_add_override: AddOverrideAction,
    pub on_patch: MoePatchAction,
}

/// The four segmented mode ids (TSX `setMoeModeKind` keys).
const MODE_FULL_GPU: &str = "full_gpu";
const MODE_ALL_CPU: &str = "all_experts_cpu";
const MODE_SMART_HYBRID: &str = "first_n_layers_experts_cpu";
const MODE_CUSTOM: &str = "custom_overrides";

/// Reproduced TSX `setMoeModeKind` side effects (gpu_layers 999, Smart Hybrid init value).
fn apply_moe_mode(
    config: &mut LoadConfig,
    kind: &str,
    max_moe_layers: u32,
    recommended: Option<u32>,
) {
    match kind {
        MODE_FULL_GPU => config.moe_offload = MoeOffloadMode::FullGpu,
        MODE_ALL_CPU => {
            config.moe_offload = MoeOffloadMode::AllExpertsCpu;
            config.gpu_layers = Some(999);
        }
        MODE_SMART_HYBRID => {
            let init_n = recommended.unwrap_or(max_moe_layers / 2);
            config.moe_offload = MoeOffloadMode::FirstNLayersExpertsCpu(init_n.max(1));
            config.gpu_layers = Some(999);
        }
        _ => {
            config.moe_offload = MoeOffloadMode::CustomOverrides(vec![TensorOverride {
                pattern: "blk\\.\\d+\\.ffn_.*_exps\\.weight".to_string(),
                buffer: "CPU".to_string(),
            }]);
            config.gpu_layers = Some(999);
        }
    }
}

fn mode_kind(mode: &MoeOffloadMode) -> &'static str {
    match mode {
        MoeOffloadMode::FullGpu => MODE_FULL_GPU,
        MoeOffloadMode::AllExpertsCpu => MODE_ALL_CPU,
        MoeOffloadMode::FirstNLayersExpertsCpu(_) => MODE_SMART_HYBRID,
        MoeOffloadMode::CustomOverrides(_) => MODE_CUSTOM,
    }
}

/// Renders the purple MoE offloading card.
pub fn render_moe_offload_section(
    theme: &BibuTheme,
    props: &MoeOffloadSectionProps<'_>,
) -> impl IntoElement {
    let p = props;
    let active_kind = mode_kind(&p.config.moe_offload);

    let autofit_handle = p.on_auto_fit_moe.clone();
    let autofit_button = div()
        .id("moe-autofit")
        .h(px(32.)) // h-8
        .px(px(12.)) // px-3
        .rounded(px(8.)) // rounded-lg
        .bg(theme.signal_purple)
        .text_color(c_hex(0xffffff))
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.)) // gap-1.5
        .flex_shrink_0()
        .cursor_pointer()
        .shadow(vec![
            BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.1)).blur_radius(px(2.)),
        ])
        .child(icon_svg("sparkles", px(14.), c_hex(0xffffff)))
        .child("Auto-Fit MoE to VRAM")
        .hover(|s| s.bg(theme.signal_purple_fill)) // brightness-110 approximation
        .on_click(move |_, window, cx| autofit_handle(window, cx));

    let mut header = div().flex().items_center().justify_between().gap(px(8.));
    header = header.child(
        div()
            .flex()
            .items_center()
            .gap(px(10.)) // gap-2.5
            .child(
                div()
                    .flex_shrink_0()
                    .child(icon_svg("layers", px(16.), theme.signal_purple)),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("MoE Selective VRAM / RAM Offloading"),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child(
                                "Keep attention, shared experts & KV cache on GPU VRAM; spill only \
                                 routed MoE experts to System RAM.",
                            ),
                    ),
            ),
    );
    header = header.child(autofit_button);

    // apple-segmented grid-cols-4 w-full → equal-width items in a flex bar.
    let mut segmented = segmented_bar(theme).w_full();
    for (kind, label) in [
        (MODE_FULL_GPU, "Full GPU"),
        (MODE_ALL_CPU, "All Experts RAM"),
        (MODE_SMART_HYBRID, "Smart Hybrid"),
        (MODE_CUSTOM, "Custom Rules"),
    ] {
        let patch_handle = p.on_patch.clone();
        let mut next = p.config.clone();
        apply_moe_mode(&mut next, kind, p.max_moe_layers, p.recommended_n_cpu_moe);
        segmented = segmented.child(
            segmented_item(
                theme,
                format!("moe-mode-{kind}"),
                label,
                active_kind == kind,
            )
            .py(px(6.)) // py-1.5
            .text_size(px(11.))
            .flex_1()
            .on_click(move |_, window, cx| patch_handle(next.clone(), window, cx)),
        );
    }

    let mut card = div()
        .rounded(px(12.)) // rounded-xl
        .border_1()
        .border_color(theme.signal_purple_border)
        .bg(theme.signal_purple_soft)
        .p(px(16.)) // p-4
        .flex()
        .flex_col()
        .gap(px(12.)); // space-y-3

    card = card.child(header).child(segmented);

    if active_kind == MODE_SMART_HYBRID {
        card = card.child(smart_hybrid_controls(theme, p));
    } else if let MoeOffloadMode::CustomOverrides(rules) = &p.config.moe_offload {
        card = card.child(tensor_overrides_editor(theme, p, rules));
    }

    card
}

/// Smart Hybrid branch: label row with VRAM-layer count + clamped number input, then the range
/// slider (`space-y-1.5 pt-1`).
fn smart_hybrid_controls(theme: &BibuTheme, p: &MoeOffloadSectionProps<'_>) -> Div {
    let current_n = match &p.config.moe_offload {
        MoeOffloadMode::FirstNLayersExpertsCpu(n) => *n,
        _ => 0,
    };
    let on_vram = p.max_moe_layers.saturating_sub(current_n); // Math.max(0, …)

    let mut row = div().flex().items_center().justify_between();
    row = row.child(
        div()
            .text_color(theme.label_primary)
            .child("Routed MoE Expert Layers on CPU RAM (--n-cpu-moe)"),
    );

    // Host parses/clamps the input (TSX onChange clamps to 0..=maxMoeLayers) and patches.
    let count_input = div()
        .id("moe-expert-count")
        .w(px(64.)) // w-16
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
        .child(Input::new(p.expert_count_input).appearance(false).w_full());

    row = row.child(
        div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(
                div()
                    .text_size(px(11.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.signal_green)
                    .child(format!("{on_vram} layers on VRAM")),
            )
            .child(count_input),
    );

    let slider = div().w_full().child(styled_slider(p.expert_slider));

    div()
        .flex()
        .flex_col()
        .gap(px(6.)) // space-y-1.5
        .pt(px(4.)) // pt-1
        .child(row)
        .child(slider)
}

/// `TensorOverridesEditor` — pattern/buffer rows with ghost remove buttons and the add-rule
/// link (`space-y-2 pt-1`).
pub fn tensor_overrides_editor(
    theme: &BibuTheme,
    p: &MoeOffloadSectionProps<'_>,
    rules: &[TensorOverride],
) -> Div {
    let mut column = div().flex().flex_col().gap(px(8.)).pt(px(4.));

    for (idx, _rule) in rules.iter().enumerate() {
        let (Some(pattern_input), Some(buffer_input)) = (
            p.override_pattern_inputs.get(idx),
            p.override_buffer_inputs.get(idx),
        ) else {
            continue; // Host keeps input entities aligned with the rule list.
        };

        let remove_handle = p.on_remove_override.clone();
        let mut row = div().flex().items_center().gap(px(8.));
        row = row.child(
            rule_text_input(theme, format!("moe-rule-pattern-{idx}"), pattern_input).flex_1(),
        );
        row = row.child(div().text_color(theme.label_tertiary).child("="));
        row = row.child(
            rule_text_input(theme, format!("moe-rule-buffer-{idx}"), buffer_input).w(px(96.)),
        ); // w-24
        row = row.child(
            btn_ghost(theme, format!("moe-rule-remove-{idx}"))
                .child(icon_svg("trash-2", px(14.), theme.label_secondary))
                .on_click(move |_, window, cx| remove_handle(idx, window, cx)),
        );

        column = column.child(row);
    }

    let add_handle = p.on_add_override.clone();
    // hover:underline has no gpui equivalent; skipped.
    let add_button = div()
        .id("moe-rule-add")
        .flex()
        .items_center()
        .gap(px(4.)) // gap-1
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.accent_text)
        .cursor_pointer()
        .child(icon_svg("plus", px(12.), theme.accent_text))
        .child("Add Tensor Override Rule")
        .on_click(move |_, window, cx| add_handle(window, cx));

    column.child(add_button)
}

/// `bibulm-input h-7 font-mono text-[11px]` wrapper for override rule fields.
fn rule_text_input(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    input: &Entity<InputState>,
) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(28.)) // h-7
        .px(px(6.))
        .flex()
        .items_center()
        .rounded(px(8.))
        .bg(theme.bg_surface)
        .border_1()
        .border_color(theme.border_hairline)
        .text_size(px(11.))
        .text_color(theme.label_primary)
        .font_family(mono_font())
        .child(Input::new(input).appearance(false).w_full())
}
