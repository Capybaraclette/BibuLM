//! Hardware & Telemetry view, ported 1:1 from `ui/src/views/HardwareView.tsx`.
//!
//! Displays the CPU and Memory Capacity cards, detected GPUs with per-GPU
//! enable/disable toggles (`disabled_gpu_ids`), WDDM spillover alert banner,
//! live VRAM/Shared/RAM/CPU/Temperature progress bars with a Reset VRAM Average
//! action, copyable hardware summary, refresh button, and memory loading
//! guardrails selector.

use std::sync::Arc;
use std::time::Duration;

use bibulm_core::{AppSettings, GuardrailLevel};
use bibulm_hardware::{SystemHardwareProfile, TelemetrySnapshot};
use gpui::{
    BoxShadow, ClipboardItem, Context, Div, ElementId, EventEmitter, FontWeight, Hsla,
    InteractiveElement, IntoElement, ParentElement, Render, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::backend::{AppState, service_core};
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_accent, badge_green, badge_red, card, card_inset,
    icon_svg, page_header, progress_bar, toggle_switch,
};
use crate::components::widgets::{mono_font, spawn_tokio};
use crate::format::format_bytes;
use crate::theme::{BibuTheme, c_hex, c_rgba};

/// Duration of copy/reset confirmation flashes.
const FLASH_DURATION: Duration = Duration::from_millis(1500);

/// Guardrail options matching `GUARDRAILS` in `HardwareView.tsx`.
const GUARDRAILS: [(GuardrailLevel, &str, &str); 4] = [
    (
        GuardrailLevel::Off,
        "OFF (Not Recommended)",
        "No precautions against VRAM/RAM overload",
    ),
    (
        GuardrailLevel::Relaxed,
        "Relaxed",
        "Mild precautions — warns above 97% VRAM or 92% RAM",
    ),
    (
        GuardrailLevel::Balanced,
        "Balanced",
        "Moderate precautions — warns above 90% VRAM or 85% RAM",
    ),
    (
        GuardrailLevel::Strict,
        "Strict",
        "Strict safety headroom — warns above 82% VRAM or 75% RAM",
    ),
];

/// Events emitted by [`HardwareView`] to its host shell.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum HardwareViewEvent {
    SaveSettings(AppSettings),
    RefreshProfile,
}

impl EventEmitter<HardwareViewEvent> for HardwareView {}

/// The `HardwareView` GPUI entity.
pub struct HardwareView {
    state: Arc<AppState>,
    profile: Option<SystemHardwareProfile>,
    telemetry: Option<TelemetrySnapshot>,
    settings: AppSettings,
    copied_info: bool,
    reset_flash: bool,
}

impl HardwareView {
    /// Creates a new [`HardwareView`], seeding settings from `state` if
    /// immediately readable.
    pub fn new(state: Arc<AppState>, _window: &mut Window, _cx: &mut Context<Self>) -> Self {
        let settings = state
            .settings
            .try_read()
            .map(|s| s.clone())
            .unwrap_or_default();
        Self {
            state,
            profile: None,
            telemetry: None,
            settings,
            copied_info: false,
            reset_flash: false,
        }
    }

    /// Synchronizes hardware profile, live telemetry snapshot, and settings
    /// pushed from the host shell.
    pub fn sync_data(
        &mut self,
        profile: Option<SystemHardwareProfile>,
        telemetry: Option<TelemetrySnapshot>,
        settings: Option<AppSettings>,
        cx: &mut Context<Self>,
    ) {
        self.profile = profile;
        self.telemetry = telemetry;
        if let Some(next_settings) = settings {
            self.settings = next_settings;
        }
        cx.notify();
    }

    // -- Actions -------------------------------------------------------------

    fn copy_hardware_summary(&mut self, cx: &mut Context<Self>) {
        let text = service_core::format_hardware_summary(&self.state)
            .ok()
            .or_else(|| self.profile.as_ref().map(|p| p.format_summary()))
            .unwrap_or_else(|| "Hardware profile unavailable.".to_string());
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.copied_info = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(FLASH_DURATION).await;
            let _ = this.update(cx, |view, cx| {
                view.copied_info = false;
                cx.notify();
            });
        })
        .detach();
    }

    fn reset_vram_average(&mut self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        spawn_tokio(
            &self.state,
            cx,
            async move { service_core::reset_vram_usage_average(&state).await },
            |view, result, cx| {
                if result.is_ok() {
                    view.reset_flash = true;
                    cx.notify();
                    cx.spawn(async move |this, cx| {
                        cx.background_executor().timer(FLASH_DURATION).await;
                        let _ = this.update(cx, |view, cx| {
                            view.reset_flash = false;
                            cx.notify();
                        });
                    })
                    .detach();
                }
            },
        );
    }

    fn toggle_gpu(&mut self, device_id: u32, enabled: bool, cx: &mut Context<Self>) {
        if enabled {
            self.settings.disabled_gpu_ids.retain(|&id| id != device_id);
        } else if !self.settings.disabled_gpu_ids.contains(&device_id) {
            self.settings.disabled_gpu_ids.push(device_id);
        }
        cx.emit(HardwareViewEvent::SaveSettings(self.settings.clone()));
        cx.notify();
    }

    fn save_settings_patch(
        &mut self,
        patch: impl FnOnce(&mut AppSettings),
        cx: &mut Context<Self>,
    ) {
        patch(&mut self.settings);
        cx.emit(HardwareViewEvent::SaveSettings(self.settings.clone()));
        cx.notify();
    }

    // -- Rendering helpers ---------------------------------------------------

    fn render_header(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let refresh_handle = cx.entity();
        let copy_handle = cx.entity();

        let actions = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(
                icon_btn_secondary(
                    theme,
                    "hw-refresh-btn",
                    "refresh-cw",
                    theme.label_primary,
                    "Refresh",
                )
                .on_click(move |_, _window, cx| {
                    refresh_handle.update(cx, |_view, cx| {
                        cx.emit(HardwareViewEvent::RefreshProfile);
                    });
                }),
            )
            .child(
                icon_btn_secondary(
                    theme,
                    "hw-copy-info-btn",
                    if self.copied_info { "check" } else { "copy" },
                    if self.copied_info {
                        theme.signal_green
                    } else {
                        theme.label_primary
                    },
                    if self.copied_info {
                        "Copied Info"
                    } else {
                        "Copy Info"
                    },
                )
                .on_click(move |_, _window, cx| {
                    copy_handle.update(cx, |view, cx| {
                        view.copy_hardware_summary(cx);
                    });
                }),
            );

        page_header(
            theme,
            "cpu",
            "Hardware & Telemetry",
            Some(
                "Live NVIDIA NVML & Windows DXGI telemetry, GPU enablement, and memory guardrails.",
            ),
            None,
            Some(actions),
        )
    }

    fn render_spillover_banner(&self, theme: &BibuTheme) -> Option<Div> {
        let tel = self.telemetry.as_ref()?;
        if !tel.wddm_spillover_warning {
            return None;
        }
        Some(
            div()
                .rounded(px(12.))
                .bg(theme.signal_red_soft)
                .border_1()
                .border_color(theme.signal_red_border)
                .px(px(16.))
                .py(px(12.))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .text_size(px(12.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.))
                        .min_w_0()
                        .child(
                            icon_svg("alert-triangle", px(18.), theme.signal_red).flex_shrink_0(),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .min_w_0()
                                .child(
                                    div()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.signal_red)
                                        .child("WDDM Shared Memory Spillover Detected"),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .child(SharedString::from(format!(
                                            "Windows is paging {} of GPU allocations into system RAM. Lower GPU layers or context length to restore full VRAM throughput.",
                                            format_bytes(tel.shared_gpu_mem_used_bytes)
                                        ))),
                                ),
                        ),
                )
                .child(badge_red(theme, "Spillover").flex_shrink_0()),
        )
    }

    fn render_cpu_and_memory_cards(&self, theme: &BibuTheme) -> Div {
        let cpu_name = self
            .profile
            .as_ref()
            .map(|p| p.cpu.name.as_str())
            .unwrap_or("Detecting…");
        let cores_text = self
            .profile
            .as_ref()
            .map(|p| {
                format!(
                    "{} physical / {} logical",
                    p.cpu.physical_cores, p.cpu.logical_cores
                )
            })
            .unwrap_or_else(|| "—".to_string());

        let mut isa_row = div().flex().flex_wrap().justify_end().gap(px(4.));
        if let Some(p) = &self.profile {
            isa_row = isa_row.child(isa_pill(theme, p.cpu.arch.clone()));
            if p.cpu.has_avx {
                isa_row = isa_row.child(isa_pill(theme, "AVX"));
            }
            if p.cpu.has_avx2 {
                isa_row = isa_row.child(isa_pill(theme, "AVX2"));
            }
            if p.cpu.has_avx512 {
                isa_row = isa_row.child(isa_pill(theme, "AVX-512"));
            }
            if p.cpu.has_fma {
                isa_row = isa_row.child(isa_pill(theme, "FMA"));
            }
        }

        let cpu_card = card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child(icon_svg("cpu", px(16.), theme.accent_text))
                            .child("CPU"),
                    )
                    .child(badge_green(theme, "✓ Compatible")),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .gap(px(8.))
                            .child(div().text_color(theme.label_secondary).child("Name"))
                            .child(
                                div()
                                    .text_color(theme.label_primary)
                                    .font_weight(FontWeight::MEDIUM)
                                    .truncate()
                                    .child(SharedString::from(cpu_name.to_string())),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .gap(px(8.))
                            .child(div().text_color(theme.label_secondary).child("Cores"))
                            .child(
                                div()
                                    .text_color(theme.label_primary)
                                    .font_family(mono_font())
                                    .child(SharedString::from(cores_text)),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_color(theme.label_secondary)
                                    .child("Architecture"),
                            )
                            .child(isa_row),
                    ),
            );

        let ram_total = self
            .profile
            .as_ref()
            .map(|p| p.ram_total_bytes)
            .unwrap_or(0);
        let vram_total = self
            .profile
            .as_ref()
            .map(|p| p.total_vram_bytes)
            .unwrap_or(0);
        let rec_backend = self
            .profile
            .as_ref()
            .map(|p| p.recommended_backend.to_uppercase())
            .unwrap_or_else(|| "CPU".to_string());
        let blackwell_label = self.profile.as_ref().and_then(|p| {
            p.gpus
                .iter()
                .find(|g| g.is_blackwell_sm12x())
                .and_then(|g| g.compute_capability_label())
        });

        let mut mem_card = card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .text_size(px(12.))
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child("Memory Capacity"),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(div().text_color(theme.label_secondary).child("System RAM"))
                            .child(
                                div()
                                    .text_size(px(14.))
                                    .font_family(mono_font())
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(SharedString::from(format_bytes(ram_total))),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.label_secondary)
                                    .child("Dedicated VRAM"),
                            )
                            .child(
                                div()
                                    .text_size(px(14.))
                                    .font_family(mono_font())
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.signal_green)
                                    .child(SharedString::from(format_bytes(vram_total))),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.label_secondary)
                                    .child("Recommended Engine / Backend"),
                            )
                            .child(badge_accent(theme, rec_backend).font_family(mono_font())),
                    ),
            );

        if let Some(sm_label) = blackwell_label {
            mem_card = mem_card.child(
                div()
                    .px(px(10.))
                    .py(px(6.))
                    .rounded(px(8.))
                    .bg(theme.accent_soft)
                    .border_1()
                    .border_color(theme.accent_border)
                    .text_size(px(11.))
                    .text_color(theme.accent_text)
                    .child(SharedString::from(format!(
                        "Blackwell {sm_label} detected — Basalt engine is recommended for .basalt models."
                    ))),
            );
        }

        div()
            .grid()
            .grid_cols(2)
            .gap(px(16.))
            .child(cpu_card)
            .child(mem_card)
    }

    fn render_gpus_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let gpu_count = self.profile.as_ref().map(|p| p.gpus.len()).unwrap_or(0);

        let mut section = card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(16.))
            .text_size(px(12.))
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(SharedString::from(format!("GPUs ({gpu_count} detected)"))),
            );

        match &self.profile {
            Some(p) if !p.gpus.is_empty() => {
                let mut list = div().flex().flex_col().gap(px(10.));
                for (idx, gpu) in p.gpus.iter().enumerate() {
                    let enabled = !self.settings.disabled_gpu_ids.contains(&gpu.device_id);
                    let dev_id = gpu.device_id;
                    let toggle_handle = this.clone();

                    let mut meta_parts = vec![
                        format!("VRAM: {}", format_bytes(gpu.vram_total_bytes)),
                        match &gpu.cuda_version {
                            Some(cuda) => format!("{} {cuda}", gpu.backend),
                            None => gpu.backend.clone(),
                        },
                    ];
                    if let Some(driver) = &gpu.driver_version {
                        meta_parts.push(format!("Driver {driver}"));
                    }
                    meta_parts.push(format!("deviceId: {dev_id}"));
                    let meta_line = meta_parts.join(" • ");

                    let mut title_row = div().flex().flex_wrap().items_center().gap(px(8.)).child(
                        div()
                            .text_size(px(14.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child(SharedString::from(gpu.name.clone())),
                    );
                    if let Some(sm) = gpu.compute_capability_label() {
                        title_row = title_row.child(
                            badge_accent(theme, sm)
                                .font_family(mono_font())
                                .text_size(px(10.)),
                        );
                    }

                    list = list.child(
                        card_inset(theme)
                            .p(px(14.))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(12.))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.))
                                    .min_w_0()
                                    .child(title_row)
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .font_family(mono_font())
                                            .text_color(theme.label_secondary)
                                            .child(SharedString::from(meta_line)),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .flex_shrink_0()
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .font_family(mono_font())
                                            .text_color(if enabled {
                                                theme.label_primary
                                            } else {
                                                theme.label_tertiary
                                            })
                                            .child(if enabled { "ON" } else { "OFF" }),
                                    )
                                    .child(
                                        toggle_switch(
                                            theme,
                                            ("hw-gpu-toggle", idx),
                                            enabled,
                                            ToggleColor::Accent,
                                            ToggleSize::Md,
                                            false,
                                        )
                                        .on_click(
                                            move |_, _window, cx| {
                                                toggle_handle.update(cx, |view, cx| {
                                                    view.toggle_gpu(dev_id, !enabled, cx);
                                                });
                                            },
                                        ),
                                    ),
                            ),
                    );
                }
                section = section.child(list);
            }
            _ => {
                section = section.child(
                    div()
                        .py(px(12.))
                        .text_color(theme.label_tertiary)
                        .child("No discrete GPU detected — inference will use the CPU backend."),
                );
            }
        }

        // Dedicated VRAM + KV cache offload toggles
        let limit_handle = this.clone();
        let kv_handle = this.clone();
        section.child(
            div()
                .pt(px(12.))
                .border_t_1()
                .border_color(theme.border_hairline)
                .flex()
                .flex_col()
                .gap(px(12.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(16.))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.label_primary)
                                        .child("Limit Model Offload to Dedicated GPU Memory"),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .child(
                                            "ON: Prevents silent Windows WDDM VRAM-to-RAM spillover warnings when estimating fit.",
                                        ),
                                ),
                        )
                        .child(
                            toggle_switch(
                                theme,
                                "hw-limit-dedicated-vram",
                                self.settings.limit_offload_to_dedicated_vram,
                                ToggleColor::Accent,
                                ToggleSize::Md,
                                false,
                            )
                            .on_click(move |_, _window, cx| {
                                limit_handle.update(cx, |view, cx| {
                                    view.save_settings_patch(
                                        |s| {
                                            s.limit_offload_to_dedicated_vram =
                                                !s.limit_offload_to_dedicated_vram
                                        },
                                        cx,
                                    );
                                });
                            }),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(16.))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.label_primary)
                                        .child("Offload KV Cache to GPU Memory"),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .child("Default KV cache placement for newly loaded models."),
                                ),
                        )
                        .child(
                            toggle_switch(
                                theme,
                                "hw-default-kv-offload",
                                self.settings.default_offload_kv_cache,
                                ToggleColor::Accent,
                                ToggleSize::Md,
                                false,
                            )
                            .on_click(move |_, _window, cx| {
                                kv_handle.update(cx, |view, cx| {
                                    view.save_settings_patch(
                                        |s| {
                                            s.default_offload_kv_cache =
                                                !s.default_offload_kv_cache
                                        },
                                        cx,
                                    );
                                });
                            }),
                        ),
                ),
        )
    }

    fn render_live_monitor(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let reset_handle = cx.entity();
        let tel = self.telemetry.as_ref();

        let vram_frac = tel
            .filter(|t| t.vram_total_bytes > 0)
            .map(|t| (t.vram_used_bytes as f64 / t.vram_total_bytes as f64) as f32)
            .unwrap_or(0.0);
        let shared_frac = tel
            .filter(|t| t.ram_total_bytes > 0)
            .map(|t| {
                (t.shared_gpu_mem_used_bytes as f64 / (t.ram_total_bytes as f64 / 2.0))
                    .clamp(0.0, 1.0) as f32
            })
            .unwrap_or(0.0);
        let ram_frac = tel
            .filter(|t| t.ram_total_bytes > 0)
            .map(|t| (t.ram_used_bytes as f64 / t.ram_total_bytes as f64) as f32)
            .unwrap_or(0.0);
        let cpu_pct = tel.map(|t| t.cpu_utilization_pct).unwrap_or(0.0);
        let cpu_frac = (cpu_pct / 100.0).clamp(0.0, 1.0);
        let gpu_temp = tel.and_then(|t| t.gpu_temp_celsius);
        let temp_frac = gpu_temp
            .map(|c| (c as f32 / 100.0).clamp(0.0, 1.0))
            .unwrap_or(0.0);

        let vram_color = if vram_frac > 0.92 {
            theme.signal_red_fill
        } else {
            theme.signal_green_fill
        };
        let shared_color = if tel.is_some_and(|t| t.wddm_spillover_warning) {
            theme.signal_red_fill
        } else {
            theme.signal_amber_fill
        };
        let cpu_color = if cpu_pct > 85.0 {
            theme.signal_amber_fill
        } else {
            theme.signal_teal_fill
        };
        let temp_color = match gpu_temp {
            Some(c) if c >= 85 => theme.signal_red_fill,
            Some(c) if c >= 75 => theme.signal_amber_fill,
            _ => theme.signal_green_fill,
        };

        let mut header_right = div().flex().items_center().gap(px(8.));
        if tel.is_some_and(|t| t.wddm_spillover_warning) {
            header_right = header_right.child(badge_red(theme, "WDDM Spillover"));
        }
        header_right = header_right.child(
            icon_btn_secondary(
                theme,
                "hw-reset-vram-avg",
                if self.reset_flash {
                    "check"
                } else {
                    "rotate-ccw"
                },
                if self.reset_flash {
                    theme.signal_green
                } else {
                    theme.label_primary
                },
                if self.reset_flash {
                    "Average Reset"
                } else {
                    "Reset VRAM Average"
                },
            )
            .h(px(28.))
            .px(px(10.))
            .text_size(px(11.))
            .on_click(move |_, _window, cx| {
                reset_handle.update(cx, |view, cx| {
                    view.reset_vram_average(cx);
                });
            }),
        );

        let vram_value = tel
            .map(|t| {
                format!(
                    "{} / {}",
                    format_bytes(t.vram_used_bytes),
                    format_bytes(t.vram_total_bytes)
                )
            })
            .unwrap_or_else(|| "—".to_string());
        let vram_sub = tel
            .map(|t| {
                let util = t
                    .gpu_utilization_pct
                    .map(|u| format!("{u:.0}"))
                    .unwrap_or_else(|| "—".to_string());
                let temp = t
                    .gpu_temp_celsius
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "—".to_string());
                format!("GPU Util: {util}% · Temp: {temp}°C")
            })
            .unwrap_or_default();

        let shared_value = tel
            .map(|t| format_bytes(t.shared_gpu_mem_used_bytes))
            .unwrap_or_else(|| "—".to_string());
        let ram_value = tel
            .map(|t| {
                format!(
                    "{} / {}",
                    format_bytes(t.ram_used_bytes),
                    format_bytes(t.ram_total_bytes)
                )
            })
            .unwrap_or_else(|| "—".to_string());
        let ram_sub = tel
            .map(|t| format!("CPU Load: {:.1}%", t.cpu_utilization_pct))
            .unwrap_or_default();
        let cpu_value = tel
            .map(|t| format!("{:.1}%", t.cpu_utilization_pct))
            .unwrap_or_else(|| "—".to_string());
        let temp_value = gpu_temp
            .map(|c| format!("{c}°C"))
            .unwrap_or_else(|| "—".to_string());

        card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(14.))
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("Live Resource Monitor"),
                    )
                    .child(header_right),
            )
            .child(
                div()
                    .grid()
                    .grid_cols(3)
                    .gap(px(12.))
                    .child(gauge_card(
                        theme,
                        "Dedicated VRAM",
                        vram_value,
                        vram_frac,
                        vram_color,
                        vram_sub,
                    ))
                    .child(gauge_card(
                        theme,
                        "Windows Shared GPU Memory",
                        shared_value,
                        shared_frac,
                        shared_color,
                        "Spillover detector (should stay near 0 GB)",
                    ))
                    .child(gauge_card(
                        theme,
                        "System RAM",
                        ram_value,
                        ram_frac,
                        theme.accent,
                        ram_sub,
                    )),
            )
            .child(
                div()
                    .grid()
                    .grid_cols(2)
                    .gap(px(12.))
                    .child(gauge_card(
                        theme,
                        "CPU Utilization",
                        cpu_value,
                        cpu_frac,
                        cpu_color,
                        if let Some(p) = &self.profile {
                            format!("{} logical cores", p.cpu.logical_cores)
                        } else {
                            String::new()
                        },
                    ))
                    .child(gauge_card(
                        theme,
                        "GPU Temperature",
                        temp_value,
                        temp_frac,
                        temp_color,
                        match gpu_temp {
                            Some(c) if c >= 85 => "Hot — check cooling / airflow",
                            Some(c) if c >= 75 => "Warm under load",
                            Some(_) => "Nominal operating temperature",
                            None => "Temperature sensor unavailable",
                        },
                    )),
            )
    }

    fn render_guardrails_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let mut options = div().flex().flex_col().gap(px(8.));

        for (idx, (level, label, desc)) in GUARDRAILS.iter().enumerate() {
            let selected = self.settings.guardrail_level == *level;
            let handle = cx.entity();
            let chosen = *level;
            let hover_border = theme.border_strong;

            options = options.child(
                div()
                    .id(("hw-guardrail", idx))
                    .p(px(12.))
                    .rounded(px(12.))
                    .border_1()
                    .cursor_pointer()
                    .flex()
                    .items_start()
                    .gap(px(12.))
                    .bg(if selected {
                        theme.accent_soft
                    } else {
                        theme.bg_surface_inset
                    })
                    .border_color(if selected {
                        theme.accent_border
                    } else {
                        theme.border_hairline
                    })
                    .hover(move |s| {
                        if !selected {
                            s.border_color(hover_border)
                        } else {
                            s
                        }
                    })
                    // Radio dot
                    .child(
                        div()
                            .mt(px(2.))
                            .size(px(14.))
                            .rounded_full()
                            .border_1()
                            .flex()
                            .items_center()
                            .justify_center()
                            .flex_shrink_0()
                            .border_color(if selected {
                                theme.accent
                            } else {
                                theme.border_strong
                            })
                            .bg(if selected {
                                theme.accent
                            } else {
                                theme.bg_surface
                            })
                            .child(div().size(px(6.)).rounded_full().bg(if selected {
                                c_hex(0xffffff)
                            } else {
                                gpui::transparent_black()
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.label_primary)
                                    .child(*label),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child(*desc),
                            ),
                    )
                    .on_click(move |_, _window, cx| {
                        handle.update(cx, |view, cx| {
                            view.save_settings_patch(|s| s.guardrail_level = chosen, cx);
                        });
                    }),
            );
        }

        card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .text_size(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(icon_svg("shield-alert", px(16.), theme.signal_amber))
                    .child("Model Loading Guardrails"),
            )
            .child(options)
    }
}

impl Render for HardwareView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());

        let mut content = div()
            .max_w(px(1024.))
            .w_full()
            .mx_auto()
            .flex()
            .flex_col()
            .gap(px(20.));

        if let Some(banner) = self.render_spillover_banner(&theme) {
            content = content.child(banner);
        }

        content = content
            .child(self.render_cpu_and_memory_cards(&theme))
            .child(self.render_gpus_card(&theme, cx))
            .child(self.render_live_monitor(&theme, cx))
            .child(self.render_guardrails_card(&theme, cx));

        div()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.bg_canvas)
            .child(self.render_header(&theme, cx))
            .child(
                div()
                    .id("hardware-main-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(px(24.))
                    .child(content),
            )
    }
}

/// Compact ISA instruction-set pill (`AVX`, `AVX2`, `AVX-512`, `FMA`, arch).
fn isa_pill(theme: &BibuTheme, label: impl Into<SharedString>) -> Div {
    badge(theme, label)
        .font_family(mono_font())
        .text_size(px(10.))
        .py(px(1.))
        .px(px(6.))
}

/// Recessed telemetry gauge card with title, monospace readout, progress bar, and subtitle.
fn gauge_card(
    theme: &BibuTheme,
    title: impl Into<SharedString>,
    value: impl Into<SharedString>,
    fraction: f32,
    bar_color: Hsla,
    sub: impl Into<SharedString>,
) -> Div {
    card_inset(theme)
        .p(px(14.))
        .flex()
        .flex_col()
        .gap(px(8.))
        .child(
            div()
                .text_size(px(11.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.label_secondary)
                .child(title.into()),
        )
        .child(
            div()
                .text_size(px(14.))
                .font_family(mono_font())
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child(value.into()),
        )
        .child(progress_bar(theme, fraction, bar_color))
        .child(
            div()
                .text_size(px(11.))
                .text_color(theme.label_tertiary)
                .child(sub.into()),
        )
}

/// Secondary button with a leading SVG icon tinted to `icon_color`.
fn icon_btn_secondary(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    icon_color: Hsla,
    label: impl Into<SharedString>,
) -> Stateful<Div> {
    let hover_bg = theme.bg_control_hover;
    let hover_border = theme.border_strong;
    div()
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
        .hover(move |s| s.bg(hover_bg).border_color(hover_border))
        .child(icon_svg(icon_name, px(14.), icon_color))
        .child(label.into())
}
