//! Matrix benchmark tab (`llama-bench` / `basalt-bench` / `strata bench` / `vllm bench serve`),
//! ported 1:1 from `ui/src/components/bench/MatrixBenchTab.tsx`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bibulm_bench::{LlamaBenchRequest, LlamaBenchRow};
use bibulm_core::{AppSettings, InstalledRuntimeRecord};
use bibulm_models::LocalModelEntry;
use bibulm_runtime::LoadedModelInfo;
use gpui::{
    BoxShadow, Context, DefiniteLength, Div, ElementId, Entity, EventEmitter, FontWeight,
    InteractiveElement, IntoElement, Length, ParentElement, Render, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use gpui_component::input::InputState;

use crate::backend::AppState;
use crate::backend::service_core;
use crate::components::load_config::field_primitives::file_name_only;
use crate::components::primitives::{
    badge_amber, badge_green, badge_teal, card, card_inset, icon_svg,
};
use crate::components::widgets::{
    input_value, mono_font, new_input, select_dropdown_panel, select_option_row, select_trigger,
    spawn_tokio, styled_input_mono,
};
use crate::format::format_bytes;
use crate::theme::{BibuTheme, c_hex, c_rgba};

/// Events emitted by [`MatrixBenchTab`] to its host [`super::BenchmarkView`].
#[derive(Debug, Clone)]
pub enum MatrixBenchTabEvent {
    /// User clicked "Open Library" / quick load when no models are indexed.
    OpenQuickLoad,
}

impl EventEmitter<MatrixBenchTabEvent> for MatrixBenchTab {}

/// Interactive sweep-matrix runner supporting `llama-bench`, `basalt-bench`, `strata bench`,
/// and `vllm bench serve`.
pub struct MatrixBenchTab {
    state: Arc<AppState>,
    active_model: Option<LoadedModelInfo>,
    local_models: Vec<LocalModelEntry>,
    runtimes: Vec<InstalledRuntimeRecord>,
    settings: Option<AppSettings>,

    selected_model_id: String,
    selected_runtime_id: String,
    model_dropdown_open: bool,
    runtime_dropdown_open: bool,
    basalt_kv_dropdown_open: bool,

    // llama-bench controls
    prompt_sizes_input: Entity<InputState>,
    gen_sizes_input: Entity<InputState>,
    ngl_input: Entity<InputState>,
    cache_types_k_input: Entity<InputState>,
    repetitions_input: Entity<InputState>,
    threads_input: Entity<InputState>,
    batch_size_input: Entity<InputState>,
    fa_off: bool,
    fa_on: bool,
    ple_path: Option<PathBuf>,

    // Basalt / Strata controls
    basalt_prefill_input: Entity<InputState>,
    basalt_fixtures: Vec<String>,
    basalt_kv: String,
    basalt_spec_input: Entity<InputState>,
    basalt_max_ctx_input: Entity<InputState>,
    basalt_gpu_input: Entity<InputState>,
    basalt_reps_input: Entity<InputState>,
    basalt_extra_args_input: Entity<InputState>,

    // vLLM controls
    vllm_num_prompts_input: Entity<InputState>,
    vllm_input_len_input: Entity<InputState>,
    vllm_output_len_input: Entity<InputState>,
    vllm_request_rate_input: Entity<InputState>,
    vllm_max_concurrency_input: Entity<InputState>,

    running: bool,
    error: Option<String>,
    rows: Vec<LlamaBenchRow>,
    last_run_was_non_llama: bool,
}

impl MatrixBenchTab {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let prompt_sizes_input = seeded_input(window, cx, "128, 512", "128, 512");
        let gen_sizes_input = seeded_input(window, cx, "64, 128", "64, 128");
        let ngl_input = seeded_input(window, cx, "0, 32, 99", "99");
        let cache_types_k_input = seeded_input(window, cx, "f16, q8_0", "f16, q8_0");
        let repetitions_input = seeded_input(window, cx, "3", "3");
        let threads_input = seeded_input(window, cx, "Auto", "");
        let batch_size_input = seeded_input(window, cx, "Auto", "");

        let basalt_prefill_input = seeded_input(window, cx, "4096, 16384", "4096, 16384");
        let basalt_spec_input = seeded_input(window, cx, "Default (8)", "");
        let basalt_max_ctx_input = seeded_input(window, cx, "Auto (sized to fixtures)", "");
        let basalt_gpu_input = seeded_input(window, cx, "0 (default) or 0,1 or all", "");
        let basalt_reps_input = seeded_input(window, cx, "1", "1");
        let basalt_extra_args_input = seeded_input(window, cx, "e.g. --vram-reserve-mib 512", "");

        let vllm_num_prompts_input = seeded_input(window, cx, "32", "32");
        let vllm_input_len_input = seeded_input(window, cx, "1024", "1024");
        let vllm_output_len_input = seeded_input(window, cx, "256", "256");
        let vllm_request_rate_input = seeded_input(window, cx, "inf (burst)", "");
        let vllm_max_concurrency_input = seeded_input(window, cx, "4", "4");

        Self {
            state,
            active_model: None,
            local_models: Vec::new(),
            runtimes: Vec::new(),
            settings: None,
            selected_model_id: String::new(),
            selected_runtime_id: String::new(),
            model_dropdown_open: false,
            runtime_dropdown_open: false,
            basalt_kv_dropdown_open: false,
            prompt_sizes_input,
            gen_sizes_input,
            ngl_input,
            cache_types_k_input,
            repetitions_input,
            threads_input,
            batch_size_input,
            fa_off: false,
            fa_on: true,
            ple_path: None,
            basalt_prefill_input,
            basalt_fixtures: vec!["conv".into(), "struct".into(), "prose".into()],
            basalt_kv: String::new(),
            basalt_spec_input,
            basalt_max_ctx_input,
            basalt_gpu_input,
            basalt_reps_input,
            basalt_extra_args_input,
            vllm_num_prompts_input,
            vllm_input_len_input,
            vllm_output_len_input,
            vllm_request_rate_input,
            vllm_max_concurrency_input,
            running: false,
            error: None,
            rows: Vec::new(),
            last_run_was_non_llama: false,
        }
    }

    /// Push updated shell context (active model, library list, runtimes, settings).
    pub fn sync_context(
        &mut self,
        active_model: Option<LoadedModelInfo>,
        local_models: Vec<LocalModelEntry>,
        runtimes: Vec<InstalledRuntimeRecord>,
        settings: Option<AppSettings>,
        cx: &mut Context<Self>,
    ) {
        let prev_model_id = self.selected_model_id.clone();
        self.active_model = active_model;
        self.local_models = local_models;
        self.runtimes = runtimes;
        self.settings = settings;

        if self.selected_model_id.is_empty()
            || !self
                .local_models
                .iter()
                .any(|m| m.id == self.selected_model_id)
        {
            self.selected_model_id = self.default_model_id();
        }

        if self.selected_runtime_id.is_empty() {
            self.selected_runtime_id = self.default_runtime_id();
        }

        self.reconcile_compatible_runtime();

        if self.selected_model_id != prev_model_id {
            self.refresh_ple_for_selected_model();
            self.reconcile_basalt_kv();
        }

        cx.notify();
    }

    fn default_model_id(&self) -> String {
        if let Some(active) = &self.active_model
            && let Some(matched) = self
                .local_models
                .iter()
                .find(|m| m.id == active.model_id || m.path == active.load_config.model_path)
        {
            return matched.id.clone();
        }
        self.local_models
            .first()
            .map(|m| m.id.clone())
            .unwrap_or_default()
    }

    fn default_runtime_id(&self) -> String {
        if let Some(active_id) = self
            .settings
            .as_ref()
            .and_then(|s| s.active_runtime_id.as_deref())
            && self.runtimes.iter().any(|r| r.id == active_id)
        {
            return active_id.to_string();
        }
        self.runtimes
            .iter()
            .find(|r| r.bench_exe.is_some())
            .or_else(|| self.runtimes.first())
            .map(|r| r.id.clone())
            .unwrap_or_default()
    }

    fn chosen_model(&self) -> Option<&LocalModelEntry> {
        self.local_models
            .iter()
            .find(|m| m.id == self.selected_model_id)
            .or_else(|| self.local_models.first())
    }

    fn is_vllm_model_selected(&self) -> bool {
        self.chosen_model().is_some_and(is_vllm_model)
    }

    fn is_basalt_model_selected(&self) -> bool {
        !self.is_vllm_model_selected() && self.chosen_model().is_some_and(is_basalt_model)
    }

    fn active_is_strata(&self) -> bool {
        match (&self.active_model, self.chosen_model()) {
            (Some(a), Some(m)) => a.model_id == m.id && a.engine == "strata",
            _ => false,
        }
    }

    fn compatible_runtimes(&self) -> Vec<&InstalledRuntimeRecord> {
        let is_vllm = self.is_vllm_model_selected();
        let is_basalt = self.is_basalt_model_selected();
        self.runtimes
            .iter()
            .filter(|r| {
                if is_vllm {
                    is_vllm_rt(r)
                } else if is_basalt {
                    is_basalt_rt(r)
                } else {
                    !is_basalt_rt(r) && !is_vllm_rt(r)
                }
            })
            .collect()
    }

    fn chosen_runtime(&self) -> Option<&InstalledRuntimeRecord> {
        let compat = self.compatible_runtimes();
        compat
            .iter()
            .copied()
            .find(|r| r.id == self.selected_runtime_id)
            .or_else(|| compat.first().copied())
    }

    fn is_strata_selected(&self) -> bool {
        let rt_is_strata = !self.is_vllm_model_selected()
            && !self.is_basalt_model_selected()
            && self.chosen_runtime().is_some_and(is_strata_rt);
        self.active_is_strata() || rt_is_strata
    }

    fn reconcile_compatible_runtime(&mut self) {
        let compat = self.compatible_runtimes();
        if compat.is_empty() {
            return;
        }
        if self.active_is_strata() {
            let current_is_strata = compat
                .iter()
                .any(|r| r.id == self.selected_runtime_id && is_strata_rt(r));
            if !current_is_strata && let Some(strata_rt) = compat.iter().find(|r| is_strata_rt(r)) {
                self.selected_runtime_id = strata_rt.id.clone();
                return;
            }
        }
        if !compat.iter().any(|r| r.id == self.selected_runtime_id) {
            let preferred = compat
                .iter()
                .find(|r| r.bench_exe.is_some())
                .unwrap_or(&compat[0]);
            self.selected_runtime_id = preferred.id.clone();
        }
    }

    fn reconcile_basalt_kv(&mut self) {
        if !self.is_basalt_model_selected() || self.basalt_kv.is_empty() {
            return;
        }
        let arch = self.chosen_model().and_then(|m| m.architecture.as_deref());
        let (_def, opts) = basalt_kv_options(arch);
        if !opts.iter().any(|(v, _)| *v == self.basalt_kv) {
            self.basalt_kv.clear();
        }
    }

    fn refresh_ple_for_selected_model(&mut self) {
        let Some(model) = self.chosen_model() else {
            self.ple_path = None;
            return;
        };
        let active_ple = self
            .active_model
            .as_ref()
            .filter(|a| a.model_id == model.id)
            .and_then(|a| a.load_config.ple_path.clone());
        let initial = active_ple.or_else(|| model.ple_path.clone());
        let saved_ple = service_core::get_model_preset(&self.state, model.id.clone())
            .ok()
            .flatten()
            .and_then(|p| p.ple_path);
        self.ple_path = saved_ple.or(initial);
    }

    fn browse_ple(&mut self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(move || {
                    rfd::FileDialog::new()
                        .set_title("Select N-gram / PLE Table (*.gguf)")
                        .add_filter("GGUF N-gram / PLE Table", &["gguf"])
                        .pick_file()
                })
                .await
                .ok()
                .flatten()
            },
            |tab, selected, cx| {
                if let Some(path) = selected {
                    tab.ple_path = Some(path);
                    cx.notify();
                }
            },
        );
    }

    fn toggle_basalt_fixture(&mut self, fixture: &str, cx: &mut Context<Self>) {
        if let Some(pos) = self.basalt_fixtures.iter().position(|f| f == fixture) {
            self.basalt_fixtures.remove(pos);
        } else {
            self.basalt_fixtures.push(fixture.to_string());
        }
        cx.notify();
    }

    fn run_matrix(&mut self, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        let Some(model) = self.chosen_model().cloned() else {
            return;
        };
        let chosen_rt = self.chosen_runtime().cloned();
        let runtime_id = chosen_rt.as_ref().map(|r| r.id.clone()).or_else(|| {
            (!self.selected_runtime_id.is_empty()).then(|| self.selected_runtime_id.clone())
        });
        let runtime_tag = chosen_rt
            .as_ref()
            .map(|r| r.tag.clone())
            .unwrap_or_else(|| "active".to_string());

        let use_vllm = self.is_vllm_model_selected() || chosen_rt.as_ref().is_some_and(is_vllm_rt);
        let use_basalt = !use_vllm
            && (self.is_basalt_model_selected() || chosen_rt.as_ref().is_some_and(is_basalt_rt));
        let use_strata = !use_vllm && !use_basalt && chosen_rt.as_ref().is_some_and(is_strata_rt);

        let request = if use_vllm {
            let input_len = input_value(&self.vllm_input_len_input, cx)
                .trim()
                .parse::<u32>()
                .unwrap_or(1024)
                .max(16);
            let output_len = input_value(&self.vllm_output_len_input, cx)
                .trim()
                .parse::<u32>()
                .unwrap_or(256)
                .max(16);
            let num_prompts = input_value(&self.vllm_num_prompts_input, cx)
                .trim()
                .parse::<u32>()
                .unwrap_or(32)
                .max(1);
            let req_rate_raw = input_value(&self.vllm_request_rate_input, cx);
            let vllm_request_rate = req_rate_raw
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.to_string());
            let vllm_max_concurrency = input_value(&self.vllm_max_concurrency_input, cx)
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|v| *v > 0);
            LlamaBenchRequest {
                model_path: model.path,
                model_id: model.id,
                runtime_tag,
                prompt_sizes: vec![input_len],
                gen_sizes: vec![output_len],
                n_gpu_layers: Vec::new(),
                flash_attn: Vec::new(),
                cache_types_k: Vec::new(),
                cache_types_v: Vec::new(),
                threads: None,
                batch_size: None,
                ubatch_size: None,
                repetitions: 1,
                ple_path: None,
                extra_args: Vec::new(),
                basalt_fixtures: Vec::new(),
                basalt_kv: None,
                basalt_spec: None,
                basalt_max_context: None,
                basalt_gpu: None,
                vllm_num_prompts: Some(num_prompts),
                vllm_request_rate,
                vllm_max_concurrency,
            }
        } else if use_basalt {
            let prefill_raw = input_value(&self.basalt_prefill_input, cx);
            let extra_raw = input_value(&self.basalt_extra_args_input, cx);
            let spec_val = input_value(&self.basalt_spec_input, cx)
                .trim()
                .parse::<u32>()
                .ok();
            let max_ctx_val = input_value(&self.basalt_max_ctx_input, cx)
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|v| *v > 0);
            let gpu_raw = input_value(&self.basalt_gpu_input, cx);
            let reps = input_value(&self.basalt_reps_input, cx)
                .trim()
                .parse::<u32>()
                .unwrap_or(1)
                .max(1);
            LlamaBenchRequest {
                model_path: model.path,
                model_id: model.id,
                runtime_tag,
                prompt_sizes: parse_optional_u32_list(&prefill_raw),
                gen_sizes: Vec::new(),
                n_gpu_layers: Vec::new(),
                flash_attn: Vec::new(),
                cache_types_k: Vec::new(),
                cache_types_v: Vec::new(),
                threads: None,
                batch_size: None,
                ubatch_size: None,
                repetitions: reps,
                ple_path: None,
                extra_args: if extra_raw.trim().is_empty() {
                    Vec::new()
                } else {
                    vec![extra_raw.trim().to_string()]
                },
                basalt_fixtures: self.basalt_fixtures.clone(),
                basalt_kv: (!self.basalt_kv.is_empty()).then(|| self.basalt_kv.clone()),
                basalt_spec: spec_val,
                basalt_max_context: max_ctx_val,
                basalt_gpu: (!gpu_raw.trim().is_empty()).then(|| gpu_raw.trim().to_string()),
                vllm_num_prompts: None,
                vllm_request_rate: None,
                vllm_max_concurrency: None,
            }
        } else if use_strata {
            let extra_raw = input_value(&self.basalt_extra_args_input, cx);
            LlamaBenchRequest {
                model_path: model.path,
                model_id: model.id,
                runtime_tag,
                prompt_sizes: Vec::new(),
                gen_sizes: Vec::new(),
                n_gpu_layers: Vec::new(),
                flash_attn: Vec::new(),
                cache_types_k: Vec::new(),
                cache_types_v: Vec::new(),
                threads: None,
                batch_size: None,
                ubatch_size: None,
                repetitions: 1,
                ple_path: None,
                extra_args: if extra_raw.trim().is_empty() {
                    Vec::new()
                } else {
                    vec![extra_raw.trim().to_string()]
                },
                basalt_fixtures: Vec::new(),
                basalt_kv: None,
                basalt_spec: None,
                basalt_max_context: None,
                basalt_gpu: None,
                vllm_num_prompts: None,
                vllm_request_rate: None,
                vllm_max_concurrency: None,
            }
        } else {
            let mut flash_attn = Vec::new();
            if self.fa_off {
                flash_attn.push(false);
            }
            if self.fa_on {
                flash_attn.push(true);
            }
            if flash_attn.is_empty() {
                flash_attn.push(true);
            }
            let prompt_sizes =
                parse_u32_list(&input_value(&self.prompt_sizes_input, cx), &[128, 512]);
            let gen_sizes = parse_u32_list(&input_value(&self.gen_sizes_input, cx), &[64, 128]);
            let n_gpu_layers = parse_u32_list(&input_value(&self.ngl_input, cx), &[99]);
            let cache_types_k =
                parse_string_list(&input_value(&self.cache_types_k_input, cx), &["f16"]);
            let threads = input_value(&self.threads_input, cx)
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|v| *v > 0);
            let batch_size = input_value(&self.batch_size_input, cx)
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|v| *v > 0);
            let repetitions = input_value(&self.repetitions_input, cx)
                .trim()
                .parse::<u32>()
                .unwrap_or(3)
                .max(1);
            LlamaBenchRequest {
                model_path: model.path,
                model_id: model.id,
                runtime_tag,
                prompt_sizes,
                gen_sizes,
                n_gpu_layers,
                flash_attn,
                cache_types_k,
                cache_types_v: vec!["f16".to_string()],
                threads,
                batch_size,
                ubatch_size: None,
                repetitions,
                ple_path: self.ple_path.clone(),
                extra_args: Vec::new(),
                basalt_fixtures: Vec::new(),
                basalt_kv: None,
                basalt_spec: None,
                basalt_max_context: None,
                basalt_gpu: None,
                vllm_num_prompts: None,
                vllm_request_rate: None,
                vllm_max_concurrency: None,
            }
        };

        self.running = true;
        self.error = None;
        self.rows.clear();
        cx.notify();

        let non_llama = use_basalt || use_vllm || use_strata;
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_core::run_llama_bench_matrix(&state, runtime_id, request).await },
            move |tab, res, cx| {
                tab.running = false;
                match res {
                    Ok(rows) => {
                        tab.last_run_was_non_llama = non_llama;
                        tab.rows = rows;
                    }
                    Err(err) => {
                        tab.error = Some(err);
                    }
                }
                cx.notify();
            },
        );
    }

    fn render_results_table(&self, theme: &BibuTheme) -> Div {
        let max_speed = self.rows.iter().map(|r| r.avg_ts).fold(1.0_f64, f64::max);
        let show_draft = self
            .rows
            .iter()
            .any(|r| r.accept_pct.is_some() || r.draft_len.is_some());
        let show_vllm = self.rows.iter().any(|r| {
            r.mean_ttft_ms.is_some() || r.mean_tpot_ms.is_some() || r.request_throughput.is_some()
        });

        let mut header = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .px(px(12.))
            .py(px(8.))
            .bg(theme.bg_surface_inset)
            .border_b_1()
            .border_color(theme.border_hairline)
            .text_size(px(11.))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(theme.label_secondary)
            .child(div().w(px(108.)).flex_shrink_0().child("Test"))
            .child(
                div()
                    .w(px(96.))
                    .flex_shrink_0()
                    .text_right()
                    .child("Prompt / Gen"),
            )
            .child(div().w(px(48.)).flex_shrink_0().text_right().child("NGL"))
            .child(div().w(px(40.)).flex_shrink_0().text_center().child("FA"))
            .child(div().w(px(76.)).flex_shrink_0().child("KV Type"));

        if show_draft {
            header = header.child(
                div()
                    .w(px(88.))
                    .flex_shrink_0()
                    .text_right()
                    .child("Draft / Acc"),
            );
        }
        if show_vllm {
            header = header
                .child(
                    div()
                        .w(px(72.))
                        .flex_shrink_0()
                        .text_right()
                        .child("TTFT (ms)"),
                )
                .child(
                    div()
                        .w(px(72.))
                        .flex_shrink_0()
                        .text_right()
                        .child("TPOT (ms)"),
                )
                .child(div().w(px(58.)).flex_shrink_0().text_right().child("Req/s"));
        }

        header = header
            .child(
                div()
                    .w(px(126.))
                    .flex_shrink_0()
                    .text_right()
                    .child("Throughput (tok/s)"),
            )
            .child(div().flex_1().min_w(px(110.)).child("Relative"));

        let mut body = div().flex().flex_col();
        for (idx, row) in self.rows.iter().enumerate() {
            let pct = ((row.avg_ts / max_speed) * 100.0).round().clamp(4.0, 100.0) as f32;
            let is_prompt = row.test_label.starts_with("pp");
            let kv_label = if row.type_k == row.type_v {
                row.type_k.clone()
            } else {
                format!("{}/{}", row.type_k, row.type_v)
            };

            let mut r = div()
                .flex()
                .items_center()
                .gap(px(8.))
                .px(px(12.))
                .py(px(8.))
                .text_size(px(12.))
                .hover(|s| s.bg(theme.bg_control))
                .child(
                    div().w(px(108.)).flex_shrink_0().flex().child(
                        if is_prompt {
                            badge_teal(theme, row.test_label.clone())
                        } else {
                            badge_green(theme, row.test_label.clone())
                        }
                        .font_family(mono_font())
                        .text_size(px(10.)),
                    ),
                )
                .child(
                    div()
                        .w(px(96.))
                        .flex_shrink_0()
                        .text_right()
                        .font_family(mono_font())
                        .text_color(theme.label_secondary)
                        .child(SharedString::from(format!(
                            "p{} / n{}",
                            row.n_prompt, row.n_gen
                        ))),
                )
                .child(
                    div()
                        .w(px(48.))
                        .flex_shrink_0()
                        .text_right()
                        .font_family(mono_font())
                        .text_color(theme.label_secondary)
                        .child(SharedString::from(if self.last_run_was_non_llama {
                            "—".to_string()
                        } else {
                            row.n_gpu_layers.to_string()
                        })),
                )
                .child(
                    div()
                        .w(px(40.))
                        .flex_shrink_0()
                        .text_center()
                        .font_family(mono_font())
                        .text_color(theme.label_secondary)
                        .child(if self.last_run_was_non_llama {
                            "—"
                        } else if row.flash_attn {
                            "on"
                        } else {
                            "off"
                        }),
                )
                .child(
                    div()
                        .w(px(76.))
                        .flex_shrink_0()
                        .font_family(mono_font())
                        .text_color(theme.label_tertiary)
                        .truncate()
                        .child(SharedString::from(kv_label)),
                );

            if show_draft {
                let text = match row.accept_pct {
                    Some(acc) => match row.draft_len {
                        Some(dl) => format!("{acc:.0}% ({dl:.1}t)"),
                        None => format!("{acc:.0}%"),
                    },
                    None => "—".to_string(),
                };
                r = r.child(
                    div()
                        .w(px(88.))
                        .flex_shrink_0()
                        .text_right()
                        .font_family(mono_font())
                        .text_color(theme.label_secondary)
                        .child(SharedString::from(text)),
                );
            }

            if show_vllm {
                r = r
                    .child(
                        div()
                            .w(px(72.))
                            .flex_shrink_0()
                            .text_right()
                            .font_family(mono_font())
                            .text_color(theme.label_secondary)
                            .child(SharedString::from(
                                row.mean_ttft_ms
                                    .map(|v| format!("{v:.1}"))
                                    .unwrap_or_else(|| "—".to_string()),
                            )),
                    )
                    .child(
                        div()
                            .w(px(72.))
                            .flex_shrink_0()
                            .text_right()
                            .font_family(mono_font())
                            .text_color(theme.label_secondary)
                            .child(SharedString::from(
                                row.mean_tpot_ms
                                    .map(|v| format!("{v:.1}"))
                                    .unwrap_or_else(|| "—".to_string()),
                            )),
                    )
                    .child(
                        div()
                            .w(px(58.))
                            .flex_shrink_0()
                            .text_right()
                            .font_family(mono_font())
                            .text_color(theme.label_secondary)
                            .child(SharedString::from(
                                row.request_throughput
                                    .map(|v| format!("{v:.2}"))
                                    .unwrap_or_else(|| "—".to_string()),
                            )),
                    );
            }

            r = r
                .child(
                    div()
                        .w(px(126.))
                        .flex_shrink_0()
                        .flex()
                        .items_baseline()
                        .justify_end()
                        .gap(px(4.))
                        .font_family(mono_font())
                        .child(
                            div()
                                .font_weight(FontWeight::BOLD)
                                .text_color(theme.label_primary)
                                .child(SharedString::from(format!("{:.2}", row.avg_ts))),
                        )
                        .child(
                            div()
                                .text_size(px(10.))
                                .text_color(theme.label_tertiary)
                                .child(SharedString::from(format!("± {:.2}", row.stddev_ts))),
                        ),
                )
                .child(
                    div().flex_1().min_w(px(110.)).child(
                        div()
                            .h(px(8.))
                            .w_full()
                            .rounded_full()
                            .bg(theme.bg_control)
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .w(Length::Definite(DefiniteLength::Fraction(pct / 100.0)))
                                    .rounded_full()
                                    .bg(if is_prompt {
                                        c_hex(0x06b6d4)
                                    } else {
                                        theme.signal_green_fill
                                    }),
                            ),
                    ),
                );

            if idx > 0 {
                r = r.border_t_1().border_color(theme.border_hairline);
            }
            body = body.child(r);
        }

        card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(13.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(icon_svg("table-2", px(15.), theme.signal_green))
                    .child(SharedString::from(format!(
                        "Matrix Results ({} measurements)",
                        self.rows.len()
                    ))),
            )
            .child(
                div()
                    .id("matrix-results-scroll")
                    .overflow_x_scroll()
                    .rounded(px(12.))
                    .border_1()
                    .border_color(theme.border_hairline)
                    .bg(theme.bg_surface)
                    .child(div().min_w(px(680.)).child(header).child(body)),
            )
    }
}

impl Render for MatrixBenchTab {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());
        let this = cx.entity();

        let chosen_model = self.chosen_model().cloned();
        let compat_runtimes: Vec<InstalledRuntimeRecord> =
            self.compatible_runtimes().into_iter().cloned().collect();
        let chosen_runtime = self.chosen_runtime().cloned();

        let is_vllm = self.is_vllm_model_selected();
        let is_basalt = self.is_basalt_model_selected();
        let is_strata = self.is_strata_selected();

        let title = if is_vllm {
            "vllm bench serve Benchmark"
        } else if is_basalt {
            "basalt-bench Suite"
        } else if is_strata {
            "Strata Bench Suite"
        } else {
            "llama-bench Sweep Matrix"
        };

        let subtitle = if is_vllm {
            "Runs vllm bench serve against your active vLLM Docker container (requires model loaded)."
        } else if is_basalt {
            "Runs native basalt-bench -o json across decode fixtures (conv, struct, prose) and prefill depths with speculative acceptance stats."
        } else if is_strata {
            "Runs strata bench run against your loaded Strata server instance (requires model loaded via Strata)."
        } else {
            "Runs official llama-bench -o json sweeps across prompt sizes, generation lengths, GPU layers, Flash Attention, and KV quantization."
        };

        let run_label = if self.running {
            if is_vllm {
                "Running vllm bench…"
            } else if is_basalt {
                "Running basalt-bench…"
            } else if is_strata {
                "Running strata bench…"
            } else {
                "Running Matrix…"
            }
        } else if is_vllm {
            "Run vllm bench serve"
        } else if is_basalt {
            "Run basalt-bench"
        } else if is_strata {
            "Run strata bench"
        } else {
            "Run llama-bench Sweep"
        };

        let basalt_empty_targets = is_basalt
            && self.basalt_fixtures.is_empty()
            && parse_optional_u32_list(&input_value(&self.basalt_prefill_input, cx)).is_empty();
        let run_disabled = chosen_model.is_none()
            || self.running
            || chosen_runtime
                .as_ref()
                .is_none_or(|r| r.bench_exe.is_none())
            || basalt_empty_targets;

        let run_handle = this.clone();
        let mut config_card = card(&theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(14.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(icon_svg("bar-chart-3", px(15.), theme.accent_text))
                                    .child(title),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child(subtitle),
                            ),
                    )
                    .child(
                        primary_icon_btn(
                            &theme,
                            "matrix-run-btn",
                            if self.running { "loader-2" } else { "play" },
                            run_label,
                            run_disabled,
                        )
                        .px(px(16.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .on_click(move |_, _window, cx| {
                            run_handle.update(cx, |tab, cx| tab.run_matrix(cx));
                        }),
                    ),
            );

        // Model & Runtime selector grid
        let model_col = if self.local_models.is_empty() {
            let open_handle = this.clone();
            div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(field_label(&theme, "Target Local Model"))
                .child(
                    card_inset(&theme)
                        .px(px(10.))
                        .py(px(7.))
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(12.))
                        .text_color(theme.label_secondary)
                        .child("No local GGUF or Basalt models indexed.")
                        .child(
                            div()
                                .id("matrix-open-library")
                                .text_size(px(11.))
                                .text_color(theme.accent_text)
                                .cursor_pointer()
                                .child("Open Library")
                                .on_click(move |_, _window, cx| {
                                    open_handle.update(cx, |_, cx| {
                                        cx.emit(MatrixBenchTabEvent::OpenQuickLoad);
                                    });
                                }),
                        ),
                )
        } else {
            let selected_label = chosen_model
                .as_ref()
                .map(model_display_label)
                .unwrap_or_default();
            let toggle_handle = this.clone();
            let mut col = div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(field_label(&theme, "Target Local Model"))
                .child(
                    select_trigger(&theme, "matrix-model-select", selected_label)
                        .w_full()
                        .on_click(move |_, _window, cx| {
                            toggle_handle.update(cx, |tab, cx| {
                                tab.model_dropdown_open = !tab.model_dropdown_open;
                                tab.runtime_dropdown_open = false;
                                tab.basalt_kv_dropdown_open = false;
                                cx.notify();
                            });
                        }),
                );
            if self.model_dropdown_open {
                let mut panel = select_dropdown_panel(&theme);
                for (i, m) in self.local_models.iter().enumerate() {
                    let is_sel = chosen_model.as_ref().is_some_and(|cm| cm.id == m.id);
                    let mid = m.id.clone();
                    let pick_handle = this.clone();
                    panel = panel.child(
                        select_option_row(
                            &theme,
                            SharedString::from(format!("matrix-model-opt-{i}")),
                            model_display_label(m),
                            is_sel,
                        )
                        .on_click(move |_, _window, cx| {
                            let id = mid.clone();
                            pick_handle.update(cx, |tab, cx| {
                                tab.selected_model_id = id;
                                tab.model_dropdown_open = false;
                                tab.reconcile_compatible_runtime();
                                tab.refresh_ple_for_selected_model();
                                tab.reconcile_basalt_kv();
                                cx.notify();
                            });
                        }),
                    );
                }
                col = col.child(panel);
            }
            col
        };

        let rt_header_label = if is_vllm {
            "vLLM Docker Runtime"
        } else if is_basalt {
            "Basalt Runtime"
        } else if is_strata {
            "Strata CLI Runtime"
        } else {
            "llama.cpp / Strata Runtime"
        };
        let mut rt_label_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.))
            .child(field_label(&theme, rt_header_label));
        if let Some(rt) = &chosen_runtime {
            let ready_text = if rt.bench_exe.is_some() {
                if is_vllm {
                    "vllm bench ready"
                } else if is_basalt {
                    "basalt-bench ready"
                } else if is_strata {
                    "strata bench ready"
                } else {
                    "llama-bench ready"
                }
            } else {
                "bench_exe missing"
            };
            rt_label_row = rt_label_row.child(
                if rt.bench_exe.is_some() {
                    badge_green(&theme, ready_text)
                } else {
                    badge_amber(&theme, ready_text)
                }
                .font_family(mono_font())
                .text_size(px(10.))
                .py(px(0.))
                .px(px(6.)),
            );
        }

        let rt_trigger_label = chosen_runtime
            .as_ref()
            .map(|r| format!("{} ({} · {})", r.display_name, r.backend, r.tag))
            .unwrap_or_else(|| {
                if is_vllm {
                    "No vLLM runtime registered".to_string()
                } else if is_basalt {
                    "No Basalt runtime installed".to_string()
                } else {
                    "No llama.cpp runtime installed".to_string()
                }
            });
        let rt_toggle_handle = this.clone();
        let mut rt_col = div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(rt_label_row)
            .child(
                select_trigger(&theme, "matrix-rt-select", rt_trigger_label)
                    .w_full()
                    .on_click(move |_, _window, cx| {
                        rt_toggle_handle.update(cx, |tab, cx| {
                            tab.runtime_dropdown_open = !tab.runtime_dropdown_open;
                            tab.model_dropdown_open = false;
                            tab.basalt_kv_dropdown_open = false;
                            cx.notify();
                        });
                    }),
            );
        if self.runtime_dropdown_open && !compat_runtimes.is_empty() {
            let mut panel = select_dropdown_panel(&theme);
            for (i, rt) in compat_runtimes.iter().enumerate() {
                let is_sel = chosen_runtime.as_ref().is_some_and(|cr| cr.id == rt.id);
                let rid = rt.id.clone();
                let pick_handle = this.clone();
                panel = panel.child(
                    select_option_row(
                        &theme,
                        SharedString::from(format!("matrix-rt-opt-{i}")),
                        format!("{} ({} · {})", rt.display_name, rt.backend, rt.tag),
                        is_sel,
                    )
                    .on_click(move |_, _window, cx| {
                        let id = rid.clone();
                        pick_handle.update(cx, |tab, cx| {
                            tab.selected_runtime_id = id;
                            tab.runtime_dropdown_open = false;
                            cx.notify();
                        });
                    }),
                );
            }
            rt_col = rt_col.child(panel);
        }

        config_card = config_card.child(
            div()
                .grid()
                .grid_cols(2)
                .gap(px(12.))
                .child(model_col)
                .child(rt_col),
        );

        if let Some(rt) = &chosen_runtime
            && rt.bench_exe.is_none()
        {
            let bin_name = if is_basalt {
                "basalt-bench"
            } else {
                "llama-bench"
            };
            config_card = config_card.child(
                div()
                    .p(px(10.))
                    .rounded(px(8.))
                    .bg(theme.signal_amber_soft)
                    .border_1()
                    .border_color(theme.signal_amber_border)
                    .text_size(px(11.))
                    .text_color(theme.signal_amber)
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(icon_svg("alert-triangle", px(14.), theme.signal_amber))
                    .child(SharedString::from(format!(
                        "The selected runtime ({}) does not contain a {bin_name} binary. Install or update a runtime release that bundles it.",
                        rt.tag
                    ))),
            );
        }

        // Optional PLE / N-gram table picker
        let has_ple_meta = chosen_model
            .as_ref()
            .and_then(|m| m.gguf.as_ref())
            .is_some_and(|g| g.has_per_layer_embd);
        if has_ple_meta || self.ple_path.is_some() {
            let embedded_ple_bytes = chosen_model
                .as_ref()
                .and_then(|m| m.gguf.as_ref())
                .map(|g| g.tensor_summary.per_layer_embd_bytes)
                .unwrap_or(0);
            let missing_ple = has_ple_meta && embedded_ple_bytes == 0 && self.ple_path.is_none();
            let ple_display = if let Some(p) = &self.ple_path {
                file_name_only(Some(p.as_path()))
            } else if embedded_ple_bytes > 0 {
                format!("Embedded in shards ({})", format_bytes(embedded_ple_bytes))
            } else {
                "Missing — browse to select external ngram/PLE .gguf".to_string()
            };
            let browse_handle = this.clone();
            let clear_handle = this.clone();
            let mut ple_actions = div()
                .flex()
                .items_center()
                .gap(px(6.))
                .flex_shrink_0()
                .child(
                    secondary_icon_btn(&theme, "matrix-browse-ple", "folder-open", "Browse")
                        .h(px(28.))
                        .px(px(10.))
                        .text_size(px(11.))
                        .on_click(move |_, _window, cx| {
                            browse_handle.update(cx, |tab, cx| tab.browse_ple(cx));
                        }),
                );
            if self.ple_path.is_some() {
                ple_actions = ple_actions.child(
                    secondary_icon_btn(&theme, "matrix-clear-ple", "x", "")
                        .size(px(28.))
                        .px(px(0.))
                        .on_click(move |_, _window, cx| {
                            clear_handle.update(cx, |tab, cx| {
                                tab.ple_path = None;
                                cx.notify();
                            });
                        }),
                );
            }

            let mut ple_row = div()
                .p(px(10.))
                .rounded(px(10.))
                .border_1()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .text_size(px(11.));
            if missing_ple {
                ple_row = ple_row
                    .bg(theme.signal_amber_soft)
                    .border_color(theme.signal_amber_border);
            } else {
                ple_row = ple_row
                    .bg(theme.bg_surface_inset)
                    .border_color(theme.border_hairline);
            }

            config_card = config_card.child(
                ple_row
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .min_w(px(0.))
                            .child(icon_svg(
                                "database",
                                px(14.),
                                if missing_ple {
                                    theme.signal_amber
                                } else {
                                    theme.accent_text
                                },
                            ))
                            .child(
                                div()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.label_primary)
                                    .child("N-gram / PLE Table:"),
                            )
                            .child(
                                div()
                                    .font_family(mono_font())
                                    .text_color(theme.label_secondary)
                                    .truncate()
                                    .child(SharedString::from(ple_display)),
                            ),
                    )
                    .child(ple_actions),
            );
        }

        // Engine-specific sweep parameter grid
        if is_strata {
            config_card = config_card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(
                        card_inset(&theme)
                            .p(px(12.))
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child("strata bench run benchmarks the currently loaded Strata server instance using Strata's benchmark suite and records TTFT, throughput, and MTP acceptance stats."),
                    )
                    .child(labeled_input(
                        &theme,
                        "Extra strata bench arguments (optional)",
                        &self.basalt_extra_args_input,
                    )),
            );
        } else if is_vllm {
            config_card = config_card.child(
                div()
                    .grid()
                    .grid_cols(5)
                    .gap(px(10.))
                    .child(labeled_input(
                        &theme,
                        "Num Prompts",
                        &self.vllm_num_prompts_input,
                    ))
                    .child(labeled_input(
                        &theme,
                        "Input Tokens",
                        &self.vllm_input_len_input,
                    ))
                    .child(labeled_input(
                        &theme,
                        "Output Tokens",
                        &self.vllm_output_len_input,
                    ))
                    .child(labeled_input(
                        &theme,
                        "Max Concurrency",
                        &self.vllm_max_concurrency_input,
                    ))
                    .child(labeled_input(
                        &theme,
                        "Request Rate (req/s)",
                        &self.vllm_request_rate_input,
                    )),
            );
        } else if is_basalt {
            let arch = chosen_model
                .as_ref()
                .and_then(|m| m.architecture.as_deref());
            let (default_kv, kv_opts) = basalt_kv_options(arch);
            let kv_label = if self.basalt_kv.is_empty() {
                format!("Model default ({default_kv})")
            } else {
                kv_opts
                    .iter()
                    .find(|(v, _)| *v == self.basalt_kv)
                    .map(|(_, l)| (*l).to_string())
                    .unwrap_or_else(|| self.basalt_kv.clone())
            };

            let mut fx_bar = div()
                .h(px(30.))
                .px(px(10.))
                .rounded(px(8.))
                .bg(theme.bg_surface)
                .border_1()
                .border_color(theme.border_hairline)
                .flex()
                .items_center()
                .gap(px(12.));
            for fx in ["conv", "struct", "prose", "grammar"] {
                let checked = self.basalt_fixtures.iter().any(|x| x == fx);
                let fx_handle = this.clone();
                fx_bar = fx_bar.child(
                    checkbox_pill(&theme, format!("matrix-fx-{fx}"), fx, checked, true).on_click(
                        move |_, _window, cx| {
                            fx_handle.update(cx, |tab, cx| tab.toggle_basalt_fixture(fx, cx));
                        },
                    ),
                );
            }

            let kv_toggle_handle = this.clone();
            let mut kv_col = div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(field_label(&theme, "KV format (--kv)"))
                .child(
                    select_trigger(&theme, "matrix-basalt-kv-select", kv_label)
                        .w_full()
                        .on_click(move |_, _window, cx| {
                            kv_toggle_handle.update(cx, |tab, cx| {
                                tab.basalt_kv_dropdown_open = !tab.basalt_kv_dropdown_open;
                                tab.model_dropdown_open = false;
                                tab.runtime_dropdown_open = false;
                                cx.notify();
                            });
                        }),
                );
            if self.basalt_kv_dropdown_open {
                let mut panel = select_dropdown_panel(&theme);
                let def_handle = this.clone();
                panel = panel.child(
                    select_option_row(
                        &theme,
                        "matrix-basalt-kv-default",
                        format!("Model default ({default_kv})"),
                        self.basalt_kv.is_empty(),
                    )
                    .on_click(move |_, _window, cx| {
                        def_handle.update(cx, |tab, cx| {
                            tab.basalt_kv.clear();
                            tab.basalt_kv_dropdown_open = false;
                            cx.notify();
                        });
                    }),
                );
                for &(val, label) in kv_opts {
                    let pick_handle = this.clone();
                    let is_sel = self.basalt_kv == val;
                    panel = panel.child(
                        select_option_row(
                            &theme,
                            SharedString::from(format!("matrix-basalt-kv-{val}")),
                            label,
                            is_sel,
                        )
                        .on_click(move |_, _window, cx| {
                            pick_handle.update(cx, |tab, cx| {
                                tab.basalt_kv = val.to_string();
                                tab.basalt_kv_dropdown_open = false;
                                cx.notify();
                            });
                        }),
                    );
                }
                kv_col = kv_col.child(panel);
            }

            config_card = config_card
                .child(
                    div()
                        .grid()
                        .grid_cols(5)
                        .gap(px(10.))
                        .child(labeled_input(
                            &theme,
                            "Prefill depths (-p)",
                            &self.basalt_prefill_input,
                        ))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(4.))
                                .col_span(2)
                                .child(field_label(&theme, "Decode fixtures (-t)"))
                                .child(fx_bar),
                        )
                        .child(kv_col)
                        .child(labeled_input(
                            &theme,
                            "Spec window (--spec)",
                            &self.basalt_spec_input,
                        )),
                )
                .child(
                    div()
                        .grid()
                        .grid_cols(4)
                        .gap(px(10.))
                        .child(labeled_input(
                            &theme,
                            "Repetitions (-r)",
                            &self.basalt_reps_input,
                        ))
                        .child(labeled_input(
                            &theme,
                            "Max Context (--max-context)",
                            &self.basalt_max_ctx_input,
                        ))
                        .child(labeled_input(
                            &theme,
                            "GPUs (--gpu)",
                            &self.basalt_gpu_input,
                        ))
                        .child(labeled_input(
                            &theme,
                            "Extra Engine Args (after --)",
                            &self.basalt_extra_args_input,
                        )),
                );
        } else {
            let fa_off_handle = this.clone();
            let fa_on_handle = this.clone();
            let fa_box = div()
                .h(px(30.))
                .px(px(10.))
                .rounded(px(8.))
                .bg(theme.bg_surface)
                .border_1()
                .border_color(theme.border_hairline)
                .flex()
                .items_center()
                .gap(px(12.))
                .child(
                    checkbox_pill(&theme, "matrix-fa-off", "Off", self.fa_off, false).on_click(
                        move |_, _window, cx| {
                            fa_off_handle.update(cx, |tab, cx| {
                                tab.fa_off = !tab.fa_off;
                                cx.notify();
                            });
                        },
                    ),
                )
                .child(
                    checkbox_pill(&theme, "matrix-fa-on", "On", self.fa_on, false).on_click(
                        move |_, _window, cx| {
                            fa_on_handle.update(cx, |tab, cx| {
                                tab.fa_on = !tab.fa_on;
                                cx.notify();
                            });
                        },
                    ),
                );

            config_card = config_card
                .child(
                    div()
                        .grid()
                        .grid_cols(6)
                        .gap(px(10.))
                        .child(labeled_input(
                            &theme,
                            "Prompt sizes (-p)",
                            &self.prompt_sizes_input,
                        ))
                        .child(labeled_input(
                            &theme,
                            "Gen sizes (-n)",
                            &self.gen_sizes_input,
                        ))
                        .child(labeled_input(&theme, "GPU layers (-ngl)", &self.ngl_input))
                        .child(labeled_input(
                            &theme,
                            "KV type_k (-ctk)",
                            &self.cache_types_k_input,
                        ))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(4.))
                                .child(field_label(&theme, "Flash Attn (-fa)"))
                                .child(fa_box),
                        )
                        .child(labeled_input(
                            &theme,
                            "Repetitions (-r)",
                            &self.repetitions_input,
                        )),
                )
                .child(
                    div()
                        .grid()
                        .grid_cols(4)
                        .gap(px(10.))
                        .child(labeled_input(
                            &theme,
                            "Threads (optional)",
                            &self.threads_input,
                        ))
                        .child(labeled_input(
                            &theme,
                            "Batch size (optional)",
                            &self.batch_size_input,
                        )),
                );
        }

        if let Some(err) = &self.error {
            config_card = config_card.child(
                div()
                    .p(px(12.))
                    .rounded(px(8.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .text_size(px(12.))
                    .font_family(mono_font())
                    .text_color(theme.signal_red)
                    .child(SharedString::from(err.clone())),
            );
        }

        let mut root = div().flex().flex_col().gap(px(16.)).child(config_card);
        if !self.rows.is_empty() {
            root = root.child(self.render_results_table(&theme));
        }
        root
    }
}

fn seeded_input(
    window: &mut Window,
    cx: &mut Context<MatrixBenchTab>,
    placeholder: &str,
    initial: &str,
) -> Entity<InputState> {
    let input = new_input(window, cx, placeholder);
    if !initial.is_empty() {
        crate::components::widgets::set_input_value(&input, initial, window, cx);
    }
    input
}

fn field_label(theme: &BibuTheme, label: &str) -> Div {
    div()
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.label_secondary)
        .child(SharedString::from(label.to_string()))
}

fn labeled_input(theme: &BibuTheme, label: &str, input: &Entity<InputState>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(4.))
        .child(field_label(theme, label))
        .child(styled_input_mono(input, theme))
}

fn checkbox_pill(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: &str,
    checked: bool,
    mono: bool,
) -> Stateful<Div> {
    let mut box_el = div()
        .size(px(14.))
        .rounded(px(4.))
        .border_1()
        .flex()
        .items_center()
        .justify_center();
    if checked {
        box_el = box_el
            .bg(theme.accent)
            .border_color(theme.accent)
            .child(icon_svg("check", px(10.), c_hex(0xffffff)));
    } else {
        box_el = box_el
            .bg(theme.bg_surface)
            .border_color(theme.border_strong);
    }

    let mut text = div()
        .text_size(px(11.))
        .text_color(theme.label_primary)
        .child(SharedString::from(label.to_string()));
    if mono {
        text = text.font_family(mono_font());
    }

    div()
        .id(id)
        .flex()
        .items_center()
        .gap(px(5.))
        .cursor_pointer()
        .child(box_el)
        .child(text)
}

fn primary_icon_btn(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
    disabled: bool,
) -> Stateful<Div> {
    let btn = div()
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
        .child(icon_svg(icon_name, px(14.), c_hex(0xffffff)))
        .child(label.into());
    if disabled {
        btn.opacity(0.45).cursor_not_allowed()
    } else {
        btn.hover(|s| s.bg(theme.accent_hover))
    }
}

fn secondary_icon_btn(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    icon_name: &str,
    label: impl Into<SharedString>,
) -> Stateful<Div> {
    let mut btn = div()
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
        .child(icon_svg(icon_name, px(13.), theme.label_primary));
    let label = label.into();
    if !label.is_empty() {
        btn = btn.child(label);
    }
    btn.hover(|s| {
        s.bg(theme.bg_control_hover)
            .border_color(theme.border_strong)
    })
}

fn model_display_label(m: &LocalModelEntry) -> String {
    let fmt = if m.format == "basalt" {
        "BASALT"
    } else if is_vllm_model(m) {
        "SAFETENSORS"
    } else {
        "GGUF"
    };
    let quant = m.quantization.as_deref().unwrap_or("Auto");
    format!(
        "{} ({fmt} · {quant} · {})",
        m.display_name,
        format_bytes(m.size_bytes)
    )
}

fn is_vllm_model(m: &LocalModelEntry) -> bool {
    let fmt = m.format.to_ascii_lowercase();
    let p = m.path.to_string_lossy().to_ascii_lowercase();
    fmt == "safetensors" || fmt == "vllm_hf" || p.starts_with("hf://")
}

fn is_basalt_model(m: &LocalModelEntry) -> bool {
    m.format == "basalt"
        || m.path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
}

fn is_basalt_rt(rt: &InstalledRuntimeRecord) -> bool {
    bibulm_runtime::is_basalt_runtime(&rt.backend, Path::new(&rt.server_exe))
        || rt.id.to_ascii_lowercase().starts_with("basalt-")
}

fn is_vllm_rt(rt: &InstalledRuntimeRecord) -> bool {
    bibulm_runtime::is_vllm_runtime(&rt.backend, Path::new(&rt.server_exe))
        || rt.id.to_ascii_lowercase().starts_with("vllm-")
}

fn is_strata_rt(rt: &InstalledRuntimeRecord) -> bool {
    bibulm_runtime::is_strata_runtime(&rt.backend, Path::new(&rt.server_exe))
        || rt.id.to_ascii_lowercase().starts_with("strata-")
}

fn basalt_kv_options(
    arch: Option<&str>,
) -> (&'static str, &'static [(&'static str, &'static str)]) {
    let arch = arch.unwrap_or("").trim().to_ascii_lowercase();
    if arch.starts_with("gemma4") || arch.starts_with("hy4") {
        ("fp16", &[("fp16", "fp16 (default)"), ("fp8", "fp8")])
    } else if arch.starts_with("deepseek") || arch.starts_with("ernie") {
        ("fp8", &[("fp8", "fp8 (default)"), ("fp16", "fp16")])
    } else if arch.starts_with("inkling") {
        (
            "fp16",
            &[
                ("fp16", "fp16 (default)"),
                ("fp8", "fp8"),
                ("int8", "int8"),
                ("nvfp4", "nvfp4"),
            ],
        )
    } else if arch.starts_with("qwen4") {
        (
            "fp16",
            &[
                ("fp16", "fp16 (default)"),
                ("int8", "int8 (recommended)"),
                ("nvfp4", "nvfp4"),
                ("q4_0", "q4_0"),
                ("k8v4", "k8v4"),
                ("k8v5", "k8v5"),
            ],
        )
    } else if arch.starts_with("qwen") {
        (
            "fp16",
            &[
                ("fp16", "fp16 (default)"),
                ("int8", "int8 (recommended)"),
                ("nvfp4", "nvfp4"),
                ("k8v5", "k8v5"),
            ],
        )
    } else if arch.starts_with("glm") {
        ("fp16", &[("fp16", "fp16 (default)")])
    } else {
        (
            "fp16",
            &[
                ("fp16", "fp16 (default)"),
                ("fp8", "fp8"),
                ("int8", "int8"),
                ("nvfp4", "nvfp4"),
                ("q4_0", "q4_0"),
            ],
        )
    }
}

fn parse_u32_list(raw: &str, fallback: &[u32]) -> Vec<u32> {
    let nums: Vec<u32> = raw
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    if nums.is_empty() {
        fallback.to_vec()
    } else {
        nums
    }
}

fn parse_optional_u32_list(raw: &str) -> Vec<u32> {
    raw.split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok().filter(|v| *v > 0))
        .collect()
}

fn parse_string_list(raw: &str, fallback: &[&str]) -> Vec<String> {
    let items: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if items.is_empty() {
        fallback.iter().map(|s| (*s).to_string()).collect()
    } else {
        items
    }
}
