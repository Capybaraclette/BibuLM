//! Local Model Library view, ported 1:1 from `ui/src/views/LibraryView.tsx`.
//!
//! Built from [`crate::components::primitives`] and [`crate::components::widgets`],
//! styled through [`BibuTheme`]. Mutating actions that belong to the host shell
//! (rescan, saving settings, opening the load modal) are emitted via [`LibraryViewEvent`].

use std::sync::Arc;
use std::time::Duration;

use bibulm_core::{AppSettings, ExternalModelSource, ExternalSourceKind};
use bibulm_models::LocalModelEntry;
use bibulm_runtime::LoadedModelInfo;
use gpui::prelude::FluentBuilder;
use gpui::{
    ClipboardItem, Context, Div, Entity, EventEmitter, FontWeight, Hsla, InteractiveElement,
    IntoElement, ParentElement, Render, SharedString, StatefulInteractiveElement, Styled,
    Subscription, Window, div, px,
};
use gpui_component::input::{InputEvent, InputState};

use crate::backend::{AppState, service_models};
use crate::components::primitives::{
    badge, badge_accent, badge_green, badge_purple, btn_destructive, btn_ghost, btn_primary,
    btn_secondary, card, card_inset, icon_svg, page_header, section_label, segmented_bar,
    segmented_item,
};
use crate::components::widgets::{
    input_value, mono_font, new_input, select_dropdown_panel, select_option_row, select_trigger,
    spawn_tokio, styled_input, styled_input_mono,
};
use crate::format::format_bytes;
use crate::theme::{BibuTheme, c_hex};

/// Events emitted by [`LibraryView`] to its host shell.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum LibraryViewEvent {
    /// Request a fresh scan of all configured and external model directories.
    Rescan,
    /// Persist updated settings (e.g. after adding a model directory).
    SaveSettings(AppSettings),
    /// Open the load-configuration sheet for the chosen model entry.
    ConfigureLoad(LocalModelEntry),
}

impl EventEmitter<LibraryViewEvent> for LibraryView {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CapabilityFilter {
    All,
    Safetensors,
    Basalt,
    Moe,
    Reasoning,
    Vision,
    Embedding,
}

impl CapabilityFilter {
    const ALL: [Self; 7] = [
        Self::All,
        Self::Safetensors,
        Self::Basalt,
        Self::Moe,
        Self::Reasoning,
        Self::Vision,
        Self::Embedding,
    ];

    fn id(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Safetensors => "safetensors",
            Self::Basalt => "basalt",
            Self::Moe => "moe",
            Self::Reasoning => "reasoning",
            Self::Vision => "vision",
            Self::Embedding => "embedding",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::All => "All Models",
            Self::Safetensors => "Safetensors (vLLM)",
            Self::Basalt => "Basalt (.basalt)",
            Self::Moe => "MoE",
            Self::Reasoning => "Reasoning",
            Self::Vision => "Vision (mmproj)",
            Self::Embedding => "Embedding",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SortOrder {
    NameAsc,
    SizeDesc,
    SizeAsc,
    ContextDesc,
}

impl SortOrder {
    const ALL: [Self; 4] = [
        Self::NameAsc,
        Self::SizeDesc,
        Self::SizeAsc,
        Self::ContextDesc,
    ];

    fn id(self) -> &'static str {
        match self {
            Self::NameAsc => "name_asc",
            Self::SizeDesc => "size_desc",
            Self::SizeAsc => "size_asc",
            Self::ContextDesc => "ctx_desc",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::NameAsc => "Name (A–Z)",
            Self::SizeDesc => "Largest First",
            Self::SizeAsc => "Smallest First",
            Self::ContextDesc => "Max Context",
        }
    }
}

/// The `LibraryView` component (TSX `ui/src/views/LibraryView.tsx`).
pub struct LibraryView {
    state: Arc<AppState>,
    models: Vec<LocalModelEntry>,
    loaded_models: Vec<LoadedModelInfo>,
    settings: Option<AppSettings>,
    scanning: bool,
    discovered_sources: Vec<ExternalModelSource>,
    show_sources: bool,

    query_input: Entity<InputState>,
    query_text: String,
    cap_filter: CapabilityFilter,
    sort_order: SortOrder,
    sort_dropdown_open: bool,

    hf_repo_input: Entity<InputState>,
    hf_repo_text: String,
    inspecting_hf_repo: bool,
    hf_inspect_error: Option<String>,

    copied_id: Option<String>,
    confirm_delete_id: Option<String>,
    deleting_id: Option<String>,
    action_error: Option<String>,

    _subscriptions: Vec<Subscription>,
}

impl LibraryView {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let query_input = new_input(window, cx, "Filter local models…");
        let hf_repo_input = new_input(window, cx, "HF repo for vLLM (e.g. Qwen/Qwen4-35B-A3B-FP8)");

        let mut subscriptions = Vec::new();
        subscriptions.push(cx.subscribe_in(
            &query_input,
            window,
            |this, entity, event, _window, cx| {
                if let InputEvent::Change = event {
                    this.query_text = input_value(entity, cx);
                    cx.notify();
                }
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &hf_repo_input,
            window,
            |this, entity, event, _window, cx| match event {
                InputEvent::Change => {
                    this.hf_repo_text = input_value(entity, cx);
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    this.hf_repo_text = input_value(entity, cx);
                    this.inspect_hf_repo(cx);
                }
                _ => {}
            },
        ));

        let view = Self {
            state: state.clone(),
            models: Vec::new(),
            loaded_models: Vec::new(),
            settings: None,
            scanning: false,
            discovered_sources: Vec::new(),
            show_sources: false,
            query_input,
            query_text: String::new(),
            cap_filter: CapabilityFilter::All,
            sort_order: SortOrder::NameAsc,
            sort_dropdown_open: false,
            hf_repo_input,
            hf_repo_text: String::new(),
            inspecting_hf_repo: false,
            hf_inspect_error: None,
            copied_id: None,
            confirm_delete_id: None,
            deleting_id: None,
            action_error: None,
            _subscriptions: subscriptions,
        };

        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_models::list_discovered_model_sources().await },
            |this, result, cx| {
                if let Ok(sources) = result {
                    this.discovered_sources = sources;
                    cx.notify();
                }
            },
        );

        view
    }

    /// Push fresh library data from the host shell into the view.
    pub fn sync_data(
        &mut self,
        models: Vec<LocalModelEntry>,
        loaded_models: Vec<LoadedModelInfo>,
        settings: Option<AppSettings>,
        scanning: bool,
        cx: &mut Context<Self>,
    ) {
        self.models = models;
        self.loaded_models = loaded_models;
        self.settings = settings;
        self.scanning = scanning;
        if let Some(id) = self.confirm_delete_id.as_deref()
            && !self.models.iter().any(|m| m.id == id)
        {
            self.confirm_delete_id = None;
        }
        cx.notify();
    }

    fn inspect_hf_repo(&mut self, cx: &mut Context<Self>) {
        let clean = self.hf_repo_text.trim().to_string();
        if clean.is_empty() || self.inspecting_hf_repo {
            return;
        }
        self.inspecting_hf_repo = true;
        self.hf_inspect_error = None;
        cx.notify();

        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_models::inspect_hf_repo_for_vllm_cmd(&state, clean).await },
            |this, result, cx| {
                this.inspecting_hf_repo = false;
                match result {
                    Ok(entry) => {
                        this.hf_inspect_error = None;
                        cx.emit(LibraryViewEvent::ConfigureLoad(entry));
                    }
                    Err(err) => {
                        this.hf_inspect_error = Some(err);
                    }
                }
                cx.notify();
            },
        );
    }

    fn add_folder(&mut self, cx: &mut Context<Self>) {
        let Some(current_settings) = self.settings.clone() else {
            return;
        };
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(move || {
                    rfd::FileDialog::new()
                        .set_title("Add Models Folder (GGUF / .basalt)")
                        .pick_folder()
                })
                .await
                .ok()
                .flatten()
            },
            move |this, selected, cx| {
                if let Some(folder) = selected {
                    let mut next = this.settings.clone().unwrap_or(current_settings);
                    if !next.models_dirs.contains(&folder) {
                        next.models_dirs.push(folder);
                        this.settings = Some(next.clone());
                        cx.emit(LibraryViewEvent::SaveSettings(next));
                        cx.emit(LibraryViewEvent::Rescan);
                        cx.notify();
                    }
                }
            },
        );
    }

    fn delete_model(&mut self, model_id: String, path: String, cx: &mut Context<Self>) {
        if self.deleting_id.is_some() {
            return;
        }
        self.deleting_id = Some(model_id);
        self.action_error = None;
        cx.notify();

        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_models::delete_local_model_files(&state, path).await },
            |this, result, cx| {
                this.deleting_id = None;
                this.confirm_delete_id = None;
                match result {
                    Ok(_) => cx.emit(LibraryViewEvent::Rescan),
                    Err(err) => this.action_error = Some(format!("Delete failed: {err}")),
                }
                cx.notify();
            },
        );
    }

    fn copy_model_id(&mut self, model_id: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(model_id.clone()));
        self.copied_id = Some(model_id.clone());
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1500))
                .await;
            let _ = this.update(cx, |view, cx| {
                if view.copied_id.as_deref() == Some(model_id.as_str()) {
                    view.copied_id = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn filtered_and_sorted(&self) -> Vec<&LocalModelEntry> {
        let q = self.query_text.trim().to_ascii_lowercase();
        let mut out: Vec<&LocalModelEntry> = self
            .models
            .iter()
            .filter(|m| {
                match self.cap_filter {
                    CapabilityFilter::All => {}
                    CapabilityFilter::Safetensors => {
                        if m.format != "safetensors" && m.format != "vllm_hf" {
                            return false;
                        }
                    }
                    CapabilityFilter::Basalt => {
                        if m.format != "basalt" {
                            return false;
                        }
                    }
                    CapabilityFilter::Moe => {
                        if !m.is_moe {
                            return false;
                        }
                    }
                    CapabilityFilter::Reasoning => {
                        if !m.supports_reasoning {
                            return false;
                        }
                    }
                    CapabilityFilter::Vision => {
                        if !m.supports_vision {
                            return false;
                        }
                    }
                    CapabilityFilter::Embedding => {
                        if !m.is_embedding {
                            return false;
                        }
                    }
                }
                if q.is_empty() {
                    return true;
                }
                m.display_name.to_ascii_lowercase().contains(&q)
                    || m.id.to_ascii_lowercase().contains(&q)
                    || m.architecture
                        .as_deref()
                        .is_some_and(|a| a.to_ascii_lowercase().contains(&q))
                    || m.quantization
                        .as_deref()
                        .is_some_and(|qt| qt.to_ascii_lowercase().contains(&q))
                    || m.source
                        .as_deref()
                        .is_some_and(|s| s.to_ascii_lowercase().contains(&q))
            })
            .collect();

        match self.sort_order {
            SortOrder::NameAsc => {
                out.sort_by(|a, b| {
                    a.display_name
                        .to_ascii_lowercase()
                        .cmp(&b.display_name.to_ascii_lowercase())
                });
            }
            SortOrder::SizeDesc => {
                out.sort_by_key(|m| std::cmp::Reverse(m.size_bytes));
            }
            SortOrder::SizeAsc => {
                out.sort_by_key(|m| m.size_bytes);
            }
            SortOrder::ContextDesc => {
                out.sort_by(|a, b| {
                    b.max_context_length
                        .unwrap_or(0)
                        .cmp(&a.max_context_length.unwrap_or(0))
                });
            }
        }
        out
    }

    fn render_model_card(
        &self,
        theme: &BibuTheme,
        m: &LocalModelEntry,
        is_loaded: bool,
        cx: &mut Context<Self>,
    ) -> Div {
        let this = cx.entity();
        let is_confirming = self.confirm_delete_id.as_deref() == Some(m.id.as_str());
        let is_deleting = self.deleting_id.as_deref() == Some(m.id.as_str());
        let is_copied = self.copied_id.as_deref() == Some(m.id.as_str());

        let mut badges = div().flex().items_center().flex_wrap().gap(px(6.)).child(
            div()
                .text_size(px(14.))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child(SharedString::from(m.display_name.clone())),
        );

        if m.format == "basalt" {
            badges = badges.child(
                badge_accent(theme, "BASALT")
                    .font_family(mono_font())
                    .text_size(px(10.))
                    .font_weight(FontWeight::SEMIBOLD),
            );
        } else if m.format == "safetensors" || m.format == "vllm_hf" {
            badges = badges.child(
                badge_purple(theme, "SAFETENSORS · vLLM")
                    .font_family(mono_font())
                    .text_size(px(10.))
                    .font_weight(FontWeight::SEMIBOLD),
            );
        }
        if m.strata_recommended {
            badges = badges.child(
                badge_green(theme, "STRATA REC.")
                    .font_family(mono_font())
                    .text_size(px(10.))
                    .font_weight(FontWeight::SEMIBOLD),
            );
        }
        if let Some(source) = &m.source {
            badges = badges.child(badge_accent(theme, source.clone()).text_size(px(10.)));
        }
        if let Some(quant) = &m.quantization {
            badges = badges.child(
                badge(theme, quant.clone())
                    .font_family(mono_font())
                    .text_size(px(10.)),
            );
        }
        if is_loaded {
            badges = badges.child(
                badge_green(theme, "LOADED")
                    .text_size(px(10.))
                    .font_weight(FontWeight::SEMIBOLD),
            );
        }
        if m.is_moe {
            let mut label = String::from("MoE");
            if let Some(ec) = m.expert_count {
                label.push_str(&format!(" {ec}E"));
            }
            if let Some(eu) = m.expert_used_count {
                label.push_str(&format!("/{eu}A"));
            }
            badges = badges.child(badge_with_icon(
                theme,
                label,
                "layers",
                theme.signal_purple_soft,
                theme.signal_purple_border,
                theme.signal_purple,
            ));
        }
        if m.supports_reasoning {
            badges = badges.child(badge_with_icon(
                theme,
                "Reasoning",
                "brain",
                theme.signal_green_soft,
                theme.signal_green_border,
                theme.signal_green,
            ));
        }
        if m.supports_vision {
            badges = badges.child(badge_with_icon(
                theme,
                "Vision",
                "eye",
                theme.signal_amber_soft,
                theme.signal_amber_border,
                theme.signal_amber,
            ));
        }
        if m.has_mtp {
            badges = badges.child(badge_with_icon(
                theme,
                "MTP",
                "zap",
                theme.signal_purple_soft,
                theme.signal_purple_border,
                theme.signal_purple,
            ));
        }
        if let Some(gguf) = &m.gguf
            && gguf.has_per_layer_embd
        {
            let has_ple = m.ple_path.is_some() || gguf.tensor_summary.per_layer_embd_bytes > 0;
            if has_ple {
                badges = badges.child(badge_with_icon(
                    theme,
                    "N-gram / PLE",
                    "database",
                    theme.signal_teal_soft,
                    theme.signal_teal_border,
                    theme.signal_teal,
                ));
            } else {
                badges = badges.child(badge_with_icon(
                    theme,
                    "N-gram missing",
                    "database",
                    theme.signal_amber_soft,
                    theme.signal_amber_border,
                    theme.signal_amber,
                ));
            }
        }
        if m.supports_tools {
            badges = badges.child(badge_with_icon(
                theme,
                "Tools",
                "wrench",
                theme.signal_teal_soft,
                theme.signal_teal_border,
                theme.signal_teal,
            ));
        }

        // Metadata row.
        let mut meta = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(14.))
            .text_size(px(11.))
            .font_family(mono_font())
            .text_color(theme.label_secondary)
            .child(SharedString::from(format_bytes(m.size_bytes)));
        if m.shard_count > 1 {
            meta = meta.child(SharedString::from(format!("{} shards", m.shard_count)));
        }
        if let Some(arch) = &m.architecture {
            meta = meta.child(SharedString::from(format!("arch: {arch}")));
        }
        if let Some(params) = m.parameter_count {
            meta = meta.child(SharedString::from(format!(
                "params: {}",
                format_params(Some(params))
            )));
        }
        if let Some(layers) = m.layer_count {
            meta = meta.child(SharedString::from(format!("{layers} layers")));
        }
        if let Some(heads) = m.head_count {
            let text = match m.head_count_kv {
                Some(kv) => format!("heads: {heads}/{kv} KV"),
                None => format!("heads: {heads}"),
            };
            meta = meta.child(SharedString::from(text));
        }
        if let Some(ctx) = m.max_context_length {
            meta = meta.child(SharedString::from(format!(
                "max ctx: {}",
                format_count(u64::from(ctx))
            )));
        }

        let load_handle = this.clone();
        let load_entry = m.clone();
        let copy_handle = this.clone();
        let copy_id = m.id.clone();
        let reveal_path = m.path.to_string_lossy().into_owned();
        let reveal_handle = this.clone();
        let delete_toggle_handle = this.clone();
        let delete_toggle_id = m.id.clone();

        let actions = div()
            .flex()
            .items_center()
            .gap(px(6.))
            .flex_shrink_0()
            .child(
                btn_primary(theme, format!("lib-load-{}", m.id), "Load", false)
                    .px(px(14.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(icon_svg("sliders", px(13.), c_hex(0xffffff)))
                    .on_click(move |_, _window, cx| {
                        let entry = load_entry.clone();
                        load_handle.update(cx, |_view, cx| {
                            cx.emit(LibraryViewEvent::ConfigureLoad(entry));
                        });
                    }),
            )
            .child(
                btn_ghost(theme, format!("lib-copy-{}", m.id))
                    .size(px(30.))
                    .child(icon_svg(
                        if is_copied { "check" } else { "copy" },
                        px(14.),
                        if is_copied {
                            theme.signal_green
                        } else {
                            theme.label_secondary
                        },
                    ))
                    .on_click(move |_, _window, cx| {
                        let id = copy_id.clone();
                        copy_handle.update(cx, |view, cx| view.copy_model_id(id, cx));
                    }),
            )
            .child(
                btn_ghost(theme, format!("lib-reveal-{}", m.id))
                    .size(px(30.))
                    .child(icon_svg("folder-open", px(14.), theme.label_secondary))
                    .on_click(move |_, _window, cx| {
                        let path = reveal_path.clone();
                        if let Err(err) = service_models::reveal_in_explorer(path) {
                            reveal_handle.update(cx, |view, cx| {
                                view.action_error = Some(format!("Reveal failed: {err}"));
                                cx.notify();
                            });
                        }
                    }),
            )
            .child(
                btn_ghost(theme, format!("lib-del-{}", m.id))
                    .size(px(30.))
                    .child(icon_svg(
                        "trash-2",
                        px(14.),
                        if is_confirming {
                            theme.signal_red
                        } else {
                            theme.label_secondary
                        },
                    ))
                    .on_click(move |_, _window, cx| {
                        let id = delete_toggle_id.clone();
                        delete_toggle_handle.update(cx, |view, cx| {
                            if view.confirm_delete_id.as_deref() == Some(id.as_str()) {
                                view.confirm_delete_id = None;
                            } else {
                                view.confirm_delete_id = Some(id);
                            }
                            cx.notify();
                        });
                    }),
            );

        let mut container = card(theme)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .when(is_loaded, |c| {
                c.border_color(theme.signal_green_border)
                    .bg(theme.signal_green_soft)
            })
            .when(is_confirming && !is_loaded, |c| {
                c.border_color(theme.signal_red_border)
            })
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(14.))
                    .child(
                        div()
                            .min_w(px(0.))
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .child(badges)
                            .child(meta)
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_family(mono_font())
                                    .text_color(theme.label_tertiary)
                                    .truncate()
                                    .child(SharedString::from(m.id.clone())),
                            ),
                    )
                    .child(actions),
            );

        if is_confirming {
            let cancel_handle = this.clone();
            let confirm_handle = this.clone();
            let del_id = m.id.clone();
            let del_path = m.path.to_string_lossy().into_owned();
            let file_word = if m.shard_count > 1 { "files" } else { "file" };
            container = container.child(
                div()
                    .rounded(px(10.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .p(px(12.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.signal_red)
                            .child(SharedString::from(format!(
                                "Permanently delete {} ({}, {} {file_word}) from disk?",
                                m.display_name,
                                format_bytes(m.size_bytes),
                                m.shard_count
                            ))),
                    )
                    .child(
                        card_inset(theme)
                            .px(px(10.))
                            .py(px(6.))
                            .text_size(px(11.))
                            .font_family(mono_font())
                            .text_color(theme.label_secondary)
                            .child(SharedString::from(del_path.clone())),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap(px(8.))
                            .child(
                                btn_secondary(
                                    theme,
                                    format!("lib-del-cancel-{}", m.id),
                                    "Cancel",
                                    is_deleting,
                                )
                                .on_click(move |_, _window, cx| {
                                    cancel_handle.update(cx, |view, cx| {
                                        view.confirm_delete_id = None;
                                        cx.notify();
                                    });
                                }),
                            )
                            .child(
                                btn_destructive(
                                    theme,
                                    format!("lib-del-confirm-{}", m.id),
                                    if is_deleting {
                                        "Deleting…"
                                    } else {
                                        "Delete Permanently"
                                    },
                                    is_deleting,
                                )
                                .on_click(move |_, _window, cx| {
                                    let id = del_id.clone();
                                    let path = del_path.clone();
                                    confirm_handle.update(cx, |view, cx| {
                                        view.delete_model(id, path, cx);
                                    });
                                }),
                            ),
                    ),
            );
        }

        container
    }
}

impl Render for LibraryView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());
        let this = cx.entity();

        let total_size: u64 = self.models.iter().map(|m| m.size_bytes).sum();
        let dir_count = self
            .settings
            .as_ref()
            .map(|s| s.models_dirs.len())
            .unwrap_or(0);
        let dir_word = if dir_count == 1 {
            "directory"
        } else {
            "directories"
        };
        let subtitle = format!(
            "Native Rust GGUF, Safetensors & .basalt inspection · {} across {dir_count} {dir_word}",
            format_bytes(total_size)
        );
        let header_title = format!("Local Model Library ({})", self.models.len());

        let add_handle = this.clone();
        let rescan_handle = this.clone();
        let header_actions = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(
                div()
                    .w(px(224.))
                    .relative()
                    .child(styled_input(&self.query_input, &theme).w_full().pl(px(26.)))
                    .child(div().absolute().left(px(8.)).top(px(8.)).child(icon_svg(
                        "search",
                        px(13.),
                        theme.label_tertiary,
                    ))),
            )
            .child(
                btn_secondary(
                    &theme,
                    "lib-add-folder",
                    "Add Folder",
                    self.settings.is_none(),
                )
                .child(icon_svg("folder-plus", px(14.), theme.label_secondary))
                .on_click(move |_, _window, cx| {
                    add_handle.update(cx, |view, cx| view.add_folder(cx));
                }),
            )
            .child(
                btn_secondary(
                    &theme,
                    "lib-rescan",
                    if self.scanning {
                        "Scanning…"
                    } else {
                        "Rescan"
                    },
                    self.scanning,
                )
                .child(icon_svg("refresh-cw", px(14.), theme.label_secondary))
                .on_click(move |_, _window, cx| {
                    rescan_handle.update(cx, |_view, cx| cx.emit(LibraryViewEvent::Rescan));
                }),
            );

        let header = page_header(
            &theme,
            "library",
            header_title,
            Some(subtitle.as_str()),
            None,
            Some(header_actions),
        );

        // Capability filter segmented bar + sort picker + direct HF repo vLLM launcher.
        let mut seg = segmented_bar(&theme);
        for filter in CapabilityFilter::ALL {
            let filter_handle = this.clone();
            let active = self.cap_filter == filter;
            seg = seg.child(
                segmented_item(
                    &theme,
                    format!("lib-cap-{}", filter.id()),
                    filter.label(),
                    active,
                )
                .on_click(move |_, _window, cx| {
                    filter_handle.update(cx, |view, cx| {
                        view.cap_filter = filter;
                        cx.notify();
                    });
                }),
            );
        }

        let sort_toggle_handle = this.clone();
        let mut sort_wrap = div().w(px(148.)).relative().child(
            select_trigger(&theme, "lib-sort-select", self.sort_order.label())
                .h(px(28.))
                .text_size(px(11.))
                .on_click(move |_, _window, cx| {
                    sort_toggle_handle.update(cx, |view, cx| {
                        view.sort_dropdown_open = !view.sort_dropdown_open;
                        cx.notify();
                    });
                }),
        );
        if self.sort_dropdown_open {
            let mut panel = select_dropdown_panel(&theme);
            for order in SortOrder::ALL {
                let pick_handle = this.clone();
                panel = panel.child(
                    select_option_row(
                        &theme,
                        format!("lib-sort-opt-{}", order.id()),
                        order.label(),
                        self.sort_order == order,
                    )
                    .text_size(px(11.))
                    .on_click(move |_, _window, cx| {
                        pick_handle.update(cx, |view, cx| {
                            view.sort_order = order;
                            view.sort_dropdown_open = false;
                            cx.notify();
                        });
                    }),
                );
            }
            sort_wrap = sort_wrap.child(div().mt(px(4.)).child(panel));
        }

        let inspect_handle = this.clone();
        let hf_disabled = self.hf_repo_text.trim().is_empty() || self.inspecting_hf_repo;
        let vllm_launcher = div()
            .flex()
            .items_center()
            .gap(px(6.))
            .child(
                styled_input_mono(&self.hf_repo_input, &theme)
                    .h(px(28.))
                    .w(px(270.))
                    .text_size(px(11.)),
            )
            .child(
                btn_secondary(
                    &theme,
                    "lib-open-vllm",
                    if self.inspecting_hf_repo {
                        "Inspecting…"
                    } else {
                        "Open with vLLM"
                    },
                    hf_disabled,
                )
                .h(px(28.))
                .text_size(px(11.))
                .on_click(move |_, _window, cx| {
                    inspect_handle.update(cx, |view, cx| view.inspect_hf_repo(cx));
                }),
            );

        let filter_bar = div()
            .px(px(24.))
            .py(px(10.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_canvas)
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .flex_shrink_0()
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.))
                    .child(seg)
                    .child(sort_wrap),
            )
            .child(vllm_launcher);

        // Discovered external sources strip (LM Studio / Ollama / HuggingFace / etc.).
        let auto_discover = self
            .settings
            .as_ref()
            .map(|s| s.auto_discover_external_models)
            .unwrap_or(true);
        let sources_bar = if !self.discovered_sources.is_empty() {
            let toggle_handle = this.clone();
            let mut bar = div()
                .px(px(24.))
                .py(px(8.))
                .border_b_1()
                .border_color(theme.border_hairline)
                .bg(theme.bg_surface_inset)
                .flex()
                .flex_col()
                .gap(px(6.))
                .flex_shrink_0()
                .child(
                    div()
                        .id("lib-sources-toggle")
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .cursor_pointer()
                        .on_click(move |_, _window, cx| {
                            toggle_handle.update(cx, |view, cx| {
                                view.show_sources = !view.show_sources;
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(icon_svg("hard-drive", px(13.), theme.label_tertiary))
                                .child(section_label(
                                    &theme,
                                    format!(
                                        "DISCOVERED EXTERNAL SOURCES ({})",
                                        self.discovered_sources.len()
                                    ),
                                ))
                                .child(if auto_discover {
                                    badge_green(&theme, "Auto-discover On").text_size(px(10.))
                                } else {
                                    badge(&theme, "Auto-discover Off").text_size(px(10.))
                                }),
                        )
                        .child(icon_svg(
                            if self.show_sources {
                                "chevron-down"
                            } else {
                                "chevron-right"
                            },
                            px(13.),
                            theme.label_tertiary,
                        )),
                );

            if self.show_sources {
                let mut rows = div().flex().flex_wrap().gap(px(6.));
                for (idx, src) in self.discovered_sources.iter().enumerate() {
                    let kind_label = match src.kind {
                        ExternalSourceKind::Ollama => "Ollama",
                        ExternalSourceKind::GgufDir => "Directory",
                    };
                    let reveal_path = src.path.to_string_lossy().into_owned();
                    rows = rows.child(
                        div()
                            .id(format!("lib-src-{idx}"))
                            .px(px(10.))
                            .py(px(5.))
                            .rounded(px(8.))
                            .bg(theme.bg_surface)
                            .border_1()
                            .border_color(theme.border_hairline)
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .text_size(px(11.))
                            .cursor_pointer()
                            .hover(move |s| s.bg(theme.bg_control_hover))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.label_primary)
                                    .child(SharedString::from(src.app_name.clone())),
                            )
                            .child(badge(&theme, kind_label).text_size(px(10.)))
                            .child(
                                div()
                                    .max_w(px(260.))
                                    .font_family(mono_font())
                                    .text_color(theme.label_tertiary)
                                    .truncate()
                                    .child(SharedString::from(reveal_path.clone())),
                            )
                            .on_click(move |_, _window, _cx| {
                                let _ = service_models::reveal_in_explorer(reveal_path.clone());
                            }),
                    );
                }
                bar = bar.child(rows);
            }
            Some(bar)
        } else {
            None
        };

        // Main scrollable model list.
        let filtered = self.filtered_and_sorted();
        let mut list = div()
            .id("library-model-list")
            .flex_1()
            .overflow_y_scroll()
            .p(px(24.))
            .flex()
            .flex_col()
            .gap(px(10.));

        if filtered.is_empty() {
            list = list.child(
                card(&theme)
                    .py(px(64.))
                    .px(px(24.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .text_size(px(14.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child("No local models found"),
                    )
                    .child(
                        div()
                            .max_w(px(440.))
                            .text_size(px(12.))
                            .text_color(theme.label_secondary)
                            .child(
                                "Download models from the Model Search tab, or click Add Folder to link any local directory containing .gguf or .basalt model files.",
                            ),
                    ),
            );
        } else {
            for m in filtered {
                let is_loaded = self.loaded_models.iter().any(|lm| lm.model_id == m.id);
                list = list.child(self.render_model_card(&theme, m, is_loaded, cx));
            }
        }

        div()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.bg_canvas)
            .child(header)
            .child(filter_bar)
            .when_some(sources_bar, |root, bar| root.child(bar))
            .when_some(self.hf_inspect_error.clone(), |root, err| {
                root.child(
                    div()
                        .mx(px(24.))
                        .mt(px(12.))
                        .px(px(14.))
                        .py(px(8.))
                        .rounded(px(10.))
                        .bg(theme.signal_red_soft)
                        .border_1()
                        .border_color(theme.signal_red_border)
                        .text_size(px(11.))
                        .text_color(theme.signal_red)
                        .child(SharedString::from(format!(
                            "Failed to inspect HF repo for vLLM: {err}"
                        ))),
                )
            })
            .when_some(self.action_error.clone(), |root, err| {
                root.child(
                    div()
                        .mx(px(24.))
                        .mt(px(12.))
                        .px(px(14.))
                        .py(px(8.))
                        .rounded(px(10.))
                        .bg(theme.signal_red_soft)
                        .border_1()
                        .border_color(theme.signal_red_border)
                        .text_size(px(11.))
                        .text_color(theme.signal_red)
                        .child(SharedString::from(err)),
                )
            })
            .child(list)
    }
}

fn badge_with_icon(
    _theme: &BibuTheme,
    label: impl Into<SharedString>,
    icon_name: &str,
    bg: Hsla,
    border: Hsla,
    fg: Hsla,
) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(4.))
        .py(px(2.))
        .px(px(7.))
        .rounded(px(6.))
        .text_size(px(10.))
        .font_weight(FontWeight::MEDIUM)
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .child(icon_svg(icon_name, px(11.), fg))
        .child(label.into())
}

fn format_params(n: Option<u64>) -> String {
    let Some(n) = n.filter(|&v| v > 0) else {
        return "—".to_string();
    };
    if n >= 1_000_000_000 {
        format!("{:.1}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.0}M", n as f64 / 1e6)
    } else {
        n.to_string()
    }
}

fn format_count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}
