//! HuggingFace Model Search view, ported 1:1 from `ui/src/views/SearchView.tsx`.
//!
//! Features format tabs (GGUF / `.basalt` / Safetensors), search input + quick tags +
//! sort dropdown, target machine picker (local vs online manageable Link peers),
//! split master-detail layout, quantization list with [`fit_verdict_badge`], optional
//! `mmproj` and `PLE` selectors, downloadable queues, and a native README tab rendered
//! via [`markdown_view`].

use std::sync::Arc;
use std::time::Duration;

use bibulm_hardware::SystemHardwareProfile;
use bibulm_link::RemotePeer;
use bibulm_models::{
    HfDownloadFile, HfModelDetail, HfModelFormat, HfModelSummary, HfQuantOption, HfSortOrder,
};
use gpui::prelude::FluentBuilder;
use gpui::{
    ClipboardItem, Context, Div, Entity, EventEmitter, FontWeight, InteractiveElement, IntoElement,
    ParentElement, Render, SharedString, StatefulInteractiveElement, Styled, Subscription, Window,
    div, px,
};
use gpui_component::input::{InputEvent, InputState};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

use crate::backend::{AppState, service_link, service_models};
use crate::components::placement_badge::fit_verdict_badge;
use crate::components::primitives::{
    badge, badge_accent, badge_amber, badge_green, badge_purple, badge_teal, btn_ghost,
    btn_primary, btn_secondary, card, icon_svg, page_header, section_label, segmented_bar,
    segmented_item,
};
use crate::components::widgets::{
    input_value, markdown_view, mono_font, new_input, select_dropdown_panel, select_option_row,
    select_trigger, set_input_value, spawn_tokio, styled_input,
};
use crate::format::{format_bytes, format_mib};
use crate::theme::{BibuTheme, c_hex};

/// Events emitted by [`SearchView`] to its host shell.
#[derive(Debug, Clone)]
pub enum SearchViewEvent {
    /// Target download machine changed (`None` = this machine, `Some(node_id)` = peer).
    SelectPeerId(Option<String>),
    /// A local HuggingFace download job was enqueued.
    DownloadStarted,
    /// A remote HuggingFace download job was enqueued on the given Link peer.
    RemoteDownloadStarted(String),
}

impl EventEmitter<SearchViewEvent> for SearchView {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetailTab {
    Files,
    Readme,
}

const GGUF_QUICK_TAGS: [(&str, &str); 4] = [
    ("Trending GGUF", ""),
    ("Qwen3", "Qwen3"),
    ("DeepSeek", "DeepSeek"),
    ("Gemma", "gemma"),
];

const BASALT_QUICK_TAGS: [(&str, &str); 4] = [
    ("Trending Basalt", ""),
    ("jesdga", "jesdga"),
    ("Qwen4", "Qwen4"),
    ("DeepSeek", "DeepSeek"),
];

const SAFETENSORS_QUICK_TAGS: [(&str, &str); 4] = [
    ("Trending Safetensors", ""),
    ("Qwen4", "Qwen4"),
    ("Qwen4-35B-A3B", "Qwen4-35B-A3B"),
    ("DeepSeek", "DeepSeek"),
];

const SORT_OPTIONS: [(HfSortOrder, &str, &str); 4] = [
    (HfSortOrder::BestMatch, "best_match", "Best Match"),
    (
        HfSortOrder::MostDownloads,
        "most_downloads",
        "Most Downloads",
    ),
    (HfSortOrder::MostLikes, "most_likes", "Most Likes"),
    (
        HfSortOrder::RecentlyUpdated,
        "recently_updated",
        "Recently Updated",
    ),
];

/// The `SearchView` component (TSX `ui/src/views/SearchView.tsx`).
pub struct SearchView {
    state: Arc<AppState>,
    hw_profile: Option<SystemHardwareProfile>,
    link_peers: Vec<RemotePeer>,
    selected_peer_id: Option<String>,

    model_format: HfModelFormat,
    query_input: Entity<InputState>,
    query_text: String,
    sort: HfSortOrder,
    sort_dropdown_open: bool,

    results: Vec<HfModelSummary>,
    searching: bool,
    search_error: Option<String>,

    selected_repo: Option<String>,
    detail: Option<HfModelDetail>,
    loading_detail: bool,
    detail_error: Option<String>,
    detail_tab: DetailTab,

    selected_mmproj_path: String,
    mmproj_dropdown_open: bool,
    selected_ple_path: String,
    ple_dropdown_open: bool,

    copied_repo: bool,
    queued_quant_id: Option<String>,
    download_error: Option<String>,

    /// Monotonic token to discard stale async search/detail responses.
    search_seq: u64,
    detail_seq: u64,

    _subscriptions: Vec<Subscription>,
}

impl SearchView {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let query_input = new_input(window, cx, "Search HuggingFace GGUF models…");

        let mut subscriptions = Vec::new();
        subscriptions.push(cx.subscribe_in(
            &query_input,
            window,
            |this, entity, event, _window, cx| match event {
                InputEvent::Change => {
                    this.query_text = input_value(entity, cx);
                }
                InputEvent::PressEnter { .. } => {
                    let q = input_value(entity, cx);
                    this.query_text = q.clone();
                    this.run_search(q, this.sort, this.model_format, cx);
                }
                _ => {}
            },
        ));

        let mut view = Self {
            state,
            hw_profile: None,
            link_peers: Vec::new(),
            selected_peer_id: None,
            model_format: HfModelFormat::Gguf,
            query_input,
            query_text: String::new(),
            sort: HfSortOrder::BestMatch,
            sort_dropdown_open: false,
            results: Vec::new(),
            searching: false,
            search_error: None,
            selected_repo: None,
            detail: None,
            loading_detail: false,
            detail_error: None,
            detail_tab: DetailTab::Files,
            selected_mmproj_path: String::new(),
            mmproj_dropdown_open: false,
            selected_ple_path: String::new(),
            ple_dropdown_open: false,
            copied_repo: false,
            queued_quant_id: None,
            download_error: None,
            search_seq: 0,
            detail_seq: 0,
            _subscriptions: subscriptions,
        };
        view.run_search(
            String::new(),
            HfSortOrder::BestMatch,
            HfModelFormat::Gguf,
            cx,
        );
        view
    }

    /// Push fresh hardware profile, remote Link peers, and active target peer into the view.
    pub fn sync_data(
        &mut self,
        hw_profile: Option<SystemHardwareProfile>,
        link_peers: Vec<RemotePeer>,
        selected_peer_id: Option<String>,
        cx: &mut Context<Self>,
    ) {
        let prev_peer = self.selected_peer().map(|p| p.node_id.clone());
        self.hw_profile = hw_profile;
        self.link_peers = link_peers;
        self.selected_peer_id = selected_peer_id;

        // Clear stale selection if the peer went offline or lost manage permissions.
        if self.selected_peer_id.is_some() && self.selected_peer().is_none() {
            self.selected_peer_id = None;
        }

        let next_peer = self.selected_peer().map(|p| p.node_id.clone());
        if prev_peer != next_peer
            && let Some(repo) = self.selected_repo.clone()
        {
            self.select_repo(repo, cx);
        }
        cx.notify();
    }

    fn manageable_peers(&self) -> Vec<&RemotePeer> {
        self.link_peers
            .iter()
            .filter(|p| p.online && p.allow_remote_manage)
            .collect()
    }

    fn selected_peer(&self) -> Option<&RemotePeer> {
        let id = self.selected_peer_id.as_deref()?;
        self.link_peers
            .iter()
            .find(|p| p.node_id == id && p.online && p.allow_remote_manage)
    }

    fn blackwell_sm_label(&self) -> Option<String> {
        let profile = self.hw_profile.as_ref()?;
        profile
            .gpus
            .iter()
            .find(|g| g.is_blackwell_sm12x())
            .and_then(|g| g.compute_capability_label())
    }

    fn format_str(fmt: HfModelFormat) -> &'static str {
        match fmt {
            HfModelFormat::Basalt => "basalt",
            HfModelFormat::Safetensors => "safetensors",
            HfModelFormat::All => "all",
            HfModelFormat::Gguf => "gguf",
        }
    }

    fn run_search(
        &mut self,
        query: String,
        sort: HfSortOrder,
        fmt: HfModelFormat,
        cx: &mut Context<Self>,
    ) {
        self.search_seq = self.search_seq.wrapping_add(1);
        let seq = self.search_seq;
        self.model_format = fmt;
        self.sort = sort;
        self.searching = true;
        self.search_error = None;
        cx.notify();

        let state = self.state.clone();
        let fmt_param = Some(Self::format_str(fmt).to_string());
        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_models::search_hf_models(&state, query, sort, None, fmt_param).await },
            move |this, result, cx| {
                if this.search_seq != seq {
                    return;
                }
                this.searching = false;
                match result {
                    Ok(list) => {
                        let first = list.first().map(|m| m.repo_id.clone());
                        this.results = list;
                        if let Some(repo_id) = first {
                            this.select_repo(repo_id, cx);
                        } else {
                            this.selected_repo = None;
                            this.detail = None;
                            this.detail_error = None;
                        }
                    }
                    Err(err) => {
                        this.search_error = Some(err);
                    }
                }
                cx.notify();
            },
        );
    }

    fn select_repo(&mut self, repo_id: String, cx: &mut Context<Self>) {
        self.detail_seq = self.detail_seq.wrapping_add(1);
        let seq = self.detail_seq;
        self.selected_repo = Some(repo_id.clone());
        self.detail = None;
        self.detail_error = None;
        self.download_error = None;
        self.loading_detail = true;
        self.selected_mmproj_path.clear();
        self.selected_ple_path.clear();
        self.mmproj_dropdown_open = false;
        self.ple_dropdown_open = false;
        self.detail_tab = DetailTab::Files;
        cx.notify();

        let (vram_bytes, ram_bytes) = match self.selected_peer() {
            Some(peer) => (
                Some((peer.vram_total_mib * 1024.0 * 1024.0).round() as u64),
                Some((peer.ram_total_mib * 1024.0 * 1024.0).round() as u64),
            ),
            None => (None, None),
        };

        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                service_models::get_hf_model_detail_cmd(&state, repo_id, vram_bytes, ram_bytes)
                    .await
            },
            move |this, result, cx| {
                if this.detail_seq != seq {
                    return;
                }
                this.loading_detail = false;
                match result {
                    Ok(d) => {
                        if let Some(first_mm) = d.mmproj_files.first() {
                            this.selected_mmproj_path = first_mm.path.clone();
                        }
                        if let Some(first_ple) = d.ple_files.first() {
                            this.selected_ple_path = first_ple.path.clone();
                        }
                        this.detail = Some(d);
                    }
                    Err(err) => {
                        this.detail_error = Some(err);
                    }
                }
                cx.notify();
            },
        );
    }

    fn enqueue_files(
        &mut self,
        title: String,
        files: Vec<HfDownloadFile>,
        queue_key: String,
        cx: &mut Context<Self>,
    ) {
        let Some(repo_id) = self.detail.as_ref().map(|d| d.summary.repo_id.clone()) else {
            return;
        };
        self.download_error = None;
        cx.notify();

        let peer_id = self.selected_peer().map(|p| p.node_id.clone());
        let state = self.state.clone();
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                if let Some(pid) = peer_id.clone() {
                    service_link::remote_enqueue_model_download(
                        &state,
                        pid.clone(),
                        title,
                        repo_id,
                        files,
                    )
                    .await
                    .map(|_| Some(pid))
                } else {
                    service_models::enqueue_model_download(&state, title, repo_id, files)
                        .await
                        .map(|_| None)
                }
            },
            move |this, result, cx| match result {
                Ok(remote_pid) => {
                    this.queued_quant_id = Some(queue_key.clone());
                    if let Some(pid) = remote_pid {
                        cx.emit(SearchViewEvent::RemoteDownloadStarted(pid));
                    } else {
                        cx.emit(SearchViewEvent::DownloadStarted);
                    }
                    cx.notify();
                    cx.spawn(async move |entity, cx| {
                        cx.background_executor()
                            .timer(Duration::from_millis(2000))
                            .await;
                        let _ = entity.update(cx, |view, cx| {
                            if view.queued_quant_id.as_deref() == Some(queue_key.as_str()) {
                                view.queued_quant_id = None;
                                cx.notify();
                            }
                        });
                    })
                    .detach();
                }
                Err(err) => {
                    this.download_error = Some(err);
                    cx.notify();
                }
            },
        );
    }

    fn download_quant(&mut self, quant: &HfQuantOption, cx: &mut Context<Self>) {
        let Some(detail) = &self.detail else {
            return;
        };
        let mut files = quant.files.clone();
        if !self.selected_mmproj_path.is_empty()
            && let Some(mm) = detail
                .mmproj_files
                .iter()
                .find(|f| f.path == self.selected_mmproj_path)
        {
            files.push(mm.clone());
        }
        if !self.selected_ple_path.is_empty()
            && let Some(ple) = detail
                .ple_files
                .iter()
                .find(|f| f.path == self.selected_ple_path)
        {
            files.push(ple.clone());
        }
        let title = format!("{} ({})", detail.summary.repo_id, quant.quantization);
        self.enqueue_files(title, files, quant.id.clone(), cx);
    }

    fn download_ple_only(&mut self, cx: &mut Context<Self>) {
        let Some(detail) = &self.detail else {
            return;
        };
        if self.selected_ple_path.is_empty() {
            return;
        }
        let Some(ple) = detail
            .ple_files
            .iter()
            .find(|f| f.path == self.selected_ple_path)
            .cloned()
        else {
            return;
        };
        let title = format!("{} (N-gram / PLE)", detail.summary.repo_id);
        self.enqueue_files(title, vec![ple], "__ple__".to_string(), cx);
    }

    fn copy_repo_id(&mut self, repo_id: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(repo_id));
        self.copied_repo = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1500))
                .await;
            let _ = this.update(cx, |view, cx| {
                view.copied_repo = false;
                cx.notify();
            });
        })
        .detach();
    }

    fn render_target_bar(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Option<Div> {
        let peers = self.manageable_peers();
        if peers.is_empty() {
            return None;
        }
        let this = cx.entity();
        let local_active = self.selected_peer().is_none();

        let local_handle = this.clone();
        let mut bar = div()
            .px(px(24.))
            .py(px(10.))
            .border_b_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_surface_inset)
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.))
            .flex_shrink_0()
            .child(section_label(theme, "DOWNLOAD TARGET").mr(px(4.)))
            .child(
                div()
                    .id("search-target-local")
                    .h(px(28.))
                    .px(px(10.))
                    .rounded(px(8.))
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .font_weight(FontWeight::MEDIUM)
                    .cursor_pointer()
                    .bg(if local_active {
                        theme.accent
                    } else {
                        theme.bg_surface
                    })
                    .border_1()
                    .border_color(if local_active {
                        theme.accent
                    } else {
                        theme.border_hairline
                    })
                    .text_color(if local_active {
                        c_hex(0xffffff)
                    } else {
                        theme.label_primary
                    })
                    .when(!local_active, |b| {
                        let hover_bg = theme.bg_control_hover;
                        b.hover(move |s| s.bg(hover_bg))
                    })
                    .child(icon_svg(
                        "laptop",
                        px(13.),
                        if local_active {
                            c_hex(0xffffff)
                        } else {
                            theme.label_secondary
                        },
                    ))
                    .child("This Machine")
                    .on_click(move |_, _window, cx| {
                        local_handle.update(cx, |view, cx| {
                            view.selected_peer_id = None;
                            cx.emit(SearchViewEvent::SelectPeerId(None));
                            if let Some(repo) = view.selected_repo.clone() {
                                view.select_repo(repo, cx);
                            }
                            cx.notify();
                        });
                    }),
            );

        for peer in peers {
            let active =
                self.selected_peer().map(|p| p.node_id.as_str()) == Some(peer.node_id.as_str());
            let peer_handle = this.clone();
            let peer_id = peer.node_id.clone();
            let icon = if peer.is_headless { "server" } else { "laptop" };
            bar = bar.child(
                div()
                    .id(format!("search-target-{}", peer.node_id))
                    .h(px(28.))
                    .px(px(10.))
                    .rounded(px(8.))
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(12.))
                    .font_weight(FontWeight::MEDIUM)
                    .cursor_pointer()
                    .bg(if active {
                        theme.accent
                    } else {
                        theme.bg_surface
                    })
                    .border_1()
                    .border_color(if active {
                        theme.accent
                    } else {
                        theme.border_hairline
                    })
                    .text_color(if active {
                        c_hex(0xffffff)
                    } else {
                        theme.label_primary
                    })
                    .when(!active, |b| {
                        let hover_bg = theme.bg_control_hover;
                        b.hover(move |s| s.bg(hover_bg))
                    })
                    .child(icon_svg(
                        icon,
                        px(13.),
                        if active {
                            c_hex(0xffffff)
                        } else {
                            theme.label_secondary
                        },
                    ))
                    .child(SharedString::from(peer.device_name.clone()))
                    .child(
                        div()
                            .text_size(px(10.))
                            .font_family(mono_font())
                            .opacity(0.85)
                            .child(SharedString::from(format!(
                                "({} VRAM / {} RAM)",
                                format_mib(peer.vram_total_mib),
                                format_mib(peer.ram_total_mib)
                            ))),
                    )
                    .on_click(move |_, _window, cx| {
                        let id = peer_id.clone();
                        peer_handle.update(cx, |view, cx| {
                            view.selected_peer_id = Some(id.clone());
                            cx.emit(SearchViewEvent::SelectPeerId(Some(id)));
                            if let Some(repo) = view.selected_repo.clone() {
                                view.select_repo(repo, cx);
                            }
                            cx.notify();
                        });
                    }),
            );
        }

        Some(bar)
    }

    fn render_sidebar(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let blackwell = self.blackwell_sm_label();

        // Format segmented bar (GGUF / .basalt / Safetensors).
        let gguf_handle = this.clone();
        let basalt_handle = this.clone();
        let st_handle = this.clone();
        let mut basalt_item = segmented_item(
            theme,
            "search-fmt-basalt",
            ".basalt",
            self.model_format == HfModelFormat::Basalt,
        )
        .flex_1()
        .on_click(move |_, _window, cx| {
            basalt_handle.update(cx, |view, cx| {
                view.run_search(
                    view.query_text.clone(),
                    view.sort,
                    HfModelFormat::Basalt,
                    cx,
                );
            });
        });
        if let Some(sm) = blackwell {
            basalt_item = basalt_item.child(
                badge_accent(theme, sm)
                    .text_size(px(9.))
                    .py(px(0.))
                    .px(px(4.)),
            );
        }

        let format_bar = segmented_bar(theme)
            .w_full()
            .child(
                segmented_item(
                    theme,
                    "search-fmt-gguf",
                    "GGUF",
                    self.model_format == HfModelFormat::Gguf,
                )
                .flex_1()
                .on_click(move |_, _window, cx| {
                    gguf_handle.update(cx, |view, cx| {
                        view.run_search(
                            view.query_text.clone(),
                            view.sort,
                            HfModelFormat::Gguf,
                            cx,
                        );
                    });
                }),
            )
            .child(basalt_item)
            .child(
                segmented_item(
                    theme,
                    "search-fmt-safetensors",
                    "Safetensors",
                    self.model_format == HfModelFormat::Safetensors,
                )
                .flex_1()
                .on_click(move |_, _window, cx| {
                    st_handle.update(cx, |view, cx| {
                        view.run_search(
                            view.query_text.clone(),
                            view.sort,
                            HfModelFormat::Safetensors,
                            cx,
                        );
                    });
                }),
            );

        // Search input.
        let search_box = div()
            .w_full()
            .relative()
            .child(
                styled_input(&self.query_input, theme)
                    .h(px(34.))
                    .w_full()
                    .pl(px(28.)),
            )
            .child(div().absolute().left(px(9.)).top(px(10.)).child(icon_svg(
                "search",
                px(14.),
                theme.label_tertiary,
            )));

        // Quick tag chips + Sort dropdown.
        let tags = match self.model_format {
            HfModelFormat::Basalt => BASALT_QUICK_TAGS,
            HfModelFormat::Safetensors => SAFETENSORS_QUICK_TAGS,
            _ => GGUF_QUICK_TAGS,
        };
        let mut tags_row = div().flex().flex_wrap().gap(px(4.)).flex_1().min_w(px(0.));
        for (label, query) in tags {
            let tag_handle = this.clone();
            let q = query.to_string();
            let hover_bg = theme.bg_control_hover;
            let hover_fg = theme.label_primary;
            tags_row = tags_row.child(
                div()
                    .id(format!("search-tag-{label}"))
                    .px(px(7.))
                    .py(px(2.))
                    .rounded(px(6.))
                    .bg(theme.bg_surface)
                    .border_1()
                    .border_color(theme.border_hairline)
                    .text_size(px(10.))
                    .text_color(theme.label_secondary)
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg).text_color(hover_fg))
                    .child(label)
                    .on_click(move |_, window, cx| {
                        let next_q = q.clone();
                        tag_handle.update(cx, |view, cx| {
                            view.query_text = next_q.clone();
                            set_input_value(&view.query_input, next_q.clone(), window, cx);
                            view.run_search(next_q, view.sort, view.model_format, cx);
                        });
                    }),
            );
        }

        let current_sort_label = SORT_OPTIONS
            .iter()
            .find(|(o, _, _)| *o == self.sort)
            .map(|(_, _, l)| *l)
            .unwrap_or("Best Match");
        let sort_toggle = this.clone();
        let sort_trigger = select_trigger(theme, "search-sort-select", current_sort_label)
            .h(px(26.))
            .text_size(px(11.))
            .on_click(move |_, _window, cx| {
                sort_toggle.update(cx, |view, cx| {
                    view.sort_dropdown_open = !view.sort_dropdown_open;
                    cx.notify();
                });
            });

        let mut controls_col = div().flex().flex_col().gap(px(8.)).child(
            div()
                .flex()
                .items_start()
                .justify_between()
                .gap(px(8.))
                .child(tags_row)
                .child(div().w(px(136.)).flex_shrink_0().child(sort_trigger)),
        );
        if self.sort_dropdown_open {
            let mut panel = select_dropdown_panel(theme);
            for (order, id, label) in SORT_OPTIONS {
                let pick = this.clone();
                panel = panel.child(
                    select_option_row(
                        theme,
                        format!("search-sort-{id}"),
                        label,
                        self.sort == order,
                    )
                    .text_size(px(11.))
                    .on_click(move |_, _window, cx| {
                        pick.update(cx, |view, cx| {
                            view.sort_dropdown_open = false;
                            view.run_search(view.query_text.clone(), order, view.model_format, cx);
                        });
                    }),
                );
            }
            controls_col = controls_col.child(panel);
        }

        // Scrollable results list.
        let mut results_list = div()
            .id("search-results-scroll")
            .flex_1()
            .overflow_y_scroll()
            .p(px(8.))
            .flex()
            .flex_col()
            .gap(px(4.));

        if self.searching {
            results_list = results_list.child(
                div()
                    .py(px(48.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.))
                    .text_size(px(12.))
                    .text_color(theme.label_secondary)
                    .child(icon_svg("loader-2", px(20.), theme.accent))
                    .child("Searching HuggingFace Hub…"),
            );
        } else if let Some(err) = &self.search_error {
            results_list = results_list.child(
                div()
                    .m(px(8.))
                    .p(px(12.))
                    .rounded(px(10.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .text_size(px(12.))
                    .text_color(theme.signal_red)
                    .child(SharedString::from(err.clone())),
            );
        } else if self.results.is_empty() {
            let label = match self.model_format {
                HfModelFormat::Basalt => "No .basalt models matched.",
                HfModelFormat::Safetensors => "No Safetensors models matched.",
                _ => "No GGUF models matched.",
            };
            results_list = results_list.child(
                div()
                    .py(px(48.))
                    .flex()
                    .justify_center()
                    .text_size(px(12.))
                    .text_color(theme.label_tertiary)
                    .child(label),
            );
        } else {
            for item in &self.results {
                let active = self.selected_repo.as_deref() == Some(item.repo_id.as_str());
                let row_handle = this.clone();
                let repo_id = item.repo_id.clone();

                let mut caps = div().flex().items_center().gap(px(4.)).flex_shrink_0();
                if item.capabilities.vision {
                    caps = caps.child(icon_svg("eye", px(13.), theme.signal_amber));
                }
                if item.capabilities.tool_use {
                    caps = caps.child(icon_svg("wrench", px(13.), theme.signal_teal));
                }
                if item.capabilities.reasoning {
                    caps = caps.child(icon_svg("brain", px(13.), theme.signal_green));
                }
                if item.capabilities.moe {
                    caps = caps.child(icon_svg("layers", px(13.), theme.signal_purple));
                }

                let mut stats = div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(SharedString::from(format!(
                        "↓ {}",
                        format_count(item.downloads)
                    )))
                    .child(SharedString::from(format!(
                        "♥ {}",
                        format_count(item.likes)
                    )));
                if let Some(p) = &item.param_count_label {
                    stats = stats.child(SharedString::from(p.clone()));
                }

                let hover_bg = theme.bg_control;
                results_list =
                    results_list.child(
                        div()
                            .id(format!("search-item-{}", item.repo_id))
                            .w_full()
                            .p(px(10.))
                            .rounded(px(10.))
                            .border_1()
                            .border_color(if active {
                                theme.accent_border
                            } else {
                                gpui::transparent_black()
                            })
                            .bg(if active {
                                theme.accent_soft
                            } else {
                                gpui::transparent_black()
                            })
                            .cursor_pointer()
                            .when(!active, |r| r.hover(move |s| s.bg(hover_bg)))
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .child(
                                div()
                                    .flex()
                                    .items_start()
                                    .justify_between()
                                    .gap(px(8.))
                                    .child(
                                        div()
                                            .min_w(px(0.))
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .gap(px(1.))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(5.))
                                                    .text_size(px(13.))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(if active {
                                                        theme.accent_text
                                                    } else {
                                                        theme.label_primary
                                                    })
                                                    .child(div().min_w(px(0.)).truncate().child(
                                                        SharedString::from(item.name.clone()),
                                                    ))
                                                    .when(item.gated, |r| {
                                                        r.child(icon_svg(
                                                            "lock",
                                                            px(11.),
                                                            theme.label_secondary,
                                                        ))
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .text_color(theme.label_secondary)
                                                    .truncate()
                                                    .child(SharedString::from(item.author.clone())),
                                            ),
                                    )
                                    .child(caps),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .text_size(px(10.))
                                    .font_family(mono_font())
                                    .text_color(theme.label_tertiary)
                                    .child(stats)
                                    .child(SharedString::from(format_relative_date(
                                        &item.last_modified,
                                    ))),
                            )
                            .on_click(move |_, _window, cx| {
                                let id = repo_id.clone();
                                row_handle.update(cx, |view, cx| view.select_repo(id, cx));
                            }),
                    );
            }
        }

        div()
            .w(px(380.))
            .flex_shrink_0()
            .border_r_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_sidebar)
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(
                div()
                    .p(px(12.))
                    .border_b_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(format_bar)
                    .child(search_box)
                    .child(controls_col),
            )
            .child(results_list)
    }

    fn render_detail(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> gpui::Stateful<Div> {
        let this = cx.entity();
        let mut pane = div()
            .id("search-detail-scroll")
            .flex_1()
            .overflow_y_scroll()
            .p(px(24.))
            .bg(theme.bg_canvas)
            .flex()
            .flex_col()
            .gap(px(20.));

        if self.loading_detail {
            return pane.child(
                div()
                    .py(px(120.))
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(8.))
                    .text_size(px(12.))
                    .text_color(theme.label_secondary)
                    .child(icon_svg("loader-2", px(24.), theme.accent))
                    .child("Resolving quantizations & hardware fit…"),
            );
        }

        if let Some(err) = &self.detail_error {
            return pane.child(
                div()
                    .p(px(16.))
                    .rounded(px(12.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .text_size(px(12.))
                    .text_color(theme.signal_red)
                    .child(SharedString::from(err.clone())),
            );
        }

        let Some(detail) = &self.detail else {
            return pane.child(
                div()
                    .py(px(120.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_size(px(12.))
                    .text_color(theme.label_tertiary)
                    .child(
                        "Select a repository from the left to inspect quantizations and VRAM fit.",
                    ),
            );
        };

        // Header row.
        let copy_handle = this.clone();
        let repo_id_for_copy = detail.summary.repo_id.clone();
        let repo_url = format!("https://huggingface.co/{}", detail.summary.repo_id);
        let header = div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .min_w(px(0.))
                    .child(
                        div()
                            .text_size(px(18.))
                            .font_weight(FontWeight::BOLD)
                            .text_color(theme.label_primary)
                            .truncate()
                            .child(SharedString::from(detail.summary.repo_id.clone())),
                    )
                    .child(
                        btn_ghost(theme, "search-copy-repo")
                            .size(px(28.))
                            .child(icon_svg(
                                if self.copied_repo { "check" } else { "copy" },
                                px(14.),
                                if self.copied_repo {
                                    theme.signal_green
                                } else {
                                    theme.label_secondary
                                },
                            ))
                            .on_click(move |_, _window, cx| {
                                let id = repo_id_for_copy.clone();
                                copy_handle.update(cx, |view, cx| view.copy_repo_id(id, cx));
                            }),
                    )
                    .child(
                        btn_ghost(theme, "search-open-hf")
                            .size(px(28.))
                            .child(icon_svg("external-link", px(14.), theme.label_secondary))
                            .on_click(move |_, _window, _cx| {
                                let _ = open::that(repo_url.as_str());
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(12.))
                    .text_size(px(12.))
                    .font_family(mono_font())
                    .text_color(theme.label_secondary)
                    .flex_shrink_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .child(icon_svg("download", px(13.), theme.label_tertiary))
                            .child(SharedString::from(format_count(detail.summary.downloads))),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .child(icon_svg("heart", px(13.), theme.label_tertiary))
                            .child(SharedString::from(format_count(detail.summary.likes))),
                    )
                    .child(SharedString::from(format!(
                        "Updated {}",
                        format_relative_date(&detail.summary.last_modified)
                    ))),
            );

        // Metadata & capabilities card.
        let mut meta_left = div().flex().flex_wrap().items_center().gap(px(14.));
        if let Some(params) = &detail.summary.param_count_label {
            meta_left = meta_left.child(meta_kv(theme, "PARAMS", params.clone()));
        }
        if let Some(arch) = &detail.summary.architecture {
            meta_left = meta_left.child(meta_kv(theme, "ARCH", arch.clone()));
        }
        if let Some(ctx) = detail.summary.context_length {
            meta_left = meta_left.child(meta_kv(theme, "CONTEXT", format_count(u64::from(ctx))));
        }
        let fmt_label = match detail.summary.format.as_str() {
            "basalt" => "BASALT",
            "safetensors" => "SAFETENSORS",
            _ => "GGUF",
        };
        meta_left = meta_left.child(
            badge_accent(theme, fmt_label)
                .font_family(mono_font())
                .font_weight(FontWeight::SEMIBOLD),
        );

        let mut cap_badges = div().flex().flex_wrap().gap(px(6.));
        if detail.summary.capabilities.vision {
            cap_badges = cap_badges.child(badge_amber(theme, "Vision"));
        }
        if detail.summary.capabilities.tool_use {
            cap_badges = cap_badges.child(badge_teal(theme, "Tool Use"));
        }
        if detail.summary.capabilities.reasoning {
            cap_badges = cap_badges.child(badge_green(theme, "Reasoning"));
        }
        if detail.summary.capabilities.moe {
            cap_badges = cap_badges.child(badge_purple(theme, "MoE"));
        }

        let meta_card = card(theme)
            .p(px(14.))
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(12.))
            .child(meta_left)
            .child(cap_badges);

        // Detail tab segmented bar (Files & Quants | README).
        let files_handle = this.clone();
        let readme_handle = this.clone();
        let has_readme = !detail.readme_markdown.trim().is_empty();
        let tabs = segmented_bar(theme)
            .child(
                segmented_item(
                    theme,
                    "search-tab-files",
                    format!("Files & Downloads ({})", detail.quant_options.len()),
                    self.detail_tab == DetailTab::Files,
                )
                .on_click(move |_, _window, cx| {
                    files_handle.update(cx, |view, cx| {
                        view.detail_tab = DetailTab::Files;
                        cx.notify();
                    });
                }),
            )
            .child(
                segmented_item(
                    theme,
                    "search-tab-readme",
                    if has_readme {
                        "README"
                    } else {
                        "README (empty)"
                    },
                    self.detail_tab == DetailTab::Readme,
                )
                .on_click(move |_, _window, cx| {
                    readme_handle.update(cx, |view, cx| {
                        view.detail_tab = DetailTab::Readme;
                        cx.notify();
                    });
                }),
            );

        pane = pane
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(header)
                    .child(meta_card),
            )
            .child(div().flex().child(tabs));

        match self.detail_tab {
            DetailTab::Files => {
                pane = pane.child(self.render_files_tab(theme, detail, cx));
            }
            DetailTab::Readme => {
                if has_readme {
                    pane = pane.child(card(theme).p(px(20.)).child(markdown_view(
                        "search-readme-markdown",
                        detail.readme_markdown.clone(),
                    )));
                } else {
                    pane = pane.child(
                        card(theme)
                            .p(px(24.))
                            .text_size(px(12.))
                            .text_color(theme.label_tertiary)
                            .child("No README.md found in this repository."),
                    );
                }
            }
        }

        pane
    }

    fn render_files_tab(
        &self,
        theme: &BibuTheme,
        detail: &HfModelDetail,
        cx: &mut Context<Self>,
    ) -> Div {
        let this = cx.entity();
        let mut col = div().flex().flex_col().gap(px(12.));

        if let Some(peer) = self.selected_peer() {
            col = col.child(
                div()
                    .px(px(14.))
                    .py(px(8.))
                    .rounded(px(10.))
                    .bg(theme.accent_soft)
                    .border_1()
                    .border_color(theme.accent_border)
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .text_size(px(11.))
                    .text_color(theme.label_primary)
                    .child(icon_svg("server", px(14.), theme.accent_text))
                    .child(SharedString::from(format!(
                        "Downloading directly to {} — fit verdicts calculated for {} VRAM / {} RAM.",
                        peer.device_name,
                        format_mib(peer.vram_total_mib),
                        format_mib(peer.ram_total_mib)
                    ))),
            );
        }

        if let Some(err) = &self.download_error {
            col = col.child(
                div()
                    .px(px(14.))
                    .py(px(8.))
                    .rounded(px(10.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .text_size(px(12.))
                    .text_color(theme.signal_red)
                    .child(SharedString::from(format!(
                        "Failed to start download: {err}"
                    ))),
            );
        }

        // Optional Vision mmproj and N-gram / PLE selectors.
        if !detail.mmproj_files.is_empty() || !detail.ple_files.is_empty() {
            let mut extras = div().flex().flex_wrap().items_start().gap(px(12.));

            if !detail.mmproj_files.is_empty() {
                let current_label = if self.selected_mmproj_path.is_empty() {
                    "None".to_string()
                } else {
                    detail
                        .mmproj_files
                        .iter()
                        .find(|m| m.path == self.selected_mmproj_path)
                        .map(|m| format!("{} ({})", m.file_name, format_bytes(m.size_bytes)))
                        .unwrap_or_else(|| "None".to_string())
                };
                let mm_toggle = this.clone();
                let mut mm_col = div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .min_w(px(260.))
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child("Include Vision mmproj:"),
                    )
                    .child(
                        select_trigger(theme, "search-mmproj-select", current_label)
                            .h(px(28.))
                            .text_size(px(11.))
                            .on_click(move |_, _window, cx| {
                                mm_toggle.update(cx, |view, cx| {
                                    view.mmproj_dropdown_open = !view.mmproj_dropdown_open;
                                    cx.notify();
                                });
                            }),
                    );
                if self.mmproj_dropdown_open {
                    let mut panel = select_dropdown_panel(theme);
                    let none_handle = this.clone();
                    panel = panel.child(
                        select_option_row(
                            theme,
                            "search-mmproj-none",
                            "None",
                            self.selected_mmproj_path.is_empty(),
                        )
                        .text_size(px(11.))
                        .on_click(move |_, _window, cx| {
                            none_handle.update(cx, |view, cx| {
                                view.selected_mmproj_path.clear();
                                view.mmproj_dropdown_open = false;
                                cx.notify();
                            });
                        }),
                    );
                    for mm in &detail.mmproj_files {
                        let pick = this.clone();
                        let path = mm.path.clone();
                        panel = panel.child(
                            select_option_row(
                                theme,
                                format!("search-mmproj-{}", mm.path),
                                format!("{} ({})", mm.file_name, format_bytes(mm.size_bytes)),
                                self.selected_mmproj_path == mm.path,
                            )
                            .text_size(px(11.))
                            .on_click(move |_, _window, cx| {
                                let p = path.clone();
                                pick.update(cx, |view, cx| {
                                    view.selected_mmproj_path = p;
                                    view.mmproj_dropdown_open = false;
                                    cx.notify();
                                });
                            }),
                        );
                    }
                    mm_col = mm_col.child(panel);
                }
                extras = extras.child(mm_col);
            }

            if !detail.ple_files.is_empty() {
                let current_label = if self.selected_ple_path.is_empty() {
                    "None".to_string()
                } else {
                    detail
                        .ple_files
                        .iter()
                        .find(|p| p.path == self.selected_ple_path)
                        .map(|p| format!("{} ({})", p.file_name, format_bytes(p.size_bytes)))
                        .unwrap_or_else(|| "None".to_string())
                };
                let ple_toggle = this.clone();
                let mut ple_row = div().flex().items_center().gap(px(8.)).child(
                    div().min_w(px(240.)).child(
                        select_trigger(theme, "search-ple-select", current_label)
                            .h(px(28.))
                            .text_size(px(11.))
                            .on_click(move |_, _window, cx| {
                                ple_toggle.update(cx, |view, cx| {
                                    view.ple_dropdown_open = !view.ple_dropdown_open;
                                    cx.notify();
                                });
                            }),
                    ),
                );
                if !self.selected_ple_path.is_empty() {
                    let ple_queued = self.queued_quant_id.as_deref() == Some("__ple__");
                    let ple_dl = this.clone();
                    ple_row = ple_row.child(
                        btn_secondary(
                            theme,
                            "search-download-ple",
                            if ple_queued {
                                "Queued"
                            } else {
                                "Download PLE only"
                            },
                            false,
                        )
                        .h(px(28.))
                        .text_size(px(11.))
                        .when(ple_queued, |b| {
                            b.bg(theme.signal_green_fill)
                                .border_color(theme.signal_green_fill)
                                .text_color(c_hex(0xffffff))
                        })
                        .child(icon_svg(
                            if ple_queued { "check" } else { "download" },
                            px(12.),
                            if ple_queued {
                                c_hex(0xffffff)
                            } else {
                                theme.label_secondary
                            },
                        ))
                        .on_click(move |_, _window, cx| {
                            ple_dl.update(cx, |view, cx| view.download_ple_only(cx));
                        }),
                    );
                }
                let mut ple_col = div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme.label_secondary)
                            .child("Include N-gram / PLE:"),
                    )
                    .child(ple_row);
                if self.ple_dropdown_open {
                    let mut panel = select_dropdown_panel(theme);
                    let none_handle = this.clone();
                    panel = panel.child(
                        select_option_row(
                            theme,
                            "search-ple-none",
                            "None",
                            self.selected_ple_path.is_empty(),
                        )
                        .text_size(px(11.))
                        .on_click(move |_, _window, cx| {
                            none_handle.update(cx, |view, cx| {
                                view.selected_ple_path.clear();
                                view.ple_dropdown_open = false;
                                cx.notify();
                            });
                        }),
                    );
                    for ple in &detail.ple_files {
                        let pick = this.clone();
                        let path = ple.path.clone();
                        panel = panel.child(
                            select_option_row(
                                theme,
                                format!("search-ple-{}", ple.path),
                                format!("{} ({})", ple.file_name, format_bytes(ple.size_bytes)),
                                self.selected_ple_path == ple.path,
                            )
                            .text_size(px(11.))
                            .on_click(move |_, _window, cx| {
                                let p = path.clone();
                                pick.update(cx, |view, cx| {
                                    view.selected_ple_path = p;
                                    view.ple_dropdown_open = false;
                                    cx.notify();
                                });
                            }),
                        );
                    }
                    ple_col = ple_col.child(panel);
                }
                extras = extras.child(ple_col);
            }

            col = col.child(extras);
        }

        if detail.quant_options.is_empty() {
            return col.child(
                card(theme)
                    .p(px(16.))
                    .text_size(px(12.))
                    .text_color(theme.label_tertiary)
                    .child("No .gguf, .basalt, or Safetensors files found in the main branch of this repository."),
            );
        }

        let mut list_card = card(theme).overflow_hidden().flex().flex_col();
        for (idx, quant) in detail.quant_options.iter().enumerate() {
            let queued = self.queued_quant_id.as_deref() == Some(quant.id.as_str());
            let dl_handle = this.clone();
            let quant_clone = quant.clone();
            let hover_bg = theme.bg_control;

            let mut row = div()
                .px(px(16.))
                .py(px(10.))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .hover(move |s| s.bg(hover_bg));
            if idx > 0 {
                row = row.border_t_1().border_color(theme.border_hairline);
            }

            let mut left = div()
                .min_w(px(0.))
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(10.))
                .child(
                    badge(theme, quant.quantization.clone())
                        .font_family(mono_font())
                        .text_size(px(12.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary),
                )
                .child(
                    div()
                        .max_w(px(300.))
                        .text_size(px(12.))
                        .text_color(theme.label_secondary)
                        .truncate()
                        .child(SharedString::from(quant.label.clone())),
                )
                .child(fit_verdict_badge(theme, quant.fit_verdict));
            if quant.shard_count > 1 {
                left = left.child(
                    badge(theme, format!("{} shards", quant.shard_count))
                        .font_family(mono_font())
                        .text_size(px(10.)),
                );
            }

            let green_fill = theme.signal_green_fill;
            let dl_btn = btn_primary(
                theme,
                format!("search-dl-{}", quant.id),
                if queued { "Queued" } else { "Download" },
                false,
            )
            .h(px(28.))
            .when(queued, |b| {
                b.bg(green_fill).hover(move |s| s.bg(green_fill))
            })
            .child(icon_svg(
                if queued { "check" } else { "download" },
                px(13.),
                c_hex(0xffffff),
            ))
            .on_click(move |_, _window, cx| {
                let q = quant_clone.clone();
                dl_handle.update(cx, |view, cx| view.download_quant(&q, cx));
            });

            row = row.child(left).child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(12.))
                    .flex_shrink_0()
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_family(mono_font())
                            .text_color(theme.label_secondary)
                            .child(SharedString::from(format_bytes(quant.total_size_bytes))),
                    )
                    .child(dl_btn),
            );

            list_card = list_card.child(row);
        }

        col.child(list_card)
    }
}

impl Render for SearchView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());

        let header = page_header(
            &theme,
            "search",
            "Model Search",
            Some(
                "Discover HuggingFace GGUF, Safetensors (vLLM) & .basalt repositories with live VRAM fit verdicts and resumable downloads.",
            ),
            None,
            None,
        );

        let target_bar = self.render_target_bar(&theme, cx);
        let sidebar = self.render_sidebar(&theme, cx);
        let detail = self.render_detail(&theme, cx);

        div()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.bg_canvas)
            .child(header)
            .when_some(target_bar, |root, bar| root.child(bar))
            .child(
                div()
                    .flex_1()
                    .min_h(px(0.))
                    .flex()
                    .overflow_hidden()
                    .child(sidebar)
                    .child(detail),
            )
    }
}

fn meta_kv(theme: &BibuTheme, label: &str, value: String) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(6.))
        .child(
            div()
                .text_size(px(11.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.label_tertiary)
                .child(SharedString::from(label.to_string())),
        )
        .child(
            div()
                .text_size(px(12.))
                .font_family(mono_font())
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child(SharedString::from(value)),
        )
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

fn format_relative_date(iso: &str) -> String {
    if iso.is_empty() {
        return "—".to_string();
    }
    let Ok(dt) = OffsetDateTime::parse(iso, &Rfc3339) else {
        return iso.to_string();
    };
    let days = (OffsetDateTime::now_utc() - dt).whole_days();
    if days <= 0 {
        "Today".to_string()
    } else if days == 1 {
        "Yesterday".to_string()
    } else if days < 30 {
        format!("{days}d ago")
    } else {
        format!("{:04}-{:02}-{:02}", dt.year(), dt.month() as u8, dt.day())
    }
}
