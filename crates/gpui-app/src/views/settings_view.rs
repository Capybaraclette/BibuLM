//! 1:1 GPUI port of `ui/src/views/SettingsView.tsx`.

use crate::backend::updater::{AppUpdateInfo, AppUpdateProgress};
use crate::backend::{AppState, service_models};
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_accent, badge_green, btn_ghost, btn_primary,
    btn_secondary, card, card_inset, icon_svg, kbd_pill, page_header, progress_bar, toggle_switch,
};
use crate::components::widgets::{
    input_value, new_input, set_input_value, spawn_tokio, styled_input_mono,
};
use crate::format::format_bytes;
use crate::theme::BibuTheme;
use bibulm_core::{AppSettings, ExternalModelSource};
use gpui::{
    Context, Div, EventEmitter, InteractiveElement, IntoElement, ParentElement, Render,
    SharedString, StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};
use gpui_component::input::{InputEvent, InputState};
use std::sync::Arc;
use std::time::Duration;

const RELEASES_URL: &str = "https://github.com/Capybaraclette/bibulm/releases";

/// Events emitted by [`SettingsView`] up to `BibuApp`.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum SettingsViewEvent {
    SaveSettings(AppSettings),
    RescanLibrary,
    CheckUpdate,
    InstallUpdate(AppUpdateInfo),
}

impl EventEmitter<SettingsViewEvent> for SettingsView {}

/// Application settings view: updates, storage folders, tokens, tray lifecycle, and shortcuts.
pub struct SettingsView {
    state: Arc<AppState>,
    settings: Option<AppSettings>,
    app_version: String,
    update_info: Option<AppUpdateInfo>,
    update_progress: Option<AppUpdateProgress>,
    checking_update: bool,
    installing_update: bool,
    update_error: Option<String>,
    discovered_sources: Vec<ExternalModelSource>,

    hf_token_input: gpui::Entity<InputState>,
    gh_token_input: gpui::Entity<InputState>,
    hf_token_draft: String,
    gh_token_draft: String,
    show_hf_token: bool,
    show_gh_token: bool,
    saved_notice: bool,
    suppress_events: bool,
    _subscriptions: Vec<Subscription>,
}

impl SettingsView {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let hf_token_input = new_input(window, cx, "hf_...");
        let gh_token_input = new_input(window, cx, "ghp_...");
        let mut subs = Vec::new();

        subs.push(cx.subscribe_in(
            &hf_token_input,
            window,
            |this, entity, event: &InputEvent, _window, cx| {
                if let InputEvent::Change = event
                    && !this.suppress_events
                {
                    this.hf_token_draft = input_value(entity, cx);
                }
            },
        ));
        subs.push(cx.subscribe_in(
            &gh_token_input,
            window,
            |this, entity, event: &InputEvent, _window, cx| {
                if let InputEvent::Change = event
                    && !this.suppress_events
                {
                    this.gh_token_draft = input_value(entity, cx);
                }
            },
        ));

        let view = Self {
            state: Arc::clone(&state),
            settings: None,
            app_version: String::new(),
            update_info: None,
            update_progress: None,
            checking_update: false,
            installing_update: false,
            update_error: None,
            discovered_sources: Vec::new(),
            hf_token_input,
            gh_token_input,
            hf_token_draft: String::new(),
            gh_token_draft: String::new(),
            show_hf_token: false,
            show_gh_token: false,
            saved_notice: false,
            suppress_events: false,
            _subscriptions: subs,
        };

        spawn_tokio(
            &state.clone(),
            cx,
            async move { service_models::list_discovered_model_sources().await },
            |this, res, cx| {
                this.discovered_sources = res.unwrap_or_default();
                cx.notify();
            },
        );

        view
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync_data(
        &mut self,
        settings: Option<AppSettings>,
        app_version: String,
        update_info: Option<AppUpdateInfo>,
        update_progress: Option<AppUpdateProgress>,
        checking_update: bool,
        installing_update: bool,
        update_error: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let settings_changed = self.settings.is_none() && settings.is_some();
        if settings_changed && let Some(ref s) = settings {
            self.hf_token_draft = s.hf_token.clone().unwrap_or_default();
            self.gh_token_draft = s.github_token.clone().unwrap_or_default();
            self.suppress_events = true;
            set_input_value(
                &self.hf_token_input,
                self.hf_token_draft.clone(),
                window,
                cx,
            );
            set_input_value(
                &self.gh_token_input,
                self.gh_token_draft.clone(),
                window,
                cx,
            );
            self.suppress_events = false;
        }
        self.settings = settings;
        self.app_version = app_version;
        self.update_info = update_info;
        self.update_progress = update_progress;
        self.checking_update = checking_update;
        self.installing_update = installing_update;
        self.update_error = update_error;
        cx.notify();
    }

    fn save_tokens(&mut self, cx: &mut Context<Self>) {
        let Some(mut next) = self.settings.clone() else {
            return;
        };
        let hf = self.hf_token_draft.trim().to_string();
        let gh = self.gh_token_draft.trim().to_string();
        next.hf_token = if hf.is_empty() { None } else { Some(hf) };
        next.github_token = if gh.is_empty() { None } else { Some(gh) };
        self.settings = Some(next.clone());
        cx.emit(SettingsViewEvent::SaveSettings(next));
        self.saved_notice = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1500))
                .await;
            let _ = this.update(cx, |view, cx| {
                view.saved_notice = false;
                cx.notify();
            });
        })
        .detach();
    }

    fn add_models_dir(&mut self, cx: &mut Context<Self>) {
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(|| {
                    rfd::FileDialog::new()
                        .set_title("Select Models Directory")
                        .pick_folder()
                })
                .await
                .ok()
                .flatten()
            },
            |this, picked, cx| {
                let Some(path) = picked else { return };
                if let Some(mut next) = this.settings.clone()
                    && !next.models_dirs.iter().any(|d| d == &path)
                {
                    next.models_dirs.push(path);
                    this.settings = Some(next.clone());
                    cx.emit(SettingsViewEvent::SaveSettings(next));
                    cx.emit(SettingsViewEvent::RescanLibrary);
                    cx.notify();
                }
            },
        );
    }

    fn pick_runtimes_dir(&mut self, cx: &mut Context<Self>) {
        let state = Arc::clone(&self.state);
        spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(|| {
                    rfd::FileDialog::new()
                        .set_title("Select Runtimes Directory")
                        .pick_folder()
                })
                .await
                .ok()
                .flatten()
            },
            |this, picked, cx| {
                let Some(path) = picked else { return };
                if let Some(mut next) = this.settings.clone() {
                    next.runtimes_dir = path;
                    this.settings = Some(next.clone());
                    cx.emit(SettingsViewEvent::SaveSettings(next));
                    cx.notify();
                }
            },
        );
    }

    fn render_updates_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let Some(ref settings) = self.settings else {
            return card(theme);
        };
        let auto_check = settings.auto_check_app_updates;
        let check_disabled = self.checking_update || self.installing_update;

        let mut sec = card(theme).p(px(20.)).flex().flex_col().gap(px(14.));

        // Header row
        sec = sec.child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(icon_svg("arrow-down-to-line", px(16.), theme.accent_text))
                        .child(
                            div()
                                .text_size(px(13.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(theme.label_primary)
                                .child("Application Updates"),
                        )
                        .child(badge(theme, format!("v{}", self.app_version))),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(
                            btn_secondary(theme, "settings-open-releases", "Releases", false)
                                .child(icon_svg("external-link", px(13.), theme.label_secondary))
                                .on_click(|_, _, _| {
                                    let _ = open::that(RELEASES_URL);
                                }),
                        )
                        .child(
                            btn_primary(
                                theme,
                                "settings-check-updates",
                                if self.checking_update {
                                    "Checking…"
                                } else {
                                    "Check for Updates"
                                },
                                check_disabled,
                            )
                            .on_click(cx.listener(|_, _, _, cx| {
                                cx.emit(SettingsViewEvent::CheckUpdate);
                            })),
                        ),
                ),
        );

        // Auto check row
        let s_auto = settings.clone();
        sec = sec.child(
            div()
                .pt(px(10.))
                .border_t_1()
                .border_color(theme.border_hairline)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(theme.label_primary)
                                .child("Check for BibuLM updates on launch"),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.label_secondary)
                                .child("Queries GitHub Releases silently at startup and notifies you when a new installer is ready."),
                        ),
                )
                .child(
                    toggle_switch(
                        theme,
                        "settings-toggle-auto-update",
                        auto_check,
                        ToggleColor::Accent,
                        ToggleSize::Md,
                        false,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let mut next = s_auto.clone();
                        next.auto_check_app_updates = !next.auto_check_app_updates;
                        this.settings = Some(next.clone());
                        cx.emit(SettingsViewEvent::SaveSettings(next));
                        cx.notify();
                    })),
                ),
        );

        if let Some(ref err) = self.update_error {
            sec = sec.child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(8.))
                    .rounded(px(10.))
                    .bg(theme.signal_red_soft)
                    .border_1()
                    .border_color(theme.signal_red_border)
                    .px(px(12.))
                    .py(px(8.))
                    .text_size(px(11.))
                    .text_color(theme.signal_red)
                    .child(icon_svg("alert-triangle", px(14.), theme.signal_red))
                    .child(div().flex_1().child(err.clone())),
            );
        }

        if let Some(ref info) = self.update_info {
            if !info.update_available && self.update_error.is_none() {
                sec = sec.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .rounded(px(10.))
                        .bg(theme.signal_green_soft)
                        .border_1()
                        .border_color(theme.signal_green_border)
                        .px(px(12.))
                        .py(px(8.))
                        .text_size(px(11.))
                        .text_color(theme.signal_green)
                        .child(icon_svg("check-circle-2", px(14.), theme.signal_green))
                        .child(format!("BibuLM is up to date (v{}).", info.current_version)),
                );
            } else if info.update_available {
                let info_install = info.clone();
                let html_url = info.html_url.clone();
                let mut box_el = div()
                    .rounded(px(12.))
                    .bg(theme.accent_soft)
                    .border_1()
                    .border_color(theme.accent_border)
                    .p(px(14.))
                    .flex()
                    .flex_col()
                    .gap(px(10.));

                let title_text = if info.release_name.trim().is_empty() {
                    format!("BibuLM v{}", info.latest_version)
                } else {
                    info.release_name.clone()
                };
                let mut meta = format!("v{} → v{}", info.current_version, info.latest_version);
                if let Some(ref name) = info.asset_name {
                    meta.push_str(&format!(
                        " • {} ({})",
                        name,
                        format_bytes(info.asset_size_bytes)
                    ));
                }

                let action_btn = if info.asset_url.is_some() {
                    btn_primary(
                        theme,
                        "settings-install-update",
                        if self.installing_update {
                            "Installing…"
                        } else {
                            "Download & Install Update"
                        },
                        self.installing_update,
                    )
                    .on_click(cx.listener(move |_, _, _, cx| {
                        cx.emit(SettingsViewEvent::InstallUpdate(info_install.clone()));
                    }))
                } else {
                    btn_secondary(
                        theme,
                        "settings-open-release-page",
                        "Open Release Page",
                        false,
                    )
                    .on_click(move |_, _, _| {
                        let _ = open::that(&html_url);
                    })
                };

                box_el = box_el.child(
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
                                        .gap(px(8.))
                                        .text_size(px(12.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(theme.label_primary)
                                        .child(title_text)
                                        .children(
                                            info.sha256
                                                .as_ref()
                                                .map(|_| badge_green(theme, "SHA-256 verified")),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .child(meta),
                                ),
                        )
                        .child(action_btn),
                );

                if self.installing_update
                    && let Some(ref prog) = self.update_progress
                {
                    let detail = if prog.total_bytes > 0 {
                        format!(
                            "{} / {} ({:.0}%)",
                            format_bytes(prog.downloaded_bytes),
                            format_bytes(prog.total_bytes),
                            prog.percent
                        )
                    } else {
                        format!("{:.0}%", prog.percent)
                    };
                    box_el = box_el.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .text_size(px(11.))
                                    .text_color(theme.accent_text)
                                    .child(prog.message.clone())
                                    .child(detail),
                            )
                            .child(progress_bar(
                                theme,
                                (prog.percent / 100.0).clamp(0.0, 1.0),
                                theme.accent,
                            )),
                    );
                }

                if !info.release_notes.trim().is_empty() {
                    box_el = box_el.child(
                        div()
                            .id("settings-release-notes")
                            .max_h(px(144.))
                            .overflow_y_scroll()
                            .rounded(px(8.))
                            .bg(theme.bg_terminal)
                            .border_1()
                            .border_color(theme.border_hairline)
                            .p(px(10.))
                            .text_size(px(11.))
                            .text_color(gpui::rgb(0xe5e5ea))
                            .child(info.release_notes.trim().to_string()),
                    );
                }

                sec = sec.child(box_el);
            }
        }

        sec
    }

    fn render_storage_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let Some(ref settings) = self.settings else {
            return card(theme);
        };
        let mut sec = card(theme).p(px(20.)).flex().flex_col().gap(px(14.));

        sec = sec.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(13.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .child("Model Storage Directories"),
                )
                .child(
                    btn_secondary(theme, "settings-add-dir", "Add Folder", false).on_click(
                        cx.listener(|this, _, _, cx| {
                            this.add_models_dir(cx);
                        }),
                    ),
                ),
        );

        let mut dirs_col = div().flex().flex_col().gap(px(6.));
        let can_remove = settings.models_dirs.len() > 1;
        for (idx, dir) in settings.models_dirs.iter().enumerate() {
            let dir_open = dir.to_string_lossy().into_owned();
            let dir_display = dir_open.clone();
            let dir_rm = dir.clone();
            let s_rm = settings.clone();
            let mut row = card_inset(theme)
                .px(px(12.))
                .py(px(8.))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .min_w(px(0.))
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .children((idx == 0).then(|| badge_accent(theme, "Primary")))
                        .child(
                            div()
                                .min_w(px(0.))
                                .truncate()
                                .text_size(px(12.))
                                .text_color(theme.label_primary)
                                .child(dir_display),
                        ),
                );
            let mut actions = div()
                .flex()
                .items_center()
                .gap(px(4.))
                .flex_shrink_0()
                .child(
                    btn_ghost(theme, SharedString::from(format!("dir-open-{idx}")))
                        .child(icon_svg("folder-open", px(14.), theme.label_secondary))
                        .on_click(move |_, _, _| {
                            let _ = service_models::reveal_in_explorer(dir_open.clone());
                        }),
                );
            if can_remove {
                actions = actions.child(
                    btn_ghost(theme, SharedString::from(format!("dir-rm-{idx}")))
                        .child(icon_svg("trash-2", px(14.), theme.label_secondary))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut next = s_rm.clone();
                            next.models_dirs.retain(|d| d != &dir_rm);
                            this.settings = Some(next.clone());
                            cx.emit(SettingsViewEvent::SaveSettings(next));
                            cx.emit(SettingsViewEvent::RescanLibrary);
                            cx.notify();
                        })),
                );
            }
            row = row.child(actions);
            dirs_col = dirs_col.child(row);
        }
        sec = sec.child(dirs_col);

        // Auto-discover external models
        let s_disc = settings.clone();
        let mut ext_sec = div()
            .pt(px(12.))
            .border_t_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(theme.label_primary)
                                    .child("Auto-discover models from external apps"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("Automatically scans Ollama, LM Studio, Jan, GPT4All, llama.cpp, HuggingFace Hub, AnythingLLM, Msty, Backyard AI, LocalAI, Nexa, and legacy rustStudio folders."),
                            ),
                    )
                    .child(
                        toggle_switch(
                            theme,
                            "settings-toggle-discover",
                            settings.auto_discover_external_models,
                            ToggleColor::Accent,
                            ToggleSize::Md,
                            false,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut next = s_disc.clone();
                            next.auto_discover_external_models =
                                !next.auto_discover_external_models;
                            this.settings = Some(next.clone());
                            cx.emit(SettingsViewEvent::SaveSettings(next));
                            cx.emit(SettingsViewEvent::RescanLibrary);
                            cx.notify();
                        })),
                    ),
            );

        if settings.auto_discover_external_models && !self.discovered_sources.is_empty() {
            ext_sec = ext_sec.child(
                div()
                    .text_size(px(11.))
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(theme.label_secondary)
                    .child(format!(
                        "Detected External Model Folders ({})",
                        self.discovered_sources.len()
                    )),
            );
            for (i, src) in self.discovered_sources.iter().enumerate() {
                let p_open = src.path.to_string_lossy().into_owned();
                let p_display = p_open.clone();
                ext_sec = ext_sec.child(
                    card_inset(theme)
                        .px(px(12.))
                        .py(px(6.))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .child(
                            div()
                                .min_w(px(0.))
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(badge_accent(theme, src.app_name.clone()))
                                .child(
                                    div()
                                        .min_w(px(0.))
                                        .truncate()
                                        .text_size(px(11.))
                                        .text_color(theme.label_primary)
                                        .child(p_display),
                                ),
                        )
                        .child(
                            btn_ghost(theme, SharedString::from(format!("ext-open-{i}")))
                                .child(icon_svg("folder-open", px(14.), theme.label_secondary))
                                .on_click(move |_, _, _| {
                                    let _ = service_models::reveal_in_explorer(p_open.clone());
                                }),
                        ),
                );
            }
        }
        sec = sec.child(ext_sec);

        // Runtimes & Logs directories
        let runtimes_str = settings.runtimes_dir.to_string_lossy().into_owned();
        let logs_str = settings.logs_dir.to_string_lossy().into_owned();
        let logs_open = logs_str.clone();
        sec = sec.child(
            div()
                .pt(px(12.))
                .border_t_1()
                .border_color(theme.border_hairline)
                .flex()
                .gap(px(12.))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(0.))
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(theme.label_secondary)
                                .child("Runtimes Directory"),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(6.))
                                .child(
                                    card_inset(theme)
                                        .flex_1()
                                        .min_w(px(0.))
                                        .h(px(30.))
                                        .px(px(10.))
                                        .flex()
                                        .items_center()
                                        .truncate()
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .child(runtimes_str),
                                )
                                .child(
                                    btn_secondary(theme, "settings-pick-runtimes", "Change", false)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.pick_runtimes_dir(cx);
                                        })),
                                ),
                        ),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w(px(0.))
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(theme.label_secondary)
                                .child("Rotating Server Logs Directory"),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(6.))
                                .child(
                                    card_inset(theme)
                                        .flex_1()
                                        .min_w(px(0.))
                                        .h(px(30.))
                                        .px(px(10.))
                                        .flex()
                                        .items_center()
                                        .truncate()
                                        .text_size(px(11.))
                                        .text_color(theme.label_secondary)
                                        .child(logs_str),
                                )
                                .child(
                                    btn_secondary(theme, "settings-open-logs", "Open", false)
                                        .on_click(move |_, _, _| {
                                            let _ = service_models::reveal_in_explorer(
                                                logs_open.clone(),
                                            );
                                        }),
                                ),
                        ),
                ),
        );

        sec
    }

    fn render_tokens_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let save_label = if self.saved_notice {
            "Saved"
        } else {
            "Save Tokens"
        };
        card(theme)
            .p(px(20.))
            .flex()
            .flex_col()
            .gap(px(14.))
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
                            .text_size(px(13.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(theme.label_primary)
                            .child(icon_svg("key-round", px(15.), theme.accent_text))
                            .child("Access Tokens (Optional)"),
                    )
                    .child(
                        btn_primary(theme, "settings-save-tokens", save_label, false).on_click(
                            cx.listener(|this, _, _, cx| {
                                this.save_tokens(cx);
                            }),
                        ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("HuggingFace Access Token (for gated GGUFs)")
                                    .child(
                                        btn_ghost(theme, "settings-toggle-hf-vis")
                                            .child(icon_svg(
                                                if self.show_hf_token { "eye-off" } else { "eye" },
                                                px(13.),
                                                theme.label_tertiary,
                                            ))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.show_hf_token = !this.show_hf_token;
                                                cx.notify();
                                            })),
                                    ),
                            )
                            .child(if self.show_hf_token {
                                styled_input_mono(&self.hf_token_input, theme)
                            } else {
                                card_inset(theme)
                                    .h(px(30.))
                                    .px(px(10.))
                                    .flex()
                                    .items_center()
                                    .text_size(px(12.))
                                    .text_color(theme.label_tertiary)
                                    .child(if self.hf_token_draft.is_empty() {
                                        "hf_... (click eye icon to edit)".to_string()
                                    } else {
                                        "•".repeat(self.hf_token_draft.len().min(28))
                                    })
                            }),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("GitHub Personal Access Token (higher API rate limit)")
                                    .child(
                                        btn_ghost(theme, "settings-toggle-gh-vis")
                                            .child(icon_svg(
                                                if self.show_gh_token { "eye-off" } else { "eye" },
                                                px(13.),
                                                theme.label_tertiary,
                                            ))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.show_gh_token = !this.show_gh_token;
                                                cx.notify();
                                            })),
                                    ),
                            )
                            .child(if self.show_gh_token {
                                styled_input_mono(&self.gh_token_input, theme)
                            } else {
                                card_inset(theme)
                                    .h(px(30.))
                                    .px(px(10.))
                                    .flex()
                                    .items_center()
                                    .text_size(px(12.))
                                    .text_color(theme.label_tertiary)
                                    .child(if self.gh_token_draft.is_empty() {
                                        "ghp_... (click eye icon to edit)".to_string()
                                    } else {
                                        "•".repeat(self.gh_token_draft.len().min(28))
                                    })
                            }),
                    ),
            )
    }

    fn render_desktop_card(&self, theme: &BibuTheme, cx: &mut Context<Self>) -> Div {
        let Some(ref settings) = self.settings else {
            return card(theme);
        };
        let s1 = settings.clone();
        let s2 = settings.clone();
        let s3 = settings.clone();

        card(theme)
            .p(px(20.))
            .flex()
            .flex_col()
            .child(
                div()
                    .pb(px(12.))
                    .text_size(px(13.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child("Desktop & Background Behavior"),
            )
            .child(
                div()
                    .py(px(12.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(theme.label_primary)
                                    .child("Auto-start OpenAI API Server on launch"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("Starts the local gateway immediately when BibuLM opens."),
                            ),
                    )
                    .child(
                        toggle_switch(
                            theme,
                            "settings-toggle-autostart",
                            settings.auto_start_server,
                            ToggleColor::Accent,
                            ToggleSize::Md,
                            false,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut next = s1.clone();
                            next.auto_start_server = !next.auto_start_server;
                            this.settings = Some(next.clone());
                            cx.emit(SettingsViewEvent::SaveSettings(next));
                            cx.notify();
                        })),
                    ),
            )
            .child(
                div()
                    .py(px(12.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(theme.label_primary)
                                    .child("Minimize to System Tray on close"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("Hides the native window while keeping the API server, Link, and loaded models running in the tray."),
                            ),
                    )
                    .child(
                        toggle_switch(
                            theme,
                            "settings-toggle-tray",
                            settings.minimize_to_tray,
                            ToggleColor::Accent,
                            ToggleSize::Md,
                            false,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut next = s2.clone();
                            next.minimize_to_tray = !next.minimize_to_tray;
                            this.settings = Some(next.clone());
                            cx.emit(SettingsViewEvent::SaveSettings(next));
                            cx.notify();
                        })),
                    ),
            )
            .child(
                div()
                    .pt(px(12.))
                    .border_t_1()
                    .border_color(theme.border_hairline)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(theme.label_primary)
                                    .child("Start minimized to tray"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme.label_secondary)
                                    .child("Launch silently in the background without popping up the window."),
                            ),
                    )
                    .child(
                        toggle_switch(
                            theme,
                            "settings-toggle-startmin",
                            settings.start_minimized,
                            ToggleColor::Accent,
                            ToggleSize::Md,
                            false,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut next = s3.clone();
                            next.start_minimized = !next.start_minimized;
                            this.settings = Some(next.clone());
                            cx.emit(SettingsViewEvent::SaveSettings(next));
                            cx.notify();
                        })),
                    ),
            )
    }

    fn render_shortcuts_card(&self, theme: &BibuTheme) -> Div {
        let shortcuts = [
            ("Ctrl + L", "Quick Load / Switch Model"),
            ("Ctrl + R", "Reload Last Used Model"),
            ("Ctrl + 1–8", "Switch Workspace Section"),
            ("Ctrl + ,", "Open Settings"),
            ("Esc", "Close Popover / Modal"),
        ];
        let mut grid = div().flex().flex_wrap().gap(px(8.));
        for (key, label) in shortcuts {
            grid = grid.child(
                card_inset(theme)
                    .w(px(360.))
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(12.))
                    .py(px(8.))
                    .text_size(px(12.))
                    .child(div().text_color(theme.label_primary).child(label))
                    .child(kbd_pill(theme, key)),
            );
        }
        card(theme)
            .p(px(20.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_size(px(13.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(theme.label_primary)
                    .child(icon_svg("keyboard", px(15.), theme.label_tertiary))
                    .child("Keyboard Shortcuts"),
            )
            .child(grid)
    }
}

impl Render for SettingsView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());
        let ver_badge = badge(&theme, format!("v{}", self.app_version));

        div()
            .flex()
            .flex_col()
            .size_full()
            .overflow_hidden()
            .child(page_header(
                &theme,
                "settings",
                "Settings",
                Some("App updates, storage directories, desktop tray lifecycle, and HuggingFace / GitHub access tokens."),
                Some(ver_badge),
                None,
            ))
            .child(
                div()
                    .id("settings-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(24.))
                    .child(
                        div()
                            .max_w(px(896.))
                            .mx_auto()
                            .flex()
                            .flex_col()
                            .gap(px(20.))
                            .child(self.render_updates_card(&theme, cx))
                            .child(self.render_storage_card(&theme, cx))
                            .child(self.render_tokens_card(&theme, cx))
                            .child(self.render_desktop_card(&theme, cx))
                            .child(self.render_shortcuts_card(&theme)),
                    ),
            )
    }
}
