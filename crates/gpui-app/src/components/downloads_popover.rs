//! 1:1 port of the `DownloadsPopover` component from
//! `ui/src/components/DownloadsPopover.tsx`, styled through [`BibuTheme`].
//!
//! The web popover is a fixed-position glass sheet anchored under the top bar
//! (`top-[58px] right-3`, `max-h-[580px]`) listing local and remote Link
//! download jobs with a filter field, status tabs, progress bars, and per-job
//! Pause / Resume / Cancel / Open Folder actions. This port is a pure,
//! callback-driven view builder: the host view owns all state (`filter`, `tab`,
//! `selectedPeerId`, the downloads maps) and supplies it through
//! [`DownloadsPopoverProps`]; backend calls happen inside the host callbacks,
//! mirroring the TSX inline `api.*` calls (see the per-field docs).
//!
//! gpui 0.3 gaps (consistent with [`crate::components::primitives`]
//! conventions):
//! - `position: fixed` has no gpui equivalent: the sheet uses `.absolute()`
//!   anchored to the nearest positioned ancestor, so the host must place it
//!   inside a relative root (same convention as the quick-load popover in
//!   [`crate::components::top_bar`]).
//! - `z-50` has no gpui equivalent: the host should render the sheet last so
//!   it paints above sibling content.
//! - `max-w-[94vw]` (viewport-relative) is unavailable; the port spec's fixed
//!   `w(px(420.))` applies instead of the web's `w-[450px]`.
//! - The TSX surface is `apple-glass`; per the port spec this uses
//!   [`sheet_container`] (opaque `bg_surface`, `border_strong`, the same
//!   `--shadow-popover`). Backdrop blur is unavailable on both paths anyway.
//! - CSS `tracking-tight`, `capitalize`, and `tabular-nums` have no gpui 0.3
//!   equivalent: labels are passed pre-capitalized and monospace fonts stand in
//!   for tabular numerals.
//! - `title`/`aria-label` attributes have no gpui equivalent and are skipped.
//! - Icon mapping (only the allowed icon set is used): TSX `Cpu` and
//!   `HardDriveDownload` job icons → `download`, `Server` (headless peers) →
//!   `globe`, `RotateCcw` (resume/retry) → `play`, `AlertCircle` →
//!   `alert-triangle`.
//! - The TSX clear button reads "Clear History"; the port spec renames it
//!   "Clear Completed".

use std::collections::HashMap;
use std::sync::Arc;

use bibulm_link::types::RemotePeer;
use bibulm_models::downloader::{DownloadJobState, JobKind, JobStatus};
use gpui::prelude::*;
use gpui::{
    App, BoxShadow, Div, ElementId, Entity, FontWeight, Hsla, InteractiveElement, ParentElement,
    Pixels, SharedString, Stateful, Styled, Window, div, px,
};
use gpui_component::input::InputState;

use crate::backend::service_models::reveal_in_explorer;
use crate::components::primitives::{
    badge_accent, btn_ghost, icon_svg, progress_bar, segmented_bar, segmented_item, sheet_container,
};
use crate::components::title_bar::WindowAction;
use crate::components::widgets::{input_value, mono_font, styled_input};
use crate::format::{format_bytes, format_eta, format_speed};
use crate::theme::{BibuTheme, c_hex, c_rgba};

/// TSX `onRefreshRemote(peerId)` — carries an owned peer node id.
pub type PeerIdAction = Arc<dyn Fn(String, &mut Window, &mut App)>;

/// Optional-peer action: `None` selects "This Machine" (peer selection) or the
/// local downloader side (clear-completed).
pub type PeerOptionAction = Arc<dyn Fn(Option<String>, &mut Window, &mut App)>;

/// Per-job backend action carrying `(remote peer id, job id)`; a `None` peer
/// selects the local downloader.
pub type JobAction = Arc<dyn Fn(Option<String>, String, &mut Window, &mut App)>;

/// `setTab(t)` callback carrying the newly selected [`DownloadsTab`].
pub type TabAction = Arc<dyn Fn(DownloadsTab, &mut Window, &mut App)>;

/// The TSX `tab` state (`'all' | 'active' | 'completed'`, TSX line 54).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DownloadsTab {
    /// Every job.
    #[default]
    All,
    /// Queued / downloading / verifying / paused (TSX line 83).
    Active,
    /// Completed / failed / cancelled (TSX line 86; [`JobStatus::is_finished`]).
    Completed,
}

impl DownloadsTab {
    /// Lowercase id suffix, matching the TSX union members.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Active => "active",
            Self::Completed => "completed",
        }
    }

    /// Capitalized segmented-item label (CSS `capitalize` has no gpui 0.3
    /// equivalent, so the label is pre-capitalized).
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Active => "Active",
            Self::Completed => "Completed",
        }
    }
}

/// Everything the web `DownloadsPopover` receives as props, plus the two pieces
/// of TSX-local state (`filter`, `tab`) that the host owns and supplies here.
///
/// The TSX effects are host responsibilities (no gpui equivalent):
/// - stale-peer deselection (TSX lines 61-65): when `selected_peer_id` names a
///   peer that is no longer manageable, call `on_select_peer_id(None)`;
/// - refresh on open (TSX lines 67-71): when the sheet opens with an active
///   peer, call `on_refresh_remote(peer_id)`.
pub struct DownloadsPopoverProps<'a> {
    /// `open` — mirrors the TSX early return (`if (!open) return null`);
    /// [`render_downloads_popover`] returns an empty sheet when `false`, and
    /// the host may also skip calling it entirely.
    pub open: bool,
    /// `downloads` — local jobs.
    pub downloads: &'a [DownloadJobState],
    /// `modelsDir` — target of the footer "Open Models Directory" button.
    pub models_dir: &'a str,
    /// `linkPeers`.
    pub link_peers: &'a [RemotePeer],
    /// `remoteDownloads` — remote job lists keyed by peer node id.
    pub remote_downloads: &'a HashMap<String, Vec<DownloadJobState>>,
    /// `selectedPeerId` (`null` → `None`, i.e. "This Machine").
    pub selected_peer_id: Option<&'a str>,

    /// `filter` state (TSX line 53) — construct once with
    /// [`crate::components::widgets::new_input`] (placeholder
    /// "Filter downloads…") and observe the entity so typing re-renders.
    pub filter: &'a Entity<InputState>,
    /// `tab` state (TSX line 54).
    pub tab: DownloadsTab,

    /// `onClose`.
    pub on_close: WindowAction,
    /// `setTab(t)` — the host flips its own state.
    pub on_select_tab: TabAction,
    /// `onSelectPeerId(id | null)` — `None` selects "This Machine".
    pub on_select_peer_id: PeerOptionAction,
    /// `onRefresh()` — the host should call
    /// [`crate::backend::service_models::list_downloads`] and refresh its state.
    #[allow(dead_code)]
    pub on_refresh: WindowAction,
    /// `onRefreshRemote(peerId)` — the host should call
    /// [`crate::backend::service_link::remote_list_downloads`] for that peer.
    pub on_refresh_remote: PeerIdAction,
    /// `onRefreshPeers()` — the host should call
    /// [`crate::backend::service_link::refresh_link_peers`].
    pub on_refresh_peers: WindowAction,
    /// `onModelReadyScan()` — the host should call
    /// [`crate::backend::service_models::scan_local_library`].
    pub on_model_ready_scan: WindowAction,

    /// Pause (TSX lines 284-302): `(None, job_id)` →
    /// [`crate::backend::service_models::pause_download`] + `on_refresh`;
    /// `(Some(peer), job_id)` →
    /// [`crate::backend::service_link::remote_pause_download`] + remote refresh.
    pub on_pause: JobAction,
    /// Resume / retry (TSX lines 303-322): same branching with
    /// [`crate::backend::service_models::resume_download`] /
    /// [`crate::backend::service_link::remote_resume_download`].
    pub on_resume: JobAction,
    /// Cancel (TSX lines 323-341): same branching with
    /// [`crate::backend::service_models::cancel_download`] /
    /// [`crate::backend::service_link::remote_cancel_download`].
    pub on_cancel: JobAction,
    /// "Clear Completed" (TSX `handleClear`, lines 91-99): `None` →
    /// [`crate::backend::service_models::clear_completed_downloads`] +
    /// `on_refresh`; `Some(peer)` →
    /// [`crate::backend::service_link::remote_clear_completed_downloads`] +
    /// remote refresh.
    pub on_clear_completed: PeerOptionAction,
}

/// Render the downloads popover sheet. `cx` reads the filter entity; the host
/// should observe it (see [`DownloadsPopoverProps::filter`]) so typing
/// re-renders the list. Returns an empty sheet when `!props.open`.
pub fn render_downloads_popover(
    theme: &BibuTheme,
    props: &DownloadsPopoverProps<'_>,
    cx: &App,
) -> Div {
    if !props.open {
        return div();
    }

    // manageablePeers (TSX line 56): online peers that allow remote management.
    let manageable_peers: Vec<&RemotePeer> = props
        .link_peers
        .iter()
        .filter(|p| p.online && p.allow_remote_manage)
        .collect();

    // activePeer (TSX lines 57-59): the selected peer, if still manageable.
    let active_peer = match props.selected_peer_id {
        Some(id) => manageable_peers.iter().find(|p| p.node_id == id).copied(),
        None => None,
    };

    // currentJobs (TSX line 75): remote list for the active peer, else local.
    let current_jobs: &[DownloadJobState] = match active_peer {
        Some(peer) => props
            .remote_downloads
            .get(&peer.node_id)
            .map_or(props.downloads, Vec::as_slice),
        None => props.downloads,
    };

    // filtered (TSX lines 77-89): search matches title or repo_id; the tabs
    // split by status ("active" includes paused, unlike isActiveStatus).
    let q = input_value(props.filter, cx).trim().to_lowercase();
    let filtered: Vec<&DownloadJobState> = current_jobs
        .iter()
        .filter(|job| {
            if !q.is_empty()
                && !job.title.to_lowercase().contains(&q)
                && !job
                    .repo_id
                    .as_deref()
                    .unwrap_or("")
                    .to_lowercase()
                    .contains(&q)
            {
                return false;
            }
            match props.tab {
                DownloadsTab::All => true,
                DownloadsTab::Active => matches!(
                    job.status,
                    JobStatus::Queued
                        | JobStatus::Downloading
                        | JobStatus::Verifying
                        | JobStatus::Paused
                ),
                DownloadsTab::Completed => job.status.is_finished(),
            }
        })
        .collect();

    // localActiveCount (TSX line 101): isActiveStatus == JobStatus::is_active.
    let local_active_count = props
        .downloads
        .iter()
        .filter(|d| d.status.is_active())
        .count();

    // Root sheet (TSX lines 104-107): fixed top-[58px] right-3, w per port
    // spec, max-h-[580px], rounded-2xl, popover shadow, flex column.
    let mut sheet = sheet_container(theme)
        .absolute()
        .top(px(58.))
        .right(px(12.)) // right-3
        .w(px(420.)) // port spec width (web is w-[450px])
        .max_h(px(580.)) // max-h-[580px]
        .flex_col();

    sheet = sheet.child(render_header(theme, props, active_peer));
    if !manageable_peers.is_empty() {
        sheet = sheet.child(render_peer_selector(
            theme,
            props,
            active_peer,
            local_active_count,
        ));
    }
    sheet = sheet.child(render_filter_row(theme, props, active_peer));

    // Scrollable job list (TSX lines 229-408) with divide-y hairline
    // separators: border-top on every row after the first.
    let mut list = div()
        .id("downloads-scroll")
        .flex_grow(1.0)
        .overflow_y_scroll()
        .bg(theme.bg_popover_body);
    if filtered.is_empty() {
        list = list.child(empty_state(theme, active_peer));
    } else {
        for (index, job) in filtered.into_iter().enumerate() {
            let row = render_job_row(theme, props, active_peer, job);
            let row = if index > 0 {
                row.border_t_1().border_color(theme.border_hairline)
            } else {
                row
            };
            list = list.child(row);
        }
    }

    sheet
        .child(list)
        .child(render_footer(theme, props, active_peer))
}

/// The sheet header (TSX lines 108-140): title + optional peer badge on the
/// left; remote-refresh and close ghost buttons on the right.
fn render_header(
    theme: &BibuTheme,
    props: &DownloadsPopoverProps<'_>,
    active_peer: Option<&RemotePeer>,
) -> Div {
    let mut left = div()
        .flex()
        .items_center()
        .gap(px(8.)) // gap-2
        .child(
            div()
                .text_size(px(14.)) // text-[14px]
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                // CSS `tracking-tight` has no gpui 0.3 equivalent — skipped.
                .child("Downloads"),
        );
    if let Some(peer) = active_peer {
        left = left.child(
            badge_accent(theme, peer.device_name.clone())
                .text_size(px(10.)) // text-[10px]
                .font_family(mono_font()), // font-mono
        );
    }

    let mut right = div().flex().items_center().gap(px(4.)); // gap-1
    if let Some(peer) = active_peer {
        let on_refresh_remote = props.on_refresh_remote.clone();
        let peer_id = peer.node_id.clone();
        right = right.child(
            btn_ghost(theme, "downloads-refresh-remote")
                .w(px(28.))
                .h(px(28.)) // w-7 h-7
                .child(icon_svg("refresh-cw", px(14.), theme.label_secondary)) // w-3.5
                .on_click(move |_, window, cx| on_refresh_remote(peer_id.clone(), window, cx)),
        );
    }
    let on_close = props.on_close.clone();
    right = right.child(
        btn_ghost(theme, "downloads-close")
            .w(px(28.))
            .h(px(28.)) // w-7 h-7
            .child(icon_svg("x", px(16.), theme.label_secondary)) // w-4
            .on_click(move |_, window, cx| on_close(window, cx)),
    );

    div()
        .px(px(16.))
        .py(px(12.)) // px-4 py-3
        .border_b_1()
        .border_color(theme.border_hairline)
        .flex()
        .items_center()
        .justify_between()
        .child(left)
        .child(right)
}

/// The target-machine selector (TSX lines 142-194), shown only when
/// manageable peers are online: a "This Machine" pill plus one pill per peer.
fn render_peer_selector(
    theme: &BibuTheme,
    props: &DownloadsPopoverProps<'_>,
    active_peer: Option<&RemotePeer>,
    local_active_count: usize,
) -> Div {
    let mut row = div()
        .px(px(12.))
        .py(px(8.)) // px-3 py-2
        .border_b_1()
        .border_color(theme.border_hairline)
        .bg(theme.bg_surface_inset)
        .flex()
        .items_center()
        .gap(px(6.)); // gap-1.5
    // TSX `overflow-x-auto` has no gpui 0.3 equivalent (only overflow_y_scroll);
    // the row simply clips when peers exceed the sheet width.

    let on_select_local = props.on_select_peer_id.clone();
    row = row.child(
        selector_pill(
            theme,
            "downloads-peer-local",
            active_peer.is_none(),
            "laptop",
            "This Machine",
            Some((local_active_count, c_rgba(0, 0, 0, 0.2))), // bg-black/20
            None,
        )
        .on_click(move |_, window, cx| on_select_local(None, window, cx)),
    );

    for peer in props
        .link_peers
        .iter()
        .filter(|p| p.online && p.allow_remote_manage)
    {
        let selected = active_peer.is_some_and(|active| active.node_id == peer.node_id);
        // tracked (TSX lines 164-166): active jobs the host still tracks for
        // this peer; the badge is the larger of that and the peer's own count.
        let tracked = props.remote_downloads.get(&peer.node_id).map_or(0, |jobs| {
            jobs.iter().filter(|j| j.status.is_active()).count()
        });
        let badge_count = peer.active_downloads_count.max(tracked);
        // Server → globe for headless peers (allowed icon set).
        let icon_name = if peer.is_headless { "globe" } else { "laptop" };
        let peer_id = peer.node_id.clone();
        let on_select_peer = props.on_select_peer_id.clone();
        row = row.child(
            selector_pill(
                theme,
                format!("downloads-peer-{}", peer.node_id),
                selected,
                icon_name,
                peer.device_name.clone(),
                Some((badge_count, c_rgba(255, 255, 255, 0.2))), // bg-white/20
                Some(px(120.)),                                  // truncate max-w-[120px]
            )
            .on_click(move |_, window, cx| on_select_peer(Some(peer_id.clone()), window, cx)),
        );
    }

    row
}

/// One machine-selector pill (TSX lines 145-191): h-7 rounded-lg, accent-filled
/// when selected with a `shadow-sm`, bg-control otherwise; optional count badge
/// in the given background. Wire `.on_click(...)` on the returned `Stateful<Div>`.
fn selector_pill(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    selected: bool,
    icon_name: &str,
    label: impl Into<SharedString>,
    badge: Option<(usize, Hsla)>, // (count, background); drawn only when count > 0
    label_max_w: Option<Pixels>,
) -> Stateful<Div> {
    let pill = div()
        .id(id)
        .h(px(28.)) // h-7
        .px(px(10.)) // px-2.5
        .rounded(px(8.)) // rounded-lg
        .text_size(px(11.)) // text-[11px]
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .gap(px(6.)) // gap-1.5
        .flex_shrink_0() // shrink-0
        .cursor_pointer();

    let pill = if selected {
        pill.bg(theme.accent)
            .text_color(c_hex(0xffffff))
            .shadow(vec![
                BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.1)).blur_radius(px(3.)),
                BoxShadow::new(px(0.), px(1.), c_rgba(0, 0, 0, 0.1))
                    .blur_radius(px(2.))
                    .spread_radius(px(-1.)),
            ]) // Tailwind v4 `shadow-sm` (same values as the toggle knob shadow)
    } else {
        pill.bg(theme.bg_control)
            .text_color(theme.label_secondary)
            .hover(|s| s.text_color(theme.label_primary))
    };

    // SVG icons keep their own text_color; pick the pill's effective label color.
    let icon_color = if selected {
        c_hex(0xffffff)
    } else {
        theme.label_secondary
    };
    let mut pill = pill.child(icon_svg(icon_name, px(12.), icon_color)); // w-3

    if let Some(max_w) = label_max_w {
        pill = pill.child(
            div()
                .max_w(max_w)
                .min_w(px(0.))
                .truncate()
                .child(label.into()),
        );
    } else {
        pill = pill.child(label.into());
    }

    if let Some((count, badge_bg)) = badge.filter(|(count, _)| *count > 0) {
        pill = pill.child(
            div()
                .px(px(4.)) // px-1
                .rounded(px(4.)) // rounded
                .bg(badge_bg)
                .font_family(mono_font()) // font-mono; CSS `tabular-nums` unavailable
                .text_size(px(10.)) // text-[10px]
                .child(count.to_string()),
        );
    }

    pill
}

/// The filter + segmented-tab row (TSX lines 196-227) on the popover body
/// background, plus the "Clear Completed" text button.
fn render_filter_row(
    theme: &BibuTheme,
    props: &DownloadsPopoverProps<'_>,
    active_peer: Option<&RemotePeer>,
) -> Div {
    let mut tabs = segmented_bar(theme);
    for tab in [
        DownloadsTab::All,
        DownloadsTab::Active,
        DownloadsTab::Completed,
    ] {
        let on_select_tab = props.on_select_tab.clone();
        tabs = tabs.child(
            segmented_item(
                theme,
                format!("downloads-tab-{}", tab.as_str()),
                tab.label(),
                props.tab == tab,
            )
            .py(px(2.)) // py-0.5 override (TSX line 210)
            .text_size(px(11.)) // text-[11px] override
            .on_click(move |_, window, cx| on_select_tab(tab, window, cx)),
        );
    }

    let on_clear_completed = props.on_clear_completed.clone();
    let peer_id = active_peer.map(|peer| peer.node_id.clone());
    // Plain text button (no apple-btn-ghost chrome in the TSX). The label is
    // "Clear Completed" per the port spec (TSX says "Clear History").
    let clear = div()
        .id("downloads-clear-completed")
        .flex()
        .items_center()
        .gap(px(4.)) // gap-1
        .text_size(px(11.)) // text-[11px], inherited from the row in the TSX
        .text_color(theme.label_secondary)
        .cursor_pointer()
        .hover(|s| s.text_color(theme.label_primary))
        .child(icon_svg("trash-2", px(12.), theme.label_secondary)) // w-3; icon does not recolor on hover
        .child("Clear Completed")
        .on_click(move |_, window, cx| on_clear_completed(peer_id.clone(), window, cx));

    div()
        .p(px(12.)) // p-3
        .border_b_1()
        .border_color(theme.border_hairline)
        .bg(theme.bg_popover_body)
        .flex_col()
        .gap(px(10.)) // space-y-2.5
        .child(styled_input(props.filter, theme).w_full())
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(tabs)
                .child(clear),
        )
}

/// One download job row (TSX lines 237-406): kind icon + title/meta on the
/// left, action cluster on the right, progress bar and error box below.
fn render_job_row(
    theme: &BibuTheme,
    props: &DownloadsPopoverProps<'_>,
    active_peer: Option<&RemotePeer>,
    job: &DownloadJobState,
) -> Div {
    let is_model = job.kind == JobKind::Model;
    let is_active = job.status.is_active(); // TSX isActiveStatus (excludes paused)
    let is_paused = job.status == JobStatus::Paused;
    let is_completed = job.status == JobStatus::Completed;
    let is_failed = job.status == JobStatus::Failed;

    let mut row = div()
        .px(px(16.))
        .py(px(12.)) // px-4 py-3
        .hover(|s| s.bg(theme.bg_control));

    // --- Top row: kind icon + title/meta block + action cluster -------------
    let mut top = div().flex().items_start().justify_between().gap(px(8.)); // gap-2

    // Cpu/HardDriveDownload → download (allowed icon set); the capitalized kind
    // label carries the distinction between model and runtime jobs.
    let mut info = div()
        .flex()
        .items_start()
        .gap(px(10.)) // gap-2.5
        .min_w(px(0.)); // min-w-0
    info = info.child(
        div()
            .mt(px(2.)) // mt-0.5
            .flex_shrink_0()
            .child(icon_svg("download", px(16.), theme.accent_text)), // w-4 h-4
    );

    let mut text_block = div().min_w(px(0.)); // min-w-0
    text_block = text_block.child(
        div()
            .text_size(px(12.)) // text-[12px]
            .font_weight(FontWeight::MEDIUM)
            .text_color(theme.label_primary)
            .truncate()
            .child(job.title.clone()),
    );

    let mut meta = div()
        .flex()
        .items_center()
        .gap(px(6.)) // gap-1.5
        .mt(px(2.)) // mt-0.5
        .text_size(px(11.)) // text-[11px]
        .text_color(theme.label_secondary); // tabular-nums unavailable — mono context omitted here
    meta = meta
        .child(kind_label(job.kind)) // capitalize
        .child("•")
        .child(format_bytes(job.total_bytes));
    if is_completed {
        meta = meta.child(icon_svg("check-circle-2", px(14.), theme.signal_green)); // w-3.5
    }
    if is_failed {
        meta = meta.child(icon_svg("alert-triangle", px(14.), theme.signal_red)); // AlertCircle → alert-triangle
    }
    text_block = text_block.child(meta);

    if active_peer.is_some() {
        // Remote rows additionally show the peer-side destination (TSX 275-279).
        text_block = text_block.child(
            div()
                .mt(px(2.)) // mt-0.5
                .text_size(px(10.)) // text-[10px]
                .font_family(mono_font()) // font-mono
                .text_color(theme.label_tertiary)
                .truncate()
                .child(job.dest_dir.clone()),
        );
    }

    info = info.child(text_block);
    top = top.child(info);

    let mut actions = div()
        .flex()
        .items_center()
        .gap(px(4.)) // gap-1
        .flex_shrink_0(); // shrink-0

    if is_active && is_model {
        let on_pause = props.on_pause.clone();
        let peer_id = active_peer.map(|peer| peer.node_id.clone());
        let job_id = job.id.clone();
        actions = actions.child(
            btn_ghost(theme, format!("downloads-job-{}-pause", job.id))
                .w(px(28.))
                .h(px(28.)) // w-7 h-7
                .child(icon_svg("pause", px(14.), theme.label_secondary)) // w-3.5
                .on_click(move |_, window, cx| {
                    on_pause(peer_id.clone(), job_id.clone(), window, cx)
                }),
        );
    }
    if (is_paused || is_failed) && is_model {
        // RotateCcw → play; the TSX paints this button in accent-text.
        let on_resume = props.on_resume.clone();
        let peer_id = active_peer.map(|peer| peer.node_id.clone());
        let job_id = job.id.clone();
        actions = actions.child(
            btn_ghost(theme, format!("downloads-job-{}-resume", job.id))
                .w(px(28.))
                .h(px(28.)) // w-7 h-7
                .child(icon_svg("play", px(14.), theme.accent_text)) // w-3.5
                .on_click(move |_, window, cx| {
                    on_resume(peer_id.clone(), job_id.clone(), window, cx)
                }),
        );
    }
    if is_active && is_model {
        let on_cancel = props.on_cancel.clone();
        let peer_id = active_peer.map(|peer| peer.node_id.clone());
        let job_id = job.id.clone();
        actions = actions.child(
            btn_ghost(theme, format!("downloads-job-{}-cancel", job.id))
                .w(px(28.))
                .h(px(28.)) // w-7 h-7
                .child(icon_svg("x", px(14.), theme.signal_red)) // w-3.5
                .on_click(move |_, window, cx| {
                    on_cancel(peer_id.clone(), job_id.clone(), window, cx)
                }),
        );
    }
    if is_completed && is_model {
        // Completed: refresh peers (remote) or scan the library (local), then
        // close the sheet (TSX lines 342-359).
        let on_refresh_peers = props.on_refresh_peers.clone();
        let on_model_ready_scan = props.on_model_ready_scan.clone();
        let on_close = props.on_close.clone();
        let remote = active_peer.is_some();
        actions = actions.child(
            btn_ghost(theme, format!("downloads-job-{}-open", job.id))
                .w(px(28.))
                .h(px(28.)) // w-7 h-7
                .child(icon_svg("play", px(14.), theme.signal_green)) // w-3.5
                .on_click(move |_, window, cx| {
                    if remote {
                        on_refresh_peers(window, cx);
                    } else {
                        on_model_ready_scan(window, cx);
                    }
                    on_close(window, cx);
                }),
        );
    }
    if active_peer.is_none() {
        // Open Folder — local only (TSX lines 360-370), any kind/status.
        let dest_dir = job.dest_dir.clone();
        actions = actions.child(
            btn_ghost(theme, format!("downloads-job-{}-folder", job.id))
                .w(px(28.))
                .h(px(28.)) // w-7 h-7
                .child(icon_svg("folder-open", px(14.), theme.label_secondary)) // w-3.5
                .on_click(move |_, _, _| reveal_folder(&dest_dir)),
        );
    }

    top = top.child(actions);
    row = row.child(top);

    // --- Progress section (TSX lines 374-397), active or paused --------------
    if is_active || is_paused {
        let pct = progress_percent(job);
        let bar_color = if is_paused {
            theme.signal_amber_fill
        } else {
            theme.accent
        };
        let mut progress = div()
            .mt(px(8.)) // mt-2
            .flex_col()
            .gap(px(4.)); // space-y-1
        progress = progress.child(progress_bar(theme, (pct / 100.0) as f32, bar_color));

        let current = job
            .current_file
            .clone()
            .unwrap_or_else(|| job.status.as_str().to_string());
        let detail = if job.speed_bytes_per_sec > 0.0 {
            format!(
                "{pct:.1}% · {} · ETA {}",
                format_speed(job.speed_bytes_per_sec),
                format_eta(job.eta_seconds)
            )
        } else {
            format!("{pct:.1}%")
        };
        progress = progress.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .text_size(px(10.)) // text-[10px]
                .font_family(mono_font()) // font-mono; tabular-nums unavailable
                .text_color(theme.label_tertiary)
                .child(
                    div()
                        .max_w(px(210.))
                        .min_w(px(0.))
                        .truncate()
                        .child(current),
                ) // truncate max-w-[210px]
                .child(detail),
        );
        row = row.child(progress);
    }

    // --- Error box (TSX lines 399-403) ----------------------------------------
    if let Some(error) = &job.error {
        row = row.child(
            div()
                .mt(px(6.)) // mt-1.5
                .text_size(px(11.)) // text-[11px]
                .text_color(theme.signal_red)
                .bg(theme.signal_red_soft)
                .border_1()
                .border_color(theme.signal_red_border)
                .rounded(px(8.)) // rounded-lg
                .px(px(10.)) // px-2.5
                .py(px(6.)) // py-1.5
                .child(error.clone()),
        );
    }

    row
}

/// The empty-state message (TSX lines 230-235).
fn empty_state(theme: &BibuTheme, active_peer: Option<&RemotePeer>) -> Div {
    let message = match active_peer {
        Some(peer) => format!(
            "No downloads on {} yet. Select it as target in Runtime Manager or Model Search.",
            peer.device_name
        ),
        None => {
            "No downloads yet. Search HuggingFace GGUFs or install a llama.cpp runtime release."
                .to_string()
        }
    };
    div()
        .py(px(48.))
        .px(px(16.)) // py-12 px-4
        .text_center()
        .text_size(px(12.)) // text-[12px]
        .text_color(theme.label_tertiary)
        .child(message)
}

/// The sheet footer (TSX lines 410-425): remote target line for a peer, else an
/// "Open Models Directory" text button revealing `models_dir`.
fn render_footer(
    theme: &BibuTheme,
    props: &DownloadsPopoverProps<'_>,
    active_peer: Option<&RemotePeer>,
) -> Div {
    let mut footer = div()
        .px(px(16.))
        .py(px(10.)) // px-4 py-2.5
        .border_t_1()
        .border_color(theme.border_hairline)
        .bg(theme.bg_surface_inset)
        .flex()
        .items_center()
        .justify_end();

    if let Some(peer) = active_peer {
        footer = footer.child(
            div()
                .text_size(px(11.)) // text-[11px]
                .font_family(mono_font()) // font-mono
                .text_color(theme.label_tertiary)
                .truncate()
                .child(format!(
                    "Remote target: {} ({})",
                    peer.device_name, peer.tailscale_ip
                )),
        );
    } else {
        let models_dir = props.models_dir.to_string();
        footer = footer.child(
            div()
                .id("downloads-open-models-dir")
                .flex()
                .items_center()
                .gap(px(6.)) // gap-1.5
                .text_size(px(12.)) // text-[12px]
                .text_color(theme.label_secondary)
                .cursor_pointer()
                .hover(|s| s.text_color(theme.label_primary))
                .child("Open Models Directory")
                .child(icon_svg("folder-open", px(14.), theme.label_secondary)) // w-3.5; icon does not recolor on hover
                .on_click(move |_, _, _| reveal_folder(&models_dir)),
        );
    }

    footer
}

/// Capitalized `job.kind` (CSS `capitalize` has no gpui 0.3 equivalent).
fn kind_label(kind: JobKind) -> &'static str {
    match kind {
        JobKind::Model => "Model",
        JobKind::Runtime => "Runtime",
    }
}

/// TSX lines 238-243: downloaded/total clamped to 100; completed jobs without
/// a known total read as 100%; everything else starts at 0%.
fn progress_percent(job: &DownloadJobState) -> f64 {
    if job.total_bytes > 0 {
        (job.downloaded_bytes as f64 / job.total_bytes as f64 * 100.0).min(100.0)
    } else if job.status == JobStatus::Completed {
        100.0
    } else {
        0.0
    }
}

/// Fire-and-forget folder reveal, mirroring the TSX inline
/// `api.revealInExplorer(...)` calls (the web UI ignores failures).
fn reveal_folder(path: &str) {
    if let Err(err) = reveal_in_explorer(path.to_string()) {
        tracing::warn!("failed to reveal {path}: {err}");
    }
}
