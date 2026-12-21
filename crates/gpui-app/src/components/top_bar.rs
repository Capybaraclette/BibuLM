//! 1:1 port of the `TopBar` component from `ui/src/components/TopBar.tsx`,
//! styled through [`BibuTheme`].
//!
//! The web bar is a 52px glass toolbar with a three-zone layout (leading
//! identity, centered Spotlight-style model pill + quick-load popover, trailing
//! link/downloads/inspector/window controls). This port is a pure,
//! callback-driven view builder: the host view owns all state (open/closed
//! toggles, focus, maximized) and supplies it through [`TopBarProps`]; the
//! quick-load search field lives in [`QuickLoadDropdown`] as an
//! [`Entity<InputState>`] the host constructs once and observes.
//!
//! gpui 0.3 gaps (consistent with [`crate::components::primitives`] conventions):
//! - `.apple-glass` has no backdrop blur; only its background/border colors apply.
//! - CSS `grid-cols-[1fr_auto_1fr]` has no gpui equivalent: the leading and
//!   trailing zones use `flex_grow(1.0)` so free space is split evenly, but each
//!   zone keeps its own content width, so the center pill stays centered only
//!   when both side contents happen to match (CSS grid guarantees exact
//!   centering). Exact centering would need absolute positioning with a measured
//!   center width, which isn't available at build time.
//! - No `z-index`: gpui paints siblings in tree order, so the popover (a later
//!   sibling of the pill) paints above it; the header's own `z-30` against other
//!   app content is unverified (components are not wired into a view yet).
//! - The popover's `-translate-x-1/2` centering is approximated with a negative
//!   left margin of half its width; whether gpui honors negative margins at
//!   runtime is unverified.
//! - `max-w-[92vw]` has no viewport-unit equivalent in gpui 0.3; the popover
//!   keeps its fixed 560px width.
//! - No `stopPropagation`: clicking the nested Eject button inside a "Currently
//!   Loaded" row may also fire the row's select handler if gpui bubbles clicks
//!   to ancestor interactive elements (the web UI prevents this with
//!   `e.stopPropagation()`).
//! - SVG icons keep their own color: hover recolors never reach them. Icons
//!   whose color depends on state (link pill, downloads/inspector active states)
//!   are painted with the correct color at build time since the state is known.
//! - No animations: the loading spinner (`animate-spin`) and the amber link dot
//!   (`animate-pulse`) render statically.
//! - `select-none`, `title`/`aria-label` tooltips, `tracking-*` letter spacing,
//!   `tabular-nums`, and the responsive `hidden sm:inline-block` on the version
//!   label (always shown here) have no equivalents and are skipped.
//! - The quick-load search field uses gpui-component's [`Input`], which renders
//!   with themed chrome; the web input is bare/transparent and gpui-component
//!   1.0 exposes no background override.
//! - The TSX closes the popover on outside clicks (a document-level mousedown
//!   listener) and calls `setQuickLoadOpen(false)` from every selection callback.
//!   Neither has a gpui equivalent here: the host owns `quick_load_open` and
//!   should clear it inside the corresponding callback (see [`TopBarProps`])
//!   and provide its own outside-click dismissal.
//! - The bar declares [`WindowControlArea::Drag`] for the web bar's drag region;
//!   gpui dispatches clicks to interactive children before window dragging, but
//!   that runtime behavior is unverified here.
//! - CSS `text-transform: uppercase` on section labels is unavailable, so the
//!   already-uppercase text is passed per the [`section_label`] convention.

use std::sync::Arc;

use bibulm_link::types::{LinkConnectionState, LinkStatus, RemoteModelSummary, RemotePeer};
use bibulm_models::downloader::DownloadJobState;
use bibulm_models::library::LocalModelEntry;
use bibulm_runtime::supervisor::LoadedModelInfo;
use gpui::prelude::*;
use gpui::{
    App, BoxShadow, DefiniteLength, Div, ElementId, Entity, FontWeight, InteractiveElement,
    IntoElement, Length, ParentElement, SharedString, Stateful, StatefulInteractiveElement, Styled,
    Svg, Window, WindowControlArea, div, px,
};
use gpui_component::InteractiveElementExt;
use gpui_component::input::{Input, InputState};

use crate::components::placement_badge::placement_badge;
use crate::components::primitives::{
    badge, badge_accent, badge_purple, bibulm_logo, btn_ghost, icon_svg, kbd_pill, popover_shadow,
    section_label, status_dot,
};
use crate::components::title_bar::{WindowAction, window_controls};
use crate::format::{format_bytes, format_mib};
use crate::theme::{BibuTheme, c_hex, c_rgba};

/// The web UI's `ActiveRemoteModel` (`{ peer, model, qualifiedId }`). No Rust
/// equivalent exists in the workspace, so this port defines one; [`Self::qualified_id`]
/// mirrors the TSX `${peer.slug}/${model.id}` selection identity.
#[derive(Debug, Clone)]
pub struct ActiveRemoteModel {
    pub peer: RemotePeer,
    pub model: RemoteModelSummary,
}

impl ActiveRemoteModel {
    /// `${peer.slug}/${model.id}` — the TSX `qualifiedId` used to mark the
    /// selected remote entry.
    pub fn qualified_id(&self) -> String {
        format!("{}/{}", self.peer.slug, self.model.id)
    }
}

/// Callback for remote model actions carrying owned `(peer, model)` payloads
/// (all three types derive `Clone`). The TSX signatures are
/// `(peer: RemotePeer, model: RemoteModelSummary) => void`.
pub type RemoteModelAction = Arc<dyn Fn(RemotePeer, RemoteModelSummary, &mut Window, &mut App)>;

/// Callback for local model actions keyed by model id (TSX `onSelectActiveModel`
/// and `onUnloadModel`).
pub type ModelIdAction = Arc<dyn Fn(String, &mut Window, &mut App)>;

/// Callback for local library models carrying an owned entry (TSX
/// `onConfigureModel`).
pub type LocalModelAction = Arc<dyn Fn(LocalModelEntry, &mut Window, &mut App)>;

/// Everything the web `TopBar` receives as props, plus the window-control state
/// TitleBar.tsx tracks itself (focus/maximized) and this port takes as inputs.
///
/// UI toggles are no-arg actions because the host owns the state and flips it
/// (mirroring `setSidebarCollapsed(!v)` & co.); model actions carry owned
/// payloads because `'static` closures cannot borrow from the render tree.
pub struct TopBarProps<'a> {
    /// `appVersion?` — rendered as `v{version}` when present.
    pub app_version: Option<&'static str>,
    /// `loadedModels`
    pub loaded_models: &'a [LoadedModelInfo],
    /// `activeModelId` (`null` → `None`)
    pub active_model_id: Option<&'a str>,
    /// `activeRemoteModel`
    pub active_remote_model: Option<&'a ActiveRemoteModel>,
    /// `localModels`
    pub local_models: &'a [LocalModelEntry],
    /// `linkStatus` (`null` → `None`; state defaults to `Disconnected`)
    pub link_status: Option<&'a LinkStatus>,
    /// `linkPeers`
    pub link_peers: &'a [RemotePeer],
    /// `downloads`
    pub downloads: &'a [DownloadJobState],
    /// `remoteActiveDownloadsCount` (defaults to 0 in the TSX)
    pub remote_active_downloads_count: usize,
    /// `isLoadingModel`
    pub is_loading_model: bool,
    /// `quickLoadOpen`
    #[allow(dead_code)]
    pub quick_load_open: bool,
    /// `downloadsOpen`
    pub downloads_open: bool,
    /// `sidebarCollapsed`
    #[allow(dead_code)]
    pub sidebar_collapsed: bool,
    /// `inspectorOpen`
    pub inspector_open: bool,
    /// `canReloadLast`
    pub can_reload_last: bool,

    /// `setSidebarCollapsed(!sidebarCollapsed)` — host flips its own state.
    pub on_toggle_sidebar: WindowAction,
    /// `setDownloadsOpen(!downloadsOpen)`
    pub on_toggle_downloads: WindowAction,
    /// `setInspectorOpen(!inspectorOpen)`
    pub on_toggle_inspector: WindowAction,
    /// `setQuickLoadOpen(!quickLoadOpen)` — the host should also call
    /// [`QuickLoadDropdown::focus_search`] when opening and
    /// [`QuickLoadDropdown::clear_filter`] when closing (TSX effects).
    pub on_toggle_quick_load: WindowAction,
    /// `onOpenLinkTab` — the host should also clear `quick_load_open` when this
    /// is invoked from the popover's "Manage Link" button.
    pub on_open_link_tab: WindowAction,
    /// `onReloadLast`
    pub on_reload_last: WindowAction,

    /// `onSelectActiveModel(modelId)` — host clears `quick_load_open`.
    pub on_select_active_model: ModelIdAction,
    /// `onUnloadModel(modelId)`
    pub on_unload_model: ModelIdAction,
    /// `onConfigureModel(model)` — host clears `quick_load_open`.
    pub on_configure_model: LocalModelAction,
    /// `onSelectRemoteModel(peer, model)` — host clears `quick_load_open`.
    pub on_select_remote_model: RemoteModelAction,
    /// `onRemoteLoadModel(peer, model)` — host clears `quick_load_open`.
    pub on_remote_load_model: RemoteModelAction,
    /// `onConfigureRemoteModel(peer, model)` — host clears `quick_load_open`.
    pub on_configure_remote_model: RemoteModelAction,
    /// `onRemoteUnloadModel(peer, model)` — popover row eject does NOT close
    /// the dropdown (faithful to the TSX).
    pub on_remote_unload_model: RemoteModelAction,

    /// Window-control state (TitleBar.tsx tracks focus/maximized via Tauri
    /// events; here the host supplies them).
    pub window_focused: bool,
    pub window_maximized: bool,
    pub on_minimize: WindowAction,
    pub on_toggle_maximize: WindowAction,
    pub on_close: WindowAction,
}

/// State for the Spotlight-style quick-load popover: the search field entity
/// plus helpers mirroring the TSX effects (focus the input on open, clear the
/// filter on close).
///
/// The host view constructs this once (at app level — [`InputState::new`] needs
/// `&mut App`) and must observe the search entity so the filtered list re-renders
/// as the user types:
///
/// ```no_run
/// cx.observe(&dropdown.search, |_, _, cx| cx.notify());
/// ```
pub struct QuickLoadDropdown {
    /// The search field (`filter` state in the TSX).
    pub search: Entity<InputState>,
}

impl QuickLoadDropdown {
    /// Construct at app level. Mirrors `useState('')` — starts empty.
    pub fn new(window: &mut Window, cx: &mut App) -> Self {
        let search = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Search local or remote Link models…")
        });
        Self { search }
    }

    /// The trimmed, lowercased filter (`q` in the TSX).
    pub fn query(&self, cx: &App) -> String {
        self.search.read(cx).value().trim().to_lowercase()
    }

    /// Mirrors the web UI's open effect: focus the search field.
    pub fn focus_search(&self, window: &mut Window, cx: &mut App) {
        self.search.update(cx, |state, cx| state.focus(window, cx));
    }

    /// Mirrors the web UI's close effect: clear the filter.
    pub fn clear_filter(&self, window: &mut Window, cx: &mut App) {
        self.search.update(cx, |state, cx| {
            state.set_value(SharedString::from(""), window, cx);
        });
    }

    /// The filtered local library entries (TSX `filteredLocals`): match against
    /// display name, id, architecture, and quantization.
    pub fn filtered_locals<'a>(
        &self,
        local_models: &'a [LocalModelEntry],
        cx: &App,
    ) -> Vec<&'a LocalModelEntry> {
        let q = self.query(cx);
        local_models
            .iter()
            .filter(|m| {
                if q.is_empty() {
                    return true;
                }
                m.display_name.to_lowercase().contains(&q)
                    || m.id.to_lowercase().contains(&q)
                    || m.architecture
                        .as_deref()
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(&q)
                    || m.quantization
                        .as_deref()
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(&q)
            })
            .collect()
    }
}

/// Per-render derived state, computed once in [`render_top_bar`] and shared by
/// the zone builders.
struct Derived<'a> {
    active_loaded: Option<&'a LoadedModelInfo>,
    filtered_locals: Vec<&'a LocalModelEntry>,
    remote_entries: Vec<(&'a RemotePeer, &'a RemoteModelSummary)>,
    online_peers_count: usize,
    link_active: bool,
    link_amber: bool,
    total_active_downloads: usize,
}

/// Render the top bar. `cx` reads the search entity; the host should observe
/// [`QuickLoadDropdown::search`] (see its docs) so typing re-renders the list.
///
/// The quick-load popover itself should be rendered at the root overlay layer
/// via [`render_quick_load_overlay`] so it is never clipped or painted behind
/// workspace views.
pub fn render_top_bar(
    theme: &BibuTheme,
    props: &TopBarProps<'_>,
    dropdown: &QuickLoadDropdown,
    cx: &App,
) -> impl IntoElement {
    let derived = compute_derived(props, dropdown, cx);

    // Header (TSX lines 173-177): h-[52px] shrink-0 apple-glass border-b.
    // IMPORTANT: Keep `WindowControlArea::Drag` ONLY on the empty flexible
    // spacers between zones — putting it on the parent header causes Windows
    // WM_NCHITTEST (HTCAPTION) to swallow clicks on every toolbar button!
    let on_dbl_left = props.on_toggle_maximize.clone();
    let on_dbl_right = props.on_toggle_maximize.clone();
    div()
        .id("topbar")
        .h(px(52.))
        .flex_shrink_0()
        .bg(theme.bg_glass)
        .border_b_1()
        .border_color(theme.glass_border)
        .flex()
        .items_center()
        .gap(px(12.)) // gap-3
        .px(px(12.)) // px-3
        .child(render_leading_zone(theme, props))
        .child(
            div()
                .id("topbar-drag-left")
                .flex_1()
                .h_full()
                .window_control_area(WindowControlArea::Drag)
                .on_double_click(move |_, window, cx| on_dbl_left(window, cx)),
        )
        .child(render_center_zone(theme, props, dropdown, &derived))
        .child(
            div()
                .id("topbar-drag-right")
                .flex_1()
                .h_full()
                .window_control_area(WindowControlArea::Drag)
                .on_double_click(move |_, window, cx| on_dbl_right(window, cx)),
        )
        .child(render_trailing_zone(theme, props, &derived))
}

/// Render the floating Quick-Load popover at the root overlay layer above a
/// transparent click-to-close backdrop.
pub fn render_quick_load_overlay(
    theme: &BibuTheme,
    props: &TopBarProps<'_>,
    dropdown: &QuickLoadDropdown,
    cx: &App,
) -> Div {
    let derived = compute_derived(props, dropdown, cx);
    let on_dismiss = props.on_toggle_quick_load.clone();
    div()
        .absolute()
        .inset_0()
        .child(
            div()
                .id("topbar-quickload-backdrop")
                .absolute()
                .inset_0()
                .occlude()
                .on_click(move |_, window, cx| on_dismiss(window, cx)),
        )
        .child(render_quick_load_popover(theme, props, dropdown, &derived))
}

fn compute_derived<'a>(
    props: &'a TopBarProps<'_>,
    dropdown: &QuickLoadDropdown,
    cx: &App,
) -> Derived<'a> {
    let q = dropdown.query(cx);

    // activeLoaded (TSX lines 100-102): remote selection suppresses the local
    // pill; otherwise find(activeModelId) ?? first loaded.
    let active_loaded = if props.active_remote_model.is_some() {
        None
    } else {
        props
            .loaded_models
            .iter()
            .find(|m| props.active_model_id.is_some_and(|id| id == m.model_id))
            .or_else(|| props.loaded_models.first())
    };

    // activeDownloads filters downloading/queued/verifying == JobStatus::is_active.
    let total_active_downloads = props
        .downloads
        .iter()
        .filter(|d| d.status.is_active())
        .count()
        + props.remote_active_downloads_count;

    let filtered_locals = dropdown.filtered_locals(props.local_models, cx);

    // exposingPeers: online && expose_local_models; loaded models always match,
    // available models only when allow_remote_load (TSX lines 139-166).
    let mut remote_entries: Vec<(&RemotePeer, &RemoteModelSummary)> = Vec::new();
    for peer in props
        .link_peers
        .iter()
        .filter(|p| p.online && p.expose_local_models)
    {
        for m in &peer.loaded_models {
            if remote_matches(&q, peer, m) {
                remote_entries.push((peer, m));
            }
        }
        if peer.allow_remote_load {
            for m in &peer.available_models {
                if remote_matches(&q, peer, m) {
                    remote_entries.push((peer, m));
                }
            }
        }
    }

    let link_state = props.link_status.map(|s| s.state).unwrap_or_default();
    let online_peers_count = props.link_peers.iter().filter(|p| p.online).count();
    let link_active = link_state == LinkConnectionState::Connected || online_peers_count > 0;
    let link_amber = matches!(
        link_state,
        LinkConnectionState::NeedsLogin
            | LinkConnectionState::Connecting
            | LinkConnectionState::Starting
    );

    Derived {
        active_loaded,
        filtered_locals,
        remote_entries,
        online_peers_count,
        link_active,
        link_amber,
        total_active_downloads,
    }
}

/// Remote entry match (TSX lines 143-149/155-161): display name, model id, or
/// the peer's device name / slug.
fn remote_matches(q: &str, peer: &RemotePeer, model: &RemoteModelSummary) -> bool {
    q.is_empty()
        || model.display_name.to_lowercase().contains(q)
        || model.id.to_lowercase().contains(q)
        || peer.device_name.to_lowercase().contains(q)
        || peer.slug.to_lowercase().contains(q)
}

/// The leading zone (TSX lines 180-206): sidebar toggle + app identity.
fn render_leading_zone(theme: &BibuTheme, props: &TopBarProps<'_>) -> Div {
    let on_toggle_sidebar = props.on_toggle_sidebar.clone();
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap(px(10.)) // gap-2.5
        .min_w(px(0.)) // min-w-0
        .child(
            btn_ghost(theme, "topbar-toggle-sidebar")
                .w(px(32.))
                .h(px(32.)) // w-8 h-8
                .child(icon_svg("panel-left", px(16.), theme.label_secondary))
                .on_click(move |_, window, cx| on_toggle_sidebar(window, cx)),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.)) // gap-2
                .min_w(px(0.)) // min-w-0
                .pr(px(4.)) // pr-1
                .child(bibulm_logo(px(20.))) // w-5 h-5
                .child(
                    div()
                        .text_size(px(13.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.label_primary)
                        .truncate()
                        .child("BibuLM"),
                )
                .when_some(props.app_version, |row, version| {
                    row.child(
                        div()
                            .text_size(px(11.))
                            .font_family(mono_font())
                            .text_color(theme.label_tertiary)
                            .child(SharedString::from(format!("v{version}"))),
                    )
                }),
        )
}

/// The center zone (TSX lines 209-577): model pill, action buttons, and the
/// quick-load popover.
fn render_center_zone(
    theme: &BibuTheme,
    props: &TopBarProps<'_>,
    dropdown: &QuickLoadDropdown,
    derived: &Derived<'_>,
) -> Div {
    let mut zone = div()
        .relative() // anchor for the popover and the action buttons
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.)); // gap-1.5

    // --- Model pill (TSX lines 215-258) ------------------------------------
    let on_toggle_quick_load = props.on_toggle_quick_load.clone();
    let pill = div()
        .id("topbar-pill")
        .h(px(32.)) // h-8
        .min_w(px(320.))
        .max_w(px(540.))
        .px(px(12.)) // px-3
        .rounded(px(10.)) // rounded-[10px]
        .bg(theme.bg_control)
        .border_1()
        .border_color(theme.border_hairline)
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.)) // gap-3
        .text_size(px(12.)) // text-[12px]
        .cursor_pointer()
        .hover(|s| s.bg(theme.bg_control_hover))
        .on_click(move |_, window, cx| on_toggle_quick_load(window, cx));

    // Pill content order mirrors the TSX chain: loading → remote → loaded →
    // placeholder (mutually exclusive branches).
    let mut pill_left = div().flex().items_center().gap(px(8.)).min_w(px(0.));
    if props.is_loading_model {
        pill_left = pill_left
            .child(icon_svg("loader-2", px(14.), theme.accent)) // w-3.5; animate-spin static
            .child(
                div()
                    .text_color(theme.accent_text)
                    .font_weight(FontWeight::MEDIUM)
                    .truncate()
                    .child("Loading llama-server…"),
            );
    } else if let Some(remote) = props.active_remote_model {
        pill_left = pill_left
            .child(status_dot(theme.accent, px(8.)).flex_shrink_0()) // w-2
            .child(
                div()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_primary)
                    .truncate()
                    .child(remote.model.display_name.clone()),
            )
            .child(badge_accent_mini_icon(
                theme,
                "link-2",
                &remote.peer.device_name,
            ));
    } else if let Some(loaded) = derived.active_loaded {
        pill_left = pill_left
            .child(status_dot(theme.signal_green_fill, px(8.)).flex_shrink_0()) // w-2
            .child(
                div()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_primary)
                    .truncate()
                    .child(loaded.display_name.clone()),
            )
            .child(placement_badge(theme, loaded.placement_status, true));
    } else {
        pill_left = pill_left.child(
            div()
                .text_color(theme.label_tertiary)
                .truncate()
                .child("Select or load a model…"),
        );
    }

    let pill_right = div()
        .flex()
        .items_center()
        .gap(px(6.)) // gap-1.5
        .flex_shrink_0()
        .child(kbd_pill(theme, "⌃L"))
        .child(icon_svg("chevron-down", px(14.), theme.label_tertiary));

    zone = zone.child(pill.child(pill_left).child(pill_right));

    // --- Eject for the active local model (TSX lines 260-270) ---------------
    if let Some(loaded) = derived.active_loaded {
        let on_unload_model = props.on_unload_model.clone();
        let model_id = loaded.model_id.clone();
        zone = zone.child(eject_button(theme, "topbar-eject", move |window, cx| {
            on_unload_model(model_id.clone(), window, cx)
        }));
    }

    // --- Remote configure + eject (TSX lines 272-297) -----------------------
    if let Some(remote) = props.active_remote_model
        && remote.peer.allow_remote_load
    {
        let on_configure = props.on_configure_remote_model.clone();
        let on_unload = props.on_remote_unload_model.clone();
        let peer_c = remote.peer.clone();
        let model_c = remote.model.clone();
        let peer_e = remote.peer.clone();
        let model_e = remote.model.clone();
        zone = zone
            .child(configure_button(
                theme,
                "topbar-remote-configure",
                move |window, cx| on_configure(peer_c.clone(), model_c.clone(), window, cx),
            ))
            .child(eject_button(
                theme,
                "topbar-remote-eject",
                move |window, cx| on_unload(peer_e.clone(), model_e.clone(), window, cx),
            ));
    }

    // --- Reload-last button (TSX lines 299-309) ------------------------------
    if derived.active_loaded.is_none()
        && props.active_remote_model.is_none()
        && props.can_reload_last
        && !props.is_loading_model
    {
        let on_reload_last = props.on_reload_last.clone();
        zone = zone.child(
            primary_button(
                theme,
                "topbar-reload",
                "Reload",
                Some(icon_svg("rotate-ccw", px(14.), c_hex(0xffffff))),
            )
            .h(px(32.)) // h-8 override
            .on_click(move |_, window, cx| on_reload_last(window, cx)),
        );
    }

    // Quick-load popover is rendered at root overlay level via `render_quick_load_overlay`.
    let _ = (dropdown,);

    zone
}

/// The trailing zone (TSX lines 580-655): link status, downloads, inspector
/// toggle, divider, and window controls.
fn render_trailing_zone(theme: &BibuTheme, props: &TopBarProps<'_>, derived: &Derived<'_>) -> Div {
    // Link status pill (TSX lines 585-617). Colors per state; hover only in the
    // inactive state.
    let (pill_bg, pill_border, pill_text, dot_color) = if derived.link_active {
        (
            theme.signal_green_soft,
            theme.signal_green_border,
            theme.signal_green,
            theme.signal_green_fill,
        )
    } else if derived.link_amber {
        (
            theme.signal_amber_soft,
            theme.signal_amber_border,
            theme.signal_amber,
            theme.signal_amber_fill,
        )
    } else {
        (
            theme.bg_control,
            theme.border_hairline,
            theme.label_secondary,
            theme.label_quaternary,
        )
    };

    let on_open_link_tab = props.on_open_link_tab.clone();
    let mut link_pill = div()
        .id("topbar-link-status")
        .h(px(28.)) // h-7
        .px(px(10.)) // px-2.5
        .rounded(px(8.)) // rounded-lg
        .border_1()
        .border_color(pill_border)
        .bg(pill_bg)
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(pill_text)
        .flex()
        .items_center()
        .gap(px(6.)) // gap-1.5
        .cursor_pointer()
        .child(status_dot(dot_color, px(6.))) // w-1.5; animate-pulse skipped
        .child(icon_svg("link-2", px(14.), pill_text))
        .child("Link")
        .when(derived.link_active, |pill| {
            pill.child(
                div()
                    .font_family(mono_font())
                    .text_size(px(10.))
                    .opacity(0.9)
                    .child(SharedString::from(derived.online_peers_count.to_string())),
            )
        })
        .on_click(move |_, window, cx| on_open_link_tab(window, cx));

    if !derived.link_active && !derived.link_amber {
        link_pill =
            link_pill.hover(|s| s.text_color(theme.label_primary).bg(theme.bg_control_hover));
    }

    // Downloads button (TSX lines 619-636) with the active-count badge.
    let on_toggle_downloads = props.on_toggle_downloads.clone();
    let downloads_icon_color = if props.downloads_open {
        theme.accent_text
    } else {
        theme.label_secondary
    };
    let mut downloads_button = btn_ghost(theme, "topbar-downloads")
        .w(px(32.))
        .h(px(28.)) // w-8 h-7
        .relative() // anchor for the badge
        .child(icon_svg("download", px(16.), downloads_icon_color))
        .when(props.downloads_open, |b| {
            b.bg(theme.accent_soft)
                .border_1()
                .border_color(theme.accent_border)
                .text_color(theme.accent_text)
        });
    if derived.total_active_downloads > 0 {
        downloads_button = downloads_button.child(
            div()
                .absolute()
                .top(px(-2.))
                .right(px(-2.)) // -top-0.5 -right-0.5
                .min_w(px(16.))
                .h(px(16.)) // h-4
                .px(px(4.)) // px-1
                .rounded_full()
                .bg(theme.accent)
                .text_color(c_hex(0xffffff))
                .text_size(px(10.))
                .font_weight(FontWeight::BOLD)
                .flex()
                .items_center()
                .justify_center()
                .child(SharedString::from(
                    derived.total_active_downloads.to_string(),
                )),
        );
    }
    downloads_button =
        downloads_button.on_click(move |_, window, cx| on_toggle_downloads(window, cx));

    // Inspector toggle (TSX lines 638-650).
    let on_toggle_inspector = props.on_toggle_inspector.clone();
    let inspector_icon_color = if props.inspector_open {
        theme.accent_text
    } else {
        theme.label_secondary
    };
    let inspector_button = btn_ghost(theme, "topbar-toggle-inspector")
        .w(px(32.))
        .h(px(28.)) // w-8 h-7
        .child(icon_svg("panel-right", px(16.), inspector_icon_color))
        .when(props.inspector_open, |b| {
            b.bg(theme.accent_soft)
                .border_1()
                .border_color(theme.accent_border)
                .text_color(theme.accent_text)
        })
        .on_click(move |_, window, cx| on_toggle_inspector(window, cx));

    // Divider (TSX line 652).
    let divider = div()
        .w(px(1.)) // w-px
        .h(px(16.)) // h-4
        .bg(theme.border_hairline)
        .mx(px(4.)) // mx-1
        .flex_shrink_0();

    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_end()
        .gap(px(6.)) // gap-1.5
        .min_w(px(0.))
        .child(link_pill)
        .child(downloads_button)
        .child(inspector_button)
        .child(divider)
        .child(window_controls(
            theme,
            props.window_focused,
            props.window_maximized,
            props.on_minimize.clone(),
            props.on_toggle_maximize.clone(),
            props.on_close.clone(),
        ))
}

/// The Spotlight-style quick-load popover (TSX lines 312-576).
fn render_quick_load_popover(
    theme: &BibuTheme,
    props: &TopBarProps<'_>,
    dropdown: &QuickLoadDropdown,
    derived: &Derived<'_>,
) -> Div {
    let popover = div()
        .absolute()
        .top(px(56.)) // just below 52px TopBar
        .left(Length::Definite(DefiniteLength::Fraction(0.5))) // left-1/2
        .ml(px(-280.)) // -translate-x-1/2 approximation (half of 560px)
        .w(px(560.)) // w-[560px]
        .max_h(px(480.)) // max-h-[480px]
        .rounded(px(16.)) // rounded-2xl
        .occlude()
        .bg(theme.bg_surface_elevated)
        .border_1()
        .border_color(theme.border_strong)
        .shadow(popover_shadow(theme))
        .flex()
        .flex_col()
        .overflow_hidden();

    // Search header (TSX lines 317-326).
    let header = div()
        .px(px(14.)) // px-3.5
        .py(px(10.)) // py-2.5
        .border_b_1()
        .border_color(theme.border_hairline)
        .flex()
        .items_center()
        .gap(px(10.)) // gap-2.5
        .child(icon_svg("search", px(16.), theme.label_tertiary))
        .child(
            div()
                .flex_grow(1.0)
                .min_w(px(0.))
                .child(Input::new(&dropdown.search)),
        );

    // Body sections (TSX lines 328-574) with divide-y hairline separators:
    // border-top on every section after the first.
    let mut sections: Vec<Div> = Vec::new();
    if !props.loaded_models.is_empty() {
        sections.push(render_loaded_section(theme, props, derived));
    }
    if !derived.remote_entries.is_empty() {
        sections.push(render_remote_section(theme, props, derived));
    }
    sections.push(render_local_section(theme, props, derived));

    let mut body = div()
        .id("topbar-quickload-body")
        .overflow_y_scroll()
        .bg(theme.bg_popover_body)
        .flex_col();
    for (index, section) in sections.into_iter().enumerate() {
        let section = if index > 0 {
            section.border_t_1().border_color(theme.border_hairline)
        } else {
            section
        };
        body = body.child(section);
    }

    popover.child(header).child(body)
}

/// The "Currently Loaded" popover section (TSX lines 329-367): every loaded
/// model, selectable rows with an inline Eject button.
fn render_loaded_section(theme: &BibuTheme, props: &TopBarProps<'_>, derived: &Derived<'_>) -> Div {
    let mut section = div()
        .p(px(8.)) // p-2
        .child(
            div()
                .px(px(8.))
                .pb(px(4.)) // px-2 pb-1
                .child(section_label(
                    theme,
                    format!("CURRENTLY LOADED ({})", props.loaded_models.len()),
                )),
        );

    for m in props.loaded_models {
        let selected = props.active_remote_model.is_none()
            && derived
                .active_loaded
                .is_some_and(|a| a.model_id == m.model_id);

        let mut row = div()
            .id(format!("topbar-loaded-row-{id}", id = m.model_id))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.)) // gap-2
            .px(px(10.)) // px-2.5
            .py(px(8.)) // py-2
            .rounded(px(8.)) // rounded-lg
            .cursor_pointer();
        if selected {
            row = row
                .bg(theme.accent_soft)
                .border_1()
                .border_color(theme.accent_border);
        } else {
            row = row.hover(|s| s.bg(theme.bg_control));
        }

        let left = div()
            .flex()
            .items_center()
            .gap(px(8.)) // gap-2
            .min_w(px(0.)) // min-w-0
            .child(status_dot(theme.signal_green_fill, px(8.)).flex_shrink_0()) // w-2
            .child(
                div()
                    .text_size(px(12.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_primary)
                    .truncate()
                    .child(m.display_name.clone()),
            )
            .child(placement_badge(theme, m.placement_status, true));

        // Row click selects the model (TSX lines 342-345); the host clears
        // quick_load_open inside the callback. The nested Eject button relies on
        // stopPropagation in the web UI — see module docs for the gpui caveat.
        let on_select_active_model = props.on_select_active_model.clone();
        let model_id = m.model_id.clone();
        row =
            row.on_click(move |_, window, cx| on_select_active_model(model_id.clone(), window, cx));

        let on_unload_model = props.on_unload_model.clone();
        let eject_model_id = m.model_id.clone();
        let eject = div()
            .id(format!("topbar-loaded-eject-{eject_model_id}"))
            .text_size(px(11.))
            .px(px(8.)) // px-2
            .py(px(4.)) // py-1
            .rounded(px(6.)) // rounded-md
            .bg(theme.bg_control)
            .text_color(theme.label_secondary)
            .font_weight(FontWeight::MEDIUM)
            .cursor_pointer()
            .hover(|s| s.bg(theme.signal_red_soft).text_color(theme.signal_red))
            .child("Eject")
            .on_click(move |_, window, cx| on_unload_model(eject_model_id.clone(), window, cx));

        section = section.child(row.child(left).child(eject));
    }

    section
}

/// The "Remote Peers" popover section (TSX lines 370-506): Link models from
/// online peers exposing their library.
fn render_remote_section(theme: &BibuTheme, props: &TopBarProps<'_>, derived: &Derived<'_>) -> Div {
    let on_open_link_tab = props.on_open_link_tab.clone();
    let manage_link = div()
        .id("topbar-manage-link")
        .text_size(px(11.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.label_secondary)
        .cursor_pointer()
        .hover(|s| s.text_color(theme.label_primary))
        .child("Manage Link") // CSS normal-case: no uppercase transform here
        .on_click(move |_, window, cx| on_open_link_tab(window, cx));

    let header = div()
        .px(px(8.))
        .pb(px(4.)) // px-2 pb-1
        .flex()
        .items_center()
        .justify_between()
        .text_size(px(11.))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme.accent_text)
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(4.)) // gap-1
                .child(icon_svg("link-2", px(12.), theme.accent_text)) // w-3
                .child(SharedString::from(format!(
                    "REMOTE PEERS ({})",
                    derived.remote_entries.len()
                ))),
        )
        .child(manage_link);

    let mut section = div().p(px(8.)).child(header);

    for (peer, model) in &derived.remote_entries {
        let qualified_id = format!("{}/{}", peer.slug, model.id);
        // Element ids: format strings can't do field access, so bind once.
        let node_id = peer.node_id.as_str();
        let model_id = model.id.as_str();
        // Owned copies for the click closures: listeners must be 'static and
        // cannot borrow these entries from `derived`.
        let peer = (*peer).clone();
        let model = (*model).clone();
        let selected = props
            .active_remote_model
            .is_some_and(|r| r.qualified_id() == qualified_id);

        let mut row = div()
            .id(format!("topbar-remote-row-{node_id}-{model_id}"))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.)) // gap-2
            .px(px(10.)) // px-2.5
            .py(px(8.)) // py-2
            .rounded(px(8.)) // rounded-lg
            .cursor_pointer();
        if selected {
            row = row
                .bg(theme.accent_soft)
                .border_1()
                .border_color(theme.accent_border);
        } else {
            row = row.hover(|s| s.bg(theme.bg_control));
        }

        // Clickable info column: loaded models select, unloaded ones configure.
        let peer_c = peer.clone();
        let model_c = model.clone();
        let loaded = model.loaded;
        let on_select_remote_model = props.on_select_remote_model.clone();
        let on_configure_remote_model = props.on_configure_remote_model.clone();
        let mut info = div()
            .id(format!("topbar-remote-info-{node_id}-{model_id}"))
            .flex_col()
            .flex_1()
            .min_w(px(0.))
            .cursor_pointer()
            .on_click(move |_, window, cx| {
                if loaded {
                    on_select_remote_model(peer_c.clone(), model_c.clone(), window, cx);
                } else {
                    on_configure_remote_model(peer_c.clone(), model_c.clone(), window, cx);
                }
            });

        let mut info_row = div().flex().items_center().gap(px(8.)); // gap-2
        info_row = info_row
            .child(status_dot(dot_color_for(model.loaded, theme), px(8.)).flex_shrink_0()) // w-2
            .child(
                div()
                    .text_size(px(12.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.label_primary)
                    .truncate()
                    .child(model.display_name.clone()),
            )
            .child(mini_badge(badge_accent(theme, &peer.device_name)));
        if let Some(quantization) = &model.quantization {
            info_row = info_row
                .child(mini_badge(badge(theme, quantization.clone())).font_family(mono_font()));
        }

        let info_sub = div()
            .text_size(px(11.))
            .text_color(theme.label_tertiary)
            .flex()
            .items_center()
            .gap(px(8.)) // gap-2
            .mt(px(2.)) // mt-0.5
            .pl(px(16.)) // pl-4
            .child(if model.loaded {
                "Loaded remotely"
            } else {
                "Available on peer"
            })
            .child(SharedString::from(format!(
                "• VRAM {}/{}",
                format_mib(peer.vram_used_mib),
                format_mib(peer.vram_total_mib)
            )));

        info = info.child(info_row).child(info_sub);

        // Action column (TSX lines 438-501).
        let mut actions = div().flex().items_center().gap(px(4.)).flex_shrink_0(); // gap-1
        if model.loaded {
            let peer_u = peer.clone();
            let model_u = model.clone();
            let on_use = props.on_select_remote_model.clone();
            actions = actions.child(
                primary_button(
                    theme,
                    format!("topbar-remote-use-{node_id}-{model_id}"),
                    "Use",
                    Some(icon_svg("play", px(12.), c_hex(0xffffff))), // w-3
                )
                .h(px(28.)) // h-7
                .px(px(10.)) // px-2.5
                .on_click(move |_, window, cx| on_use(peer_u.clone(), model_u.clone(), window, cx)),
            );
            if peer.allow_remote_load {
                let peer_s = peer.clone();
                let model_s = model.clone();
                let peer_e = peer.clone();
                let model_e = model.clone();
                let on_configure = props.on_configure_remote_model.clone();
                let on_unload = props.on_remote_unload_model.clone();
                actions = actions
                    .child(
                        btn_ghost(
                            theme,
                            format!("topbar-remote-configure-{node_id}-{model_id}"),
                        )
                        .child(icon_svg("sliders", px(14.), theme.label_secondary)) // w-3.5
                        .on_click(move |_, window, cx| {
                            on_configure(peer_s.clone(), model_s.clone(), window, cx)
                        }),
                    )
                    .child(
                        btn_ghost(theme, format!("topbar-remote-eject-{node_id}-{model_id}"))
                            .child(icon_svg(
                                "arrow-up-from-line",
                                px(14.),
                                theme.label_secondary,
                            )) // w-3.5
                            // Faithful to the TSX: row eject does NOT close the popover.
                            .on_click(move |_, window, cx| {
                                on_unload(peer_e.clone(), model_e.clone(), window, cx)
                            }),
                    );
            }
        } else {
            let peer_l = peer.clone();
            let model_l = model.clone();
            let peer_q = peer.clone();
            let model_q = model.clone();
            let on_configure = props.on_configure_remote_model.clone();
            let on_load = props.on_remote_load_model.clone();
            actions = actions
                .child(
                    primary_button(
                        theme,
                        format!("topbar-remote-load-{node_id}-{model_id}"),
                        "Load",
                        Some(icon_svg("sliders", px(12.), c_hex(0xffffff))), // w-3
                    )
                    .h(px(28.)) // h-7
                    .px(px(10.)) // px-2.5
                    .on_click(move |_, window, cx| {
                        on_configure(peer_l.clone(), model_l.clone(), window, cx)
                    }),
                )
                .child(
                    btn_ghost(
                        theme,
                        format!("topbar-remote-quickload-{node_id}-{model_id}"),
                    )
                    .child(icon_svg("play", px(14.), theme.label_secondary)) // w-3.5
                    .on_click(move |_, window, cx| {
                        on_load(peer_q.clone(), model_q.clone(), window, cx)
                    }),
                );
        }

        section = section.child(row.child(info).child(actions));
    }

    section
}

/// The "Local Library" popover section (TSX lines 508-573): the filtered local
/// GGUF library with a Load button per row.
fn render_local_section(theme: &BibuTheme, props: &TopBarProps<'_>, derived: &Derived<'_>) -> Div {
    let mut section = div()
        .p(px(8.)) // p-2
        .child(
            div()
                .px(px(8.))
                .pb(px(4.)) // px-2 pb-1
                .child(section_label(
                    theme,
                    format!("LOCAL LIBRARY ({})", derived.filtered_locals.len()),
                )),
        );

    if derived.filtered_locals.is_empty() {
        section = section.child(
            div()
                .px(px(12.)) // px-3
                .py(px(24.)) // py-6
                .w_full()
                .flex()
                .justify_center()
                .text_size(px(12.))
                .text_color(theme.label_tertiary)
                .child("No local GGUF models found. Download models from Model Search or add a folder in Library."),
        );
        return section;
    }

    for m in &derived.filtered_locals {
        let model_id = m.id.as_str();
        // Owned copy for the click closures: listeners must be 'static and
        // cannot borrow from `derived`.
        let m = (*m).clone();
        let row = div()
            .id(format!("topbar-local-row-{model_id}"))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.)) // gap-2
            .px(px(10.)) // px-2.5
            .py(px(8.)) // py-2
            .rounded(px(8.)) // rounded-lg
            .hover(|s| s.bg(theme.bg_control));

        // Clickable info column (TSX lines 523-528): the host clears
        // quick_load_open inside on_configure_model.
        let model = m.clone();
        let on_configure_model = props.on_configure_model.clone();
        let mut info = div()
            .id(format!("topbar-local-info-{model_id}"))
            .flex_col()
            .flex_1()
            .min_w(px(0.))
            .cursor_pointer()
            .on_click(move |_, window, cx| on_configure_model(model.clone(), window, cx));

        let mut info_row = div().flex().items_center().gap(px(8.)); // gap-2
        info_row = info_row.child(
            div()
                .text_size(px(12.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.label_primary)
                .truncate()
                .child(m.display_name.clone()),
        );
        if let Some(quantization) = &m.quantization {
            info_row = info_row
                .child(mini_badge(badge(theme, quantization.clone())).font_family(mono_font()));
        }
        if m.is_moe {
            info_row = info_row.child(mini_badge(badge_purple(theme, "MoE")));
        }
        if m.has_mtp {
            info_row = info_row.child(mini_badge(badge_purple(theme, "MTP")));
        }

        // JS truthiness: empty architecture strings and zero layer counts are
        // hidden, mirroring `m.architecture && ...` / `m.layer_count && ...`.
        let mut info_sub = div()
            .text_size(px(11.))
            .text_color(theme.label_tertiary)
            .flex()
            .items_center()
            .gap(px(8.)) // gap-2
            .mt(px(2.)) // mt-0.5
            .child(SharedString::from(format_bytes(m.size_bytes)));
        if let Some(architecture) = m.architecture.as_deref()
            && !architecture.is_empty()
        {
            info_sub = info_sub.child(SharedString::from(format!("• {architecture}")));
        }
        if let Some(layers) = m.layer_count
            && layers > 0
        {
            info_sub = info_sub.child(SharedString::from(format!("• {layers} layers")));
        }

        info = info.child(info_row).child(info_sub);

        let model_for_load = m.clone();
        let on_configure_load = props.on_configure_model.clone();
        let load = primary_button(
            theme,
            format!("topbar-local-load-{model_id}"),
            "Load",
            Some(icon_svg("sliders", px(12.), c_hex(0xffffff))), // w-3
        )
        .h(px(28.)) // h-7
        .px(px(10.)) // px-2.5
        .on_click(move |_, window, cx| on_configure_load(model_for_load.clone(), window, cx));

        let actions = div()
            .flex()
            .items_center()
            .gap(px(4.)) // gap-1
            .flex_shrink_0()
            .child(load);

        section = section.child(row.child(info).child(actions));
    }

    section
}

/// The Eject button beside the model pill (`h-8 px-2.5 rounded-[10px]`,
/// red-tinted hover). The web UI recolors the icon red on hover; gpui paints
/// SVGs with their own color, so the glyph stays secondary (module docs).
fn eject_button<F>(theme: &BibuTheme, id: impl Into<ElementId>, action: F) -> Stateful<Div>
where
    F: Fn(&mut Window, &mut App) + 'static,
{
    div()
        .id(id)
        .h(px(32.)) // h-8
        .px(px(10.)) // px-2.5
        .rounded(px(10.)) // rounded-[10px]
        .bg(theme.bg_control)
        .border_1()
        .border_color(theme.border_hairline)
        .text_color(theme.label_secondary)
        .flex()
        .items_center()
        .gap(px(6.)) // gap-1.5
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .cursor_pointer()
        .child(icon_svg(
            "arrow-up-from-line",
            px(14.),
            theme.label_secondary,
        )) // w-3.5
        .child("Eject")
        .hover(|s| {
            s.bg(theme.signal_red_soft)
                .text_color(theme.signal_red)
                .border_color(theme.signal_red_border)
        })
        .on_click(move |_, window, cx| action(window, cx))
}

/// The 32×32 configure button beside the model pill for remote models
/// (`h-8 w-8 rounded-[10px]`, TSX lines 274-284).
fn configure_button<F>(theme: &BibuTheme, id: impl Into<ElementId>, action: F) -> Stateful<Div>
where
    F: Fn(&mut Window, &mut App) + 'static,
{
    div()
        .id(id)
        .h(px(32.)) // h-8
        .w(px(32.)) // w-8
        .rounded(px(10.)) // rounded-[10px]
        .bg(theme.bg_control)
        .border_1()
        .border_color(theme.border_hairline)
        .text_color(theme.label_secondary)
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .child(icon_svg("sliders", px(14.), theme.label_secondary)) // w-3.5
        .hover(|s| s.bg(theme.bg_control_hover).text_color(theme.label_primary))
        .on_click(move |_, window, cx| action(window, cx))
}

/// A `.bibulm-btn-primary` variant that can place an icon child before the
/// label (the TSX ordering); [`btn_primary`] appends the label as its only
/// child and cannot express that, so the geometry is mirrored here. The CSS
/// `:active` scale has no gpui 0.3 equivalent and is skipped.
fn primary_button(
    theme: &BibuTheme,
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    icon: Option<Svg>,
) -> Stateful<Div> {
    div()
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
        .when_some(icon, |b, i| b.child(i))
        .child(label.into())
        .hover(|s| s.bg(theme.accent_hover))
}

/// `.apple-badge-accent` with an icon child before the label, mini-sized
/// (`text-[10px] py-0 px-1.5`). [`badge_accent`] cannot express the icon-first
/// ordering, so the base geometry is mirrored here (same precedent as
/// `placement_badge::badge_with_icon`).
fn badge_accent_mini_icon(
    theme: &BibuTheme,
    icon_name: &str,
    label: impl Into<SharedString>,
) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(4.))
        .py(px(0.)) // py-0
        .px(px(6.)) // px-1.5
        .rounded(px(6.))
        .text_size(px(10.))
        .font_weight(FontWeight::MEDIUM)
        .bg(theme.accent_soft)
        .border_1()
        .border_color(theme.accent_border)
        .text_color(theme.accent_text)
        .child(icon_svg(icon_name, px(10.), theme.accent_text)) // w-2.5
        .child(label.into())
}

/// The popover's mini badge overrides (`text-[10px] py-0 px-1.5`).
fn mini_badge(badge: Div) -> Div {
    badge.text_size(px(10.)).py(px(0.)).px(px(6.))
}

/// Remote entry dot color: accent when loaded, quaternary otherwise
/// (TSX lines 413-416).
fn dot_color_for(loaded: bool, theme: &BibuTheme) -> gpui::Hsla {
    if loaded {
        theme.accent
    } else {
        theme.label_quaternary
    }
}

/// Monospace family for `font-mono` text (mirrors `primitives::kbd_pill`: the
/// web stack collapses to the first family available per platform).
fn mono_font() -> SharedString {
    if cfg!(windows) {
        SharedString::from("Consolas")
    } else {
        SharedString::from("SF Mono")
    }
}
