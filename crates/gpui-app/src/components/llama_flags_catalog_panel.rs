//! 1:1 port of `ui/src/components/LlamaFlagsCatalogPanel.tsx`, styled through
//! [`BibuTheme`].
//!
//! The panel lists every flag of the active runtime catalog (llama-server or
//! vLLM Serve), merged with flags discovered from the installed binary's help
//! output. It is an [`Entity`] view following the [`crate::components::inspector_panel`]
//! convention: the view owns its working copy of `cliFlags` (mirroring
//! `LoadConfig::cli_flags`, a `BTreeMap<String, CliFlagValue>`), mutates it in
//! place, and emits [`LlamaFlagsCatalogEvent::Changed`] for the host view
//! (the future `LoadConfigModal`) on every edit — the TSX `onChange(next)` prop.
//!
//! gpui 0.3 gaps (consistent with [`crate::components::primitives`] conventions):
//! - Native `<select>` has no gpui equivalent: tri-state and enum selects use
//!   the `select_trigger` + inline dropdown panel pair from
//!   [`crate::components::widgets`] (same convention as the inspector's preset
//!   selector); the dropdown expands inline instead of floating.
//! - `type="number"` inputs (with `step`) have no gpui-component equivalent;
//!   int/float flags use plain text inputs and keep their `Value(String)` semantics.
//! - CSS `text-right` / `tabular-nums` on numeric inputs have no verified
//!   gpui-component equivalent; inputs render left-aligned.
//! - `title` tooltips (alias hints, "in build" verification note, browse/reset
//!   labels) are skipped — gpui 0.3 has no tooltip API.
//! - The Tauri `open()` dialog is replaced by `rfd` (already a dependency), run
//!   on the Tokio blocking pool via [`crate::components::widgets::spawn_tokio`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use gpui::{
    Context, Div, ElementId, Entity, EventEmitter, FontWeight, InteractiveElement, IntoElement,
    ParentElement, Render, StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};
use gpui_component::input::{InputEvent, InputState};

use bibulm_core::CliFlagValue;
use bibulm_runtime::DiscoveredCliFlag;

use crate::backend::AppState;
use crate::components::primitives::{
    ToggleColor, ToggleSize, badge, badge_accent, badge_green, btn_ghost, btn_secondary,
    card_inset, icon_svg, toggle_switch,
};
use crate::components::widgets::{
    input_value, mono_font, new_input, select_dropdown_panel, select_option_row, select_trigger,
    set_input_value, styled_input,
};
use crate::data::llama_flags_catalog::{FlagControl, LLAMA_FLAG_CATEGORIES, LLAMA_FLAGS_CATALOG};
use crate::data::vllm_flags_catalog::{VLLM_FLAG_CATEGORIES, VLLM_FLAGS_CATALOG};
use crate::theme::BibuTheme;

/// Runtime engine selection, mirroring `RuntimeEngine` in `ui/src/types.ts`
/// (the TSX default is `'llama.cpp'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RuntimeEngine {
    /// `llama.cpp` / `llama-server` (TSX default).
    #[default]
    LlamaCpp,
    /// vLLM served via `vllm serve`.
    Vllm,
}

impl RuntimeEngine {
    fn catalog_title(self) -> &'static str {
        match self {
            Self::Vllm => "vLLM Serve",
            Self::LlamaCpp => "llama.cpp",
        }
    }

    fn search_target(self) -> &'static str {
        match self {
            Self::Vllm => "vllm serve",
            Self::LlamaCpp => "llama-server",
        }
    }

    /// Help output the detection badge refers to (TSX header badge).
    fn help_source(self) -> &'static str {
        match self {
            Self::Vllm => "vllm serve --help=all",
            Self::LlamaCpp => "--help",
        }
    }

    /// Full help command named in the uncataloged-flags card (TSX line 563).
    fn help_full(self) -> &'static str {
        match self {
            Self::Vllm => "vllm serve --help=all",
            Self::LlamaCpp => "llama-server --help",
        }
    }

    fn short_name(self) -> &'static str {
        match self {
            Self::Vllm => "vLLM",
            Self::LlamaCpp => "llama.cpp",
        }
    }
}

/// Events emitted by [`LlamaFlagsCatalogPanel`] to its host view.
#[derive(Debug, Clone)]
pub enum LlamaFlagsCatalogEvent {
    /// The flag map changed (TSX `onChange(next)`); the host should store it
    /// as `LoadConfig::cli_flags`.
    Changed(BTreeMap<String, CliFlagValue>),
}

impl EventEmitter<LlamaFlagsCatalogEvent> for LlamaFlagsCatalogPanel {}

/// One catalog entry unified across both engines, mirroring the TSX
/// `CatalogFlagSpec` (TSX lines 13-25). Built from [`LLAMA_FLAGS_CATALOG`] or
/// [`VLLM_FLAGS_CATALOG`] depending on [`RuntimeEngine`]; all fields are
/// `'static`, so entries are cheap to copy into click closures.
#[derive(Debug, Clone, Copy)]
struct CatalogFlag {
    flag: &'static str,
    neg_flag: Option<&'static str>,
    label: &'static str,
    /// Category id ( [`LlamaFlagCategory::id`] / [`VllmFlagCategory::id`]).
    category: &'static str,
    control: FlagControl,
    aliases: &'static [&'static str],
    description: &'static str,
    options: Option<&'static [&'static str]>,
    placeholder: Option<&'static str>,
    env_var: Option<&'static str>,
    multi_arg_labels: Option<&'static [&'static str]>,
}

/// Which slot of a cached value input the subscription handler edits.
#[derive(Debug, Clone, Copy)]
enum InputKind {
    /// Single-value control (int/float/string/path, uncataloged hint).
    Single,
    /// Positional slot `i` of a multi-arg control.
    MultiArg(usize),
    /// Item slot `i` of a repeatable control.
    Repeatable(usize),
}

/// The `LlamaFlagsCatalogPanel` component (TSX lines 49-654).
pub struct LlamaFlagsCatalogPanel {
    state: Arc<AppState>,
    engine: RuntimeEngine,
    /// Working copy of the TSX `cliFlags` prop; mutated in place and emitted.
    cli_flags: BTreeMap<String, CliFlagValue>,
    /// TSX `discoveredFlags` prop (mutable via [`Self::set_discovered_flags`]).
    discovered_flags: Vec<DiscoveredCliFlag>,

    // -- Derived catalog state (built once from `engine`) ----------------------
    catalog: Vec<CatalogFlag>,
    /// `(id, label)` pairs in display order.
    categories: Vec<(&'static str, &'static str)>,

    // -- UI state ---------------------------------------------------------------
    /// TSX `activeCategory` (`"all"` → `None`).
    active_category: Option<String>,
    /// TSX `modifiedOnly`.
    modified_only: bool,
    /// Flag whose tri-state/enum dropdown is open (one at a time).
    open_select: Option<String>,

    // -- Widgets ------------------------------------------------------------------
    search_input: Entity<InputState>,
    /// Lazily created value inputs keyed by flag name; multi-arg and repeatable
    /// slots use `"<flag>#<index>"`.
    value_inputs: HashMap<String, Entity<InputState>>,
    /// Guards widget syncs against re-emitting events while values are being
    /// written programmatically (same convention as `InspectorPanel`).
    suppress_widget_events: bool,
    /// Set by the async browse dialog (which has no `Window` in its callback);
    /// drained at the start of the next render.
    pending_sync: bool,

    _subscriptions: Vec<Subscription>,
}

impl LlamaFlagsCatalogPanel {
    /// Builds the panel from the TSX props (`cliFlags`, `discoveredFlags`,
    /// `engine`). The catalog and category list are selected by `engine`
    /// (TSX lines 55-61).
    pub fn new(
        state: Arc<AppState>,
        engine: RuntimeEngine,
        cli_flags: BTreeMap<String, CliFlagValue>,
        discovered_flags: Vec<DiscoveredCliFlag>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let (catalog, categories) = match engine {
            RuntimeEngine::Vllm => (
                VLLM_FLAGS_CATALOG
                    .iter()
                    .map(|def| CatalogFlag {
                        flag: def.flag,
                        neg_flag: def.neg_flag,
                        label: def.label,
                        category: def.category.id(),
                        control: def.control,
                        aliases: def.aliases,
                        description: def.description,
                        options: def.options,
                        placeholder: def.placeholder,
                        env_var: def.env_var,
                        multi_arg_labels: def.multi_arg_labels,
                    })
                    .collect::<Vec<CatalogFlag>>(),
                VLLM_FLAG_CATEGORIES
                    .iter()
                    .map(|cat| (cat.id(), cat.label()))
                    .collect::<Vec<(&'static str, &'static str)>>(),
            ),
            RuntimeEngine::LlamaCpp => (
                LLAMA_FLAGS_CATALOG
                    .iter()
                    .map(|def| CatalogFlag {
                        flag: def.flag,
                        neg_flag: def.neg_flag,
                        label: def.label,
                        category: def.category.id(),
                        control: def.control,
                        aliases: def.aliases,
                        description: def.description,
                        options: def.options,
                        placeholder: def.placeholder,
                        env_var: def.env_var,
                        multi_arg_labels: def.multi_arg_labels,
                    })
                    .collect::<Vec<CatalogFlag>>(),
                LLAMA_FLAG_CATEGORIES
                    .iter()
                    .map(|cat| (cat.id(), cat.label()))
                    .collect::<Vec<(&'static str, &'static str)>>(),
            ),
        };

        let search_input = new_input(
            window,
            cx,
            &format!(
                "Search all {} flags by name, --flag, alias, env var, or description…",
                engine.search_target()
            ),
        );

        let mut panel = Self {
            state,
            engine,
            cli_flags,
            discovered_flags,
            catalog,
            categories,
            active_category: None,
            modified_only: false,
            open_select: None,
            search_input,
            value_inputs: HashMap::new(),
            suppress_widget_events: false,
            pending_sync: false,
            _subscriptions: Vec::new(),
        };

        // Search box is local UI state (TSX line 63): typing only re-renders.
        panel._subscriptions.push(cx.subscribe_in(
            &panel.search_input,
            window,
            |_this, _entity, event, _window, cx| {
                if matches!(event, InputEvent::Change) {
                    cx.notify();
                }
            },
        ));
        panel
    }

    /// Push newly discovered flags (TSX `discoveredFlags` prop update). The host
    /// discovers them asynchronously via
    /// [`bibulm_runtime::discover_runtime_cli_flags`].
    pub fn set_discovered_flags(
        &mut self,
        discovered_flags: Vec<DiscoveredCliFlag>,
        cx: &mut Context<Self>,
    ) {
        self.discovered_flags = discovered_flags;
        cx.notify();
    }

    // -- TSX map mutations (lines 130-146) ---------------------------------------

    /// `setFlagEntry(key, value | null, alsoDelete?)`: copy-on-write is not
    /// needed here — the working copy is mutated in place and the full map is
    /// emitted. Programmatic changes resync the affected inputs.
    fn set_flag_entry(
        &mut self,
        key: &str,
        value: Option<CliFlagValue>,
        also_delete: Option<&str>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(other) = also_delete {
            self.cli_flags.remove(other);
        }
        match value {
            Some(value) => {
                self.cli_flags.insert(key.to_string(), value);
            }
            None => {
                self.cli_flags.remove(key);
            }
        }
        self.sync_flag_inputs(key, window, cx);
        if let Some(other) = also_delete {
            self.sync_flag_inputs(other, window, cx);
        }
        cx.emit(LlamaFlagsCatalogEvent::Changed(self.cli_flags.clone()));
        cx.notify();
    }

    /// `clearSpec(spec)`: remove both the flag and its negated variant.
    fn clear_spec(&mut self, spec: CatalogFlag, window: &mut Window, cx: &mut Context<Self>) {
        self.cli_flags.remove(spec.flag);
        if let Some(neg) = spec.neg_flag {
            self.cli_flags.remove(neg);
        }
        self.sync_flag_inputs(spec.flag, window, cx);
        cx.emit(LlamaFlagsCatalogEvent::Changed(self.cli_flags.clone()));
        cx.notify();
    }

    /// TSX Reset button (`onChange({})`, line 197).
    fn reset_all(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.cli_flags.clear();
        self.sync_all_inputs(window, cx);
        cx.emit(LlamaFlagsCatalogEvent::Changed(BTreeMap::new()));
        cx.notify();
    }

    /// `handleBrowsePath(spec)` (TSX lines 148-161): open a native file/folder
    /// dialog (Tauri `open()` → `rfd`) on the blocking pool and store the
    /// selected path. The callback has no `Window`, so input resync is deferred
    /// to the next render via [`Self::pending_sync`].
    fn browse_path(&mut self, spec: CatalogFlag, cx: &mut Context<Self>) {
        let placeholder_upper = spec.placeholder.unwrap_or("").to_uppercase();
        let is_dir = placeholder_upper.contains("DIR")
            || spec.flag.ends_with("-dir")
            || spec.flag.ends_with("-path");
        let directory = is_dir && !spec.flag.contains("file") && !spec.flag.contains("cache");
        let title = format!("Select {} ({})", spec.label, spec.flag);
        let flag = spec.flag.to_string();
        let state = self.state.clone();

        crate::components::widgets::spawn_tokio(
            &state.clone(),
            cx,
            async move {
                tokio::task::spawn_blocking(move || {
                    let dialog = rfd::FileDialog::new().set_title(title.as_str());
                    let selected = if directory {
                        dialog.pick_folder()
                    } else {
                        dialog.pick_file()
                    };
                    selected.map(|path| path.to_string_lossy().into_owned())
                })
                .await
                .ok()
                .flatten()
            },
            move |panel, selected, cx| {
                if let Some(path) = selected.filter(|path| !path.trim().is_empty()) {
                    panel
                        .cli_flags
                        .insert(flag.clone(), CliFlagValue::Value(path));
                    panel.pending_sync = true;
                    cx.emit(LlamaFlagsCatalogEvent::Changed(panel.cli_flags.clone()));
                    cx.notify();
                }
            },
        );
    }

    // -- Widget sync ---------------------------------------------------------------

    /// Current display text for a cached input key, derived from `cli_flags`.
    fn input_text_for_key(&self, key: &str) -> String {
        let (flag, slot) = split_input_key(key);
        match slot {
            None => match self.cli_flags.get(flag) {
                Some(CliFlagValue::Value(value)) => value.clone(),
                _ => String::new(),
            },
            Some(slot) => match self.cli_flags.get(flag) {
                Some(CliFlagValue::MultiArg(values)) | Some(CliFlagValue::Repeatable(values)) => {
                    values.get(slot).cloned().unwrap_or_default()
                }
                _ => String::new(),
            },
        }
    }

    /// Resync every cached input belonging to `flag` (programmatic changes).
    fn sync_flag_inputs(&mut self, flag: &str, window: &mut Window, cx: &mut Context<Self>) {
        let keys: Vec<String> = self
            .value_inputs
            .keys()
            .filter(|key| split_input_key(key).0 == flag)
            .cloned()
            .collect();
        if keys.is_empty() {
            return;
        }
        self.suppress_widget_events = true;
        for key in &keys {
            if let Some(input) = self.value_inputs.get(key) {
                set_input_value(input, self.input_text_for_key(key), window, cx);
            }
        }
        self.suppress_widget_events = false;
    }

    /// Resync every cached input (after Reset-all or the browse dialog).
    fn sync_all_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let keys: Vec<String> = self.value_inputs.keys().cloned().collect();
        if keys.is_empty() {
            return;
        }
        self.suppress_widget_events = true;
        for key in &keys {
            if let Some(input) = self.value_inputs.get(key) {
                set_input_value(input, self.input_text_for_key(key), window, cx);
            }
        }
        self.suppress_widget_events = false;
    }

    /// Get (or lazily create + subscribe) the value input cached under `key`.
    /// Creation happens during render so dynamic rows (repeatable items,
    /// uncataloged flags) get entities exactly when first shown.
    fn value_input(
        &mut self,
        key: String,
        placeholder: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(existing) = self.value_inputs.get(&key).cloned() {
            return existing;
        }

        let (flag, slot) = split_input_key(&key);
        let kind = match slot {
            None => InputKind::Single,
            Some(slot) => {
                let control = self
                    .catalog
                    .iter()
                    .find(|entry| entry.flag == flag)
                    .map(|entry| entry.control);
                match control {
                    Some(FlagControl::MultiArg) => InputKind::MultiArg(slot),
                    _ => InputKind::Repeatable(slot),
                }
            }
        };
        let slot_count = match kind {
            InputKind::MultiArg(_) => self
                .catalog
                .iter()
                .find(|entry| entry.flag == flag)
                .and_then(|entry| entry.multi_arg_labels)
                .map_or(2, |labels| labels.len()),
            _ => 0,
        };

        let input = new_input(window, cx, placeholder);
        let initial = self.input_text_for_key(&key);
        set_input_value(&input, initial, window, cx);

        let flag = flag.to_string();
        self._subscriptions.push(cx.subscribe_in(
            &input,
            window,
            move |this, entity, event, _window, cx| {
                if !matches!(event, InputEvent::Change) || this.suppress_widget_events {
                    return;
                }
                let text = input_value(entity, cx);
                match kind {
                    InputKind::Single => {
                        if text.is_empty() {
                            this.cli_flags.remove(&flag);
                        } else {
                            this.cli_flags
                                .insert(flag.clone(), CliFlagValue::Value(text));
                        }
                    }
                    InputKind::MultiArg(slot) => {
                        let mut values: Vec<String> = match this.cli_flags.get(&flag) {
                            Some(CliFlagValue::MultiArg(current)) => {
                                let mut padded = current.clone();
                                padded.resize(slot_count, String::new());
                                padded.truncate(slot_count);
                                padded
                            }
                            _ => vec![String::new(); slot_count],
                        };
                        values[slot] = text;
                        if values.iter().all(|value| value.trim().is_empty()) {
                            this.cli_flags.remove(&flag);
                        } else {
                            this.cli_flags
                                .insert(flag.clone(), CliFlagValue::MultiArg(values));
                        }
                    }
                    InputKind::Repeatable(slot) => {
                        if let Some(CliFlagValue::Repeatable(current)) = this.cli_flags.get(&flag) {
                            let mut values = current.clone();
                            if slot < values.len() {
                                values[slot] = text;
                                this.cli_flags
                                    .insert(flag.clone(), CliFlagValue::Repeatable(values));
                            }
                        }
                    }
                }
                cx.emit(LlamaFlagsCatalogEvent::Changed(this.cli_flags.clone()));
                cx.notify();
            },
        ));

        self.value_inputs.insert(key, input.clone());
        input
    }
}

/// Split a cached input key into `(flag, slot_index)`. Flags never contain `#`.
fn split_input_key(key: &str) -> (&str, Option<usize>) {
    match key.split_once('#') {
        Some((flag, index)) => (flag, index.parse::<usize>().ok()),
        None => (key, None),
    }
}

/// TSX `isSpecModified` (lines 34-47).
fn is_spec_modified(spec: &CatalogFlag, cli_flags: &BTreeMap<String, CliFlagValue>) -> bool {
    if spec.control == FlagControl::TriBool {
        let pos = cli_flags.get(spec.flag);
        let neg = spec.neg_flag.and_then(|neg| cli_flags.get(neg));
        return pos.is_some_and(|value| matches!(value, CliFlagValue::Flag(true)))
            || neg.is_some_and(|value| matches!(value, CliFlagValue::Flag(true)));
    }
    match cli_flags.get(spec.flag) {
        Some(CliFlagValue::Flag(value)) => *value,
        Some(CliFlagValue::Value(value)) => !value.trim().is_empty(),
        Some(CliFlagValue::MultiArg(values)) | Some(CliFlagValue::Repeatable(values)) => {
            values.iter().any(|value| !value.trim().is_empty())
        }
        None => false,
    }
}

/// Category pill button (`.px-2 .py-1 .rounded-md .text-[10px] .font-medium .border`,
/// active → accent soft/border/text; inactive → surface/hairline/secondary).
fn pill(theme: &BibuTheme, id: impl Into<ElementId>, active: bool) -> gpui::Stateful<Div> {
    let pill = div()
        .id(id)
        .px(px(8.))
        .py(px(4.))
        .rounded(px(6.))
        .border_1()
        .text_size(px(10.))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .gap(px(4.))
        .cursor_pointer();

    if active {
        pill.bg(theme.accent_soft)
            .border_color(theme.accent_border)
            .text_color(theme.accent_text)
    } else {
        pill.bg(theme.bg_surface)
            .border_color(theme.border_hairline)
            .text_color(theme.label_secondary)
            .hover(move |s| s.text_color(theme.label_primary))
    }
}

impl Render for LlamaFlagsCatalogPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = BibuTheme::for_appearance(window.appearance());
        // Self handle so click handlers can mutate the view (TSX owns this state locally).
        let this = cx.entity();

        // Deferred input resync from the async browse dialog.
        if self.pending_sync {
            self.pending_sync = false;
            self.sync_all_inputs(window, cx);
        }

        // -- Derived state (TSX useMemos, lines 67-128) ----------------------------
        let search_text = input_value(&self.search_input, cx);
        let query = search_text.trim().to_lowercase();

        // discoveredSet (lines 67-75): null when there are no discovered flags.
        let discovered_set: Option<HashSet<String>> = if self.discovered_flags.is_empty() {
            None
        } else {
            let mut set = HashSet::new();
            for discovered in &self.discovered_flags {
                set.insert(discovered.flag.clone());
                for alias in &discovered.aliases {
                    set.insert(alias.clone());
                }
            }
            Some(set)
        };

        // uncatalogedFlags (lines 77-94).
        let known: HashSet<&str> = self
            .catalog
            .iter()
            .flat_map(|spec| {
                let mut names = vec![spec.flag];
                if let Some(neg) = spec.neg_flag {
                    names.push(neg);
                }
                names.extend(spec.aliases.iter().copied());
                names
            })
            .collect();
        let uncataloged: Vec<DiscoveredCliFlag> = self
            .discovered_flags
            .iter()
            .filter(|discovered| {
                if known.contains(discovered.flag.as_str())
                    || discovered
                        .aliases
                        .iter()
                        .any(|alias| known.contains(alias.as_str()))
                {
                    return false;
                }
                if query.is_empty() {
                    return true;
                }
                discovered.flag.to_lowercase().contains(&query)
                    || discovered.description.to_lowercase().contains(&query)
            })
            .cloned()
            .collect();

        // modifiedCount (lines 96-99).
        let modified_count = self
            .catalog
            .iter()
            .filter(|spec| is_spec_modified(spec, &self.cli_flags))
            .count();

        // categoryCounts (lines 101-111).
        let mut total_by_category: HashMap<&str, usize> = HashMap::new();
        let mut modified_by_category: HashMap<&str, usize> = HashMap::new();
        for spec in &self.catalog {
            *total_by_category.entry(spec.category).or_insert(0) += 1;
            if is_spec_modified(spec, &self.cli_flags) {
                *modified_by_category.entry(spec.category).or_insert(0) += 1;
            }
        }

        // filteredSpecs (lines 113-128).
        let filtered_specs: Vec<CatalogFlag> = self
            .catalog
            .iter()
            .copied()
            .filter(|spec| {
                if self
                    .active_category
                    .as_deref()
                    .is_some_and(|active| spec.category != active)
                {
                    return false;
                }
                if self.modified_only && !is_spec_modified(spec, &self.cli_flags) {
                    return false;
                }
                if query.is_empty() {
                    return true;
                }
                spec.flag.to_lowercase().contains(&query)
                    || spec
                        .neg_flag
                        .is_some_and(|neg| neg.to_lowercase().contains(&query))
                    || spec.label.to_lowercase().contains(&query)
                    || spec.description.to_lowercase().contains(&query)
                    || spec
                        .env_var
                        .is_some_and(|env| env.to_lowercase().contains(&query))
                    || spec
                        .aliases
                        .iter()
                        .any(|alias| alias.to_lowercase().contains(&query))
            })
            .collect();

        // -- Root (TSX line 164: space-y-3 pt-3 border-t) ---------------------------
        let mut root = div()
            .pt(px(12.))
            .border_t_1()
            .border_color(theme.border_hairline)
            .flex()
            .flex_col()
            .gap(px(12.));

        // -- Header row (TSX lines 165-206) ------------------------------------------
        let mut header_left = div().flex().items_center().gap(px(8.)).child(
            icon_svg("sliders-horizontal", px(16.), theme.accent_text), // w-4 h-4
        );
        header_left = header_left.child(
            div()
                .text_size(px(13.))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.label_primary)
                .child(format!(
                    "All {} Flags ({})",
                    self.engine.catalog_title(),
                    self.catalog.len()
                )),
        );
        if !self.discovered_flags.is_empty() {
            header_left = header_left.child(
                badge_green(
                    &theme,
                    format!(
                        "{} detected via {}",
                        self.discovered_flags.len(),
                        self.engine.help_source()
                    ),
                )
                .text_size(px(10.))
                .font_family(mono_font()),
            );
        }
        if modified_count > 0 {
            header_left = header_left.child(
                badge_accent(&theme, format!("{} active", modified_count))
                    .text_size(px(10.))
                    .font_family(mono_font()),
            );
        }

        // "Modified only (N)" toggle button (TSX lines 183-193).
        let modified_handle = this.clone();
        let mut modified_only_button = div()
            .id("flags-modified-only")
            .h(px(28.))
            .px(px(10.))
            .rounded(px(8.))
            .border_1()
            .text_size(px(11.))
            .font_weight(FontWeight::MEDIUM)
            .flex()
            .items_center()
            .cursor_pointer();
        if self.modified_only {
            modified_only_button = modified_only_button
                .bg(theme.accent_soft)
                .border_color(theme.accent_border)
                .text_color(theme.accent_text);
        } else {
            modified_only_button = modified_only_button
                .bg(theme.bg_surface)
                .border_color(theme.border_hairline)
                .text_color(theme.label_secondary)
                .hover(move |s| s.text_color(theme.label_primary));
        }
        modified_only_button = modified_only_button
            .child(format!("Modified only ({})", modified_count))
            .on_click(move |_, _window, cx| {
                modified_handle.update(cx, |panel, _cx| {
                    panel.modified_only = !panel.modified_only;
                    _cx.notify();
                });
            });

        // Reset button (TSX lines 194-204), only when something is modified.
        let mut header_right = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(modified_only_button);
        if modified_count > 0 {
            let reset_handle = this.clone();
            header_right = header_right.child(
                btn_secondary(&theme, "flags-reset-all", "", false)
                    .h(px(28.))
                    .px(px(10.))
                    .text_size(px(11.))
                    .child(icon_svg("rotate-ccw", px(12.), theme.label_primary)) // w-3 h-3
                    .child("Reset")
                    .on_click(move |_, _window, cx| {
                        reset_handle.update(cx, |panel, cx| panel.reset_all(_window, cx));
                    }),
            );
        }

        root = root.child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(header_left)
                .child(header_right),
        );

        // -- Search bar (TSX lines 208-227) ------------------------------------------
        // The icon sits at the vertical center of the 30px input: (30 - 14) / 2.
        let mut search_bar = div()
            .relative()
            .w_full()
            .child(
                div().absolute().left(px(10.)).top(px(8.)).child(icon_svg(
                    "search",
                    px(14.),
                    theme.label_tertiary,
                )), // w-3.5
            )
            .child(
                styled_input(&self.search_input, &theme)
                    .w_full()
                    .pl(px(32.))
                    .pr(px(28.)),
            );
        if !search_text.is_empty() {
            let clear_handle = this.clone();
            search_bar = search_bar.child(
                div()
                    .id("flags-search-clear")
                    .absolute()
                    .right(px(8.))
                    .top(px(8.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .child(icon_svg("x", px(14.), theme.label_tertiary))
                    .on_click(move |_, _window, cx| {
                        clear_handle.update(cx, |panel, cx| {
                            set_input_value(&panel.search_input, "", _window, cx);
                            cx.notify();
                        });
                    }),
            );
        }
        root = root.child(search_bar);

        // -- Category pills (TSX lines 229-267) --------------------------------------
        let mut pills = div().flex().flex_wrap().gap(px(4.));

        let all_handle = this.clone();
        pills = pills.child(
            pill(&theme, "flags-category-all", self.active_category.is_none())
                .child(format!("All ({})", self.catalog.len()))
                .on_click(move |_, _window, cx| {
                    all_handle.update(cx, |panel, _cx| {
                        panel.active_category = None;
                        _cx.notify();
                    });
                }),
        );

        for (category_id, category_label) in &self.categories {
            let count = total_by_category.get(category_id).copied().unwrap_or(0);
            if count == 0 {
                continue; // TSX line 245: categories without flags are skipped.
            }
            let modified = modified_by_category.get(category_id).copied().unwrap_or(0);
            let active = self.active_category.as_deref() == Some(*category_id);

            let category_handle = this.clone();
            let category_id = *category_id;
            let mut pill_button = pill(&theme, format!("flags-category-{}", category_id), active)
                .child(div().child(*category_label));
            pill_button = pill_button.child(
                div()
                    .text_color(theme.label_tertiary)
                    .font_family(mono_font())
                    .child(count.to_string()),
            );
            if modified > 0 {
                pill_button = pill_button.child(
                    div()
                        .px(px(4.))
                        .rounded(px(4.))
                        .bg(theme.accent_soft)
                        .text_color(theme.accent_text)
                        .font_family(mono_font())
                        .child(modified.to_string()),
                );
            }
            pills = pills.child(pill_button.on_click(move |_, _window, cx| {
                category_handle.update(cx, |panel, _cx| {
                    panel.active_category = Some(category_id.to_string());
                    _cx.notify();
                });
            }));
        }
        root = root.child(pills);

        // -- Flag rows (TSX lines 269-555) -------------------------------------------
        let mut row_list = div()
            .id("flags-row-list")
            .overflow_y_scroll()
            .max_h(px(320.)) // max-h-80
            .rounded(px(12.)) // rounded-xl
            .border_1()
            .border_color(theme.border_hairline)
            .bg(theme.bg_surface);

        if filtered_specs.is_empty() {
            row_list = row_list.child(
                div()
                    .p(px(16.))
                    .text_center()
                    .text_size(px(11.))
                    .text_color(theme.label_tertiary)
                    .child(format!(
                        "No {} flags match your current filter.",
                        self.engine.short_name()
                    )),
            );
        } else {
            let total = filtered_specs.len();
            for (index, spec) in filtered_specs.iter().enumerate() {
                let spec = *spec;
                let modified = is_spec_modified(&spec, &self.cli_flags);

                let mut row = div().px(px(12.)).py(px(8.)).flex().flex_col().gap(px(6.));
                if modified {
                    row = row.bg(theme.accent_soft);
                }
                if index < total - 1 {
                    row = row.border_b_1().border_color(theme.border_hairline); // divide-y
                }

                // inCurrentBuild (TSX lines 279-284).
                let in_current_build = discovered_set.as_ref().is_some_and(|set| {
                    !set.is_empty()
                        && (set.contains(spec.flag)
                            || spec.neg_flag.is_some_and(|neg| set.contains(neg))
                            || spec.aliases.iter().any(|alias| set.contains(*alias)))
                });

                // Left column: label + badges + description (TSX lines 293-329).
                let mut badge_row = div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .flex_wrap()
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.label_primary)
                            .child(spec.label),
                    )
                    .child(
                        badge_accent(&theme, spec.flag)
                            .text_size(px(10.))
                            .font_family(mono_font())
                            .py(px(0.))
                            .px(px(6.)), // py-0 px-1.5
                    );
                if in_current_build {
                    badge_row = badge_row.child(
                        badge_green(&theme, "in build")
                            .text_size(px(9.))
                            .font_family(mono_font())
                            .py(px(0.))
                            .px(px(4.)), // py-0 px-1
                    );
                }
                if let Some(neg) = spec.neg_flag {
                    badge_row = badge_row.child(
                        badge(&theme, neg)
                            .text_size(px(10.))
                            .font_family(mono_font())
                            .py(px(0.))
                            .px(px(4.)),
                    );
                }
                for alias in spec
                    .aliases
                    .iter()
                    .filter(|alias| {
                        **alias != spec.flag && !spec.neg_flag.is_some_and(|neg| **alias == neg)
                    })
                    .take(2)
                {
                    badge_row = badge_row.child(
                        div()
                            .text_size(px(10.))
                            .font_family(mono_font())
                            .text_color(theme.label_tertiary)
                            .child(*alias),
                    );
                }

                let left_column = div().min_w(px(0.)).flex_1().child(badge_row).child(
                    div()
                        .mt(px(2.)) // mt-0.5
                        .text_size(px(10.))
                        .text_color(theme.label_secondary)
                        .child(spec.description),
                );

                // Control column (TSX lines 332-510).
                let control = self.render_control(spec, modified, &theme, window, cx);

                let top_row = div()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap(px(12.))
                    .child(left_column)
                    .child(control);
                row = row.child(top_row);

                // Repeatable items editor (TSX lines 513-550).
                if let Some(items_editor) = self.render_repeatable_items(spec, &theme, window, cx) {
                    row = row.child(items_editor);
                }

                row_list = row_list.child(row);
            }
        }
        root = root.child(row_list);

        // -- Uncataloged flags card (TSX lines 557-651) ------------------------------
        if !uncataloged.is_empty() && !self.modified_only {
            let mut card = card_inset(&theme).p(px(12.)).flex().flex_col().gap(px(8.));

            let card_header = div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(3.))
                        .text_size(px(11.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.label_primary)
                        .child("Additional flags detected in installed")
                        .child(
                            div()
                                .font_family(mono_font())
                                .text_color(theme.signal_green)
                                .child(self.engine.help_full()),
                        )
                        .child(format!("({})", uncataloged.len())),
                )
                .child(
                    div()
                        .text_size(px(10.))
                        .text_color(theme.label_tertiary)
                        .child("Not yet in static catalog"),
                );
            card = card.child(card_header);

            let mut uncataloged_list = div()
                .id("flags-uncataloged-list")
                .overflow_y_scroll()
                .max_h(px(176.)) // max-h-44
                .rounded(px(8.)) // rounded-lg
                .border_1()
                .border_color(theme.border_hairline)
                .bg(theme.bg_surface);

            let total = uncataloged.len();
            for (index, discovered) in uncataloged.iter().enumerate() {
                let flag = discovered.flag.clone();
                let is_enabled = self.cli_flags.contains_key(&discovered.flag);
                let checked = matches!(
                    self.cli_flags.get(&discovered.flag),
                    Some(CliFlagValue::Flag(true))
                );

                let mut row = div()
                    .px(px(10.)) // px-2.5
                    .py(px(6.)) // py-1.5
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.));
                if index < total - 1 {
                    row = row.border_b_1().border_color(theme.border_hairline); // divide-y
                }

                // Left: green flag badge, value hint, aliases, truncated description.
                let mut badge_row = div().flex().items_center().gap(px(6.)).flex_wrap().child(
                    badge_green(&theme, flag.clone())
                        .text_size(px(10.))
                        .font_family(mono_font())
                        .py(px(0.))
                        .px(px(6.)), // py-0 px-1.5
                );
                if let Some(hint) = &discovered.value_hint {
                    badge_row = badge_row.child(
                        div()
                            .text_size(px(10.))
                            .font_family(mono_font())
                            .text_color(theme.label_secondary)
                            .child(hint.clone()),
                    );
                }
                for alias in discovered.aliases.iter().take(2) {
                    badge_row = badge_row.child(
                        div()
                            .text_size(px(10.))
                            .font_family(mono_font())
                            .text_color(theme.label_tertiary)
                            .child(alias.clone()),
                    );
                }

                let mut left_column = div().min_w(px(0.)).flex_1().child(badge_row);
                if !discovered.description.is_empty() {
                    left_column = left_column.child(
                        div()
                            .mt(px(2.))
                            .text_size(px(10.))
                            .text_color(theme.label_tertiary)
                            .truncate()
                            .child(discovered.description.clone()),
                    );
                }
                row = row.child(left_column);

                // Right: hint input or toggle, plus remove button when enabled.
                let mut controls = div().flex().items_center().gap(px(6.)).flex_shrink_0();
                if discovered.value_hint.is_some() {
                    let placeholder = discovered
                        .value_hint
                        .clone()
                        .unwrap_or_else(|| "value".to_string());
                    let input = self.value_input(flag.clone(), &placeholder, window, cx);
                    controls = controls.child(
                        styled_input(&input, &theme)
                            .w(px(112.)) // w-28
                            .h(px(24.)) // h-6
                            .font_family(mono_font())
                            .text_size(px(10.)),
                    );
                } else {
                    let toggle_handle = this.clone();
                    let toggle_flag = flag.clone();
                    controls = controls.child(
                        toggle_switch(
                            &theme,
                            format!("flags-uncataloged-toggle-{}", flag),
                            checked,
                            ToggleColor::Accent,
                            ToggleSize::Sm,
                            false,
                        )
                        .on_click(move |_, _window, cx| {
                            toggle_handle.update(cx, |panel, cx| {
                                let next = !matches!(
                                    panel.cli_flags.get(&toggle_flag),
                                    Some(CliFlagValue::Flag(true))
                                );
                                panel.set_flag_entry(
                                    &toggle_flag,
                                    if next {
                                        Some(CliFlagValue::Flag(true))
                                    } else {
                                        None
                                    },
                                    None,
                                    _window,
                                    cx,
                                );
                            });
                        }),
                    );
                }
                if is_enabled {
                    let remove_handle = this.clone();
                    controls = controls.child(
                        btn_ghost(&theme, format!("flags-uncataloged-remove-{}", flag))
                            .w(px(24.)) // w-6
                            .h(px(24.)) // h-6
                            .child(icon_svg("x", px(12.), theme.label_tertiary)) // w-3 h-3
                            .hover(move |s| s.text_color(theme.signal_red))
                            .on_click(move |_, _window, cx| {
                                remove_handle.update(cx, |panel, cx| {
                                    panel.set_flag_entry(&flag, None, None, _window, cx);
                                });
                            }),
                    );
                }
                row = row.child(controls);

                uncataloged_list = uncataloged_list.child(row);
            }
            card = card.child(uncataloged_list);
            root = root.child(card);
        }

        root
    }
}

impl LlamaFlagsCatalogPanel {
    /// The control cluster for one catalog row (TSX lines 332-510): the widget
    /// matching `spec.control`, plus the X reset button when modified.
    fn render_control(
        &mut self,
        spec: CatalogFlag,
        modified: bool,
        theme: &BibuTheme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let this = cx.entity();
        let mut cluster = div().flex().items_center().gap(px(6.)).flex_shrink_0();

        match spec.control {
            FlagControl::Bool => {
                let checked = matches!(
                    self.cli_flags.get(spec.flag),
                    Some(CliFlagValue::Flag(true))
                );
                let toggle_handle = this.clone();
                cluster = cluster.child(
                    toggle_switch(
                        theme,
                        format!("flags-toggle-{}", spec.flag),
                        checked,
                        ToggleColor::Accent,
                        ToggleSize::Sm,
                        false,
                    )
                    .on_click(move |_, _window, cx| {
                        toggle_handle.update(cx, |panel, cx| {
                            let next = !matches!(
                                panel.cli_flags.get(spec.flag),
                                Some(CliFlagValue::Flag(true))
                            );
                            panel.set_flag_entry(
                                spec.flag,
                                if next {
                                    Some(CliFlagValue::Flag(true))
                                } else {
                                    None
                                },
                                None,
                                _window,
                                cx,
                            );
                        });
                    }),
                );
            }

            FlagControl::TriBool => {
                let pos_on = matches!(
                    self.cli_flags.get(spec.flag),
                    Some(CliFlagValue::Flag(true))
                );
                let neg_on = spec.neg_flag.is_some_and(|neg| {
                    matches!(self.cli_flags.get(neg), Some(CliFlagValue::Flag(true)))
                });
                let mode = if pos_on {
                    "on"
                } else if neg_on {
                    "off"
                } else {
                    "default"
                };
                let trigger_label = match mode {
                    "on" => format!("On ({})", spec.flag),
                    "off" => format!("Off ({})", spec.neg_flag.unwrap_or_default()),
                    _ => "Default".to_string(),
                };

                let mut wrapper = div().flex().flex_col().gap(px(2.));
                let trigger_handle = this.clone();
                let open_flag = spec.flag.to_string();
                wrapper = wrapper.child(
                    select_trigger(theme, format!("flags-select-{}", spec.flag), trigger_label)
                        .h(px(28.)) // h-7
                        .text_size(px(11.))
                        .on_click(move |_, _window, cx| {
                            trigger_handle.update(cx, |panel, _cx| {
                                if panel.open_select.as_deref() == Some(open_flag.as_str()) {
                                    panel.open_select = None;
                                } else {
                                    panel.open_select = Some(open_flag.clone());
                                }
                                _cx.notify();
                            });
                        }),
                );

                if self.open_select.as_deref() == Some(spec.flag) {
                    let mut dropdown = select_dropdown_panel(theme);

                    let default_handle = this.clone();
                    dropdown = dropdown.child(
                        select_option_row(
                            theme,
                            format!("flags-select-{}-default", spec.flag),
                            "Default",
                            mode == "default",
                        )
                        .on_click(move |_, _window, cx| {
                            default_handle.update(cx, |panel, cx| {
                                panel.open_select = None;
                                panel.clear_spec(spec, _window, cx);
                            });
                        }),
                    );

                    let on_handle = this.clone();
                    dropdown = dropdown.child(
                        select_option_row(
                            theme,
                            format!("flags-select-{}-on", spec.flag),
                            format!("On ({})", spec.flag),
                            mode == "on",
                        )
                        .on_click(move |_, _window, cx| {
                            on_handle.update(cx, |panel, cx| {
                                panel.open_select = None;
                                panel.set_flag_entry(
                                    spec.flag,
                                    Some(CliFlagValue::Flag(true)),
                                    spec.neg_flag,
                                    _window,
                                    cx,
                                );
                            });
                        }),
                    );

                    if let Some(neg) = spec.neg_flag {
                        let off_handle = this.clone();
                        dropdown = dropdown.child(
                            select_option_row(
                                theme,
                                format!("flags-select-{}-off", spec.flag),
                                format!("Off ({})", neg),
                                mode == "off",
                            )
                            .on_click(move |_, _window, cx| {
                                off_handle.update(cx, |panel, cx| {
                                    panel.open_select = None;
                                    panel.set_flag_entry(
                                        neg,
                                        Some(CliFlagValue::Flag(true)),
                                        Some(spec.flag),
                                        _window,
                                        cx,
                                    );
                                });
                            }),
                        );
                    }
                    wrapper = wrapper.child(dropdown);
                }
                cluster = cluster.child(wrapper);
            }

            FlagControl::Enum => {
                let current = match self.cli_flags.get(spec.flag) {
                    Some(CliFlagValue::Value(value)) if !value.is_empty() => Some(value.clone()),
                    _ => None,
                };
                let trigger_label = match &current {
                    Some(value) => value.clone(),
                    None => "Default".to_string(),
                };

                let mut wrapper = div().flex().flex_col().gap(px(2.));
                let trigger_handle = this.clone();
                let open_flag = spec.flag.to_string();
                wrapper = wrapper.child(
                    select_trigger(theme, format!("flags-select-{}", spec.flag), trigger_label)
                        .h(px(28.)) // h-7
                        .text_size(px(11.))
                        .font_family(mono_font())
                        .on_click(move |_, _window, cx| {
                            trigger_handle.update(cx, |panel, _cx| {
                                if panel.open_select.as_deref() == Some(open_flag.as_str()) {
                                    panel.open_select = None;
                                } else {
                                    panel.open_select = Some(open_flag.clone());
                                }
                                _cx.notify();
                            });
                        }),
                );

                if self.open_select.as_deref() == Some(spec.flag) {
                    let mut dropdown = select_dropdown_panel(theme);

                    let default_handle = this.clone();
                    dropdown = dropdown.child(
                        select_option_row(
                            theme,
                            format!("flags-select-{}-default", spec.flag),
                            "Default",
                            current.is_none(),
                        )
                        .on_click(move |_, _window, cx| {
                            default_handle.update(cx, |panel, cx| {
                                panel.open_select = None;
                                panel.set_flag_entry(spec.flag, None, None, _window, cx);
                            });
                        }),
                    );

                    for option in spec.options.unwrap_or(&[]).iter() {
                        let option_handle = this.clone();
                        let option = (*option).to_string();
                        dropdown = dropdown.child(
                            select_option_row(
                                theme,
                                format!("flags-select-{}-{}", spec.flag, option),
                                option.clone(),
                                current.as_deref() == Some(option.as_str()),
                            )
                            .on_click(move |_, _window, cx| {
                                option_handle.update(cx, |panel, cx| {
                                    panel.open_select = None;
                                    panel.set_flag_entry(
                                        spec.flag,
                                        if option.is_empty() {
                                            None
                                        } else {
                                            Some(CliFlagValue::Value(option.clone()))
                                        },
                                        None,
                                        _window,
                                        cx,
                                    );
                                });
                            }),
                        );
                    }
                    wrapper = wrapper.child(dropdown);
                }
                cluster = cluster.child(wrapper);
            }

            FlagControl::Int | FlagControl::Float => {
                let placeholder = spec.placeholder.unwrap_or("Default").to_string();
                let input = self.value_input(spec.flag.to_string(), &placeholder, window, cx);
                cluster = cluster.child(
                    styled_input(&input, theme)
                        .w(px(112.)) // w-28
                        .h(px(28.)) // h-7
                        .font_family(mono_font())
                        .text_size(px(11.)),
                );
            }

            FlagControl::String => {
                let placeholder = spec.placeholder.unwrap_or("Default").to_string();
                let input = self.value_input(spec.flag.to_string(), &placeholder, window, cx);
                cluster = cluster.child(
                    styled_input(&input, theme)
                        .w(px(176.)) // w-44
                        .h(px(28.)) // h-7
                        .font_family(mono_font())
                        .text_size(px(11.)),
                );
            }

            FlagControl::Path => {
                let placeholder = spec.placeholder.unwrap_or("Path").to_string();
                let input = self.value_input(spec.flag.to_string(), &placeholder, window, cx);
                let mut path_row = div().flex().items_center().gap(px(4.));
                path_row = path_row.child(
                    styled_input(&input, theme)
                        .w(px(144.)) // w-36
                        .h(px(28.)) // h-7
                        .font_family(mono_font())
                        .text_size(px(11.)),
                );
                let browse_handle = this.clone();
                path_row = path_row.child(
                    btn_secondary(theme, format!("flags-browse-{}", spec.flag), "", false)
                        .h(px(28.)) // h-7
                        .px(px(8.)) // px-2
                        .child(icon_svg("folder-open", px(14.), theme.label_primary)) // w-3.5
                        .on_click(move |_, _window, cx| {
                            browse_handle.update(cx, |panel, cx| panel.browse_path(spec, cx));
                        }),
                );
                cluster = cluster.child(path_row);
            }

            FlagControl::MultiArg => {
                let labels: &[&str] = spec.multi_arg_labels.unwrap_or(&["ARG1", "ARG2"]);
                let mut args_row = div().flex().items_center().gap(px(4.));
                for (index, label) in labels.iter().enumerate() {
                    let key = format!("{}#{}", spec.flag, index);
                    let input = self.value_input(key, label, window, cx);
                    args_row = args_row.child(
                        styled_input(&input, theme)
                            .w(px(64.)) // w-16
                            .h(px(28.)) // h-7
                            .font_family(mono_font())
                            .text_size(px(11.)),
                    );
                }
                cluster = cluster.child(args_row);
            }

            FlagControl::Repeatable => {
                let add_handle = this.clone();
                cluster = cluster.child(
                    btn_secondary(theme, format!("flags-add-{}", spec.flag), "", false)
                        .h(px(28.)) // h-7
                        .px(px(8.)) // px-2
                        .text_size(px(11.))
                        .child(icon_svg("plus", px(12.), theme.label_primary)) // w-3 h-3
                        .child("Add")
                        .on_click(move |_, _window, cx| {
                            add_handle.update(cx, |panel, cx| {
                                let previous = match panel.cli_flags.get(spec.flag) {
                                    Some(CliFlagValue::Repeatable(values)) => values.clone(),
                                    _ => Vec::new(),
                                };
                                let mut values = previous;
                                values.push(String::new());
                                panel.set_flag_entry(
                                    spec.flag,
                                    Some(CliFlagValue::Repeatable(values)),
                                    None,
                                    _window,
                                    cx,
                                );
                            });
                        }),
                );
            }
        }

        // X reset button (TSX lines 499-509).
        if modified {
            let reset_handle = this.clone();
            cluster = cluster.child(
                btn_ghost(theme, format!("flags-reset-{}", spec.flag))
                    .w(px(28.)) // w-7
                    .h(px(28.)) // h-7
                    .child(icon_svg("x", px(14.), theme.label_tertiary)) // w-3.5
                    .hover(move |s| s.text_color(theme.signal_red))
                    .on_click(move |_, _window, cx| {
                        reset_handle.update(cx, |panel, cx| panel.clear_spec(spec, _window, cx));
                    }),
            );
        }

        cluster
    }

    /// The repeatable items editor beneath a row (TSX lines 513-550): one input
    /// plus remove button per item. `None` when the flag has no repeatable entry.
    fn render_repeatable_items(
        &mut self,
        spec: CatalogFlag,
        theme: &BibuTheme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Div> {
        let items = match self.cli_flags.get(spec.flag) {
            Some(CliFlagValue::Repeatable(values)) if !values.is_empty() => values.clone(),
            _ => return None,
        };
        let placeholder = spec.placeholder.unwrap_or("value").to_string();

        let this = cx.entity();
        let mut editor = div()
            .pl(px(8.)) // pl-2
            .pt(px(2.)) // pt-0.5
            .flex()
            .flex_col()
            .gap(px(4.)); // space-y-1

        for (index, _item) in items.iter().enumerate() {
            let key = format!("{}#{}", spec.flag, index);
            let input = self.value_input(key.clone(), &placeholder, window, cx);

            let remove_handle = this.clone();
            editor = editor.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        styled_input(&input, theme)
                            .flex_1()
                            .h(px(28.)) // h-7
                            .font_family(mono_font())
                            .text_size(px(11.)),
                    )
                    .child(
                        btn_ghost(theme, format!("flags-item-remove-{}", key))
                            .w(px(28.)) // w-7
                            .h(px(28.)) // h-7
                            .child(icon_svg("x", px(14.), theme.label_tertiary)) // w-3.5
                            .hover(move |s| s.text_color(theme.signal_red))
                            .on_click(move |_, _window, cx| {
                                remove_handle.update(cx, |panel, cx| {
                                    if let Some(CliFlagValue::Repeatable(values)) =
                                        panel.cli_flags.get(spec.flag).cloned()
                                    {
                                        let mut values = values;
                                        if index < values.len() {
                                            values.remove(index);
                                            panel.set_flag_entry(
                                                spec.flag,
                                                if values.is_empty() {
                                                    None
                                                } else {
                                                    Some(CliFlagValue::Repeatable(values))
                                                },
                                                None,
                                                _window,
                                                cx,
                                            );
                                        }
                                    }
                                });
                            }),
                    ),
            );
        }

        Some(editor)
    }
}
