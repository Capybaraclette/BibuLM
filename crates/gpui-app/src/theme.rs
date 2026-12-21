//! BibuLM design-system colors, ported 1:1 from `ui/src/index.css`.
//!
//! [`BibuTheme`] mirrors every CSS custom property for light and dark mode,
//! including the `:root.platform-windows` overrides that apply to Windows
//! builds. [`sync_gpui_component_theme`] projects the palette onto
//! `gpui-component`'s global theme so built-in widgets match the web UI.

use gpui::{App, Hsla, Rgba, WindowAppearance, rgb};
use gpui_component::{Theme, ThemeColor, ThemeMode};

/// Convert an sRGB hex color (`0xRRGGBB`) to [`Hsla`].
pub fn c_hex(hex: u32) -> Hsla {
    rgb(hex).into()
}

/// Build a color from exact CSS `rgba(r, g, b, a)` channels.
pub fn c_rgba(r: u8, g: u8, b: u8, a: f32) -> Hsla {
    let rgba = Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: a.clamp(0.0, 1.0),
    };
    rgba.into()
}

/// The full BibuLM palette, one field per CSS custom property in
/// `ui/src/index.css`.
#[derive(Debug, Clone, Copy)]
pub struct BibuTheme {
    // Surfaces
    pub bg_window: Hsla,
    pub bg_canvas: Hsla,
    pub bg_surface: Hsla,
    pub bg_surface_inset: Hsla,
    pub bg_surface_elevated: Hsla,
    pub bg_popover_body: Hsla,
    pub bg_control: Hsla,
    pub bg_control_hover: Hsla,
    pub bg_segmented_active: Hsla,
    pub bg_glass: Hsla,
    pub bg_sidebar: Hsla,
    pub bg_terminal: Hsla,

    // Borders & glass
    pub border_hairline: Hsla,
    pub border_strong: Hsla,
    pub glass_border: Hsla,
    #[allow(dead_code)]
    pub glass_highlight: Hsla,

    // Labels
    pub label_primary: Hsla,
    pub label_secondary: Hsla,
    pub label_tertiary: Hsla,
    pub label_quaternary: Hsla,

    // Accent & focus
    pub accent: Hsla,
    pub accent_hover: Hsla,
    pub accent_soft: Hsla,
    pub accent_border: Hsla,
    pub accent_text: Hsla,
    pub focus_ring: Hsla,

    // Signals
    pub signal_green: Hsla,
    pub signal_green_fill: Hsla,
    pub signal_green_soft: Hsla,
    pub signal_green_border: Hsla,
    pub signal_amber: Hsla,
    pub signal_amber_fill: Hsla,
    pub signal_amber_soft: Hsla,
    pub signal_amber_border: Hsla,
    pub signal_red: Hsla,
    pub signal_red_fill: Hsla,
    pub signal_red_soft: Hsla,
    pub signal_red_border: Hsla,
    pub signal_purple: Hsla,
    pub signal_purple_fill: Hsla,
    pub signal_purple_soft: Hsla,
    pub signal_purple_border: Hsla,
    pub signal_teal: Hsla,
    pub signal_teal_fill: Hsla,
    pub signal_teal_soft: Hsla,
    pub signal_teal_border: Hsla,

    // Scrollbars
    pub scrollbar_thumb: Hsla,
    pub scrollbar_thumb_hover: Hsla,

    pub is_dark: bool,
}

impl BibuTheme {
    /// Light palette (`:root` defaults in `ui/src/index.css`).
    pub fn light() -> Self {
        Self {
            bg_window: c_hex(0xececee),
            bg_canvas: c_hex(0xf5f5f7),
            bg_surface: c_hex(0xffffff),
            bg_surface_inset: c_hex(0xf2f2f7),
            bg_surface_elevated: if cfg!(windows) {
                c_hex(0xffffff)
            } else {
                c_rgba(255, 255, 255, 0.88)
            },
            bg_popover_body: if cfg!(windows) {
                c_hex(0xffffff)
            } else {
                c_rgba(255, 255, 255, 0.84)
            },
            bg_control: c_rgba(0, 0, 0, 0.05),
            bg_control_hover: c_rgba(0, 0, 0, 0.085),
            bg_segmented_active: c_hex(0xffffff),
            bg_glass: if cfg!(windows) {
                c_hex(0xf2f2f5)
            } else {
                c_rgba(246, 246, 248, 0.80)
            },
            bg_sidebar: if cfg!(windows) {
                c_hex(0xebebef)
            } else {
                c_rgba(238, 238, 241, 0.82)
            },
            bg_terminal: c_hex(0x18181b),
            border_hairline: c_rgba(0, 0, 0, 0.09),
            border_strong: c_rgba(0, 0, 0, 0.16),
            glass_border: c_rgba(0, 0, 0, 0.10),
            glass_highlight: c_rgba(255, 255, 255, 0.72),
            label_primary: c_hex(0x1d1d1f),
            label_secondary: c_hex(0x515154),
            label_tertiary: c_hex(0x6e6e73),
            label_quaternary: c_hex(0x86868b),
            accent: c_hex(0x0071e3),
            accent_hover: c_hex(0x0077ed),
            accent_soft: c_rgba(0, 113, 227, 0.12),
            accent_border: c_rgba(0, 113, 227, 0.30),
            accent_text: c_hex(0x0066cc),
            focus_ring: c_rgba(0, 113, 227, 0.38),
            signal_green: c_hex(0x1f7a38),
            signal_green_fill: c_hex(0x28a745),
            signal_green_soft: c_rgba(31, 122, 56, 0.11),
            signal_green_border: c_rgba(31, 122, 56, 0.28),
            signal_amber: c_hex(0xa35c00),
            signal_amber_fill: c_hex(0xf59e0b),
            signal_amber_soft: c_rgba(163, 92, 0, 0.11),
            signal_amber_border: c_rgba(163, 92, 0, 0.28),
            signal_red: c_hex(0xd70015),
            signal_red_fill: c_hex(0xff3b30),
            signal_red_soft: c_rgba(215, 0, 21, 0.10),
            signal_red_border: c_rgba(215, 0, 21, 0.28),
            signal_purple: c_hex(0x8944ab),
            signal_purple_fill: c_hex(0xaf52de),
            signal_purple_soft: c_rgba(137, 68, 171, 0.11),
            signal_purple_border: c_rgba(137, 68, 171, 0.28),
            signal_teal: c_hex(0x0071a4),
            signal_teal_fill: c_hex(0x007aff),
            signal_teal_soft: c_rgba(0, 113, 164, 0.11),
            signal_teal_border: c_rgba(0, 113, 164, 0.28),
            scrollbar_thumb: c_rgba(0, 0, 0, 0.20),
            scrollbar_thumb_hover: c_rgba(0, 0, 0, 0.34),
            is_dark: false,
        }
    }

    /// Dark palette (`prefers-color-scheme: dark` in `ui/src/index.css`).
    pub fn dark() -> Self {
        Self {
            bg_window: c_hex(0x1c1c1e),
            bg_canvas: c_hex(0x161618),
            bg_surface: c_hex(0x232326),
            bg_surface_inset: c_hex(0x1c1c1f),
            bg_surface_elevated: if cfg!(windows) {
                c_hex(0x26262a)
            } else {
                c_rgba(38, 38, 42, 0.88)
            },
            bg_popover_body: if cfg!(windows) {
                c_hex(0x232326)
            } else {
                c_rgba(35, 35, 38, 0.84)
            },
            bg_control: c_rgba(255, 255, 255, 0.075),
            bg_control_hover: c_rgba(255, 255, 255, 0.12),
            bg_segmented_active: c_rgba(255, 255, 255, 0.16),
            bg_glass: if cfg!(windows) {
                c_hex(0x1e1e21)
            } else {
                c_rgba(28, 28, 30, 0.80)
            },
            bg_sidebar: if cfg!(windows) {
                c_hex(0x18181b)
            } else {
                c_rgba(24, 24, 27, 0.82)
            },
            bg_terminal: c_hex(0x141417),
            border_hairline: c_rgba(255, 255, 255, 0.09),
            border_strong: c_rgba(255, 255, 255, 0.16),
            glass_border: c_rgba(255, 255, 255, 0.11),
            glass_highlight: c_rgba(255, 255, 255, 0.10),
            label_primary: c_hex(0xf5f5f7),
            label_secondary: c_hex(0xa1a1a6),
            label_tertiary: c_hex(0x8e8e93),
            label_quaternary: c_hex(0x636366),
            accent: c_hex(0x0a84ff),
            accent_hover: c_hex(0x409cff),
            accent_soft: c_rgba(10, 132, 255, 0.18),
            accent_border: c_rgba(10, 132, 255, 0.38),
            accent_text: c_hex(0x409cff),
            focus_ring: c_rgba(10, 132, 255, 0.45),
            signal_green: c_hex(0x30d158),
            signal_green_fill: c_hex(0x30d158),
            signal_green_soft: c_rgba(48, 209, 88, 0.15),
            signal_green_border: c_rgba(48, 209, 88, 0.32),
            signal_amber: c_hex(0xff9f0a),
            signal_amber_fill: c_hex(0xff9f0a),
            signal_amber_soft: c_rgba(255, 159, 10, 0.15),
            signal_amber_border: c_rgba(255, 159, 10, 0.32),
            signal_red: c_hex(0xff453a),
            signal_red_fill: c_hex(0xff453a),
            signal_red_soft: c_rgba(255, 69, 58, 0.15),
            signal_red_border: c_rgba(255, 69, 58, 0.34),
            signal_purple: c_hex(0xbf5af2),
            signal_purple_fill: c_hex(0xbf5af2),
            signal_purple_soft: c_rgba(191, 90, 242, 0.16),
            signal_purple_border: c_rgba(191, 90, 242, 0.34),
            signal_teal: c_hex(0x64d2ff),
            signal_teal_fill: c_hex(0x64d2ff),
            signal_teal_soft: c_rgba(100, 210, 255, 0.14),
            signal_teal_border: c_rgba(100, 210, 255, 0.32),
            scrollbar_thumb: c_rgba(255, 255, 255, 0.22),
            scrollbar_thumb_hover: c_rgba(255, 255, 255, 0.36),
            is_dark: true,
        }
    }

    /// Pick the palette matching a window appearance.
    pub fn for_appearance(appearance: WindowAppearance) -> Self {
        match appearance {
            WindowAppearance::Dark | WindowAppearance::VibrantDark => Self::dark(),
            WindowAppearance::Light | WindowAppearance::VibrantLight => Self::light(),
        }
    }
}

/// Switch `gpui-component` to the mode matching `appearance`, then paint its
/// global theme colors with the BibuLM palette.
pub fn sync_gpui_component_theme(appearance: WindowAppearance, cx: &mut App) {
    let bibu = BibuTheme::for_appearance(appearance);
    let mode = match appearance {
        WindowAppearance::Dark | WindowAppearance::VibrantDark => ThemeMode::Dark,
        WindowAppearance::Light | WindowAppearance::VibrantLight => ThemeMode::Light,
    };

    Theme::change(mode, None, cx);

    // `Theme::update` writes through `Theme::global_mut` internally, but also
    // reconciles the legacy `tokens`, rebuilds the Base projection, and
    // refreshes every window — a bare `global_mut` edit would leave those
    // copies stale (see gpui-component 1.0.0 `theme/mod.rs`).
    Theme::update(cx, |theme| apply_bibu_colors(&mut theme.colors, &bibu));
}

/// Map BibuLM palette fields onto the real [`ThemeColor`] fields of
/// gpui-component 1.0.0 (verified against `theme/theme_color.rs`).
fn apply_bibu_colors(colors: &mut ThemeColor, bibu: &BibuTheme) {
    let white = c_hex(0xffffff);

    // Surfaces & chrome
    colors.background = bibu.bg_window;
    colors.sidebar = bibu.bg_sidebar;
    colors.sidebar_foreground = bibu.label_primary;
    colors.sidebar_border = bibu.border_hairline;
    colors.sidebar_accent = bibu.accent_soft;
    colors.sidebar_accent_foreground = bibu.accent_text;
    colors.sidebar_primary = bibu.accent;
    colors.sidebar_primary_foreground = white;
    colors.popover = bibu.bg_popover_body;
    colors.popover_foreground = bibu.label_primary;
    colors.title_bar = bibu.bg_window;
    colors.title_bar_border = bibu.border_hairline;
    colors.status_bar = bibu.bg_window;
    colors.status_bar_border = bibu.border_hairline;

    // Text
    colors.foreground = bibu.label_primary;
    colors.muted_foreground = bibu.label_tertiary;

    // Borders & focus
    colors.border = bibu.border_hairline;
    colors.input = bibu.border_strong;
    colors.drag_border = bibu.accent;
    colors.window_border = bibu.border_hairline;
    colors.ring = bibu.focus_ring;

    // Accent, links & selection
    colors.accent = bibu.accent;
    colors.accent_foreground = bibu.accent_text;
    colors.primary = bibu.accent;
    colors.primary_hover = bibu.accent_hover;
    colors.primary_active = bibu.accent_hover;
    colors.primary_foreground = white;
    colors.secondary = bibu.bg_control;
    colors.secondary_hover = bibu.bg_control_hover;
    colors.secondary_active = bibu.bg_control_hover;
    colors.secondary_foreground = bibu.label_primary;
    colors.link = bibu.accent_text;
    colors.link_hover = bibu.accent_hover;
    colors.link_active = bibu.accent_text;
    colors.caret = bibu.accent;
    colors.selection = bibu.accent_soft;

    // Buttons
    colors.button = bibu.bg_control;
    colors.button_hover = bibu.bg_control_hover;
    colors.button_active = bibu.bg_control_hover;
    colors.button_foreground = bibu.label_primary;
    colors.button_primary = bibu.accent;
    colors.button_primary_hover = bibu.accent_hover;
    colors.button_primary_active = bibu.accent_hover;
    colors.button_primary_foreground = white;
    colors.button_danger = bibu.signal_red_fill;
    colors.button_danger_hover = bibu.signal_red;
    colors.button_danger_foreground = white;
    colors.button_success = bibu.signal_green_fill;
    colors.button_success_hover = bibu.signal_green;
    colors.button_success_foreground = white;
    colors.button_warning = bibu.signal_amber_fill;
    colors.button_warning_hover = bibu.signal_amber;
    colors.button_warning_foreground = white;

    // Semantic states
    colors.danger = bibu.signal_red_fill;
    colors.danger_hover = bibu.signal_red;
    colors.danger_active = bibu.signal_red;
    colors.danger_foreground = white;
    colors.success = bibu.signal_green_fill;
    colors.success_hover = bibu.signal_green;
    colors.success_active = bibu.signal_green;
    colors.success_foreground = white;
    colors.warning = bibu.signal_amber_fill;
    colors.warning_hover = bibu.signal_amber;
    colors.warning_active = bibu.signal_amber;
    colors.warning_foreground = white;
    colors.info = bibu.accent;
    colors.info_hover = bibu.accent_hover;
    colors.info_active = bibu.accent_hover;
    colors.info_foreground = white;

    // Controls
    colors.muted = bibu.bg_control;
    colors.skeleton = bibu.bg_surface_inset;
    colors.switch = bibu.bg_control;
    colors.switch_thumb = white;
    colors.slider_bar = bibu.accent;
    colors.slider_thumb = white;
    colors.progress_bar = bibu.accent;

    // Lists & tables
    colors.list = bibu.bg_surface;
    colors.list_hover = bibu.bg_control_hover;
    colors.list_active = bibu.accent_soft;
    colors.list_active_border = bibu.accent_border;
    colors.list_head = bibu.bg_surface_inset;
    colors.table = bibu.bg_surface;
    colors.table_hover = bibu.bg_control_hover;
    colors.table_active = bibu.accent_soft;
    colors.table_active_border = bibu.accent_border;
    colors.table_row_border = bibu.border_hairline;

    // Tabs
    colors.tab_bar = bibu.bg_window;
    colors.tab_bar_segmented = bibu.bg_control;
    colors.tab = bibu.bg_surface;
    colors.tab_active = bibu.bg_segmented_active;
    colors.tab_foreground = bibu.label_secondary;
    colors.tab_active_foreground = bibu.label_primary;

    // Scrollbars
    colors.scrollbar = bibu.bg_control;
    colors.scrollbar_thumb = bibu.scrollbar_thumb;
    colors.scrollbar_thumb_hover = bibu.scrollbar_thumb_hover;

    // Base palette (charts & badges)
    colors.red = bibu.signal_red;
    colors.green = bibu.signal_green;
    colors.blue = bibu.accent;
    colors.yellow = bibu.signal_amber;
    colors.magenta = bibu.signal_purple;
    colors.cyan = bibu.signal_teal;
    colors.chart_bullish = bibu.signal_green;
    colors.chart_bearish = bibu.signal_red;
    colors.chart_grid = bibu.border_hairline;
}
