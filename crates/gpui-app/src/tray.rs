//! Native system tray icon (`tray-icon`) and Windows shell helpers (AUMID, working set trim).

use crate::backend::{AppEvent, AppState};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tray_icon::menu::{Menu, MenuEvent, MenuItem};
use tray_icon::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

const TRAY_PNG_BYTES: &[u8] = include_bytes!("../assets/tray-icon.png");

/// Set Windows AppUserModelID so taskbar grouping matches BibuLM.
#[cfg(windows)]
pub fn init_windows_app_user_model_id() {
    // SAFETY: Passes a valid static null-terminated UTF-16 string literal (`w!`).
    unsafe {
        let _ = windows::Win32::UI::Shell::SetCurrentProcessExplicitAppUserModelID(
            windows::core::w!("com.bibulm.app"),
        );
    }
}

#[cfg(not(windows))]
pub fn init_windows_app_user_model_id() {}

/// Trim cold startup pages (e.g. NVML) out of the active Windows working set.
#[cfg(windows)]
pub fn trim_working_set() {
    use windows::Win32::System::Threading::{GetCurrentProcess, SetProcessWorkingSetSize};
    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle to the current process.
    unsafe {
        let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}

#[cfg(not(windows))]
pub fn trim_working_set() {}

/// Build the system tray icon and wire its menu/click events onto `state.events_tx`.
/// Keep the returned `TrayIcon` alive for the lifetime of the process.
pub fn setup_tray(state: Arc<AppState>) -> Option<TrayIcon> {
    let menu = Menu::new();
    let show_item = MenuItem::with_id("show", "Open BibuLM", true, None);
    let unload_item = MenuItem::with_id("unload_all", "Unload All Models", true, None);
    let quit_item = MenuItem::with_id("quit", "Quit BibuLM", true, None);
    let _ = menu.append(&show_item);
    let _ = menu.append(&unload_item);
    let _ = menu.append(&quit_item);

    let icon = image::load_from_memory(TRAY_PNG_BYTES)
        .ok()
        .map(|img| img.into_rgba8())
        .and_then(|rgba| {
            let (w, h) = rgba.dimensions();
            tray_icon::Icon::from_rgba(rgba.into_raw(), w, h).ok()
        });

    let mut builder = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip("BibuLM — Local LLM Workbench")
        .with_menu_on_left_click(false);
    if let Some(ic) = icon {
        builder = builder.with_icon(ic);
    }

    let tray = match builder.build() {
        Ok(t) => t,
        Err(e) => {
            tracing::warn!("Failed to build system tray icon: {e}");
            return None;
        }
    };

    // Forward tray menu clicks into Tokio / AppEvent bus.
    let menu_state = Arc::clone(&state);
    std::thread::Builder::new()
        .name("bibulm-tray-events".to_string())
        .spawn(move || {
            let menu_rx = MenuEvent::receiver();
            let tray_rx = TrayIconEvent::receiver();
            loop {
                if let Ok(ev) = menu_rx.try_recv() {
                    match ev.id.as_ref() {
                        "show" => {
                            menu_state.emit(AppEvent::WakeMainWindow);
                        }
                        "unload_all" => {
                            let st = Arc::clone(&menu_state);
                            let rt = st.rt_handle.clone();
                            rt.spawn(async move {
                                st.supervisor.unload_all().await;
                                st.link.notify_peers_state_changed();
                                tokio::time::sleep(Duration::from_millis(250)).await;
                                let disabled = st.settings.read().await.disabled_gpu_ids.clone();
                                let snap_opt = st
                                    .hardware
                                    .lock()
                                    .ok()
                                    .map(|mut hw| hw.reset_memory_average(&disabled));
                                if let Some(snap) = snap_opt {
                                    st.emit(AppEvent::TelemetryUpdate(snap));
                                }
                                st.emit(AppEvent::LoadedModelsChanged(Vec::new()));
                            });
                        }
                        "quit" => {
                            let st = Arc::clone(&menu_state);
                            let rt = st.rt_handle.clone();
                            rt.spawn(async move {
                                st.allow_exit.store(true, Ordering::Release);
                                let link_cfg = st.settings.read().await.link.clone();
                                st.link.disconnect(&link_cfg).await;
                                st.gateway.stop().await;
                                st.supervisor.unload_all().await;
                                std::process::exit(0);
                            });
                        }
                        _ => {}
                    }
                }
                if let Ok(TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                }) = tray_rx.try_recv()
                {
                    menu_state.emit(AppEvent::WakeMainWindow);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        })
        .ok();

    Some(tray)
}
