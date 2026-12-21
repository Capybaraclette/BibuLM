#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod assets;
mod backend;
mod components;
mod data;
mod format;
mod theme;
mod tray;
mod views;

use app::BibuApp;
use assets::BibuAssets;
use backend::{AppEvent, AppState, SingleInstanceGuard};
use bibulm_core::default_data_dir;
use gpui::{
    App, AppContext, Bounds, Global, QuitMode, SharedString, TitlebarOptions, WindowBounds,
    WindowDecorations, WindowOptions, px, size,
};
use gpui_component::Root;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// Keeps the single-instance OS lock, TCP wakeup listener, and native tray icon
/// alive for the entire lifetime of the GPUI application (otherwise moving them
/// into the `run` closure drops them as soon as startup completes!).
struct AppRuntimeHandles {
    _instance_guard: SingleInstanceGuard,
    _tray_icon: Option<tray_icon::TrayIcon>,
}

impl Global for AppRuntimeHandles {}

fn open_main_window(state: Arc<AppState>, cx: &mut App) {
    let bounds = Bounds::centered(None, size(px(1440.0), px(900.0)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        window_min_size: Some(size(px(1080.0), px(700.0))),
        window_decorations: Some(WindowDecorations::Client),
        titlebar: Some(TitlebarOptions {
            title: Some(SharedString::from("BibuLM")),
            appears_transparent: true,
            ..Default::default()
        }),
        ..Default::default()
    };

    state.window_open.store(true, Ordering::Release);
    let close_state = Arc::clone(&state);
    let opening = cx.open_window(options, move |window, cx| {
        let on_close_state = Arc::clone(&close_state);
        window.on_window_should_close(cx, move |window, cx| {
            let minimize = on_close_state
                .settings
                .try_read()
                .map(|s| s.minimize_to_tray)
                .unwrap_or(true);
            if minimize {
                on_close_state.window_open.store(false, Ordering::Release);
                window.remove_window();
                tray::trim_working_set();
                false
            } else {
                on_close_state.allow_exit.store(true, Ordering::Release);
                let st = Arc::clone(&on_close_state);
                let rt = st.rt_handle.clone();
                rt.spawn(async move {
                    let cfg = st.settings.read().await.link.clone();
                    st.link.disconnect(&cfg).await;
                    st.gateway.stop().await;
                    st.supervisor.unload_all().await;
                });
                cx.quit();
                true
            }
        });

        let view = cx.new(|cx| BibuApp::new(state, window, cx));
        cx.new(|cx| Root::new(view, window, cx))
    });
    cx.spawn(async move |_cx| {
        if let Err(err) = opening.await {
            tracing::error!("Failed to open BibuLM window: {err}");
        }
    })
    .detach();
}

fn main() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("info,bibulm=debug")
        .try_init();

    let tokio_rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(12)
        .thread_stack_size(1024 * 1024)
        .enable_all()
        .build()
        .expect("Failed to create Tokio runtime");
    let _rt_guard = tokio_rt.enter();

    tray::init_windows_app_user_model_id();

    let mut instance_guard = match SingleInstanceGuard::acquire(&default_data_dir()) {
        Some(g) => g,
        None => {
            tracing::info!("Another BibuLM instance is already running — focusing it and exiting.");
            return;
        }
    };

    let state = Arc::new(AppState::initialize().expect("Failed to initialize BibuLM core state"));
    state.spawn_background_tasks();
    tray::trim_working_set();

    let wake_state = Arc::clone(&state);
    instance_guard.spawn_wakeup_listener(move || {
        wake_state.emit(AppEvent::WakeMainWindow);
    });

    let tray_icon = tray::setup_tray(Arc::clone(&state));

    let app_state = Arc::clone(&state);
    gpui_platform::application()
        .with_assets(BibuAssets)
        .with_quit_mode(QuitMode::Explicit)
        .run(move |cx: &mut App| {
            gpui_component::init(cx);

            // Store handles as a GPUI Global so they live for the entire process lifetime!
            cx.set_global(AppRuntimeHandles {
                _instance_guard: instance_guard,
                _tray_icon: tray_icon,
            });

            let force_show = std::env::args().any(|a| a == "--show");
            let start_min = app_state
                .settings
                .try_read()
                .map(|s| s.start_minimized)
                .unwrap_or(false);
            if !start_min || force_show {
                open_main_window(Arc::clone(&app_state), cx);
            }

            // Re-open or activate the window whenever tray or second instance emits WakeMainWindow
            let mut rx = app_state.subscribe_events();
            let (tx, mut mpsc_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
            app_state.rt_handle.spawn(async move {
                loop {
                    match rx.recv().await {
                        Ok(AppEvent::WakeMainWindow) => {
                            if tx.send(()).is_err() {
                                break;
                            }
                        }
                        Ok(_) => {}
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
            });
            let reopen_state = Arc::clone(&app_state);
            cx.spawn(async move |cx| {
                while mpsc_rx.recv().await.is_some() {
                    let st = Arc::clone(&reopen_state);
                    cx.update(|cx| {
                        let windows = cx.windows();
                        if windows.is_empty() {
                            open_main_window(st, cx);
                        } else {
                            for handle in windows {
                                let _ = handle.update(cx, |_, win, _| {
                                    win.activate_window();
                                });
                            }
                            cx.activate(true);
                        }
                    });
                }
            })
            .detach();

            // Trim cold startup pages after 5s
            app_state.rt_handle.spawn(async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                tray::trim_working_set();
            });
        });
}
