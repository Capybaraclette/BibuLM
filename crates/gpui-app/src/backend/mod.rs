//! Native backend core: the UI event bus, the single-instance lock, shared app state, and the
//! GitHub Releases auto-updater. Deliberately free of any Tauri dependency so it can back both
//! desktop shells.

pub mod events;
pub mod service_core;
pub mod service_link;
pub mod service_models;
pub mod single_instance;
pub mod state;
pub mod updater;

// Re-exports are consumed by the UI wiring in a later task; silence the binary-crate lint.
#[allow(unused_imports)]
pub use events::AppEvent;
#[allow(unused_imports)]
pub use single_instance::SingleInstanceGuard;
#[allow(unused_imports)]
pub use state::AppState;
#[allow(unused_imports)]
pub use updater::{
    AppUpdateInfo, AppUpdateProgress, check_for_app_update, current_app_version,
    download_and_install_update, is_newer_version, is_trusted_github_download_url,
    normalize_version, parse_sha256_for_file, verify_required_sha256,
};
