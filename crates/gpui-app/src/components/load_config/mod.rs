//! 1:1 ports of `ui/src/components/load-config/*` (the Load Config modal sections), styled
//! through [`crate::theme::BibuTheme`] and the shared primitives in
//! [`crate::components::primitives`] / [`crate::components::widgets`].
//!
//! All sections are pure, callback-driven view builders: the host view owns every piece of
//! state (config snapshots, `Entity<InputState>` fields, open-select tracking, async results)
//! and supplies it through props structs; mutations flow back through `Arc<dyn Fn(...)>`
//! callbacks. See each module's docs for the gpui 0.3 gaps versus the TSX originals.

pub mod field_primitives;
pub mod memory_preview_card;
pub mod moe_offload_section;
pub mod reasoning_section;
pub mod speculative_section;
