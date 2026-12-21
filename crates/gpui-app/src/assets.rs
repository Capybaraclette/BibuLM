use anyhow::Result;
use gpui::{AssetSource, SharedString};
use rust_embed::RustEmbed;
use std::borrow::Cow;

#[derive(RustEmbed)]
#[folder = "assets"]
struct BibuEmbeddedAssets;

/// Combined asset source serving BibuLM's bundled Lucide SVGs & logo first,
/// falling back to `gpui_kit_assets::Assets` for built-in component icons.
pub struct BibuAssets;

impl AssetSource for BibuAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if path.is_empty() {
            return Ok(None);
        }
        if let Some(file) = BibuEmbeddedAssets::get(path) {
            return Ok(Some(file.data));
        }
        gpui_kit_assets::Assets.load(path)
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut items: Vec<SharedString> = BibuEmbeddedAssets::iter()
            .filter(|p| p.starts_with(path))
            .map(SharedString::from)
            .collect();
        if let Ok(mut fallback) = gpui_kit_assets::Assets.list(path) {
            for item in fallback.drain(..) {
                if !items.contains(&item) {
                    items.push(item);
                }
            }
        }
        Ok(items)
    }
}
