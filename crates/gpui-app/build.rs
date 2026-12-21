fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(windows)]
    {
        let mut res = tauri_winres::WindowsResource::new();
        // GPUI's Windows backend (`gpui_platform_windows`) loads icon resource ID 1
        // via `LoadImageW(module, PCWSTR(1 as _), IMAGE_ICON, ...)` for WNDCLASSW::hIcon,
        // while Explorer & Task Manager also display resource ID 1 and VERSIONINFO strings.
        res.set_icon_with_id("assets/icon.ico", "1");
        res.set("FileDescription", "BibuLM");
        res.set("ProductName", "BibuLM");
        res.set("OriginalFilename", "bibulm-gpui.exe");
        if let Err(err) = res.compile() {
            panic!("Failed to compile Windows resources for bibulm-gpui: {err}");
        }
    }
}
