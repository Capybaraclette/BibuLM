# AGENTS.md

BibuLM is a Rust 2024 workspace (9 crates: `core`, `hardware`, `runtime`, `models`, `link`, `server`, `bench`, `cli`, `src-tauri`) with a Tauri v2 desktop shell, a Vite/TypeScript frontend (`ui/`), and an optional Go sidecar (`sidecars/`), primarily targeting Windows (`x86_64-pc-windows-msvc`).

## Dev Toolchain (`astral-dev-toolchain`)

When available on `PATH` (installed via `uv tool install astral-dev-toolchain-<tool>`), prefer these tools during local development and verification:

- **`cargo nextest run`**: Use instead of `cargo test` for faster, process-isolated test execution across the workspace (run `cargo test --doc` separately if doctests need verification).
- **`cargo shear`**: Run after adding, removing, or refactoring dependencies to detect unused or misplaced entries in workspace `Cargo.toml` files (`cargo shear --fix` to clean up).
- **`cargo audit`**: Run to scan `Cargo.lock` against the RustSec advisory database, especially after dependency updates.
- **`cargo deny check`**: Run to verify licenses, advisories, banned crates, and duplicate versions when a `deny.toml` is configured.
- **`just`**: Use for project task shortcuts when a `justfile` is present.
- **`hyperfine`**: Use for repeatable CLI or build-time benchmarks (e.g., comparing `bibulm-cli` runs before and after performance changes).

If any of these optional tools is missing in a given environment, fall back to standard `cargo test`, `cargo clippy --workspace --all-targets`, and `cargo fmt --check`.

To update the installed toolchain utilities:

```powershell
uv tool upgrade --all
```
