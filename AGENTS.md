# AGENTS.md

BibuLM is a Rust 2024 workspace (10 crates: `core`, `hardware`, `runtime`, `models`, `link`, `server`, `bench`, `cli`, `gpui-app`, `src-tauri`) with a native GPU-accelerated GPUI desktop app (`crates/gpui-app/`), a legacy Tauri v2 desktop shell + Vite/TypeScript frontend (`src-tauri/`, `ui/`), and an optional Go sidecar (`sidecars/`), primarily targeting Windows (`x86_64-pc-windows-msvc`).

## Dev Toolchain (`astral-dev-toolchain`)

Tooling reference: [astral-sh/astral-dev-toolchain](https://github.com/astral-sh/astral-dev-toolchain).

When available on `PATH` (installed via `uv tool install astral-dev-toolchain-<tool>`), prefer these tools during local development and verification:

- **`cargo nextest run`**: Up to 3× faster than `cargo test`, with per-test process isolation and first-class CI support (run `cargo test --doc` separately if doctests need verification).
- **`cargo shear`**: Run after adding, removing, or refactoring dependencies to detect unused or misplaced entries in workspace `Cargo.toml` files (`cargo shear --fix` to clean up).
- **`cargo audit`**: Run to scan `Cargo.lock` against the [RustSec](https://rustsec.org/) advisory database, especially after dependency updates.
- **`cargo deny check`**: Verify licenses, [RustSec](https://rustsec.org/) advisories, banned crates, and duplicate versions using `deny.toml` ([cargo-deny](https://embarkstudios.github.io/cargo-deny/)). Can also be enforced in CI via `EmbarkStudios/cargo-deny-action`.
- **`cargo vet`**: Supply-chain security auditing for Rust dependencies by Mozilla, used by Astral ([mozilla/cargo-vet](https://github.com/mozilla/cargo-vet)).
- **`cargo bloat`**: Identify which functions and dependency crates consume the most space in compiled binaries.
- **`cargo watch`**: Watch source files and re-run commands automatically on change (`cargo install cargo-watch`; e.g., `cargo watch -q -c -x 'run -q'`).
- **`just`**: Use for project task shortcuts when a `justfile` is present.
- **`hyperfine`**: Use for repeatable CLI or build-time benchmarks (e.g., comparing `bibulm-cli` runs before and after performance changes).
- **`prek`**: Rust Git hook runner configured in `prek.toml` (`uv tool install prek`; `prek install` activates `pre-commit` and `pre-push` hooks). Run `prek run --all-files` for commit checks and `prek run --stage pre-push --all-files` to pre-run the full CI locally before pushing.
- **`zizmor`**: Static security analyzer for GitHub Actions workflows configured in `.github/zizmor.yml` (`uv tool install zizmor`; run `zizmor --offline .` locally or via `prek`).

To update the installed toolchain utilities:

```powershell
uv tool upgrade --all
```

## Rustup, Formatting & Linting

Ensure standard Rust components are installed:

```powershell
rustup component add clippy rustfmt rust-src
```

- **[Clippy](https://github.com/rust-lang/rust-clippy)**: Official linter for bugs, style, and performance issues (`cargo clippy --workspace --all-targets`).
- **`rustfmt`**: Automatic code formatter (`cargo fmt` / `cargo fmt --check`, or `rustfmt <file>` on individual source files).

If any optional toolchain utility above is missing in a given environment, fall back to standard `cargo test`, `cargo clippy --workspace --all-targets`, and `cargo fmt --check`.

## Security Guidelines

- Follow the [ANSSI Secure Rust Guidelines](https://anssi-fr.github.io/rust-guide) (including its tips & tricks) when writing and reviewing security-sensitive Rust code.
- Combine `cargo audit`, `cargo deny check` (backed by [RustSec](https://rustsec.org/)), and `cargo vet` for dependency vulnerability and supply-chain checks.
- Example CI job for `cargo-deny`:

```yaml
name: CI
on: [push, pull_request]
jobs:
  cargo-deny:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: EmbarkStudios/cargo-deny-action@v1
```

## Build Performance

Reference: [The Cargo Book — Build Performance](https://doc.rust-lang.org/cargo/guide/build-performance.html).

1. **Trim debug info in dev builds (~20% faster rebuilds)** in `Cargo.toml`:

   ```toml
   [profile.dev]
   debug = "line-tables-only" # debug info with only filename and line numbers

   [profile.dev.package."*"]
   debug = false

   [profile.debugging]
   inherits = "dev"
   debug = true
   ```

2. **Parallel type-checker / compiler frontend (~33% faster builds)** in `.cargo/config.toml` (note: `-Z threads` requires nightly Rust):

   ```toml
   [build]
   rustflags = ["-Z", "threads=8"] # nightly: run the compiler frontend across multiple threads
   jobs = "default"                # use all CPU cores across crates
   ```

## Tokio Performance & Debugging

- **[Tokio Console](https://github.com/tokio-rs/console)**: Interactive debugger and profiler for Tokio async tasks and resources.
- **[Principles for Fast Tokio Applications](https://dial9-rs.github.io/blog/principles-for-fast-tokio-applications/)**: Practical performance guidance for Tokio-based services.
- **Batch blocking I/O**: Prefer batching multiple I/O operations into a single blocking Tokio task (`spawn_blocking`) rather than spawning many fine-grained tasks (often yields ~80% performance gains on I/O-heavy paths).
