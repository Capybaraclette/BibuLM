<p align="center">
  <img src="assets/readme/logo.png" alt="BibuLM" width="128">
</p>

<h1 align="center">BibuLM</h1>

<h3 align="center">Full llama.cpp &amp; Basalt control. Native, fast, and open source.</h3>

<p align="center">
  A lightweight, native <b>Rust + WebView</b> (Tauri v2) desktop workbench and <b>BibuLM-server</b> for running, benchmarking, and serving local LLMs directly on upstream <code>llama.cpp</code> and <code>Basalt</code>.
  <br><b>No black-box wrappers, no telemetry, no lock-in.</b>
</p>

<p align="center">
  <a href="https://github.com/Capybaraclette/Bibulm/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/Capybaraclette/Bibulm?color=2563EB&label=release"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/Capybaraclette/Bibulm?color=2563EB"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#a-closer-look">Screenshots</a> ·
  <a href="#features">Features</a> ·
  <a href="#bibulm-link-and-bibulm-server">Link &amp; BibuLM-server</a> ·
  <a href="https://github.com/Capybaraclette/Bibulm/releases">Releases</a> ·
  <a href="#contributing">Contributing</a>
</p>

## Why BibuLM

Today, running local LLMs with a desktop interface forces an awkward trade-off: existing open-source tools are often incomplete — hiding or lagging behind real inference engine capabilities — while the more complete desktop options are closed source. BibuLM is built to give you both: complete, first-class control over `llama.cpp` and `Basalt`, entirely in the open.

<table>
<tr>
<td width="50%" valign="top">

### Complete control, fully open source

No dumbed-down presets and no closed-source binary walls. BibuLM is MIT-licensed and exposes real `llama.cpp` and `Basalt` parameters directly — from KV cache quantization and Flash Attention to custom tensor overrides, speculative decoding, and raw CLI flags.

### Direct upstream `llama.cpp` &amp; `Basalt`

Pull official `ggml-org/llama.cpp` releases (CUDA with auto-matched CUDART DLLs, Vulkan, ROCm/HIP, SYCL, OpenVINO, or CPU) and `jesdga95/basalt` builds (NVIDIA Blackwell `sm_120`/`sm_121` with CUDA 13 &amp; Python `.venv` setup) directly inside the app — keep multiple versions side-by-side, or register your own compiled binary.

### Built for modern models

Pure-Rust GGUF v2/v3 and `.basalt` v2 inspectors read model metadata in milliseconds, estimate exact VRAM vs. RAM placement before loading, let you disable vision (`mmproj`) whenever you don't need it to save VRAM, and expose full thinking/reasoning controls.

</td>
<td width="50%" valign="top">

### Drop-in OpenAI &amp; Anthropic gateway

Serve your local and linked models on `http://127.0.0.1:1234` with OpenAI-compatible endpoints and Anthropic `/v1/messages` support for tools like Claude Code — complete with model alias routing, JIT loading, and idle auto-unload.

### Your devices, your own mesh

Use **BibuLM Link** to connect your laptop, desktop, and **BibuLM-server** GPU nodes over your personal Tailscale / Headscale network — or connect directly by IP/URL over LAN or an existing Tailscale/VPN.

### Native &amp; lightweight

Built with Rust, Preact, and Tauri v2 instead of Electron — keeping idle RAM low on Windows across UI, backend, and Link (with lazy-loaded views, sandboxed single-renderer WebView2, and a stripped Tailscale userspace engine) so your memory stays free for models and KV cache, alongside live VRAM/RAM spillover verification and built-in `llama-bench` and `basalt-bench` matrices.

</td>
</tr>
</table>

## Quick start

1. **Install BibuLM** — Download the latest installer for your platform from [GitHub Releases](https://github.com/Capybaraclette/Bibulm/releases) (`.exe` / `.msi` on Windows, `.dmg` on macOS Apple Silicon, `.deb` / `.rpm` / `.AppImage` on Linux) and launch the app.

2. **Download a runtime** — Open **Runtime** (`Ctrl + Shift + R`) in the sidebar. BibuLM detects your hardware and highlights the recommended official `ggml-org/llama.cpp` build (CUDA + CUDART, Vulkan, ROCm/HIP, OpenVINO, or CPU) — plus `jesdga95/basalt` on NVIDIA Blackwell (`sm_120`/`sm_121`) GPUs. Click **Install** — it is automatically set as your active default runtime.

3. **Download a model** — Open **Model Search** in the sidebar to search HuggingFace GGUF and `.basalt` repositories. Check the live VRAM fit verdict on each quantization, optionally attach a vision `mmproj`, and click **Download**. *(Already have local `.gguf` or `.basalt` files? Add your folder in **Library**.)*

4. **Load your model** — Press `Ctrl + L` (or click **+ Load Model** in **Model Server**), review your context size, GPU offloading, vision toggle, or KV cache settings, and press `Ctrl + Enter` to load. Your model is immediately ready in **Benchmark / API Playground** and served at **`http://127.0.0.1:1234/v1`**.

<details>
<summary><b>Keyboard shortcuts</b></summary>
<br>

| Shortcut | Action |
| --- | --- |
| `Ctrl + L` | Quick Load / Switch active model |
| `Ctrl + R` | Reload last used model |
| `Ctrl + Shift + R` | Open Runtime Manager |
| `Ctrl + Shift + H` | Open Hardware &amp; Live Telemetry |
| `Ctrl + Enter` | Confirm load inside Load Config Modal |

</details>

## A closer look

<p align="center">
  <img src="assets/readme/model-server.png" alt="BibuLM Model Server: loaded model memory breakdown, model alias routing, OpenAI and Anthropic endpoints, and live server logs." width="100%">
  <br>
  <sub><b>Model Server.</b> Live VRAM/RAM placement bar, model alias routing, OpenAI &amp; Anthropic endpoints, and streaming server logs.</sub>
</p>

<p align="center">
  <img src="assets/readme/model-search.png" alt="BibuLM Model Search: HuggingFace GGUF browser with live VRAM fit verdicts and resumable downloads." width="49%">
  <img src="assets/readme/runtime.png" alt="BibuLM Runtime Manager: official ggml-org/llama.cpp builds for CUDA, Vulkan, ROCm, OpenVINO, and CPU." width="49%">
  <br>
  <sub><b>Model Search</b> checks VRAM fit before you download. <b>Runtime Manager</b> pulls official <code>llama.cpp</code> builds matched to your hardware.</sub>
</p>

<p align="center">
  <img src="assets/readme/benchmark.png" alt="BibuLM Benchmark and Placement: verified VRAM vs RAM breakdown, Quick Speed Test, API Playground, llama-bench Matrix, and history." width="49%">
  <img src="assets/readme/link.png" alt="BibuLM Link: BYO Tailscale userspace mesh and Direct URL to connect devices and BibuLM-server nodes." width="49%">
  <br>
  <sub><b>Benchmark &amp; Placement</b> inspects exact memory placement and runs <code>llama-bench</code> sweeps. <b>BibuLM Link</b> connects your devices over Tailscale.</sub>
</p>

<p align="center">
  <img src="assets/readme/loading.png" alt="BibuLM Load Configuration modal: live VRAM and RAM breakdown, context length, KV cache quantization, Flash Attention, vision projector toggle, and speculative decoding." width="58%">
  <br>
  <sub><b>Load Config.</b> Preview exact VRAM/RAM headroom, tune KV cache and Flash Attention, toggle vision (<code>mmproj</code>) off to save memory, or expose every <code>llama.cpp</code> flag.</sub>
</p>

## Features

| | |
| --- | --- |
| **Runtime Manager** | Fetch official `ggml-org/llama.cpp` GitHub releases (`bXXXX`) across Windows (`x64`/`arm64`), Linux (`x64`/`arm64`), and macOS (`arm64`) plus `jesdga95/basalt` releases for NVIDIA Blackwell (`sm_120`/`sm_121`) · automatic Windows CUDA + `cudart` DLL pairing via NVML, plus live CUDA 13 &amp; Python 3.12+ `.venv` setup for Basalt · Vulkan, ROCm/HIP, SYCL, OpenVINO, and CPU builds · multiple versions side-by-side (`llama-server`/`llama-bench` and `basalt`/`basalt-bench`) · register custom compiled binaries |
| **GGUF, Basalt &amp; Memory Engine** | Pure-Rust GGUF v2/v3 and `.basalt` v2 header inspectors for single/split `.gguf` and `.basalt` files (architecture, layers, heads, chat template, reasoning support, tokenizer compatibility for Speculative Decoding) · live VRAM vs. RAM placement estimates before loading · GPU/CPU layer offloading (`-ngl`), Basalt `--gpu-mode`, and Custom Tensor Overrides (`-ot <regex>=<buffer>`) · toggle vision (`mmproj`) on or off per load to save VRAM · load-time VRAM guardrails |
| **Reasoning &amp; Controls** | Effort levels (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), `enable_thinking` toggle, token budgets (`--reasoning-budget`), cutoff messages, and `--reasoning-format` · KV cache quantization (`-ctk`/`-ctv` and per-architecture Basalt `--kv`), Flash Attention (`-fa`), RoPE/YaRN scaling, speculative decoding (`-md` and Basalt `--spec`), multimodal `mmproj` toggle, live CLI preview, discovered `--help` flag catalog, and raw CLI escape hatch |
| **Models &amp; Library** | Search HuggingFace GGUF and `.basalt` repos with capability badges (Vision, Reasoning) and sanitized READMEs · grouped split-GGUF and `.basalt` quantizations with live VRAM fit verdicts · persistent pause/resume HTTP Range downloads with SHA-256 verification · recursive local library scanning |
| **API Gateway** | Local `axum` reverse-proxy gateway on `http://127.0.0.1:1234` · OpenAI endpoints (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`) · **Anthropic `/v1/messages` &amp; `/v1/messages/count_tokens`** with `x-api-key` auth for Claude Code · exact &amp; glob Model Alias Routing + fallback · SSE streaming, CORS, LAN toggle, JIT model loading, idle TTL auto-unload, SHA-256 API keys, and rotating logs |
| **Benchmark &amp; Telemetry** | Interactive multi-turn API Playground (Vision upload, Tools JSON + `tool_calls`, Structured JSON Schema, KV prefix cache telemetry) · multi-config `llama-bench` &amp; `basalt-bench` sweep matrices · SQLite benchmark history with CSV/JSON export · live `/metrics` &amp; `/slots` telemetry and GPU VRAM vs. RAM / WDDM spillover verification |
| **Desktop App** | Native Rust + Preact + Tauri v2 app · low idle RAM footprint on Windows (lazy-loaded views, sandboxed single-renderer WebView2 with opt-in `BIBULM_WEBVIEW_UNSAFE_SINGLE_PROCESS=1`, focus-aware memory target &amp; telemetry throttling, working-set trimming) · automatic Windows updates with `SHA256SUMS.txt` verification · OS process cleanup (`Job Objects` / `PR_SET_PDEATHSIG`) · OS-encrypted tokens (Windows DPAPI) · system tray and keyboard shortcuts |
| **BibuLM Link** | BYO Tailscale / Headscale mesh via a stripped embedded Tailscale userspace engine (`ipnlocal` + WireGuard + gVisor `netstack`, ~1–5 MB resident RAM) plus Direct URL connections — discover your remote GPUs, stream remote models through your local API gateway, and trigger remote loads, unloads, runtime installs, and model downloads |
| **BibuLM-server** | Docker-ready remote GPU server (`capybaraclette/bibulm:latest`) — runs the inference gateway on port `7429`, joins your BibuLM Link tailnet or accepts direct LAN/VPN connections, and lets BibuLM Desktop manage runtimes and models remotely |

## BibuLM Link and BibuLM-server

### BibuLM Link (BYO Tailscale Mesh &amp; Direct URL)

Sign in with your own Tailscale (or self-hosted Headscale) account inside **Link**. BibuLM runs completely in userspace using Tailscale's Go engine (`ipnlocal` + WireGuard + gVisor `netstack`) — no admin rights, no system VPN install, and no third-party relay servers. Peers authenticate cryptographically via Tailscale WhoIs (`self_only` by default), so your laptop can route `http://127.0.0.1:1234/v1` requests straight to your home GPU rig over encrypted WireGuard tunnels.

Already have Tailscale, WireGuard, or a local LAN between your PC and your server? Enter your **BibuLM-server** address directly in **BibuLM Desktop → Link** (e.g. `192.168.1.50:7429` or `http://100.x.x.x:7429`) to connect without running a second Tailscale layer.

### BibuLM-server (Docker Compose)

Run **BibuLM-server** on any Linux GPU server using the published Docker image (`capybaraclette/bibulm:latest`):

```yaml
services:
  bibulm-server:
    image: capybaraclette/bibulm:latest
    container_name: bibulm-server
    restart: unless-stopped
    ports:
      - "7429:7429"
    volumes:
      - bibulm_data:/data
    environment:
      BIBULM_DEVICE_NAME: ${BIBULM_DEVICE_NAME:-bibulm-docker}
      BIBULM_ACCESS_POLICY: ${BIBULM_ACCESS_POLICY:-self_only}
    # --- NVIDIA GPU (requires nvidia-container-toolkit on the host) ---
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: all
    #           capabilities: [gpu]
    # --- AMD / Intel GPU via Vulkan ---
    # devices:
    #   - /dev/dri:/dev/dri

volumes:
  bibulm_data:
```

Start it with `docker compose up -d`. If `TS_AUTHKEY` is not set, check `docker compose logs -f` and open the Tailscale login URL printed there (or set `BIBULM_NO_LINK=1` and connect via **Direct BibuLM-server Connection** in **BibuLM Desktop → Link**).

#### Environment variables

| Variable | Description |
| --- | --- |
| `BIBULM_DEVICE_NAME` | Display name for this **BibuLM-server** in **BibuLM Desktop → Link** (default: `bibulm-docker`). |
| `BIBULM_ACCESS_POLICY` | Tailscale WhoIs policy: `self_only` (your Tailscale account only) or `same_tailnet` (anyone in your tailnet). |
| `BIBULM_PORT` | HTTP API port exposed by **BibuLM-server** inside the container (default: `7429`). |
| `TS_AUTHKEY` | Optional Tailscale auth key (`tskey-auth-...`) for unattended login. Without it, a login URL is printed in the logs. |
| `BIBULM_NO_LINK` | Set to `1` to disable the embedded Tailscale client when using direct LAN or your host's existing Tailscale/VPN. |
| `BIBULM_API_KEY` | Optional API key pre-registered for direct HTTP connections on port `7429` (otherwise a random token is generated on first start and printed once in the logs). |
| `BIBULM_NO_AUTH` | Set to `1` to allow unauthenticated direct connections on your trusted LAN/tailnet. |
| `HF_TOKEN` | Optional HuggingFace token for gated/private GGUF models and higher API rate limits. |
| `GITHUB_TOKEN` | Optional GitHub token to avoid anonymous rate limits when fetching `llama.cpp` and `Basalt` runtime releases. |

## Contributing

Contributions, bug reports, and ideas are welcome:

- **Found a bug or have an idea?** [Open an issue](https://github.com/Capybaraclette/Bibulm/issues).
- **Want to write code?** Read [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, running the app, tests, and pull request guidelines.

## Support BibuLM

BibuLM is free and open source, with no ads and no paid tier, maintained by [Capybaraclette](https://github.com/Capybaraclette). If it has earned a place in your local LLM setup, here are a couple of ways to help:

- **Star the repository.** It helps other people discover BibuLM.
- **Tell someone about it**: a friend running local models, your homelab community, or a forum post.

## License

BibuLM is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <b>Meet Abribus (Bibu)</b>
  <br>
  <em>Bibu is my cat's surname, and the logo is her face.</em>
  <br><br>
  <img src="assets/readme/bibu.jpg" alt="Abribus (Bibu)" width="340">
</p>
