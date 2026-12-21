<p align="center">
  <img src="assets/readme/logo.png" alt="BibuLM" width="128">
</p>

<h1 align="center">BibuLM</h1>

<h3 align="center">Full llama.cpp, Strata, Basalt &amp; vLLM control. Native, fast, and open source.</h3>

<p align="center">
  A lightweight, GPU-accelerated native <b>Rust + GPUI</b> desktop workbench (Direct3D 11 / Metal / Vulkan, zero WebView2/Electron overhead — alongside legacy Tauri v2 installers) and <b>BibuLM-server</b> for running, benchmarking, and serving local LLMs directly on upstream <code>llama.cpp</code>, <code>Strata</code> (MoE GGUF), <code>Basalt</code>, and <code>vLLM</code> (Docker).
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

Today, running local LLMs with a desktop interface forces an awkward trade-off: existing open-source tools are often incomplete — hiding or lagging behind real inference engine capabilities — while the more complete desktop options are closed source. BibuLM is built to give you both: complete, first-class control over `llama.cpp`, `Strata`, `Basalt`, and `vLLM`, entirely in the open.

<table>
<tr>
<td width="50%" valign="top">

### Complete control, fully open source

No dumbed-down presets and no closed-source binary walls. BibuLM is MIT-licensed and exposes real `llama.cpp`, `Strata`, `Basalt`, and `vLLM` parameters directly — from KV cache quantization (`nvfp4`, `fp8`, `q8_0`, `int8`, `q4_0`, `k8v4`) and Flash Attention to custom tensor overrides, speculative / MTP decoding, and full `vllm serve`, `strata launch`, &amp; `llama-server` flags.

### Direct upstream `llama.cpp`, `Strata`, `Basalt` &amp; `vLLM`

Pull official `ggml-org/llama.cpp` releases (CUDA with auto-matched CUDART DLLs, Vulkan, ROCm/HIP, SYCL, OpenVINO, or CPU), `Niko1221/Strata` headless CLI (auto-detected or 1-click installed without Strata Desktop UI — 3-tier VRAM/RAM/NVMe MoE engine with adaptive hot-expert cache &amp; MTP sidecar for Qwen3/Qwen4 MoE, DeepSeek MoE, Inkling, Ornith, and Hy4 Flash GGUFs), `jesdga95/basalt` builds (NVIDIA Blackwell `sm_120`/`sm_121` with CUDA 13 &amp; Python `.venv` setup), or manage **vLLM Docker containers** (`vllm/vllm-openai` CUDA &amp; `vllm/vllm-openai-rocm`, including Docker-in-Docker sibling orchestration) directly inside the app.

### Built for modern models

Pure-Rust GGUF v2/v3, `.basalt` v2, and Safetensors / Hugging Face `config.json` inspectors (including **Qwen4** MoE / Gated DeltaNet / QSA / PLE / MTP, **Gemma 4**, and **DeepSeek** MLA) read model metadata in milliseconds, automatically recommend **Strata** (`STRATA REC.`) on supported MoE GGUFs, estimate exact 2-tier / 3-tier VRAM vs. RAM placement before loading, let you toggle vision (`mmproj`) whenever you don't need it, and expose full thinking/reasoning controls.

</td>
<td width="50%" valign="top">

### Drop-in OpenAI &amp; Anthropic gateway

Serve your local and linked models on `http://127.0.0.1:1234` with OpenAI-compatible endpoints and Anthropic `/v1/messages` support for tools like Claude Code — complete with model alias routing, JIT loading, and idle auto-unload.

### Your devices, your own mesh

Use **BibuLM Link** to connect your laptop, desktop, and **BibuLM-server** GPU nodes over your personal Tailscale / Headscale network — or connect directly by IP/URL over LAN or an existing Tailscale/VPN.

### Native &amp; lightweight

Built with Rust and **GPUI** (Direct3D 11 / Metal / Vulkan GPU-accelerated rendering) instead of Electron or WebView2 — running as a **single native process** instead of 7 WebView2 processes, cutting active Windows Working Set by **~95%** (~5 MB active, ~1–5 MB tray-only), threads by **66%**, and handles by **77%**, so your RAM and VRAM stay free for models and KV cache, alongside live VRAM/RAM spillover verification and built-in `llama-bench`, `strata bench run`, `basalt-bench`, and `vllm bench serve` matrices.

</td>
</tr>
</table>

## Quick start

1. **Install BibuLM** — Download the latest package for your platform from [GitHub Releases](https://github.com/Capybaraclette/Bibulm/releases): the native GPU-accelerated GPUI desktop build (`BibuLM-GPUI-windows-x86_64.zip`, `BibuLM-GPUI-linux-x86_64.tar.gz`, `BibuLM-GPUI-macos-aarch64.tar.gz`) or the platform Tauri installers (`.exe` / `.msi` on Windows, `.dmg` on macOS Apple Silicon, `.deb` / `.rpm` / `.AppImage` on Linux) and launch the app.

2. **Download or configure a runtime** — Open **Runtime** (`Ctrl + Shift + R`) in the sidebar. BibuLM detects your hardware and highlights the recommended official `ggml-org/llama.cpp` build (CUDA + CUDART, Vulkan, ROCm/HIP, OpenVINO, or CPU), **Strata (MoE GGUF)** via `Detect & Register` or the headless CLI installer, `jesdga95/basalt` on NVIDIA Blackwell (`sm_120`/`sm_121`) GPUs, or **vLLM (Docker · Safetensors)** images (`vllm/vllm-openai` CUDA / ROCm or custom Docker image). Click **Install** / **Pull Docker Image** to activate it.

3. **Download or open a model** — Open **Model Search** to search HuggingFace `GGUF`, `.basalt`, and `Safetensors` repositories with live VRAM fit verdicts and resumable downloads. Already have local `.gguf`, `.basalt`, or Safetensors folders? Add them in **Library**, or launch any HuggingFace repo directly with vLLM via **Open with vLLM** (e.g. `Qwen/Qwen4-35B-A3B-FP8`).

4. **Load your model** — Press `Ctrl + L` (or click **+ Load Model** in **Model Server**). Supported MoE GGUFs automatically pre-select **Strata** (`Recommandé`) when installed (with a 1-click switch back to `llama.cpp`), and expose context size, GPU offloading, KV cache precision (`nvfp4`, `fp8`, `q8_0`; Strata `--kv`: `auto`, `int8`, `q4_0`, `k8v4`, `fp16`), vLLM `gpu-memory-utilization`, Qwen4 Optimal / Long Context recipes, or discovered `--help` flags. Press `Ctrl + Enter` to load — your model is immediately ready in **Benchmark / API Playground** and served at **`http://127.0.0.1:1234/v1`**.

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
| **Runtime Manager** | Fetch official `ggml-org/llama.cpp` GitHub releases (`bXXXX`) across Windows (`x64`/`arm64`), Linux (`x64`/`arm64`), and macOS (`arm64`), `Niko1221/Strata` CLI (auto-detection of existing `strata` CLI + headless 1-click installer without GUI), `jesdga95/basalt` releases for NVIDIA Blackwell (`sm_120`/`sm_121`), plus **vLLM Docker** channels (`vllm/vllm-openai` CUDA &amp; `vllm/vllm-openai-rocm`) · Docker &amp; GPU toolkit prerequisite check (`docker`, NVIDIA Container Toolkit, ROCm `/dev/kfd`) · multiple versions side-by-side · register custom binaries or custom Docker images |
| **GGUF, Basalt, Safetensors &amp; Memory Engine** | Pure-Rust GGUF v2/v3, `.basalt` v2, and Safetensors / Hugging Face `config.json` header inspectors (Qwen4 MoE/Gated DeltaNet/QSA/PLE/MTP, Gemma 4, DeepSeek MLA, vision, reasoning) · automatic `"STRATA REC."` badge &amp; pre-selection on supported MoE GGUFs (including split PLE/ngram layouts) · live 2-tier and 3-tier (VRAM/RAM/NVMe) placement estimates before loading (including Strata adaptive hot-expert cache, vLLM `nvfp4`/`fp8` KV, QSA indexer cache, CPU-offloaded PLE/N-gram RAM, `--gpu-memory-utilization`, and CUDA graph budget) · GPU/CPU layer offloading (`-ngl`), Custom Tensor Overrides (`-ot`), and `--cpu-offload-gb` · load-time VRAM guardrails |
| **Reasoning &amp; Controls** | Effort levels (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), `enable_thinking` toggle, token budgets, `--reasoning-parser` (`qwen4`, `qwen3`, `deepseek_r1`, `gemma4`), and `--tool-call-parser` (`qwen4`, `qwen3_xml`, `hermes`, etc.) · KV cache quantization (`-ctk`/`-ctv`, Strata `--kv auto`/`int8`/`q4_0`/`k8v4`/`fp16`, Basalt `--kv`, vLLM `--kv-cache-dtype nvfp4`/`fp8`), Flash Attention (`-fa`), RoPE/YaRN scaling, speculative / MTP decoding (`-md`, `--spec`, `--speculative-config`), full searchable `llama-server`, `strata launch`, &amp; `vllm serve` (`--help=all`) flag catalogs, live CLI / `docker run` preview, and raw CLI override editor |
| **Models &amp; Library** | Search HuggingFace `GGUF`, `.basalt`, and `Safetensors` repos with capability badges (Vision, Reasoning, MoE, MTP) and sanitized READMEs · grouped quantizations with live VRAM fit verdicts · persistent pause/resume HTTP Range downloads with SHA-256 verification · recursive local library scanning including Safetensors directories, auto-paired `ngram` PLE shards (skipping Strata internal prepared caches), &amp; direct `hf://org/model` inspection for vLLM |
| **API Gateway** | Local `axum` reverse-proxy gateway on `http://127.0.0.1:1234` · OpenAI endpoints (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`) · **Anthropic `/v1/messages` &amp; `/v1/messages/count_tokens`** with `x-api-key` auth for Claude Code · exact &amp; glob Model Alias Routing + fallback · SSE streaming, CORS, LAN toggle, JIT model loading (with Strata auto-selection when recommended), idle TTL auto-unload, SHA-256 API keys, and rotating logs |
| **Benchmark &amp; Telemetry** | Interactive multi-turn API Playground (Vision upload, Tools JSON + `tool_calls`, Structured JSON Schema, KV prefix cache telemetry) · multi-config `llama-bench`, `strata bench run`, `basalt-bench`, and `vllm bench serve` (TTFT, TPOT, Req/s) sweeps · SQLite benchmark history with CSV/JSON export · live Prometheus `/metrics` &amp; `/slots` + Strata JSON metrics telemetry and GPU VRAM vs. RAM / WDDM spillover verification |
| **Desktop App** | Native GPU-accelerated **Rust + GPUI** app (`bibulm-gpui`) with Direct3D 11 / Metal / Vulkan rendering and embedded icon &amp; system tray (single process vs 7 WebView2 processes, ~95% lower Working Set, −66% threads, −77% handles on Windows, ~1–5 MB tray-only) · legacy Tauri v2 installers also shipped · automatic Windows updates with `SHA256SUMS.txt` verification · OS process cleanup (`Job Objects` / `PR_SET_PDEATHSIG` + `strata launch --stop` + Docker container cleanup) · OS-encrypted tokens (Windows DPAPI) · keyboard shortcuts |
| **BibuLM Link** | BYO Tailscale / Headscale mesh via a stripped embedded Tailscale userspace engine (`ipnlocal` + WireGuard + gVisor `netstack`, ~1–5 MB resident RAM) plus Direct URL connections — discover your remote GPUs, stream remote models through your local API gateway, and trigger remote loads (including Strata &amp; vLLM Docker), unloads, runtime installs, and model downloads |
| **BibuLM-server** | Docker-ready remote GPU server (`capybaraclette/bibulm:latest`) with bundled Docker CLI for dynamic sibling `vllm/vllm-openai` container orchestration — runs the inference gateway on port `7429`, joins your BibuLM Link tailnet or accepts direct LAN/VPN connections, and lets BibuLM Desktop &amp; CLI manage runtimes and models remotely |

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
      # --- vLLM sibling Docker container orchestration ---
      # Mount Docker socket so bibulm-server can dynamically launch & stop `vllm/vllm-openai` containers:
      # - /var/run/docker.sock:/var/run/docker.sock
      # - vllm_hf_cache:/root/.cache/huggingface
    environment:
      BIBULM_DEVICE_NAME: ${BIBULM_DEVICE_NAME:-bibulm-docker}
      BIBULM_ACCESS_POLICY: ${BIBULM_ACCESS_POLICY:-self_only}
      BIBULM_VLLM_HF_CACHE: ${BIBULM_VLLM_HF_CACHE:-vllm_hf_cache}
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
  vllm_hf_cache:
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
| `BIBULM_VLLM_HF_CACHE` | Docker volume or host path mounted to `/root/.cache/huggingface` in sibling vLLM containers (default: `vllm_hf_cache`). |
| `HF_TOKEN` | Optional HuggingFace token for gated/private GGUF, Safetensors &amp; vLLM repos (`hf://...`) and higher API rate limits. |
| `GITHUB_TOKEN` | Optional GitHub token to avoid anonymous rate limits when fetching `llama.cpp`, `Strata`, `Basalt`, and `vLLM` runtime releases. |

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
