# BibuLM-server image (CLI + Tailscale userspace sidecar).
#   docker build -t bibulm-server .
#   docker run -d -p 7429:7429 -v bibulm_data:/data -e TS_AUTHKEY=tskey-... bibulm-server

FROM golang:1.27-bookworm AS go-builder
WORKDIR /src/sidecars/bibulm-linkd
COPY sidecars/bibulm-linkd/ ./
RUN go mod tidy && go mod download
RUN CGO_ENABLED=0 go build -trimpath -tags="ts_omit_ace,ts_omit_acme,ts_omit_advertiseexitnode,ts_omit_advertiseroutes,ts_omit_androidbin,ts_omit_androiddns,ts_omit_appconnectors,ts_omit_aws,ts_omit_bird,ts_omit_c2n,ts_omit_cachenetmap,ts_omit_captiveportal,ts_omit_capture,ts_omit_cliconndiag,ts_omit_clientmetrics,ts_omit_clientupdate,ts_omit_cloud,ts_omit_colorable,ts_omit_completion,ts_omit_completion_scripts,ts_omit_conn25,ts_omit_connreject,ts_omit_dbus,ts_omit_debug,ts_omit_debugeventbus,ts_omit_debugportmapper,ts_omit_desktop_sessions,ts_omit_doctor,ts_omit_drive,ts_omit_favorites,ts_omit_flashappliance,ts_omit_gro,ts_omit_hujsonconf,ts_omit_identityfederation,ts_omit_iptables,ts_omit_kube,ts_omit_linkspeed,ts_omit_linuxdnsfight,ts_omit_listenrawdisco,ts_omit_logtail,ts_omit_netlog,ts_omit_networkmanager,ts_omit_oauthkey,ts_omit_osrouter,ts_omit_outboundproxy,ts_omit_peerapiclient,ts_omit_peerapiserver,ts_omit_portlist,ts_omit_portmapper,ts_omit_posture,ts_omit_qrcodes,ts_omit_relayserver,ts_omit_remoteconfig,ts_omit_resolved,ts_omit_routecheck,ts_omit_runtimemetrics,ts_omit_sdnotify,ts_omit_serve,ts_omit_serviceclientprefs,ts_omit_ssh,ts_omit_synology,ts_omit_syslog,ts_omit_systray,ts_omit_taildrop,ts_omit_tap,ts_omit_tpm,ts_omit_tundevstats,ts_omit_unixsocketidentity,ts_omit_useexitnode,ts_omit_useproxy,ts_omit_usermetrics,ts_omit_useroutes,ts_omit_wakeonlan,ts_omit_webbrowser,ts_omit_webclient" -ldflags="-s -w" -o /out/bibulm-linkd .

FROM rust:1-bookworm AS rust-builder
WORKDIR /src
# The workspace lists src-tauri as a member, so its sources must exist for manifest resolution.
# `cargo build -p bibulm-cli` never compiles it, so no WebKit/GTK packages are needed.
COPY Cargo.toml Cargo.lock* ./
COPY crates ./crates
COPY src-tauri ./src-tauri
RUN cargo build --release -p bibulm-cli \
    && mkdir -p /out && cp target/release/bibulm /out/bibulm

FROM docker:27-cli AS docker-cli

FROM debian:bookworm-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libssl3 libvulkan1 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=rust-builder /out/bibulm /usr/local/bin/bibulm
COPY --from=go-builder /out/bibulm-linkd /usr/local/bin/bibulm-linkd

ENV BIBULM_DATA_DIR=/data
ENV BIBULM_PORT=7429
RUN mkdir -p /data
VOLUME ["/data"]
EXPOSE 7429

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${BIBULM_PORT:-7429}/health" || exit 1'

ENTRYPOINT ["bibulm"]
CMD ["serve", "--lan"]
