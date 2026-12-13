#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIDECAR_DIR="$ROOT_DIR/sidecars/bibulm-linkd"
OUT_DIR="$ROOT_DIR/src-tauri/binaries"
mkdir -p "$OUT_DIR"

HOST_TRIPLE="$(rustc -vV | awk '/host:/ { print $2 }')"
TARGET_TRIPLE="${1:-$HOST_TRIPLE}"

case "$TARGET_TRIPLE" in
  x86_64-unknown-linux-gnu)   GOOS=linux;   GOARCH=amd64; EXT="" ;;
  aarch64-unknown-linux-gnu)  GOOS=linux;   GOARCH=arm64; EXT="" ;;
  x86_64-apple-darwin)        GOOS=darwin;  GOARCH=amd64; EXT="" ;;
  aarch64-apple-darwin)       GOOS=darwin;  GOARCH=arm64; EXT="" ;;
  x86_64-pc-windows-msvc)     GOOS=windows; GOARCH=amd64; EXT=".exe" ;;
  aarch64-pc-windows-msvc)    GOOS=windows; GOARCH=arm64; EXT=".exe" ;;
  *) echo "Unsupported target triple: $TARGET_TRIPLE" >&2; exit 1 ;;
esac

TS_OMIT_TAGS="ts_omit_ace,ts_omit_acme,ts_omit_advertiseexitnode,ts_omit_advertiseroutes,ts_omit_androidbin,ts_omit_androiddns,ts_omit_appconnectors,ts_omit_aws,ts_omit_bird,ts_omit_c2n,ts_omit_cachenetmap,ts_omit_captiveportal,ts_omit_capture,ts_omit_cliconndiag,ts_omit_clientmetrics,ts_omit_clientupdate,ts_omit_cloud,ts_omit_colorable,ts_omit_completion,ts_omit_completion_scripts,ts_omit_conn25,ts_omit_connreject,ts_omit_dbus,ts_omit_debug,ts_omit_debugeventbus,ts_omit_debugportmapper,ts_omit_desktop_sessions,ts_omit_doctor,ts_omit_drive,ts_omit_favorites,ts_omit_flashappliance,ts_omit_gro,ts_omit_hujsonconf,ts_omit_identityfederation,ts_omit_iptables,ts_omit_kube,ts_omit_linkspeed,ts_omit_linuxdnsfight,ts_omit_listenrawdisco,ts_omit_logtail,ts_omit_netlog,ts_omit_networkmanager,ts_omit_oauthkey,ts_omit_osrouter,ts_omit_outboundproxy,ts_omit_peerapiclient,ts_omit_peerapiserver,ts_omit_portlist,ts_omit_portmapper,ts_omit_posture,ts_omit_qrcodes,ts_omit_relayserver,ts_omit_remoteconfig,ts_omit_resolved,ts_omit_routecheck,ts_omit_runtimemetrics,ts_omit_sdnotify,ts_omit_serve,ts_omit_serviceclientprefs,ts_omit_ssh,ts_omit_synology,ts_omit_syslog,ts_omit_syspolicy,ts_omit_systray,ts_omit_taildrop,ts_omit_tailnetlock,ts_omit_tap,ts_omit_tpm,ts_omit_tundevstats,ts_omit_unixsocketidentity,ts_omit_useexitnode,ts_omit_useproxy,ts_omit_usermetrics,ts_omit_useroutes,ts_omit_wakeonlan,ts_omit_webbrowser,ts_omit_webclient"

OUT_FILE="$OUT_DIR/bibulm-linkd-${TARGET_TRIPLE}${EXT}"
echo "Building bibulm-linkd for $TARGET_TRIPLE (GOOS=$GOOS GOARCH=$GOARCH)..."
(
  cd "$SIDECAR_DIR"
  go mod tidy
  CGO_ENABLED=0 GOOS="$GOOS" GOARCH="$GOARCH" go build -trimpath -tags="$TS_OMIT_TAGS" -ldflags="-s -w" -o "$OUT_FILE" .
)
echo "Built sidecar: $OUT_FILE"
