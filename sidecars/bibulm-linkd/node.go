package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"gvisor.dev/gvisor/pkg/tcpip"
	"gvisor.dev/gvisor/pkg/tcpip/transport/tcp"
	"tailscale.com/control/controlclient"
	"tailscale.com/envknob"
	"tailscale.com/hostinfo"
	"tailscale.com/ipn"
	"tailscale.com/ipn/ipnauth"
	"tailscale.com/ipn/ipnlocal"
	"tailscale.com/ipn/ipnstate"
	"tailscale.com/ipn/store"
	"tailscale.com/net/netmon"
	"tailscale.com/net/tsaddr"
	"tailscale.com/net/tsdial"
	"tailscale.com/tailcfg"
	"tailscale.com/tsd"
	"tailscale.com/types/bools"
	"tailscale.com/types/logid"
	"tailscale.com/types/nettype"
	"tailscale.com/wgengine"
	"tailscale.com/wgengine/netstack"
)

type NodeStatus struct {
	State             string `json:"state"` // starting | needs_login | connecting | connected | error
	AuthURL           string `json:"auth_url,omitempty"`
	Hostname          string `json:"hostname"`
	NodeID            string `json:"node_id,omitempty"`
	TailscaleIP       string `json:"tailscale_ip,omitempty"`
	MagicDNS          string `json:"magic_dns,omitempty"`
	TailnetName       string `json:"tailnet_name,omitempty"`
	AccountLogin      string `json:"account_login,omitempty"`
	AccountName       string `json:"account_name,omitempty"`
	AccessPolicy      string `json:"access_policy"`
	ExposeLocalModels bool   `json:"expose_local_models"`
	Error             string `json:"error,omitempty"`
}

type meshAddr string

func (a meshAddr) Network() string { return "tcp" }
func (a meshAddr) String() string  { return string(a) }

type chanListener struct {
	addr      meshAddr
	connCh    chan net.Conn
	closedCh  chan struct{}
	closeOnce sync.Once
}

func newChanListener(addr string) *chanListener {
	return &chanListener{
		addr:     meshAddr(addr),
		connCh:   make(chan net.Conn, 16),
		closedCh: make(chan struct{}),
	}
}

func (l *chanListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.connCh:
		return c, nil
	case <-l.closedCh:
		return nil, net.ErrClosed
	}
}

func (l *chanListener) Close() error {
	l.closeOnce.Do(func() {
		close(l.closedCh)
	})
	return nil
}

func (l *chanListener) Addr() net.Addr { return l.addr }

func (l *chanListener) handle(c net.Conn) {
	select {
	case l.connCh <- c:
		return
	case <-l.closedCh:
	case <-time.After(time.Second):
	}
	_ = c.Close()
}

type LinkNode struct {
	cfg    Config
	cancel context.CancelFunc

	sys    *tsd.System
	netMon *netmon.Monitor
	dialer *tsdial.Dialer
	ns     *netstack.Impl
	lb     *ipnlocal.LocalBackend

	mu                sync.RWMutex
	status            NodeStatus
	selfUserID        tailcfg.UserID
	tailscaleV4       netip.Addr
	tailscaleV6       netip.Addr
	gatewayPort       int
	accessPolicy      string
	exposeLocalModels bool
	meshServer        *http.Server
	meshLn            *chanListener
	meshStarted       bool
	peers             []DiscoveredPeer
	peersMu           sync.RWMutex

	activeProxyReqs   atomic.Int32
	dialClient        *http.Client
	loopbackTransport *http.Transport
}

func NewLinkNode(ctx context.Context, cfg Config, cancel context.CancelFunc) (*LinkNode, error) {
	if err := os.MkdirAll(cfg.StateDir, 0o700); err != nil {
		return nil, fmt.Errorf("create state dir: %w", err)
	}

	n := &LinkNode{
		cfg:               cfg,
		cancel:            cancel,
		gatewayPort:       cfg.GatewayPort,
		accessPolicy:      normalizePolicy(cfg.AccessPolicy),
		exposeLocalModels: cfg.ExposeLocalModels,
		status: NodeStatus{
			State:             "starting",
			Hostname:          cfg.Hostname,
			AccessPolicy:      normalizePolicy(cfg.AccessPolicy),
			ExposeLocalModels: cfg.ExposeLocalModels,
		},
	}

	n.dialClient = &http.Client{
		Transport: &http.Transport{
			DialContext:           n.dialTailnet,
			MaxIdleConns:          8,
			MaxIdleConnsPerHost:   2,
			IdleConnTimeout:       30 * time.Second,
			ReadBufferSize:        4096,
			WriteBufferSize:       4096,
			ResponseHeaderTimeout: 0, // Allow long LLM prefill / JIT model load
		},
		Timeout: 0, // Streaming SSE responses must not time out
	}

	n.loopbackTransport = &http.Transport{
		MaxIdleConns:        4,
		MaxIdleConnsPerHost: 4,
		IdleConnTimeout:     30 * time.Second,
		ReadBufferSize:      4096,
		WriteBufferSize:     4096,
	}

	return n, nil
}

func (n *LinkNode) dialTailnet(ctx context.Context, network, address string) (net.Conn, error) {
	ipp, err := netip.ParseAddrPort(address)
	if err != nil {
		return nil, fmt.Errorf("invalid tailnet address %q: %w", address, err)
	}
	n.mu.RLock()
	d := n.dialer
	lb := n.lb
	n.mu.RUnlock()
	if d == nil || lb == nil || lb.State() != ipn.Running {
		return nil, fmt.Errorf("tailnet node not connected")
	}
	if _, ok := lb.PeerForIP(ipp.Addr()); !ok {
		return nil, fmt.Errorf("refusing non-tailnet dial to %s", ipp.Addr())
	}
	return d.UserDial(ctx, network, address)
}

// newThrottledUserLogf rate-limits repeated tsnet auth-URL prompts so headless
// logs print the login banner at most once per interval.
func newThrottledUserLogf(interval time.Duration, sink func(string, ...any)) func(string, ...any) {
	var mu sync.Mutex
	var lastAuthLog time.Time
	return func(format string, args ...any) {
		msg := fmt.Sprintf(format, args...)
		if strings.Contains(msg, "To start this tsnet server") {
			mu.Lock()
			now := time.Now()
			if !lastAuthLog.IsZero() && now.Sub(lastAuthLog) < interval {
				mu.Unlock()
				return
			}
			lastAuthLog = now
			mu.Unlock()
		}
		sink("%s", msg)
	}
}

func normalizePolicy(p string) string {
	if p == "same_tailnet" {
		return "same_tailnet"
	}
	return "self_only"
}

func (n *LinkNode) Close() {
	n.mu.Lock()
	ms := n.meshServer
	ln := n.meshLn
	ns := n.ns
	lb := n.lb
	nm := n.netMon
	dl := n.dialer
	sys := n.sys
	n.meshServer = nil
	n.meshLn = nil
	n.ns = nil
	n.lb = nil
	n.netMon = nil
	n.dialer = nil
	n.sys = nil
	n.mu.Unlock()

	if ms != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		_ = ms.Shutdown(ctx)
		cancel()
	}
	if ln != nil {
		_ = ln.Close()
	}
	if ns != nil {
		_ = ns.Close()
	}
	if lb != nil {
		lb.Shutdown()
	}
	if nm != nil {
		nm.Close()
	}
	if dl != nil {
		dl.Close()
	}
	if sys != nil {
		if bus, ok := sys.Bus.GetOK(); ok && bus != nil {
			bus.Close()
		}
	}
	if n.dialClient != nil {
		n.dialClient.CloseIdleConnections()
	}
	if n.loopbackTransport != nil {
		n.loopbackTransport.CloseIdleConnections()
	}
}

func (n *LinkNode) startBackend() error {
	hostinfo.SetPackage("bibulm-linkd")

	debugLog := os.Getenv("BIBULM_LINK_DEBUG") == "1"
	tsLogf := func(format string, args ...any) {
		if debugLog {
			log.Printf("[linkd] "+format, args...)
		}
	}

	sys := tsd.NewSystem()
	netMon, err := netmon.New(sys.Bus.Get(), tsLogf)
	if err != nil {
		return fmt.Errorf("netmon.New: %w", err)
	}

	dialer := &tsdial.Dialer{Logf: tsLogf}
	dialer.SetBus(sys.Bus.Get())

	eng, err := wgengine.NewUserspaceEngine(tsLogf, wgengine.Config{
		EventBus:      sys.Bus.Get(),
		NetMon:        netMon,
		Dialer:        dialer,
		SetSubsystem:  sys.Set,
		ControlKnobs:  sys.ControlKnobs(),
		HealthTracker: sys.HealthTracker.Get(),
		Metrics:       sys.UserMetricsRegistry(),
	})
	if err != nil {
		netMon.Close()
		dialer.Close()
		return fmt.Errorf("NewUserspaceEngine: %w", err)
	}
	sys.Set(eng)
	sys.HealthTracker.Get().SetMetricsRegistry(sys.UserMetricsRegistry())

	ns, err := netstack.Create(
		tsLogf,
		sys.Tun.Get(),
		eng,
		sys.MagicSock.Get(),
		dialer,
		sys.DNSManager.Get(),
		sys.ProxyMapper(),
	)
	if err != nil {
		eng.Close()
		netMon.Close()
		dialer.Close()
		return fmt.Errorf("netstack.Create: %w", err)
	}

	// Cap gVisor TCP socket buffers from 8 MiB/6 MiB down to 512 KiB max to limit idle/stream memory.
	rxBufOpt := tcpip.TCPReceiveBufferSizeRangeOption{Min: 4096, Default: 65536, Max: 524288}
	_ = ns.SetTransportProtocolOption(tcp.ProtocolNumber, &rxBufOpt)
	txBufOpt := tcpip.TCPSendBufferSizeRangeOption{Min: 4096, Default: 65536, Max: 524288}
	_ = ns.SetTransportProtocolOption(tcp.ProtocolNumber, &txBufOpt)

	sys.Tun.Get().Start()
	sys.Set(ns)
	ns.ProcessLocalIPs = true
	ns.ProcessSubnets = false

	meshLn := newChanListener(fmt.Sprintf(":%d", n.cfg.MeshPort))
	tailscaleIPs := func() (netip.Addr, netip.Addr) {
		n.mu.RLock()
		v4, v6 := n.tailscaleV4, n.tailscaleV6
		lbRef := n.lb
		n.mu.RUnlock()
		if !v4.IsValid() && !v6.IsValid() && lbRef != nil {
			if nm := lbRef.NetMapNoPeers(); nm != nil {
				for _, addr := range nm.GetAddresses().All() {
					ip := addr.Addr()
					if ip.Is4() && !v4.IsValid() {
						v4 = ip
					} else if ip.Is6() && !v6.IsValid() {
						v6 = ip
					}
				}
			}
		}
		return v4, v6
	}
	ns.GetTCPHandlerForFlow = func(src, dst netip.AddrPort) (func(net.Conn), bool) {
		if dst.Port() == uint16(n.cfg.MeshPort) {
			v4, v6 := tailscaleIPs()
			if dst.Addr() == v4 || dst.Addr() == v6 {
				return meshLn.handle, true
			}
		}
		return nil, true
	}
	ns.GetUDPHandlerForFlow = rejectAllUDPFlows

	stateFile := filepath.Join(n.cfg.StateDir, "tailscaled.state")
	stStore, err := store.New(tsLogf, stateFile)
	if err != nil {
		_ = meshLn.Close()
		_ = ns.Close()
		eng.Close()
		netMon.Close()
		dialer.Close()
		return fmt.Errorf("store.New: %w", err)
	}
	sys.Set(stStore)

	lb, err := ipnlocal.NewLocalBackend(
		tsLogf,
		logid.PublicID{},
		sys,
		controlclient.LoginDefault|controlclient.LocalBackendStartKeyOSNeutral,
	)
	if err != nil {
		_ = meshLn.Close()
		_ = ns.Close()
		eng.Close()
		netMon.Close()
		dialer.Close()
		return fmt.Errorf("NewLocalBackend: %w", err)
	}
	lb.SetVarRoot(n.cfg.StateDir)

	dialer.UseNetstackForIP = func(ip netip.Addr) bool {
		_, ok := lb.PeerForIP(ip)
		return ok
	}
	dialer.NetstackDialTCP = func(ctx context.Context, dst netip.AddrPort) (net.Conn, error) {
		v4, v6 := tailscaleIPs()
		src := bools.IfElse(dst.Addr().Is6(), v6, v4)
		tcpConn, err := ns.DialContextTCPWithBind(ctx, src, dst)
		if err != nil {
			return nil, err
		}
		return tcpConn, nil
	}
	dialer.NetstackDialUDP = func(ctx context.Context, dst netip.AddrPort) (net.Conn, error) {
		v4, v6 := tailscaleIPs()
		src := bools.IfElse(dst.Addr().Is6(), v6, v4)
		udpConn, err := ns.DialContextUDPWithBind(ctx, src, dst)
		if err != nil {
			return nil, err
		}
		return udpConn, nil
	}

	if err := ns.Start(lb); err != nil {
		lb.Shutdown()
		_ = meshLn.Close()
		_ = ns.Close()
		netMon.Close()
		dialer.Close()
		return fmt.Errorf("netstack.Start: %w", err)
	}

	prefs := ipn.NewPrefs()
	prefs.Hostname = n.cfg.Hostname
	prefs.WantRunning = true
	prefs.ControlURL = n.cfg.ControlURL

	if err := lb.Start(ipn.Options{
		UpdatePrefs: prefs,
		AuthKey:     n.cfg.AuthKey,
	}); err != nil {
		lb.Shutdown()
		_ = meshLn.Close()
		_ = ns.Close()
		netMon.Close()
		dialer.Close()
		return fmt.Errorf("LocalBackend.Start: %w", err)
	}

	n.mu.Lock()
	n.sys = sys
	n.netMon = netMon
	n.dialer = dialer
	n.ns = ns
	n.lb = lb
	n.meshLn = meshLn
	n.mu.Unlock()

	return nil
}

func (n *LinkNode) Run(ctx context.Context) {
	if err := n.startBackend(); err != nil {
		n.setError(fmt.Sprintf("failed to start tailnet backend: %v", err))
		return
	}

	n.mu.RLock()
	lb := n.lb
	n.mu.RUnlock()

	authLogf := newThrottledUserLogf(5*time.Minute, log.Printf)
	st := lb.State()
	if st == ipn.NeedsLogin || envknob.Bool("TSNET_FORCE_LOGIN") {
		if err := lb.StartLoginInteractive(ctx); err != nil && ctx.Err() == nil {
			log.Printf("StartLoginInteractive error: %v", err)
		}
	}

	n.syncStatusFromBackend(lb)
	if n.isConnected() {
		n.ensureMeshListener(ctx)
		n.RefreshPeers(ctx)
	}

	go n.watchBus(ctx, lb, authLogf)

	// Reclaim cold init / FIPS DRBG pages shortly after startup.
	go func() {
		select {
		case <-ctx.Done():
			return
		case <-time.After(3 * time.Second):
			if n.activeProxyReqs.Load() == 0 {
				reclaimMemory()
			}
		}
	}()

	peerTicker := time.NewTicker(15 * time.Second)
	defer peerTicker.Stop()
	reclaimTicker := time.NewTicker(60 * time.Second)
	defer reclaimTicker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-peerTicker.C:
			if n.isConnected() {
				n.RefreshPeers(ctx)
			} else {
				n.syncStatusFromBackend(lb)
			}
		case <-reclaimTicker.C:
			if n.activeProxyReqs.Load() == 0 {
				reclaimMemory()
			}
		}
	}
}

func (n *LinkNode) watchBus(ctx context.Context, lb *ipnlocal.LocalBackend, authLogf func(string, ...any)) {
	loginRequested := lb.State() == ipn.NeedsLogin
	lb.WatchNotifications(ctx, ipn.NotifyInitialState, nil, func(notify *ipn.Notify) bool {
		if notify.BrowseToURL != nil && *notify.BrowseToURL != "" {
			url := *notify.BrowseToURL
			n.mu.Lock()
			n.status.State = "needs_login"
			n.status.AuthURL = url
			n.status.Error = ""
			n.mu.Unlock()
			authLogf("To start this tsnet server, restart with TS_AUTHKEY set, or go to: %s", url)
		}

		if notify.ErrMessage != nil && *notify.ErrMessage != "" {
			n.setError(*notify.ErrMessage)
		}

		if notify.State != nil {
			switch *notify.State {
			case ipn.NeedsLogin:
				n.mu.Lock()
				n.status.State = "needs_login"
				n.mu.Unlock()
				if !loginRequested {
					loginRequested = true
					go func() {
						if err := lb.StartLoginInteractive(ctx); err != nil && ctx.Err() == nil {
							log.Printf("StartLoginInteractive error: %v", err)
						}
					}()
				}
			case ipn.Starting:
				n.mu.Lock()
				if n.status.State != "needs_login" {
					n.status.State = "connecting"
				}
				n.mu.Unlock()
			case ipn.Running:
				loginRequested = false
				n.syncStatusFromBackend(lb)
				n.ensureMeshListener(ctx)
				go func() {
					n.RefreshPeers(ctx)
					time.Sleep(1500 * time.Millisecond)
					if n.activeProxyReqs.Load() == 0 {
						reclaimMemory()
					}
				}()
			}
		}
		return ctx.Err() == nil
	})
}

func (n *LinkNode) syncStatusFromBackend(lb *ipnlocal.LocalBackend) {
	if lb == nil {
		return
	}
	st := lb.StatusWithoutPeers()
	if st == nil {
		return
	}
	n.mu.Lock()
	n.applyStatusLocked(st)
	n.mu.Unlock()
}

func (n *LinkNode) applyStatusLocked(st *ipnstate.Status) {
	switch st.BackendState {
	case "Running":
		n.status.State = "connected"
		n.status.AuthURL = ""
		n.status.Error = ""
	case "NeedsLogin":
		n.status.State = "needs_login"
		if st.AuthURL != "" {
			n.status.AuthURL = st.AuthURL
		}
	case "Starting":
		if n.status.State != "needs_login" {
			n.status.State = "connecting"
		}
	}

	if st.CurrentTailnet != nil {
		n.status.TailnetName = st.CurrentTailnet.Name
	}

	if st.Self != nil {
		n.status.NodeID = string(st.Self.ID)
		var v4, v6 netip.Addr
		for _, ip := range st.Self.TailscaleIPs {
			if ip.Is4() && !v4.IsValid() {
				v4 = ip
			} else if ip.Is6() && !v6.IsValid() {
				v6 = ip
			}
		}
		n.tailscaleV4 = v4
		n.tailscaleV6 = v6
		if len(st.Self.TailscaleIPs) > 0 {
			n.status.TailscaleIP = st.Self.TailscaleIPs[0].String()
		}
		n.status.MagicDNS = st.Self.DNSName
		n.selfUserID = st.Self.UserID
		if profile, ok := st.User[st.Self.UserID]; ok {
			n.status.AccountLogin = profile.LoginName
			n.status.AccountName = profile.DisplayName
		}
	}

	n.status.AccessPolicy = n.accessPolicy
	n.status.ExposeLocalModels = n.exposeLocalModels
}

func (n *LinkNode) ensureMeshListener(ctx context.Context) {
	n.mu.Lock()
	if n.meshStarted || n.meshLn == nil {
		n.mu.Unlock()
		return
	}
	n.meshStarted = true
	ln := n.meshLn
	ms := &http.Server{
		Handler:           n.meshHandler(),
		ReadHeaderTimeout: 15 * time.Second,
	}
	n.meshServer = ms
	n.mu.Unlock()

	addr := fmt.Sprintf(":%d", n.cfg.MeshPort)
	go func() {
		log.Printf("tailnet mesh listener active on %s", addr)
		if err := ms.Serve(ln); err != nil && err != http.ErrServerClosed {
			log.Printf("mesh server error: %v", err)
		}
	}()

	go func() {
		<-ctx.Done()
		_ = ln.Close()
	}()
}

func (n *LinkNode) isConnected() bool {
	n.mu.RLock()
	defer n.mu.RUnlock()
	return n.status.State == "connected"
}

func (n *LinkNode) Status() NodeStatus {
	n.mu.RLock()
	defer n.mu.RUnlock()
	return n.status
}

func (n *LinkNode) setError(msg string) {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.status.State = "error"
	n.status.Error = msg
}

func checkAccessPolicy(policy string, selfUserID, callerUserID tailcfg.UserID) bool {
	if policy == "same_tailnet" {
		return true
	}
	// Default strict mode: only devices belonging to the exact same Tailscale user account.
	return selfUserID != 0 && callerUserID == selfUserID
}

func (n *LinkNode) BridgeHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /bridge/status", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, n.Status())
	})
	mux.HandleFunc("GET /bridge/peers", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, n.Peers())
	})
	mux.HandleFunc("POST /bridge/peers/refresh", func(w http.ResponseWriter, r *http.Request) {
		n.RefreshPeers(r.Context())
		writeJSON(w, http.StatusOK, n.Peers())
	})
	mux.HandleFunc("POST /bridge/config", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			GatewayPort       *int    `json:"gateway_port"`
			AccessPolicy      *string `json:"access_policy"`
			ExposeLocalModels *bool   `json:"expose_local_models"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		n.mu.Lock()
		if req.GatewayPort != nil && *req.GatewayPort > 0 {
			n.gatewayPort = *req.GatewayPort
		}
		if req.AccessPolicy != nil {
			n.accessPolicy = normalizePolicy(*req.AccessPolicy)
			n.status.AccessPolicy = n.accessPolicy
		}
		if req.ExposeLocalModels != nil {
			n.exposeLocalModels = *req.ExposeLocalModels
			n.status.ExposeLocalModels = *req.ExposeLocalModels
		}
		st := n.status
		n.mu.Unlock()
		writeJSON(w, http.StatusOK, st)
	})
	mux.HandleFunc("POST /bridge/logout", func(w http.ResponseWriter, r *http.Request) {
		n.mu.RLock()
		lb := n.lb
		n.mu.RUnlock()
		if lb != nil {
			logoutCtx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
			defer cancel()
			if err := lb.Logout(logoutCtx, ipnauth.Self); err != nil {
				http.Error(w, fmt.Sprintf("logout failed: %v", err), http.StatusInternalServerError)
				return
			}
		}
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		go func() {
			time.Sleep(150 * time.Millisecond)
			n.cancel()
		}()
	})
	mux.HandleFunc("POST /bridge/shutdown", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		go func() {
			time.Sleep(100 * time.Millisecond)
			n.cancel()
		}()
	})
	mux.HandleFunc("/bridge/proxy/", n.handleBridgeProxy)
	return mux
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// rejectAllUDPFlows prevents gVisor netstack from forwarding incoming Tailnet UDP
// packets to 127.0.0.1 on the host OS.
func rejectAllUDPFlows(src, dst netip.AddrPort) (func(nettype.ConnPacketConn), bool) {
	return nil, true
}

// Helper to verify IP strings cleanly when routing proxy calls.
func isValidTailscaleIP(ip string) bool {
	addr, err := netip.ParseAddr(ip)
	return err == nil && tsaddr.IsTailscaleIP(addr)
}
