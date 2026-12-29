package main

// Clients that ask and don't read, over HTTP/1.1 and HTTP/2: they cost their own connection
// and nobody else's, and a slow line or a slow model is not mistaken for one.

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// h2Server is the real HTTP server settings behind TLS, and a client that speaks HTTP/2.
func h2Server(t *testing.T, eng Engine, build []byte, mod func(*Config)) (*limitListener, string, *http.Transport) {
	t.Helper()
	cfg := testConfig()
	cfg.MaxConns, cfg.WriteTimeout = 10, 300*time.Millisecond
	if mod != nil {
		mod(&cfg)
	}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	s := NewServer(cfg, eng, log)
	s.build = build
	ts := httptest.NewUnstartedServer(nil)
	ts.Config = newHTTPServer(cfg, s.Handler(), nil, context.Background(), log)
	ll := limitConns(ts.Listener, cfg.MaxConns).(*limitListener)
	ts.Listener = ll
	ts.EnableHTTP2 = true
	ts.StartTLS()
	t.Cleanup(ts.Close)
	tr := ts.Client().Transport.(*http.Transport).Clone()
	tr.ForceAttemptHTTP2 = true
	t.Cleanup(tr.CloseIdleConnections)
	return ll, ts.URL, tr
}

func (l *limitListener) open() (conns, writing int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	for c := range l.conns {
		writing += c.out
	}
	return len(l.conns), writing
}

// A stream over HTTP/2 goes on when the model takes longer for a token than the client has
// for reading one.
func TestHTTP2StreamOutlivesWriteTimeout(t *testing.T) {
	f := newFake("a", "b", "c")
	f.delay = 700 * time.Millisecond
	_, url, tr := h2Server(t, f, nil, nil)
	r, err := (&http.Client{Transport: tr}).Post(url+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	b, err := io.ReadAll(r.Body)
	if r.ProtoMajor != 2 || err != nil || !strings.HasSuffix(string(b), "data: [DONE]\n\n") {
		t.Fatalf("%s: %v %q", r.Proto, err, b)
	}
}

// stopConn is a connection whose client stops reading when told so.
type stopConn struct {
	net.Conn
	stop *atomic.Bool
	gone chan struct{}
}

func (c stopConn) Read(b []byte) (int, error) {
	if c.stop.Load() {
		<-c.gone
	}
	return c.Conn.Read(b)
}

// An HTTP/2 client that takes nothing more from its connection loses it, also when its
// streams' windows are open: the write to the socket itself has a deadline.
func TestHTTP2StalledConnectionEnds(t *testing.T) {
	ll, url, tr := h2Server(t, newFake("a"), []byte(`"`+strings.Repeat("b", 24<<20)+`"`), nil)
	var stop atomic.Bool
	gone := make(chan struct{})
	defer close(gone)
	tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		c, err := (&net.Dialer{}).DialContext(ctx, network, addr)
		if err != nil {
			return nil, err
		}
		c.(*net.TCPConn).SetReadBuffer(4096)
		return stopConn{c, &stop, gone}, nil
	}
	tr.HTTP2 = &http.HTTP2Config{MaxReceiveBufferPerConnection: 1 << 30, MaxReceiveBufferPerStream: 1 << 30}
	hc := &http.Client{Transport: tr}
	r, err := hc.Get(url + "/healthz")
	if err != nil || r.ProtoMajor != 2 {
		t.Fatal(r, err)
	}
	io.Copy(io.Discard, r.Body)
	r.Body.Close()
	time.Sleep(50 * time.Millisecond) // the client has read what there is
	stop.Store(true)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	for range 3 {
		req, _ := http.NewRequestWithContext(ctx, "GET", url+"/v1/build", nil)
		go func() {
			if r, err := hc.Do(req); err == nil { // not read, and open until the test ends
				<-ctx.Done()
				r.Body.Close()
			}
		}()
	}
	waitFor(t, "the answers to start", func() bool { _, n := ll.open(); return n > 0 })
	// the write's deadline, and up to 5 s that crypto/tls has for its last message
	for end := time.Now().Add(10 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		if n, _ := ll.open(); n == 0 {
			break
		}
		if time.Now().After(end) {
			t.Fatal("a client that takes nothing keeps its connection")
		}
	}
}

// Clients that don't read answers that need no engine hold every connection: a new client
// gets the place of one of them. Those that do read keep theirs.
func TestStalledOutputsMakeRoom(t *testing.T) {
	const max = 4
	cfg := testConfig()
	cfg.WriteTimeout = time.Minute
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	s := NewServer(cfg, newFake("a"), log)
	s.build = []byte(`"` + strings.Repeat("b", 24<<20) + `"`)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ll := limitConns(ln, max).(*limitListener)
	hs := newHTTPServer(cfg, s.Handler(), nil, context.Background(), log)
	go serve(hs, ll)
	defer hs.Close()
	for range max {
		c, err := net.Dial("tcp", ln.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		c.(*net.TCPConn).SetReadBuffer(4096)
		fmt.Fprint(c, "GET /v1/build HTTP/1.1\r\nHost: t\r\n\r\n")
	}
	waitFor(t, "every connection to have an answer nobody reads", func() bool { _, n := ll.open(); return n == max })
	hc := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, Timeout: 5 * time.Second}
	get := func() error {
		r, err := hc.Get("http://" + ln.Addr().String() + "/healthz")
		if err == nil {
			r.Body.Close()
		}
		return err
	}
	if get() == nil {
		t.Error("a connection lost its place at once, while its client could still be reading")
	}
	time.Sleep(stalled + 100*time.Millisecond)
	if err := get(); err != nil {
		t.Errorf("a new client gets no place: %v", err)
	}
}

// deadlines notes what a statusWriter allows, for a client that takes wait for each piece.
type deadlines struct {
	http.ResponseWriter
	wait  time.Duration
	given []time.Duration
}

func (d *deadlines) Write(b []byte) (int, error) { time.Sleep(d.wait); return len(b), nil }
func (d *deadlines) Flush()                      {}
func (d *deadlines) SetWriteDeadline(t time.Time) error {
	if t.IsZero() {
		d.given = append(d.given, 0)
	} else {
		d.given = append(d.given, time.Until(t).Round(10*time.Millisecond))
	}
	return nil
}

// Every piece has the write timeout; what a client that reads far too slowly has left gets
// less, down to nothing; and after a flush there is no deadline.
func TestAnswerHasToKeepGoing(t *testing.T) {
	d := &deadlines{ResponseWriter: httptest.NewRecorder()}
	w := &statusWriter{ResponseWriter: d, timeout: 10 * time.Second}
	if n, err := w.Write(make([]byte, 5*writePiece/2)); n != 5*writePiece/2 || err != nil || len(d.given) != 3 {
		t.Fatal(n, err, d.given)
	}
	w.Flush()
	if fmt.Sprint(d.given) != "[10s 10s 10s 10s 0s]" {
		t.Errorf("a client that reads: %v", d.given)
	}
	// 1 MiB at 16 KiB a second is 64 s, and the timeout is 10
	w = &statusWriter{ResponseWriter: d, timeout: 10 * time.Second, bytes: 1 << 20}
	for waited, want := range map[time.Duration]time.Duration{60 * time.Second: 10 * time.Second, 70 * time.Second: 4 * time.Second, 80 * time.Second: 0} {
		w.waited, d.given = waited, nil
		if w.arm(); d.given[0] != want {
			t.Errorf("after %v of waiting for the client: %v, want %v", waited, d.given[0], want)
		}
	}
	d.wait, d.given = 20*time.Millisecond, nil
	w = &statusWriter{ResponseWriter: d, timeout: time.Second}
	w.Write(make([]byte, 3*writePiece))
	if w.waited < 60*time.Millisecond || w.bytes != 3*writePiece {
		t.Errorf("waited %v for %d bytes", w.waited, w.bytes)
	}
}

func TestOutputPlaces(t *testing.T) {
	var o outputs
	var back []func()
	for range maxClientOutputs {
		back = append(back, o.take("a"))
	}
	if o.take("a") != nil {
		t.Error("one client has more than its places")
	}
	for i := range maxOutputs - maxClientOutputs {
		f := o.take(fmt.Sprint("b", i/maxClientOutputs))
		if f == nil {
			t.Fatal("another client gets no place", i)
		}
		back = append(back, f)
	}
	if o.take("c") != nil {
		t.Error("more places than there are")
	}
	for _, f := range back {
		f()
	}
	if o.n != 0 || len(o.by) != 0 {
		t.Error("places are lost", o.n, o.by)
	}
	// the routes say so, and health checks don't need a place
	s, ts := newTestServer(t, newFake("a"), nil)
	for range maxClientOutputs {
		s.outputs.take("127.0.0.1")
	}
	for path, want := range map[string]int{"/metrics": 503, "/v1/models": 503, "/v1/build": 503, "/healthz": 200, "/readyz": 200} {
		r, err := http.Get(ts.URL + path)
		if err != nil || r.StatusCode != want {
			t.Error(path, r, err)
			continue
		}
		r.Body.Close()
	}
}
