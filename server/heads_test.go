package main

// What a connection makes the server hold before anybody knows who it is: the heads of its requests, whatever is in
// them, and the bodies it never finishes.  As bodies_test.go for what comes before a body: each form is sent on many
// connections, all of which then stop, and the heap says what one of them costs.  The server takes TIE_MAX_CONNECTIONS.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/binary"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"runtime/metrics"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	// connectionMost: what a connection without a token may keep, its goroutines' stacks too.
	connectionMost = 80 << 10
	// headMost: and one whose head isn't all there.
	headMost = 192 << 10
	// streamMost: and each request of an HTTP/2 connection.
	streamMost = 96 << 10
)

type head struct {
	name string
	on   int
	send []byte
}

const (
	onHTTP   = iota // plain HTTP
	onH2            // HTTP/2, after the handshake
	onH2Cert        // the same where the server wants certificates of its clients, and this one has one
	onTLS           // where a handshake belongs
)

// handshakes that aren't finished.
func h0Heads() []head {
	hello := func(says, comes int) []byte { // a ClientHello of a length, and how much of it comes, in records
		b := append([]byte{1, byte(says >> 16), byte(says >> 8), byte(says)}, make([]byte, comes)...)
		var out []byte
		for len(b) > 0 {
			n := min(len(b), 1<<14)
			out = append(append(out, 22, 3, 1, byte(n>>8), byte(n)), b[:n]...)
			b = b[n:]
		}
		return out
	}
	return []head{
		{"HTTP, nothing said", onHTTP, nil}, {"TLS, nothing said", onTLS, nil}, {"TLS, a record's first byte", onTLS, []byte{22}},
		{"TLS, a short hello, unfinished", onTLS, hello(500, 400)}, {"TLS, a record of 16 KiB, unfinished", onTLS, hello(16000, 15000)},
		{"TLS, a hello of 64 KiB, unfinished", onTLS, hello(65535, 65000)}, {"TLS, a hello of 1 MiB, unfinished", onTLS, hello(1<<20, 200<<10)},
	}
}

func h1Heads() (out []head) {
	const room = 60 << 10
	line := "GET /healthz HTTP/1.1\r\nHost: t\r\n"
	many := func(form func(i int) string) string {
		var b strings.Builder
		for i := 0; b.Len() < room; i++ {
			b.WriteString(form(i))
		}
		return b.String()
	}
	fields := map[string]string{
		"one long value":         "X-A: " + strings.Repeat("a", room) + "\r\n",
		"one long name":          "X-" + strings.Repeat("a", room) + ": a\r\n",
		"many names":             many(func(i int) string { return fmt.Sprintf("%x:\r\n", i) }),
		"many names with values": many(func(i int) string { return fmt.Sprintf("X-%x: %x\r\n", i, i) }),
		"one name again":         many(func(i int) string { return "a:\r\n" }),
		"a known name again":     many(func(i int) string { return "Cookie:a\r\n" }),
		"many tokens":            many(func(i int) string { return "Authorization: Bearer a\r\n" }),
		"many proxies":           many(func(i int) string { return "X-Forwarded-For: 1.1.1.1\r\n" }),
	}
	for name, f := range fields {
		out = append(out, head{"HTTP/1.1, " + name + ", the head unfinished", onHTTP, []byte(line + f)})
		for what, path := range map[string]string{"chunks": "POST /v1/chat/completions", "chunks to nowhere": "POST /x"} {
			l := path + " HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n"
			out = append(out, head{"HTTP/1.1, " + name + ", " + what + " unfinished", onHTTP, []byte(l + f + "\r\n5\r\nabc")})
		}
	}
	for name, p := range map[string]string{"a": strings.Repeat("a", room), "%41": strings.Repeat("%41", room/3), "names": "?" + strings.Repeat("a&", room/2), "slashes": strings.Repeat("/", room), "dots": strings.Repeat("../", room/3)} {
		out = append(out, head{"HTTP/1.1, a path of " + name + ", unfinished", onHTTP, []byte("GET /" + p + " HTTP/1.1\r\nHost: t\r\n")})
		out = append(out, head{"HTTP/1.1, a path of " + name + " and a body", onHTTP, []byte("POST /" + p + " HTTP/1.1\r\nHost: t\r\nContent-Length: 100\r\n\r\na")})
	}
	ext := "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n\r\n"
	out = append(out, head{"HTTP/1.1, a chunk's extension", onHTTP, []byte(ext + "1;" + strings.Repeat("a", room) + "\r\n")},
		head{"HTTP/1.1, chunks of one byte", onHTTP, []byte(ext + strings.Repeat("1\r\n \r\n", room/6))},
		head{"HTTP/1.1, a long trailer", onHTTP, []byte(ext + "0\r\n" + fields["many names"])},
		head{"HTTP/1.1, requests one after the other", onHTTP, []byte(strings.Repeat("GET /x HTTP/1.1\r\nHost: t\r\n\r\n", 2000))})
	return out
}

// h2frame is a frame of HTTP/2.
func h2frame(kind, flags byte, stream uint32, p []byte) []byte {
	b := []byte{byte(len(p) >> 16), byte(len(p) >> 8), byte(len(p)), kind, flags}
	return append(binary.BigEndian.AppendUint32(b, stream), p...)
}

// h2Heads: a hundred requests on a connection, none of whose answers the client takes.
func h2Heads() (out []head) {
	lit := func(index byte, name, value string) []byte { // a field with a name of its own; index 0x40: remembered
		b := append([]byte{index, byte(len(name))}, name...)
		n := len(value)
		if n < 127 {
			return append(append(b, byte(n)), value...)
		}
		b, n = append(b, 127), n-127
		for ; n >= 128; n >>= 7 {
			b = append(b, byte(n&127|128))
		}
		return append(append(b, byte(n)), value...)
	}
	start := append([]byte("PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"), h2frame(4, 0, 0, []byte{0, 4, 0, 0, 0, 0})...) // no room for answers
	for what, method := range map[string]string{"GET /healthz": "GET", "POST /v1/chat/completions": "POST"} {
		path := strings.TrimPrefix(what, method+" ")
		base := bytes.Join([][]byte{lit(0, ":method", method), lit(0, ":path", path), lit(0, ":scheme", "https"), lit(0, ":authority", "t")}, nil)
		for name, fields := range map[string][]byte{
			"nothing more":         nil,
			"one field again":      bytes.Repeat([]byte{0x80 | 62}, 1800), // (the last one remembered)
			"one long field again": bytes.Repeat([]byte{0x80 | 62}, 15),
			"many names": func() []byte {
				var b []byte
				for i := range 1700 {
					b = append(b, lit(0, fmt.Sprintf("%x", i), "")...)
				}
				return b
			}(),
		} {
			for _, end := range []byte{4, 5, 0} { // END_HEADERS, with END_STREAM too, and neither
				b := bytes.Clone(start)
				for i := range 100 {
					first := base
					if i == 0 && name == "one field again" {
						first = append(bytes.Clone(base), lit(0x40, "a", "")...)
					}
					if i == 0 && name == "one long field again" {
						first = append(bytes.Clone(base), lit(0x40, "a", strings.Repeat("a", 4000))...)
					}
					b = append(b, h2frame(1, end, uint32(2*i+1), append(bytes.Clone(first), fields...))...)
					if end == 0 {
						break // (nothing else may come before the head's end)
					}
				}
				out = append(out, head{fmt.Sprintf("HTTP/2, %s, %s, flags %d", what, name, end), onH2, b})
			}
		}
	}
	return out
}

func TestHeadsAreBounded(t *testing.T) {
	conns := 128
	if n, err := strconv.Atoi(os.Getenv("HEADS_CONNS")); err == nil { // (2048: as many as the server takes by itself)
		conns = n
	}
	ca := newTestCA(t, "CA")
	cert, key := ca.issue(t, "server")
	client, err := tls.X509KeyPair(ca.issue(t, "client"))
	if err != nil {
		t.Fatal(err)
	}
	pair := []string{filepath.Join(t.TempDir(), "crt"), filepath.Join(t.TempDir(), "key"), filepath.Join(t.TempDir(), "ca")}
	writeFile(t, pair[2], ca.pem)
	writeFile(t, pair[0], cert)
	writeFile(t, pair[1], key)
	all := slices.Concat(h0Heads(), h1Heads(), h2Heads())
	for _, x := range h2Heads() {
		if strings.Contains(x.name, "many names") {
			all = append(all, head{x.name + ", with a certificate", onH2Cert, x.send})
		}
	}
	for _, x := range all {
		if !strings.Contains(x.name, os.Getenv("HEADS_ONLY")) {
			continue
		}
		cfg := testConfig()
		cfg.APIKey, cfg.WriteTimeout, cfg.MaxConns = "secret", time.Minute, conns
		s := NewServer(cfg, newFake("a"), slog.New(slog.NewTextHandler(io.Discard, nil)))
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		var conf *tls.Config
		if x.on != onHTTP {
			cfg.TLSCert, cfg.TLSKey = pair[0], pair[1]
			if x.on == onH2Cert {
				cfg.TLSClientCA = pair[2]
			}
			if conf, _, err = newTLSConfig(cfg, s.log); err != nil {
				t.Fatal(err)
			}
		}
		hs := newHTTPServer(cfg, s.Handler(), conf, context.Background(), s.log)
		ll := limitConns(ln, conns).(*limitListener)
		go serve(hs, ll)
		used := func() int64 {
			var m runtime.MemStats
			live := []metrics.Sample{{Name: "/gc/heap/live:bytes"}} // (not what busy connections threw away since the collection)
			runtime.GC()
			runtime.GC()
			metrics.Read(live)
			runtime.ReadMemStats(&m)
			return int64(live[0].Value.Uint64() + m.StackInuse)
		}
		var open []net.Conn
		dial := func() net.Conn {
			c, err := net.Dial("tcp", ln.Addr().String())
			if err == nil && (x.on == onH2 || x.on == onH2Cert) {
				conf := &tls.Config{InsecureSkipVerify: true, NextProtos: []string{"h2", "http/1.1"}}
				if x.on == onH2Cert {
					conf.Certificates = []tls.Certificate{client}
				}
				c = tls.Client(c, conf)
				err = c.(*tls.Conn).Handshake()
			}
			if err != nil {
				t.Fatal(err)
			}
			open = append(open, c)
			return c
		}
		before := used()
		for range conns { // (the test's own ends count, too)
			dial()
		}
		for _, c := range open {
			c.SetWriteDeadline(time.Now().Add(5 * time.Second))
			c.Write(x.send) // (what's refused is closed: an error is fine)
		}
		var most int64
		for range 12 { // the most of a few looks
			time.Sleep(15 * time.Millisecond)
			now := used() - before
			if os.Getenv("HEADS_LOG") != "" {
				ll.mu.Lock()
				t.Log(now>>10, "KiB", ll.h2, "of", len(ll.conns), "connections speak HTTP/2", runtime.NumGoroutine(), "goroutines")
				ll.mu.Unlock()
			}
			most = max(most, now)
		}
		may := int64(conns)*connectionMost + int64(min(conns, maxHeads))*headMost
		if x.on == onH2 || x.on == onH2Cert {
			may += maxHTTP2 * maxStreams * streamMost
		}
		t.Logf("%6d KiB for %d connections: %s, %d bytes sent on each", most>>10, conns, x.name, len(x.send))
		if most > may {
			t.Errorf("%s: %d KiB for %d connections, more than %d", x.name, most>>10, conns, may>>10)
		}
		for _, c := range open {
			c.Close()
		}
		hs.Close()
	}
}

// A client that behaves notices nothing of the limits: 64 requests at once over one connection, and clients beyond maxHTTP2.
func TestManyClientsAtOnce(t *testing.T) {
	eng := newFake("a")
	eng.delay = 2 * time.Millisecond
	f := startTLS(t, eng, func(c *Config) { c.QueueSize, c.MaxConns, c.MaxPending, c.RequestTimeout = 64, 200, 64, time.Minute }, nil)
	ask := func(c *http.Client) (int, int) {
		r, err := c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			t.Error(err)
			return 0, 0
		}
		defer r.Body.Close()
		io.Copy(io.Discard, r.Body)
		return r.StatusCode, r.ProtoMajor
	}
	for _, h2 := range []bool{true, false} {
		c := f.client(h2, nil)
		if n, proto := ask(c); n != 200 || (proto == 2) != h2 {
			t.Fatalf("status %d, HTTP/%d", n, proto)
		}
		var all sync.WaitGroup
		for range 64 {
			all.Go(func() {
				if n, _ := ask(c); n != 200 {
					t.Errorf("HTTP/2 %v: status %d", h2, n)
				}
			})
		}
		all.Wait()
		c.CloseIdleConnections()
	}
	spoke := map[int]int{}
	var open []*http.Client
	for range maxHTTP2 + 5 {
		c := f.client(true, nil)
		n, proto := ask(c)
		if spoke[proto]++; n != 200 {
			t.Errorf("status %d", n)
		}
		open = append(open, c)
	}
	if spoke[2] != maxHTTP2 || spoke[1] != 5 {
		t.Errorf("connections by version: %v", spoke)
	}
	for _, c := range open {
		c.CloseIdleConnections()
	}
	waitFor(t, "a place for HTTP/2", func() bool {
		c := f.client(true, nil)
		defer c.CloseIdleConnections()
		_, proto := ask(c)
		return proto == 2
	})
}

// maxHeads connections may be in the middle of a head, and with one more the one that began first goes, not one that waits for its
// next request.  A head has maxHead, and more is a 431.
func TestHeadsMakeRoom(t *testing.T) {
	addr := limitedServer(t, newFake("a"), 4*maxHeads, nil)
	dial := func(say string) net.Conn {
		c, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { c.Close() })
		if _, err := io.WriteString(c, say); err != nil {
			t.Fatal(err)
		}
		return c
	}
	ask := func(c net.Conn, field int) int {
		c.SetDeadline(time.Now().Add(5 * time.Second))
		fmt.Fprintf(c, "GET /healthz HTTP/1.1\r\nHost: t\r\nX-A: %s\r\n\r\n", strings.Repeat("a", field))
		r, err := http.ReadResponse(bufio.NewReader(c), nil)
		if err != nil {
			return 0
		}
		defer r.Body.Close()
		io.Copy(io.Discard, r.Body)
		return r.StatusCode
	}
	patient := dial("")
	if n := ask(patient, 1); n != 200 {
		t.Fatal(n)
	}
	const half = "GET /healthz HTTP/1.1\r\nHost: t\r\nX-"
	first := dial(half)
	time.Sleep(20 * time.Millisecond) // (it's the first one that the server sees)
	var last net.Conn
	for range maxHeads - 1 {
		last = dial(half)
	}
	if closed(first, 200*time.Millisecond) {
		t.Error("the first head's connection is closed while there is room")
	}
	last = dial(half)
	if !closed(first, 5*time.Second) {
		t.Errorf("%d connections are in the middle of a head, and the first is still open", maxHeads+1)
	}
	if closed(last, 50*time.Millisecond) {
		t.Error("the last one is closed")
	}
	if n := ask(patient, 1); n != 200 {
		t.Errorf("a connection that waited for its next request: %d", n)
	}
	for field, want := range map[int]int{15 << 10: 200, 24 << 10: 431} { // (numbers of its own: a larger maxHead has to show here)
		if n := ask(dial(""), field); n != want {
			t.Errorf("a head with a field of %d bytes: %d, want %d", field, n, want)
		}
	}
}
