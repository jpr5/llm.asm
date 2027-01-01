//go:build unix

package splitnet

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/netip"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

var key = bytes.Repeat([]byte("0123456789abcde\xf0"), 2)

type logged struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *logged) Write(p []byte) (int, error) { l.mu.Lock(); defer l.mu.Unlock(); return l.b.Write(p) }
func (l *logged) String() string              { l.mu.Lock(); defer l.mu.Unlock(); return l.b.String() }

// machines opens n of them on this one; change alters a machine's configuration first.
func machines(t *testing.T, n int, change func(i int, c *Config)) ([]*Net, *logged) {
	t.Helper()
	log := &logged{}
	at := "127.0.0.1:1" // (machine 1 doesn't dial it)
	nets := make([]*Net, n)
	for i := range n {
		c := Config{Me: i, N: n, At: at, Listen: "127.0.0.1:0", Secret: slices.Clone(key), Same: Same("model", "abc"), Log: slog.New(slog.NewTextHandler(log, nil))}
		if change != nil {
			change(i, &c)
		}
		m, err := Open(c)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(m.Close)
		if i == 0 {
			at = m.Addr().String()
		}
		nets[i] = m
	}
	return nets, log
}

// join lets machines join side by side.
func join(ctx context.Context, nets ...*Net) ([]*Group, []error) {
	g, errs := make([]*Group, len(nets)), make([]error, len(nets))
	var wg sync.WaitGroup
	for i, n := range nets {
		wg.Go(func() { g[i], errs[i] = n.Join(ctx) })
	}
	wg.Wait()
	return g, errs
}

// engines plays the engines: each sends each other one its name and more than a socket holds, and gets the same.
func engines(t *testing.T, groups []*Group) {
	t.Helper()
	const size = 3 << 20
	text := func(from, to int) []byte {
		return bytes.Repeat([]byte(fmt.Sprintf("%d to %d;", from, to)), size/7)
	}
	var wg sync.WaitGroup
	for p, g := range groups {
		if want := fmt.Sprintf("%d/%d:3", p+1, len(groups)); !strings.HasPrefix(g.Arg(3), want) || len(g.Files()) != len(groups)-1 {
			t.Errorf("machine %d: --split %s, %d sockets", p, g.Arg(3), len(g.Files()))
		}
		for i, f := range g.Files() {
			q := i
			if q >= p {
				q++
			}
			c, err := net.FileConn(f)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { c.Close() })
			wg.Go(func() { c.Write(text(p, q)) })
			wg.Go(func() {
				b := make([]byte, len(text(q, p)))
				c.SetReadDeadline(time.Now().Add(20 * time.Second))
				if _, err := io.ReadFull(c, b); err != nil || !bytes.Equal(b, text(q, p)) {
					t.Errorf("machine %d, from %d: %v, other bytes: %v", p, q, err, !bytes.Equal(b, text(q, p)))
				}
			})
		}
	}
	wg.Wait()
}

func ended(g *Group) bool {
	select {
	case <-g.Broken():
		return true
	case <-time.After(10 * time.Second):
		return false
	}
}

func TestGroup(t *testing.T) {
	for n := 2; n <= 4; n++ {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			nets, _ := machines(t, n, nil)
			ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
			defer cancel()
			for round := range 3 { // one group after the other, as after an engine that ended
				groups, errs := join(ctx, nets...)
				if err := errors.Join(errs...); err != nil {
					t.Fatal(err)
				}
				engines(t, groups)
				// the frames that machine 0 writes come to all, and so does their end
				var wg sync.WaitGroup
				in := make([]*os.File, n)
				for p, g := range groups {
					r, w, _ := os.Pipe()
					er, ew, _ := os.Pipe()
					in[p] = w
					g.Frames(r, ew)
					wg.Go(func() {
						b, _ := io.ReadAll(er)
						if string(b) != "one frame, and another" {
							t.Errorf("round %d: machine %d's engine got %q", round, p, b)
						}
					})
				}
				io.WriteString(in[0], "one frame, ")
				io.WriteString(in[0], "and another")
				in[0].Close()
				wg.Wait()
				groups[n-1].Close() // one that ends takes the others with it
				for p, g := range groups {
					if !ended(g) {
						t.Errorf("machine %d's group goes on without machine %d", p, n-1)
					}
				}
			}
		})
	}
}

// A machine that starts over while the others think that all is well: they start over too.
func TestStartOver(t *testing.T) {
	nets, _ := machines(t, 3, nil)
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	groups, errs := join(ctx, nets...)
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}
	again := make(chan error, 1)
	go func() { _, err := nets[2].Join(ctx); again <- err }()
	if !ended(groups[0]) || !ended(groups[1]) {
		t.Fatal("the old group goes on")
	}
	if _, errs := join(ctx, nets[:2]...); errors.Join(errs...) != nil || <-again != nil {
		t.Fatal(errs)
	}
}

func TestStrangers(t *testing.T) {
	nets, log := machines(t, 2, func(i int, c *Config) {
		if i == 1 {
			c.Secret = append([]byte("another"), key...)
		}
	})
	at := nets[0].Addr().String()
	brief, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if _, errs := join(brief, nets...); errs[0] == nil || errs[1] == nil {
		t.Error("another secret joined")
	}
	if !strings.Contains(log.String(), errStranger.Error()) {
		t.Errorf("nothing says why: %s", log)
	}
	conf, err := tlsConfig(key)
	if err != nil {
		t.Fatal(err)
	}
	try := func(name string, change func(c *tls.Config)) {
		c := conf.Clone()
		change(c)
		s, err := tls.Dial("tcp", at, c)
		if err == nil { // in TLS 1.3 the client hears of a refusal with its first read
			send(s, hello{Version: version, N: 2, From: 1, Same: Same("model", "abc")})
			s.SetReadDeadline(time.Now().Add(2 * time.Second))
			_, err = s.Read(make([]byte, 1))
			s.Close()
		}
		var late net.Error
		if (err == nil || errors.As(err, &late) && late.Timeout()) != (name == "the right one") {
			t.Errorf("%s: %v", name, err)
		}
	}
	other, _ := tlsConfig(append([]byte("x"), key...))
	try("the right one", func(c *tls.Config) {})
	try("no certificate", func(c *tls.Config) { c.Certificates = nil })
	try("another key", func(c *tls.Config) { c.Certificates = other.Certificates; c.VerifyConnection = nil })
	try("TLS 1.2", func(c *tls.Config) { c.MinVersion, c.MaxVersion = tls.VersionTLS12, tls.VersionTLS12 })
	// the certificate of a machine, seen before, with a key that isn't its
	try("the right certificate without its key", func(c *tls.Config) {
		c.Certificates = []tls.Certificate{{Certificate: conf.Certificates[0].Certificate, PrivateKey: other.Certificates[0].PrivateKey}}
	})
	c, err := net.Dial("tcp", at)
	if err != nil {
		t.Fatal(err)
	}
	io.WriteString(c, "GET / HTTP/1.1\r\n\r\n")
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	if b, _ := io.ReadAll(c); bytes.Contains(b, []byte("TIE")) || len(b) > 16 {
		t.Errorf("plain text got %q", b)
	}
	c.Close()
}

// A server with another key at machine 0's address gets nothing from a machine.
func TestFalseMachineZero(t *testing.T) {
	other, _ := tlsConfig(append([]byte("x"), key...))
	other.VerifyConnection = nil
	l, err := tls.Listen("tcp", "127.0.0.1:0", other)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	got := make(chan int, 16)
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			c.SetDeadline(time.Now().Add(2 * time.Second))
			k, _ := c.Read(make([]byte, 100))
			c.Close()
			got <- k
		}
	}()
	n, err := Open(Config{Me: 1, N: 2, At: l.Addr().String(), Secret: slices.Clone(key), Log: slog.New(slog.DiscardHandler)})
	if err != nil {
		t.Fatal(err)
	}
	defer n.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if _, err := n.Join(ctx); err == nil {
		t.Error("it joined")
	}
	if k := <-got; k != 0 {
		t.Errorf("it sent %d bytes", k)
	}
}

func TestOthers(t *testing.T) {
	nets, _ := machines(t, 2, func(i int, c *Config) {
		if i == 1 {
			c.Same = Same("model", "abd")
		}
	})
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	_, errs := join(ctx, nets...)
	var ref *Refused
	if !errors.As(errs[1], &ref) || !strings.Contains(ref.Why, "another model: machine 1 has abc, the other one abd") {
		t.Errorf("another model: %v", errs[1])
	}
	for _, h := range []hello{{N: 3, From: 1}, {N: 2, From: 0}, {N: 2, From: 2}, {N: 2, From: 1, To: 1}, {N: 2, From: -1}} {
		c, err := tls.Dial("tcp", nets[0].Addr().String(), nets[0].tls)
		if err != nil {
			t.Fatal(err)
		}
		h.Version = version
		send(c, h)
		c.SetReadDeadline(time.Now().Add(5 * time.Second))
		if a, err := receive(c); err != nil || a.Refused == "" {
			t.Errorf("%+v: %+v, %v", h, a, err)
		}
		c.Close()
	}
	// a length that nobody sends takes no memory
	c, err := tls.Dial("tcp", nets[0].Addr().String(), nets[0].tls)
	if err != nil {
		t.Fatal(err)
	}
	c.Write([]byte{0xFF, 0xFF, 0xFF, 0xFF})
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := c.Read(make([]byte, 1)); err == nil {
		t.Error("4 GiB of a first message are awaited")
	}
}

func TestParse(t *testing.T) {
	for _, x := range [][2]string{{"", "a"}, {"1", "a"}, {"0/2", "a"}, {"3/2", "a"}, {"-1/2", "a"}, {"1/1", "a"}, {"1/9", "a"}, {"1/2x", "a"},
		{"1/2", ""}, {"1/2", ":7070"}, {"1/2", "a:"}, {"1/2", "a:0"}, {"1/2", "a:70700"}, {"1/2", "a:x"}, {"1/2", "a,b"}, {"1/2", "http://a"}} {
		if _, _, at, err := Parse(x[0], x[1]); err == nil {
			t.Errorf("%q with %q is taken: %q", x[0], x[1], at)
		}
	}
	for in, want := range map[string]string{"10.0.0.1": "10.0.0.1:7070", " 10.0.0.1:81 ": "10.0.0.1:81", "::1": "[::1]:7070", "[::1]": "[::1]:7070", "[::1]:2": "[::1]:2", "one.example": "one.example:7070"} {
		if me, n, at, err := Parse("2/3", in); me != 1 || n != 3 || at != want || err != nil {
			t.Errorf("%q: %d %d %q %v", in, me, n, at, err)
		}
	}
	for size, good := range map[int]bool{0: false, 31: false, 32: true, 4096: true, 4097: false} {
		p := t.TempDir() + "/k"
		os.WriteFile(p, bytes.Repeat([]byte("\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\xff"), size)[:size], 0o600)
		if _, err := Secret(p); (err == nil) != good {
			t.Errorf("a secret of %d bytes: %v", size, err)
		}
	}
}

func TestSecretText(t *testing.T) {
	secret, code := NewCode()
	digits := hex.EncodeToString(secret)
	for text, good := range map[string]bool{code: true, code + "\n": true, strings.ToLower(strings.ReplaceAll(code, "-", " ")): true, code[:len(code)-1]: false,
		digits: true, strings.ToUpper(digits) + "\n": true, digits[2:]: false, strings.Repeat("5f", 32): false, strings.Repeat("\x00", 32): false,
		"correct horse battery staple, and nobody will ever think of this one": false} {
		p := t.TempDir() + "/k"
		os.WriteFile(p, []byte(text), 0o600)
		if _, err := Secret(p); (err == nil) != good {
			t.Errorf("%q: %v", text, err)
		}
	}
	if !bytes.Equal(ParseCode(code), secret) || len(secret) != 32 || len(code) != 64 {
		t.Errorf("%q of %d bytes", code, len(secret))
	}
}

// knock is a machine with the secret that says h.
func knock(t *testing.T, n *Net, h hello) hello {
	t.Helper()
	c, err := tls.Dial("tcp", n.Addr().String(), n.tls)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	h.Version = version
	send(c, h)
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	a, _ := receive(c)
	return a
}

// Whoever has the secret and can't join leaves a group that runs alone.
func TestLateOnes(t *testing.T) {
	nets, log := machines(t, 3, nil)
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	groups, errs := join(ctx, nets...)
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}
	same := Same("model", "abc")
	for _, x := range []struct {
		h    hello
		says string
	}{
		{hello{N: 3, From: 1, ID: "x", Same: same}, "two machines were started as 2/3"},
		{hello{N: 3, From: 1, ID: "x", Same: Same("model", "abd")}, "another model"},
		{hello{N: 3, From: 1, ID: nets[1].id, Same: Same("model", "abd")}, "another model"},
		{hello{N: 5, From: 2, Same: same}, "one was started as 3/5 and one as 1/3"},
		{hello{N: 3, From: 2, To: 1, Same: same}, "every machine has to be given machine 1's"},
	} {
		if a := knock(t, nets[0], x.h); !strings.Contains(a.Refused, x.says) {
			t.Errorf("%+v: %q", x.h, a.Refused)
		}
	}
	if a := knock(t, nets[0], hello{N: 3, From: 1, Ask: true}); !slices.Equal(a.Same, same) {
		t.Errorf("asked: %+v", a)
	}
	select {
	case <-groups[0].Broken():
		t.Fatalf("the group ended: %v", groups[0].Why())
	case <-time.After(200 * time.Millisecond):
	}
	groups[2].Leave("error: \x1b[2Jno\nmemory")
	if !ended(groups[0]) || groups[0].Why() == nil || !strings.HasSuffix(groups[0].Why().Error(), "machine 3 has ended: error: ?[2Jno?memory") {
		t.Errorf("machine 1 says %v", groups[0].Why())
	}
	if l := log.String(); strings.Contains(l, "\x1b") {
		t.Errorf("%q", l)
	}
}

// Connections that say nothing keep no machine out, and don't fill the log.
func TestFlood(t *testing.T) {
	nets, log := machines(t, 2, nil)
	var l []net.Conn
	for range 100 {
		c, err := net.Dial("tcp", nets[0].Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		l = append(l, c)
	}
	defer func() {
		for _, c := range l {
			c.Close()
		}
	}()
	time.Sleep(200 * time.Millisecond)
	open := 0
	for _, c := range l {
		c.SetReadDeadline(time.Now().Add(20 * time.Millisecond))
		if _, err := c.Read(make([]byte, 1)); errors.Is(err, os.ErrDeadlineExceeded) {
			open++
		}
	}
	if k := strings.Count(log.String(), "a connection was refused"); open != maxFromOne || k != 1 {
		t.Errorf("%d of 100 silent connections are open, and %d lines say so", open, k)
	}
	// from other addresses: the one with the most makes room
	s := &strangers{from: map[netip.Prefix][]net.Conn{}}
	var closed []string
	from := func(ip string) net.Conn { return &fake{at: ip, closed: &closed} }
	for i := range maxStrangers {
		if !s.add(from(fmt.Sprintf("10.0.%d.1", i/maxFromOne))) {
			t.Fatal(i)
		}
	}
	if c := from("192.0.2.1"); s.add(c) || s.all != maxStrangers || len(closed) != 1 || !strings.HasPrefix(closed[0], "10.0.") {
		t.Errorf("the newcomer: %v", closed)
	}
	if a, b := origin(from("2001:db8::1")), origin(from("2001:db8::2")); a != b {
		t.Errorf("%v and %v count apart", a, b)
	}
}

type fake struct {
	net.Conn
	at     string
	closed *[]string
}

func (f *fake) RemoteAddr() net.Addr { return &net.TCPAddr{IP: net.ParseIP(f.at), Port: 1} }
func (f *fake) Close() error         { *f.closed = append(*f.closed, f.at); return nil }

// What machine 1 gives as an address is one, and none that leads to this machine itself or nowhere.
func TestAddresses(t *testing.T) {
	conf, _ := tlsConfig(key)
	for _, bad := range []string{"", "one.example:1", "0.0.0.0:7070", "224.0.0.1:1", "10.0.0.1", "10.0.0.1:0", "[::]:1"} {
		l, err := tls.Listen("tcp", "127.0.0.1:0", conf)
		if err != nil {
			t.Fatal(err)
		}
		go func() {
			c, err := l.Accept()
			if err == nil {
				receive(c)
				send(c, hello{Version: version, Group: "g", At: []string{"", bad, ""}})
			}
		}()
		n, err := Open(Config{Me: 2, N: 3, At: l.Addr().String(), Secret: slices.Clone(key), Log: slog.New(slog.DiscardHandler)})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		if _, err := n.Join(ctx); err == nil || !strings.Contains(err.Error(), "as machine 2's address") {
			t.Errorf("%q: %v", bad, err)
		}
		cancel()
		n.Close()
		l.Close()
	}
}
