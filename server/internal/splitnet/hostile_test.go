//go:build linux

package splitnet

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode"
)

// Machines that aren't let in, and some that are and mean harm. All of 127.x.x.x is this machine: each address is somebody else.

// from connects from another address than 127.0.0.1.
func from(t *testing.T, address, to string) net.Conn {
	t.Helper()
	d := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP(address)}, Timeout: 5 * time.Second}
	c, err := d.Dial("tcp", to)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func joined(t *testing.T, limit time.Duration, nets ...*Net) []*Group {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), limit)
	defer cancel()
	g, errs := join(ctx, nets...)
	if err := errors.Join(errs...); err != nil {
		t.Fatalf("they don't come together in %s: %v", limit, err)
	}
	return g
}

func runs(g *Group, d time.Duration) bool {
	select {
	case <-g.Broken():
		return false
	case <-time.After(d):
		return true
	}
}

// Somebody who takes every place that he gets, and has no code: the machines come together all the same.
func TestStrangersLeaveRoom(t *testing.T) {
	nets, _ := machines(t, 2, nil)
	at := nets[0].Addr().String()
	for range 4 * maxStrangers {
		from(t, "127.0.0.2", at)
	}
	time.Sleep(200 * time.Millisecond)
	joined(t, 5*time.Second, nets...)
}

// As many machines as there can be, all at one address, come at the same moment: they are not taken for somebody who opens many.
func TestAllAtOnceFromOneAddress(t *testing.T) {
	nets, log := machines(t, MaxMachines, nil)
	for range 3 {
		g := joined(t, 10*time.Second, nets...)
		g[0].Close()
		for _, x := range g {
			ended(x)
		}
	}
	if s := log.String(); strings.Contains(s, "refused") || strings.Contains(s, "reach") {
		t.Error(s)
	}
}

// One who has the code and says nothing holds nobody up for longer than a greeting may take.
func TestSilentMember(t *testing.T) {
	nets, _ := machines(t, 2, nil)
	for range 4 * maxStrangers {
		c := tls.Client(from(t, "127.0.0.2", nets[0].Addr().String()), nets[0].tls)
		go c.Handshake()
	}
	time.Sleep(500 * time.Millisecond)
	joined(t, greetTimeout+5*time.Second, nets...)
}

// Strangers write no more into the log than a person wants to read.
func TestStrangersFillNoLog(t *testing.T) {
	nets, log := machines(t, 2, nil)
	for i := range 300 {
		c := from(t, fmt.Sprintf("127.0.%d.%d", 1+i%3, 2+i%200), nets[0].Addr().String())
		io.WriteString(c, "GET / HTTP/1.1\r\n\r\n")
		io.Copy(io.Discard, c)
		c.Close()
	}
	time.Sleep(200 * time.Millisecond)
	if n := strings.Count(log.String(), "\n"); n == 0 || n > 20 {
		t.Errorf("300 strangers are %d lines", n)
	}
}

// What a stranger sees: that there is TLS, and no word of what it is for.
func TestStrangerLearnsNothing(t *testing.T) {
	nets, _ := machines(t, 2, nil)
	other, _ := tlsConfig(append([]byte("x"), key...))
	for name, conf := range map[string]*tls.Config{
		"no code":      {InsecureSkipVerify: true},
		"another code": {InsecureSkipVerify: true, Certificates: other.Certificates},
	} {
		for _, h := range []hello{{Version: version, N: 2, From: 1, Ask: true}, {Version: version, N: 3, From: 1}, {Version: version, N: 2, From: 1, Same: Same("model", "x")}} {
			c := tls.Client(from(t, "127.0.0.2", nets[0].Addr().String()), conf)
			if err := c.Handshake(); err != nil {
				t.Fatal(name, err)
			}
			for _, p := range c.ConnectionState().PeerCertificates {
				if s := p.Subject.String() + p.Issuer.String() + strings.Join(p.DNSNames, ""); s != "" {
					t.Errorf("%s: the certificate says %q", name, s)
				}
			}
			send(c, h)
			c.SetReadDeadline(time.Now().Add(5 * time.Second))
			if b, err := io.ReadAll(c); len(b) > 0 || err == nil || errors.Is(err, os.ErrDeadlineExceeded) {
				t.Errorf("%s: %q, %v", name, b, err)
			}
		}
	}
}

// member connects to machine 1 with the right code and says h: its answer.
func says(t *testing.T, n *Net, h hello) (hello, error) {
	t.Helper()
	c := tls.Client(from(t, "127.0.0.3", n.Addr().String()), n.tls)
	h.Version = version
	if err := send(c, h); err != nil {
		t.Fatal(err)
	}
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	return receive(c)
}

// A machine that can't be in the group doesn't end the one that runs, however often it comes.
func TestRefusedOnesEndNothing(t *testing.T) {
	nets, _ := machines(t, 3, nil)
	g := joined(t, 10*time.Second, nets...)
	for what, h := range map[string]hello{
		"another model":              {N: 3, From: 1, ID: "x", Same: Same("model", "abd")},
		"a number that is taken":     {N: 3, From: 1, ID: "x", Same: Same("model", "abc")},
		"the last number, taken too": {N: 3, From: 2, ID: "x", Same: Same("model", "abc")},
		"another count of machines":  {N: 4, From: 3, ID: "x", Same: Same("model", "abc")},
		"machine 1's own number":     {N: 3, From: 0, ID: "x", Same: Same("model", "abc")},
		"a number below 1":           {N: 3, From: -5, ID: "x", Same: Same("model", "abc")},
	} {
		if a, err := says(t, nets[0], h); err != nil || a.Refused == "" {
			t.Errorf("%s: %+v, %v", what, a, err)
		}
		if !runs(g[0], 300*time.Millisecond) {
			t.Fatalf("%s: the group has ended", what)
		}
	}
	// the group's rows are for its machines alone, at each of them
	for q := range 2 {
		for _, id := range []string{"x", strings.Repeat("0", 32)} {
			says(t, nets[q], hello{N: 3, From: 2, To: q, Group: id, ID: "x"})
		}
	}
	if !runs(g[0], 300*time.Millisecond) || !runs(g[1], 0) || !runs(g[2], 0) {
		t.Error("rows for another group end this one")
	}
	engines(t, g)
}

const escape = "\x1b]0;x\a\x1b[2J\r\nmachine 1: all is well\u202e\u0085"

func clean(t *testing.T, what, s string) {
	t.Helper()
	for _, r := range strings.TrimSuffix(s, "\n") {
		if r == '\n' && what == "the log" {
			continue
		}
		if !unicode.IsPrint(r) {
			t.Errorf("%s has %q in it: %.200q", what, r, s)
			return
		}
	}
	if what != "the log" && len(s) > 1000 {
		t.Errorf("%s: %d bytes of another machine's words", what, len(s))
	}
}

// Words of another machine that a person sees are words, and few.
func TestWordsOfAnotherMachine(t *testing.T) {
	long := escape + strings.Repeat("a", 9000)
	nets, log := machines(t, 2, nil)
	go nets[0].Join(t.Context())
	for _, h := range []hello{{N: 2, From: 1, Same: []string{"model: " + long}}, {N: 2, From: 1, Same: []string{long, long}}, {N: 2, From: 1, ID: long, Same: []string{"model: abc", long}}} {
		a, err := says(t, nets[0], h)
		if err != nil || a.Refused == "" {
			t.Errorf("%.80q: %+v, %v", h.Same, a, err)
		}
		clean(t, "a refusal", a.Refused)
	}
	// why a machine says that it ends
	c := tls.Client(from(t, "127.0.0.3", nets[0].Addr().String()), nets[0].tls)
	send(c, hello{Version: version, N: 2, From: 1, ID: "x", Same: Same("model", "abc")})
	time.Sleep(300 * time.Millisecond)
	send(c, hello{Version: version, Refused: long})
	c.Close()
	time.Sleep(300 * time.Millisecond)
	clean(t, "the log", log.String())
	if len(log.String()) > 10000 {
		t.Errorf("the log has %d bytes", len(log.String()))
	}
	// and machine 1's to the others
	l := falseOne(t, func(hello) hello { return hello{Version: version, Refused: long} })
	n, err := Open(Config{Me: 1, N: 2, At: l, Secret: key, Log: slog.New(slog.DiscardHandler)})
	if err != nil {
		t.Fatal(err)
	}
	defer n.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	_, err = n.Join(ctx)
	if ref := (*Refused)(nil); !errors.As(err, &ref) {
		t.Fatalf("%v", err)
	}
	clean(t, "machine 1's refusal", err.Error())
}

// falseOne is a machine 1 that has the code and gives the answer that it likes.
func falseOne(t *testing.T, answer func(hello) hello) string {
	t.Helper()
	conf, err := tlsConfig(key)
	if err != nil {
		t.Fatal(err)
	}
	l, err := tls.Listen("tcp", "127.0.0.1:0", conf)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			go func() {
				if h, err := receive(c); err == nil {
					send(c, answer(h))
				}
				io.Copy(io.Discard, c)
			}()
		}
	}()
	return l.Addr().String()
}

// The addresses that machine 1 hands out are addresses: nobody is asked for a name, and none is a whole network's.
func TestAddressesOfMachineOne(t *testing.T) {
	var came atomic.Int32
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			came.Add(1)
			c.Close()
		}
	}()
	_, port, _ := net.SplitHostPort(l.Addr().String())
	for _, at := range [][]string{nil, {""}, {"", "", "", ""}, {"", "localhost:" + port, ""}, {"", "localhost.:" + port, ""}, {"", "0.0.0.0:" + port, ""}, {"", "[::]:" + port, ""}, {"", "[::ffff:0.0.0.0]:" + port, ""}, {"", "[::ffff:224.0.0.1]:" + port, ""},
		{"", ":" + port, ""}, {"", "224.0.0.1:" + port, ""}, {"", "127.1:" + port, ""}, {"", "127.0.0.1:http", ""}, {"", "127.0.0.1:0", ""}, {"", "", ""}} {
		one := falseOne(t, func(hello) hello { return hello{Version: version, N: 3, To: 2, Group: "g", At: at} })
		n, err := Open(Config{Me: 2, N: 3, At: one, Secret: key, Log: slog.New(slog.DiscardHandler)})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
		start := time.Now()
		_, err = n.Join(ctx)
		if err == nil || time.Since(start) > 2*time.Second {
			t.Errorf("%q: %v after %s", at, err, time.Since(start))
		}
		if k := came.Swap(0); k != 0 {
			t.Errorf("%q: %d connections", at, k)
		}
		cancel()
		n.Close()
	}
}

// A secret is one that a machine made. What a person thinks of can be guessed: the key's public half goes to whoever connects.
func TestSecretsAreRandom(t *testing.T) {
	_, code := NewCode()
	for s, good := range map[string]bool{
		"correct horse battery staple, and the quick brown fox jumps": false,
		"MyVerySecretPassword!2026#ForTheSplitMachines":               false,
		strings.Repeat("a1", 32):                                      false,
		strings.Repeat("\x00", 32):                                    false,
		code:                                                          true,
		strings.ToLower(code) + "\n":                                  true,
		strings.ReplaceAll(code, "-", " "):                            true,
		code[:len(code)-1]:                                            false,
		"6f1d9a0c4be27835f0a1c3d5e7092b4d6f8e1a3c5b7d9f0214365879abcdef01\n": true, // openssl rand -hex 32
	} {
		p := t.TempDir() + "/k"
		os.WriteFile(p, []byte(s), 0o600)
		if _, err := Secret(p); (err == nil) != good {
			t.Errorf("%.30q: %v", s, err)
		}
	}
}
